//! CUDA kernels. The driver and NVIDIA's run-time compiler are loaded when needed, so building this
//! takes no CUDA installation, and machines without a GPU can still use the CPU.

use std::{
    cell::Cell,
    ffi::{CStr, CString, c_char, c_int, c_uint, c_void},
    hash::{DefaultHasher, Hash, Hasher},
    ops::Range,
    path::PathBuf,
    ptr::{null, null_mut},
    rc::Rc,
    sync::OnceLock,
    time::Instant,
};

use anyhow::{Context, Result, bail, ensure};
use half::f16;

use crate::{
    container::Container,
    grouped::Format,
    matrix::{Input, Matrix, mul_all},
    model::Model,
    trellis::{CHUNK, LANES},
};

/// An address in GPU memory.
pub(crate) type Address = u64;

unsafe extern "C" {
    fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(library: *mut c_void, name: *const c_char) -> *mut c_void;
}

/// Open the first of these libraries that exists.
fn open(names: &[String]) -> Option<*mut c_void> {
    const RTLD_NOW: c_int = 2;
    names.iter().find_map(|name| {
        let name = CString::new(name.as_str()).ok()?;
        // SAFETY: a valid string. These libraries can be loaded at any time.
        let library = unsafe { dlopen(name.as_ptr(), RTLD_NOW) };
        (!library.is_null()).then_some(library)
    })
}

/// Declares a struct of functions, and how to find them in a library.
macro_rules! library {
    ($name:ident { $($function:ident = $symbol:literal ($($arg:ty),*);)* }) => {
        #[derive(Clone, Copy)]
        struct $name { $($function: unsafe extern "C" fn($($arg),*) -> c_int,)* }

        impl $name {
            fn find(library: *mut c_void) -> Result<Self> {
                Ok(Self {
                    $($function: {
                        // SAFETY: the library is open, and stays so.
                        let symbol = unsafe { dlsym(library, $symbol.as_ptr()) };
                        ensure!(!symbol.is_null(), "{:?} is missing; the library is too old", $symbol);
                        // SAFETY: declared as in NVIDIA's headers.
                        unsafe { std::mem::transmute::<*mut c_void, unsafe extern "C" fn($($arg),*) -> c_int>(symbol) }
                    },)*
                })
            }
        }
    };
}

library!(Driver {
    init = c"cuInit"(c_uint);
    error_name = c"cuGetErrorName"(c_int, *mut *const c_char);
    device_count = c"cuDeviceGetCount"(*mut c_int);
    device_get = c"cuDeviceGet"(*mut c_int, c_int);
    device_name = c"cuDeviceGetName"(*mut c_char, c_int, c_int);
    device_attribute = c"cuDeviceGetAttribute"(*mut c_int, c_int, c_int);
    context_create = c"cuCtxCreate_v2"(*mut *mut c_void, c_uint, c_int);
    context_destroy = c"cuCtxDestroy_v2"(*mut c_void);
    context_use = c"cuCtxSetCurrent"(*mut c_void);
    context_synchronize = c"cuCtxSynchronize"();
    memory_info = c"cuMemGetInfo_v2"(*mut usize, *mut usize);
    allocate = c"cuMemAlloc_v2"(*mut Address, usize);
    free = c"cuMemFree_v2"(Address);
    clear = c"cuMemsetD8_v2"(Address, u8, usize);
    upload = c"cuMemcpyHtoD_v2"(Address, *const c_void, usize);
    download = c"cuMemcpyDtoH_v2"(*mut c_void, Address, usize);
    copy = c"cuMemcpyDtoD_v2"(Address, Address, usize);
    module_load = c"cuModuleLoadData"(*mut *mut c_void, *const c_void);
    module_function = c"cuModuleGetFunction"(*mut *mut c_void, *mut c_void, *const c_char);
    func_set_attribute = c"cuFuncSetAttribute"(*mut c_void, c_int, c_int);
    launch = c"cuLaunchKernel"(
        *mut c_void, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, *mut c_void, *const *const c_void,
        *const *const c_void
    );
});

library!(Compiler {
    create = c"nvrtcCreateProgram"(
        *mut *mut c_void, *const c_char, *const c_char, c_int, *const *const c_char, *const *const c_char
    );
    destroy = c"nvrtcDestroyProgram"(*mut *mut c_void);
    compile = c"nvrtcCompileProgram"(*mut c_void, c_int, *const *const c_char);
    log_size = c"nvrtcGetProgramLogSize"(*mut c_void, *mut usize);
    log = c"nvrtcGetProgramLog"(*mut c_void, *mut c_char);
    code_size = c"nvrtcGetCUBINSize"(*mut c_void, *mut usize);
    code = c"nvrtcGetCUBIN"(*mut c_void, *mut c_char);
});

impl Driver {
    /// The driver, if there is one with at least one GPU.
    fn get() -> Option<&'static Self> {
        static DRIVER: OnceLock<Option<Driver>> = OnceLock::new();
        let load = || {
            let driver = Self::find(open(&["libcuda.so.1".into()])?).ok()?;
            let mut count = 0;
            // SAFETY: plain calls, with a valid pointer.
            let ok = unsafe { (driver.init)(0) == 0 && (driver.device_count)(&mut count) == 0 };
            (ok && count > 0).then_some(driver)
        };
        DRIVER.get_or_init(load).as_ref()
    }

    fn check(&self, status: c_int, what: &str) -> Result<()> {
        if status == 0 {
            return Ok(());
        }
        let mut name = null();
        // SAFETY: gives a static string, or leaves null.
        unsafe { (self.error_name)(status, &mut name) };
        if name.is_null() {
            bail!("{what}: CUDA error {status}");
        }
        // SAFETY: not null, so it's a static string.
        bail!("{what}: {}", unsafe { CStr::from_ptr(name) }.to_string_lossy())
    }
}

/// Whether there's a GPU that CUDA can use.
pub fn available() -> bool {
    Driver::get().is_some()
}

/// A CUDA context. Not `Send`, so it stays on the thread that made it.
struct Device {
    driver: &'static Driver,
    context: *mut c_void,
    /// Bytes of all [`Copies`].
    copied: Cell<usize>,
}

impl Device {
    /// The driver, with this context in use. There can be several, as each [`Gpu`] has its own.
    fn driver(&self) -> &'static Driver {
        // SAFETY: the context exists as long as `self`. If this failed, so will what comes next.
        unsafe { (self.driver.context_use)(self.context) };
        self.driver
    }

    /// Free bytes of the GPU's memory, and all of them.
    fn memory(&self) -> Result<(usize, usize)> {
        let (driver, mut free, mut total) = (self.driver(), 0, 0);
        // SAFETY: valid pointers.
        let status = unsafe { (driver.memory_info)(&mut free, &mut total) };
        driver.check(status, "asking for free GPU memory")?;
        Ok((free, total))
    }

    /// Memory with anything in it.
    fn allocate(self: &Rc<Self>, len: usize) -> Result<Buffer> {
        let (driver, mut address) = (self.driver(), 0);
        // SAFETY: a valid pointer.
        let status = unsafe { (driver.allocate)(&mut address, len.max(1)) };
        if let Err(error) = driver.check(status, "allocating GPU memory") {
            let (free, total) = self.memory()?;
            return Err(error.context(format!(
                "needs {:.1} GB more GPU memory, but only {:.1} of {:.1} GB are free",
                len as f64 / 1e9,
                free as f64 / 1e9,
                total as f64 / 1e9
            )));
        }
        Ok(Buffer {
            device: self.clone(),
            address,
            len,
        })
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        // SAFETY: buffers keep the device alive, so nothing uses the context any more.
        unsafe { (self.driver.context_destroy)(self.context) };
    }
}

/// GPU memory, freed when dropped.
pub(crate) struct Buffer {
    device: Rc<Device>,
    address: Address,
    len: usize,
}

impl Drop for Buffer {
    fn drop(&mut self) {
        // SAFETY: allocated by `Gpu::allocate`. The driver waits for work that uses it.
        unsafe { (self.device.driver().free)(self.address) };
    }
}

impl Buffer {
    pub(crate) fn address(&self) -> Address {
        self.address
    }

    /// Copy out a range of bytes, once earlier work is done.
    pub(crate) fn read(&self, range: Range<usize>) -> Result<Vec<u8>> {
        let mut out = vec![0u8; range.len()];
        self.read_into(range.start, &mut out)?;
        Ok(out)
    }

    /// Copy out values from a byte offset on, once earlier work is done.
    pub(crate) fn read_into<T: Plain>(&self, start: usize, out: &mut [T]) -> Result<()> {
        let len = size_of_val(out);
        assert!(start + len <= self.len);
        if len == 0 {
            return Ok(());
        }
        let driver = self.device.driver();
        // SAFETY: in bounds on both sides, and any bytes are valid values.
        let status = unsafe { (driver.download)(out.as_mut_ptr().cast(), self.address + start as u64, len) };
        driver.check(status, "reading GPU memory")
    }

    /// Copy values in at a byte offset, in order with launched kernels.
    pub(crate) fn write<T: Plain>(&self, start: usize, data: &[T]) -> Result<()> {
        let len = size_of_val(data);
        assert!(start + len <= self.len);
        if len == 0 {
            return Ok(());
        }
        let driver = self.device.driver();
        // SAFETY: in bounds on both sides.
        let status = unsafe { (driver.upload)(self.address + start as u64, data.as_ptr().cast(), len) };
        driver.check(status, "writing GPU memory")
    }
}

/// Most bytes of [`Copies`] on a GPU, and how many they leave free there. A session's checkpoint is 180 MB, and a
/// server keeps up to two for each slot.
pub(crate) const COPIES_MOST: usize = 2 << 30;
const COPIES_SPARE: usize = 256 << 20;

/// Parts of buffers, copied one after another to other memory of the same GPU.
pub(crate) struct Copies(Buffer);

impl Copies {
    /// Copy parts of buffers, after everything launched before. `None` if there's no room for more copies.
    pub(crate) fn new(parts: &[(&Buffer, Range<usize>)]) -> Result<Option<Self>> {
        let Some((first, _)) = parts.first() else {
            return Ok(None);
        };
        let device = &first.device;
        let len: usize = parts.iter().map(|(_, range)| range.len()).sum();
        if device.copied.get() + len > COPIES_MOST || device.memory()?.0 < len + COPIES_SPARE {
            return Ok(None);
        }
        let copies = Self(device.allocate(len)?);
        device.copied.set(device.copied.get() + len);
        copies.transfer(parts, false)?;
        Ok(Some(copies))
    }

    /// Put the copies back, in order with launched kernels. The parts must be as long as the copied ones.
    pub(crate) fn restore(&self, parts: &[(&Buffer, Range<usize>)]) -> Result<()> {
        self.transfer(parts, true)
    }

    fn transfer(&self, parts: &[(&Buffer, Range<usize>)], back: bool) -> Result<()> {
        let Self(copy) = self;
        let driver = copy.device.driver();
        let mut at = 0;
        for (buffer, range) in parts {
            assert!(Rc::ptr_eq(&buffer.device, &copy.device), "copies stay on their GPU");
            assert!(range.end <= buffer.len && at + range.len() <= copy.len);
            let (here, there) = (copy.address + at as u64, buffer.address + range.start as u64);
            let (to, from) = if back { (there, here) } else { (here, there) };
            if !range.is_empty() {
                // SAFETY: in bounds on both sides, which are different buffers.
                driver.check(unsafe { (driver.copy)(to, from, range.len()) }, "copying GPU memory")?;
            }
            at += range.len();
        }
        assert!(at == copy.len, "not the parts that were copied");
        Ok(())
    }

    /// All copied bytes, once earlier work is done.
    pub(crate) fn read(&self) -> Result<Vec<u8>> {
        self.0.read(0..self.0.len)
    }
}

impl Drop for Copies {
    fn drop(&mut self) {
        let copied = &self.0.device.copied;
        copied.set(copied.get() - self.0.len);
    }
}

/// Numbers, for which any bytes are valid.
pub(crate) trait Plain: Copy {}
impl Plain for u8 {}
impl Plain for u32 {}
impl Plain for f32 {}

#[derive(Clone, Copy)]
pub(crate) struct Kernel(*mut c_void);

/// How many inputs matrix kernels can take at once, in the order they're used.
pub(crate) const WIDTHS: [usize; 5] = [16, 8, 4, 2, 1];

pub struct Gpu {
    device: Rc<Device>,
    module: *mut c_void,
    name: String,
    sm_count: usize,
}

impl Gpu {
    /// Use the first GPU. `CUDA_VISIBLE_DEVICES` can choose another.
    pub fn new() -> Result<Self> {
        let driver = Driver::get().context("no NVIDIA GPU, or no driver")?;
        let (mut id, mut major, mut minor, mut sm_count) = (0, 0, 0, 0);
        let mut name = [0 as c_char; 128];
        let mut context = null_mut();
        // Attributes 16, 75, and 76 are SM count and compute capability (major, minor).
        // SAFETY: valid pointers, and the length of `name`.
        unsafe {
            driver.check((driver.device_get)(&mut id, 0), "finding a GPU")?;
            driver.check((driver.device_name)(name.as_mut_ptr(), 127, id), "naming the GPU")?;
            driver.check((driver.device_attribute)(&mut sm_count, 16, id), "querying the GPU")?;
            driver.check((driver.device_attribute)(&mut major, 75, id), "querying the GPU")?;
            driver.check((driver.device_attribute)(&mut minor, 76, id), "querying the GPU")?;
            driver.check((driver.context_create)(&mut context, 0, id), "starting CUDA")?;
        }
        let device = Rc::new(Device {
            driver,
            context,
            copied: Cell::new(0),
        });
        let code = kernels(include_str!("cherrin.cu"), major, minor)?;
        let mut module = null_mut();
        // SAFETY: `code` is a complete image, which is copied.
        driver.check(
            unsafe { (driver.module_load)(&mut module, code.as_ptr().cast()) },
            "loading kernels",
        )?;
        // SAFETY: zeroed beforehand, and the driver writes less than its length.
        let name = unsafe { CStr::from_ptr(name.as_ptr()) };
        Ok(Self {
            device,
            module,
            name: name.to_string_lossy().into_owned(),
            sm_count: (sm_count as usize).max(1),
        })
    }

    /// Such as "NVIDIA GeForce RTX 3060".
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Number of streaming multiprocessors on this GPU.
    pub(crate) fn sm_count(&self) -> usize {
        self.sm_count
    }

    pub(crate) fn kernel(&self, name: &str) -> Result<Kernel> {
        let mut kernel = null_mut();
        let symbol = CString::new(name)?;
        let driver = self.device.driver();
        // SAFETY: a loaded module and a valid string.
        let status = unsafe { (driver.module_function)(&mut kernel, self.module, symbol.as_ptr()) };
        driver.check(status, name)?;
        Ok(Kernel(kernel))
    }

    /// Ask the driver for a specific shared-memory carveout percentage (best-effort hint).
    pub(crate) fn set_shared_carveout(&self, kernel: Kernel, percent: c_int) {
        const CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT: c_int = 9;
        let driver = self.device.driver();
        // SAFETY: `kernel.0` is a live CUfunction from this context.
        unsafe {
            (driver.func_set_attribute)(kernel.0, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, percent);
        }
    }

    /// The variants of a kernel for some widths, named after them.
    pub(crate) fn kernels<const N: usize>(&self, name: &str, widths: [usize; N]) -> Result<[Kernel; N]> {
        let all: Vec<Kernel> = widths
            .iter()
            .map(|width| self.kernel(&format!("{name}_{width}")))
            .collect::<Result<_>>()?;
        Ok(all.try_into().ok().expect("one kernel per width"))
    }

    /// Zeroed memory.
    pub(crate) fn allocate(&self, len: usize) -> Result<Buffer> {
        let buffer = self.device.allocate(len)?;
        let driver = self.device.driver();
        // SAFETY: just allocated, with this length.
        driver.check(unsafe { (driver.clear)(buffer.address, 0, len) }, "clearing GPU memory")?;
        Ok(buffer)
    }

    /// Bytes of all [`Copies`] on this GPU.
    #[cfg(test)]
    pub(crate) fn copied(&self) -> usize {
        self.device.copied.get()
    }

    /// Memory with a copy of `data`.
    pub(crate) fn upload<T: Plain>(&self, data: &[T]) -> Result<Buffer> {
        let buffer = self.device.allocate(size_of_val(data))?;
        // SAFETY: the same memory as bytes, and any are valid.
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), size_of_val(data)) };
        // Where the GPU shares the CPU's memory, as in a DGX Spark, a copy from pages of a file that aren't mapped yet
        // takes 12 us for each: 14 s for the weights. So read them all first, which takes 0.02 s on its 20 cores.
        let parts: Vec<&[u8]> = bytes.chunks(4 << 20).collect();
        crate::pool::run(parts.len(), |i| {
            std::hint::black_box(parts[i].iter().step_by(4096).map(|&b| usize::from(b)).sum::<usize>());
        });
        buffer.write(0, data)?;
        Ok(buffer)
    }

    /// Queue a kernel after everything before it, over a grid of blocks of `threads`.
    ///
    /// # Safety
    /// `P` must match the kernel's parameter struct, and the memory it points to must be large enough
    /// and stay allocated until the kernel is done.
    pub(crate) unsafe fn launch<P>(
        &self,
        kernel: Kernel,
        params: &P,
        (x, y, z): (usize, usize, usize),
        threads: usize,
    ) -> Result<()> {
        let args = [std::ptr::from_ref(params).cast::<c_void>()];
        let driver = self.device.driver();
        // SAFETY: parameters are copied by the call; the rest is up to the caller.
        let status = unsafe {
            (driver.launch)(
                kernel.0,
                x as c_uint,
                y as c_uint,
                z as c_uint,
                threads as c_uint,
                1,
                1,
                0,
                null_mut(),
                args.as_ptr(),
                null(),
            )
        };
        driver.check(status, "launching a kernel")
    }

    /// Wait for everything that was launched.
    pub(crate) fn wait(&self) -> Result<()> {
        let driver = self.device.driver();
        // SAFETY: a plain call.
        driver.check(unsafe { (driver.context_synchronize)() }, "running on the GPU")
    }
}

/// The compiled kernels, from an earlier run if possible, as compiling takes seconds.
fn kernels(source: &str, major: c_int, minor: c_int) -> Result<Vec<u8>> {
    let mut hasher = DefaultHasher::new();
    (source, major, minor).hash(&mut hasher);
    let folder = std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| Some(PathBuf::from(std::env::var_os("HOME")?).join(".cache")));
    let path = folder.map(|f| f.join(format!("cherrin/kernels-{:016x}.cubin", hasher.finish())));
    if let Some(code) = path.as_ref().and_then(|path| std::fs::read(path).ok()) {
        return Ok(code);
    }
    let code = compile(source, major, minor)?;
    // Only saves time, so failing to store it is fine. Renaming makes sure that nobody reads half a file.
    if let Some(path) = path {
        let partial = path.with_extension(format!("{}.partial", std::process::id()));
        let _ = std::fs::create_dir_all(path.parent().expect("a file in a folder"))
            .and_then(|()| std::fs::write(&partial, &code))
            .and_then(|()| std::fs::rename(&partial, &path));
    }
    Ok(code)
}

/// Compile the kernels for a GPU with this compute capability.
fn compile(source: &str, major: c_int, minor: c_int) -> Result<Vec<u8>> {
    let mut names = Vec::new();
    // CHERRIN_NVRTC can name the library, if it isn't in the usual places.
    names.extend(std::env::var("CHERRIN_NVRTC"));
    for folder in ["", "/usr/local/cuda/lib64/", "/opt/cuda/lib64/"] {
        names.extend(["libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so"].map(|name| format!("{folder}{name}")));
    }
    let library = open(&names).context(
        "libnvrtc.so wasn't found. It's part of the CUDA toolkit; CHERRIN_NVRTC can say where it is. \
         CHERRIN_DEVICE=cpu runs without a GPU",
    )?;
    let nvrtc = Compiler::find(library)?;
    let source = CString::new(source)?;
    // No automatic fused operations, so that all variants of a kernel round the same way.
    let options = [
        format!("--gpu-architecture=sm_{major}{minor}"),
        "--fmad=false".into(),
        "--std=c++17".into(),
    ];
    let options = options.map(|o| CString::new(o).expect("no zero bytes"));
    let options: Vec<*const c_char> = options.iter().map(|o| o.as_ptr()).collect();
    let mut program = null_mut();
    // SAFETY: valid strings and pointers, and buffers of the sizes asked for.
    unsafe {
        let status = (nvrtc.create)(&mut program, source.as_ptr(), c"cherrin.cu".as_ptr(), 0, null(), null());
        ensure!(status == 0, "NVRTC error {status}");
        let status = (nvrtc.compile)(program, options.len() as c_int, options.as_ptr());
        if status != 0 {
            let mut len = 0;
            (nvrtc.log_size)(program, &mut len);
            let mut log = vec![0u8; len.max(1)];
            (nvrtc.log)(program, log.as_mut_ptr().cast());
            (nvrtc.destroy)(&mut program);
            bail!("compiling kernels: {}", String::from_utf8_lossy(&log));
        }
        let mut len = 0;
        let sized = (nvrtc.code_size)(program, &mut len);
        let mut code = vec![0u8; len];
        let copied = (nvrtc.code)(program, code.as_mut_ptr().cast());
        (nvrtc.destroy)(&mut program);
        ensure!(sized == 0 && copied == 0 && len > 0, "NVRTC made no code");
        Ok(code)
    }
}

/// Threads per block of the matrix kernels, as in the kernels.
pub(crate) const MUL_THREADS: usize = 128;
const MAX_JOBS: usize = 8;

/// One matrix, and where its input and output are. Matches the struct in cherrin.cu.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct Job {
    payload: Address,
    x: Address,
    scales: Address,
    out: Address,
    rows: u32,
    kind: u32,
    parts: u32,
    x_stride: u32,
    out_stride: u32,
    unused: u32,
}

#[repr(C)]
struct Multiply {
    lut: Address,
    levels: Address,
    first: u32,
    jobs: u32,
    job: [Job; MAX_JOBS],
}

impl Job {
    /// A row-major f16 matrix.
    pub(crate) fn dense_half(matrix: Address, x: Address, cols: usize, out: Address, rows: usize) -> Self {
        Self {
            kind: 1,
            ..Self::dense(matrix, x, cols, out, rows)
        }
    }

    /// A row-major f32 matrix.
    pub(crate) fn dense(matrix: Address, x: Address, cols: usize, out: Address, rows: usize) -> Self {
        Self {
            payload: matrix,
            x,
            scales: 0,
            out,
            rows: rows as u32,
            kind: 0,
            parts: cols as u32,
            x_stride: cols as u32,
            out_stride: rows as u32,
            unused: 0,
        }
    }

    /// A 4-bit grouped NF4 matrix (32-row blocks, 128-col groups) at an explicit GPU address.
    pub(crate) fn nf4(payload: Address, x: Address, scales: Address, out: Address, rows: usize, cols: usize) -> Self {
        Self {
            payload,
            x,
            scales,
            out,
            rows: (rows / LANES) as u32,
            kind: Format::Nf4.bits() as u32,
            parts: (cols / Format::Nf4.group()) as u32,
            x_stride: cols as u32,
            out_stride: rows as u32,
            unused: 0,
        }
    }

    /// Blocks needed for `width` inputs, as in `rows_per_block`.
    fn blocks(&self, width: usize) -> usize {
        let per_block = match self.kind {
            0 | 1 => 4,
            _ if width <= NARROW => 1,
            _ => WIDE_BLOCK,
        };
        (self.rows as usize).div_ceil(per_block)
    }
}

/// Up to this many inputs, a block of the matrix kernels only handles 32 rows.
pub(crate) const NARROW: usize = 4;
/// How many times 32 rows it handles with more.
pub(crate) const WIDE_BLOCK: usize = 8;
/// The fewest blocks that are worth a kernel for 16 inputs, and one for 8. A block of theirs is a long job, and a few
/// of them take as long as many while most of the GPU has nothing to do: narrower kernels then do the same work in
/// more and shorter blocks.
pub(crate) const WIDE_LEAST: [usize; 2] = [64, 32];

/// Which trellis table a matrix uses.
#[derive(Clone, Copy)]
pub enum Table {
    Expert = 0,
    Vocab = 1,
}

/// Alignment of each packed payload tensor in GPU memory, matching NVIDIA L2 cache line granularity.
const PAYLOAD_ALIGN: usize = 256;

/// One uploaded weight file on the GPU, packing only its matrix payload tensors.
struct UploadedFile<'a> {
    container: &'a Container,
    buffer: Buffer,
    /// Sorted by file byte offset: `(file_offset, len, gpu_offset)`.
    regions: Vec<(usize, usize, usize)>,
}

/// Whether a container entry is a matrix payload needed on the GPU by [`Multiplier`].
/// Embeddings (`embed.*`) are looked up on the CPU, and scales/norms/rotations are uploaded separately.
fn is_gpu_payload(name: &str) -> bool {
    name.ends_with("pay") && !name.starts_with("embed.")
}

/// Plan packed GPU offsets for all matrix payload entries in a container.
fn pack_payload_regions(c: &Container) -> (Vec<(usize, usize, usize)>, usize) {
    pack_entries(c.header.entries.iter().map(|e| (e.name.as_str(), e.offset, e.nbytes)))
}

fn pack_entries<'a>(entries: impl Iterator<Item = (&'a str, usize, usize)>) -> (Vec<(usize, usize, usize)>, usize) {
    let mut kept: Vec<(usize, usize)> = entries
        .filter(|&(name, _, _)| is_gpu_payload(name))
        .map(|(_, offset, nbytes)| (offset, nbytes))
        .collect();
    kept.sort_unstable();
    let mut regions = Vec::with_capacity(kept.len());
    let mut size = 0usize;
    for (start, len) in kept {
        regions.push((start, len, size));
        size += len.next_multiple_of(PAYLOAD_ALIGN);
    }
    (regions, size)
}

/// Map a file byte range `(pos, slice_len)` into its packed GPU offset.
fn lookup_payload_offset(regions: &[(usize, usize, usize)], pos: usize, slice_len: usize) -> Result<usize> {
    let i = regions.partition_point(|r| r.0 <= pos);
    ensure!(i > 0, "weights aren't in an uploaded payload");
    let (start, len, dest) = regions[i - 1];
    let rel = pos - start;
    ensure!(
        rel.checked_add(slice_len).is_some_and(|end| end <= len),
        "weights extend past payload"
    );
    let gpu_off = dest + rel;
    ensure!(gpu_off.is_multiple_of(16), "misaligned weights");
    Ok(gpu_off)
}

impl<'a> UploadedFile<'a> {
    fn upload(gpu: &Gpu, c: &'a Container) -> Result<Self> {
        let (regions, size) = pack_payload_regions(c);
        let bytes = c.bytes();
        // Pre-fault only the payload pages in parallel (keeps unified-memory hosts like DGX Spark fast
        // without faulting unused CPU-only embeddings or scales into the copy path).
        let mut chunks: Vec<&[u8]> = Vec::new();
        for &(start, len, _) in &regions {
            let slice = bytes.get(start..start + len).context("payload outside weight file")?;
            chunks.extend(slice.chunks(4 << 20));
        }
        crate::pool::run(chunks.len(), |i| {
            std::hint::black_box(chunks[i].iter().step_by(4096).map(|&b| usize::from(b)).sum::<usize>());
        });
        let buffer = gpu.allocate(size).context("the weights don't fit on the GPU")?;
        for &(start, len, dest) in &regions {
            buffer.write(dest, &bytes[start..start + len])?;
        }
        Ok(Self {
            container: c,
            buffer,
            regions,
        })
    }
}

/// Matrix multiplies for every weight format.
pub(crate) struct Multiplier<'a> {
    /// Uploaded weight files (matrix payloads only). The first is Neutrino-2's.
    files: Vec<UploadedFile<'a>>,
    /// Trellis tables, by [`Table`].
    tables: [Buffer; 2],
    /// Levels of the 3, 4 and 5-bit formats.
    levels: Buffer,
    /// By width.
    kernels: [Kernel; WIDTHS.len()],
}

impl<'a> Multiplier<'a> {
    pub(crate) fn new(gpu: &Gpu, c: &'a Container) -> Result<Self> {
        let levels = [Format::Nf3, Format::Nf4, Format::Nf5].map(Format::levels).concat();
        Ok(Self {
            files: vec![UploadedFile::upload(gpu, c)?],
            tables: [
                gpu.upload(c.tensor("exp_lut_i8")?.1)?,
                gpu.upload(c.tensor("vocab_lut_i8")?.1)?,
            ],
            levels: gpu.upload(&levels)?,
            kernels: gpu.kernels("multiply", WIDTHS)?,
        })
    }

    /// Only dense and grouped (draft) matrix products, with no Neutrino-2 weight container uploaded.
    pub(crate) fn dense_only(gpu: &Gpu) -> Result<Self> {
        let levels = [Format::Nf3, Format::Nf4, Format::Nf5].map(Format::levels).concat();
        Ok(Self {
            files: Vec::new(),
            tables: [gpu.allocate(16)?, gpu.allocate(16)?],
            levels: gpu.upload(&levels)?,
            kernels: gpu.kernels("multiply", WIDTHS)?,
        })
    }

    pub(crate) fn table(&self, table: Table) -> Address {
        self.tables[table as usize].address()
    }

    /// Allow matrices from another file.
    pub(crate) fn add_file(&mut self, gpu: &Gpu, c: &'a Container) -> Result<()> {
        self.files.push(UploadedFile::upload(gpu, c)?);
        Ok(())
    }

    /// Where a slice of a mapped file is on the GPU.
    pub(crate) fn locate(&self, slice: &[u8]) -> Result<Address> {
        let addr = slice.as_ptr() as usize;
        for file in &self.files {
            let bytes = file.container.bytes();
            let pos = addr.wrapping_sub(bytes.as_ptr() as usize);
            if pos < bytes.len() {
                let gpu_off = lookup_payload_offset(&file.regions, pos, slice.len())?;
                return Ok(file.buffer.address() + gpu_off as u64);
            }
        }
        bail!("weights aren't in a mapped file")
    }

    /// `out = m * x`. Inputs are `m.cols()` values apart, and outputs follow each other.
    pub(crate) fn job(&self, m: &Matrix, x: Address, scales: Address, out: Address) -> Result<Job> {
        let (kind, parts) = match (m.rate(), m.format()) {
            (Some(rate), _) => (10 + rate, m.cols() / CHUNK),
            (_, Some(format)) => (format.bits(), m.cols() / format.group()),
            _ => bail!("unknown matrix format"),
        };
        Ok(Job {
            payload: self.locate(m.payload())?,
            x,
            scales,
            out,
            rows: (m.rows() / LANES) as u32,
            kind: kind as u32,
            parts: parts as u32,
            x_stride: m.cols() as u32,
            out_stride: m.rows() as u32,
            unused: 0,
        })
    }

    /// Run independent jobs together, each for `count` inputs.
    ///
    /// # Safety
    /// The jobs' memory must be large enough, and stay allocated until the GPU is done.
    pub(crate) unsafe fn launch(&self, gpu: &Gpu, table: Table, jobs: &[Job], count: usize) -> Result<()> {
        assert!(jobs.len() <= MAX_JOBS);
        let mut params = Multiply {
            lut: if jobs.iter().any(|j| j.kind >= 10) {
                self.table(table)
            } else {
                0
            },
            levels: self.levels.address(),
            first: 0,
            jobs: jobs.len() as u32,
            job: [Job::default(); MAX_JOBS],
        };
        params.job[..jobs.len()].copy_from_slice(jobs);
        for (n, (&kernel, width)) in self.kernels.iter().zip(WIDTHS).enumerate() {
            let groups = (count - params.first as usize) / width;
            let blocks: usize = jobs.iter().map(|j| j.blocks(width)).sum();
            if groups > 0 && WIDE_LEAST.get(n).is_none_or(|&least| groups * blocks >= least) {
                // SAFETY: the struct matches; the rest is up to the caller.
                unsafe { gpu.launch(kernel, &params, (blocks, groups, 1), MUL_THREADS)? };
                params.first += (groups * width) as u32;
            }
        }
        Ok(())
    }
}

/// Matrices that can be multiplied at the same time.
type Step<'a> = Vec<(&'a Matrix<'a>, Table)>;

/// Time one token's worth of matrix multiplies on the GPU and CPU, and check they agree.
pub fn bench(c: &Container) -> Result<()> {
    let clock = Instant::now();
    let gpu = Gpu::new()?;
    println!(
        "{}: kernels ready in {:.1} s",
        gpu.name(),
        clock.elapsed().as_secs_f64()
    );
    let clock = Instant::now();
    let multiplier = Multiplier::new(&gpu, c)?;
    println!("weights copied in {:.1} s", clock.elapsed().as_secs_f64());
    let model = Model::load(c)?;
    // Rounded, as the CPU's fast kernels keep inputs as f16. So both multiply the same numbers.
    let x = (0..3072).map(|i| f16::from_f32((i as f32 * 0.37).sin()).to_f32());
    let x: Vec<f32> = x.collect();

    // 24 layers, with the looped ones three times, using eight experts each.
    let (mut experts, mut attention): (Vec<Step>, Vec<Step>) = (Vec::new(), Vec::new());
    for (run, i) in (0..18).chain(6..18).chain(6..24).enumerate() {
        let layer = &model.layers[i];
        let picked: Vec<_> = (0..8).map(|n| &layer.experts[(run * 7 + n * 13) % 128]).collect();
        experts.push(picked.iter().map(|e| (&e.gate_up, Table::Expert)).collect());
        experts.push(picked.iter().map(|e| (&e.down, Table::Expert)).collect());
        let inputs = [&layer.q, &layer.k, &layer.v, &layer.out_gate, &layer.rel];
        attention.push(inputs.map(|m| (m, Table::Expert)).to_vec());
        attention.push(vec![(&layer.o, Table::Expert)]);
    }
    let head: Vec<Step> = vec![model.head.tiers.iter().map(|m| (m, Table::Vocab)).collect()];
    let everything: Vec<Step> = attention.iter().chain(&experts).chain(&head).cloned().collect();

    println!(
        "{:12} {:>7} {:>9} {:>9} {:>9}  worst difference",
        "", "GB", "GPU best", "median", "CPU"
    );
    let parts = [
        ("experts", experts),
        ("attention", attention),
        ("output layer", head),
        ("everything", everything),
    ];
    for (name, steps) in parts {
        bench_steps(&gpu, &multiplier, &model, name, &steps, &x)?;
    }
    Ok(())
}

fn bench_steps(gpu: &Gpu, multiplier: &Multiplier, model: &Model, name: &str, steps: &[Step], x: &[f32]) -> Result<()> {
    let all: Step = steps.iter().flatten().copied().collect();
    let scales = gpu.upload(&all.iter().flat_map(|(m, _)| m.scales()).copied().collect::<Vec<f32>>())?;
    let mut got = vec![0f32; all.iter().map(|(m, _)| m.rows()).sum()];
    let out = gpu.upload(&got)?;
    let x_buffer = gpu.upload(x)?;
    let (mut scale_at, mut out_at) = (scales.address(), out.address());
    let mut launches = Vec::new();
    for step in steps {
        let mut jobs = Vec::new();
        for (m, _) in step {
            jobs.push(multiplier.job(m, x_buffer.address(), scale_at, out_at)?);
            scale_at += m.scales().len() as u64 * 4;
            out_at += m.rows() as u64 * 4;
        }
        launches.push((step[0].1, jobs));
    }
    let mut times = Vec::new();
    for _ in 0..20 {
        let start = Instant::now();
        for (table, jobs) in &launches {
            // SAFETY: the buffers were sized for these matrices, and outlive the wait below.
            unsafe { multiplier.launch(gpu, *table, jobs, 1)? };
        }
        gpu.wait()?;
        times.push(start.elapsed().as_secs_f64() * 1e3);
    }
    times.sort_by(f64::total_cmp);
    out.read_into(0, &mut got)?;

    let books = [&model.codebook, &model.vocab_codebook];
    let start = Instant::now();
    let mut results = Vec::new();
    for step in steps {
        let inputs: Vec<Input> = step.iter().map(|(m, _)| Input::new(&x[..m.cols()])).collect();
        let jobs: Vec<_> = step.iter().zip(&inputs).map(|(&(m, _), x)| (m, vec![x])).collect();
        results.extend(mul_all(&jobs, books[step[0].1 as usize]).into_iter().flatten());
    }
    let cpu = start.elapsed().as_secs_f64() * 1e3;

    ensure!(got.iter().all(|x| x.is_finite()), "GPU results aren't finite");
    let mut worst = 0f32;
    let mut rest = &got[..];
    for want in &results {
        let part;
        (part, rest) = rest.split_at(want.len());
        let size = (want.iter().map(|w| w * w).sum::<f32>() / want.len() as f32).sqrt();
        let differences = want.iter().zip(part).map(|(w, g)| (w - g).abs() / size);
        worst = differences.fold(worst, f32::max);
    }
    let bytes: usize = all.iter().map(|(m, _)| m.payload().len()).sum();
    println!(
        "{name:12} {:7.2} {:6.1} ms {:6.1} ms {cpu:6.0} ms  {worst:.1e}",
        bytes as f64 / 1e9,
        times[0],
        times[times.len() / 2]
    );
    ensure!(worst < 1e-4, "the GPU and CPU disagree");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn payload_packing_excludes_non_payloads_and_maps_subslices() {
        let entries = [
            ("embed.q4_q", 1024, 512),
            ("embed.t1_pay", 2048, 256),
            ("L00.attn.q.sc", 4096, 128),
            ("L00.moe.dn_pay", 20_000, 300),
            ("L00.moe.gu_pay", 8192, 512),
            ("E0.attn.q_proj.pay", 40_000, 64),
            ("exp_lut_i8", 50_000, 1024),
        ];
        let (regions, total) = pack_entries(entries.into_iter());
        assert_eq!(regions, vec![(8192, 512, 0), (20_000, 300, 512), (40_000, 64, 1024)]);
        assert_eq!(total, 1280);

        // Exact tensor start and expert sub-slice inside a packed payload.
        assert_eq!(lookup_payload_offset(&regions, 8192, 512).unwrap(), 0);
        assert_eq!(lookup_payload_offset(&regions, 8192 + 128, 64).unwrap(), 128);
        assert_eq!(lookup_payload_offset(&regions, 20_000 + 32, 48).unwrap(), 512 + 32);
        assert_eq!(lookup_payload_offset(&regions, 40_000, 64).unwrap(), 1024);

        // Non-payloads, out-of-range tails, and misaligned sub-slices fail loudly.
        assert!(lookup_payload_offset(&regions, 1024, 64).is_err());
        assert!(lookup_payload_offset(&regions, 4096, 64).is_err());
        assert!(lookup_payload_offset(&regions, 8192 + 500, 32).is_err());
        assert!(lookup_payload_offset(&regions, 8192 + 8, 16).is_err());
    }
}
