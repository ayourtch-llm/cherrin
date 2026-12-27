//! Metal kernels. Weights are read straight from the mapped file.

use std::{ffi::c_void, ptr::NonNull, time::Instant};

use anyhow::{Context, Result, anyhow, bail, ensure};
use half::f16;
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_foundation::NSString;
use objc2_metal::*;

use crate::{
    container::Container,
    grouped::Format,
    matrix::{Input, Matrix, mul_all},
    model::Model,
    trellis::{CHUNK, LANES},
};

// `MTLCreateSystemDefaultDevice` needs this.
#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {}

pub(crate) type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
pub(crate) type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

const PAGE: usize = 16384;
/// How many inputs matrix kernels can take at once, in the order they're used.
pub(crate) const WIDTHS: [usize; 5] = [16, 8, 4, 2, 1];

pub struct Gpu {
    pub(crate) device: Retained<ProtocolObject<dyn MTLDevice>>,
    pub(crate) queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    library: Retained<ProtocolObject<dyn MTLLibrary>>,
}

impl Gpu {
    pub fn new() -> Result<Self> {
        let device = MTLCreateSystemDefaultDevice().context("no Metal device")?;
        let queue = device.newCommandQueue().context("no command queue")?;
        let source = NSString::from_str(include_str!("cherrin.metal"));
        // Fast math may reorder sums differently in each kernel variant. Without it, results don't
        // depend on how tokens are split into batches.
        let options = MTLCompileOptions::new();
        options.setMathMode(MTLMathMode::Safe);
        let library = device
            .newLibraryWithSource_options_error(&source, Some(&options))
            .map_err(|e| anyhow!("compiling shaders: {}", e.localizedDescription()))?;
        Ok(Self { device, queue, library })
    }

    /// Build a kernel with its `RATE`, `BITS` and `WIDTH` constants fixed.
    pub(crate) fn pipeline(&self, name: &str, rate: usize, bits: usize, width: usize) -> Result<Pipeline> {
        let constants = MTLFunctionConstantValues::new();
        for (i, value) in [rate as u32, bits as u32, width as u32].iter().enumerate() {
            // SAFETY: the pointer matches the declared type and is only read during the call.
            unsafe { constants.setConstantValue_type_atIndex(NonNull::from(value).cast(), MTLDataType::UInt, i) };
        }
        let function = self
            .library
            .newFunctionWithName_constantValues_error(&NSString::from_str(name), &constants)
            .map_err(|e| anyhow!("specializing {name}: {}", e.localizedDescription()))?;
        let pipeline = self
            .device
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|e| anyhow!("building {name}: {}", e.localizedDescription()))?;
        ensure!(
            pipeline.threadExecutionWidth() == LANES,
            "this GPU doesn't use 32-wide SIMD groups"
        );
        Ok(pipeline)
    }

    /// One pipeline for each of [`WIDTHS`].
    pub(crate) fn pipelines(&self, name: &str, rate: usize, bits: usize) -> Result<[Pipeline; WIDTHS.len()]> {
        let all = WIDTHS
            .iter()
            .map(|&width| self.pipeline(name, rate, bits, width))
            .collect::<Result<Vec<_>>>()?;
        Ok(all.try_into().expect("one pipeline per width"))
    }

    /// Wrap mapped file bytes without copying them.
    pub(crate) fn map_bytes(&self, bytes: &[u8]) -> Result<Buffer> {
        let start = NonNull::new(bytes.as_ptr().cast_mut())
            .context("empty file")?
            .cast::<c_void>();
        // SAFETY: mappings start on a page and cover whole pages. Shaders only read this buffer, and
        // callers keep the file mapping alive while using it.
        let buffer = unsafe {
            self.device.newBufferWithBytesNoCopy_length_options_deallocator(
                start,
                bytes.len().next_multiple_of(PAGE),
                MTLResourceOptions::StorageModeShared,
                None,
            )
        };
        buffer.context("couldn't map the weights for the GPU")
    }

    /// Wrap the mapped file without copying it.
    fn map(&self, c: &Container) -> Result<Buffer> {
        self.map_bytes(c.bytes())
    }

    pub(crate) fn allocate(&self, bytes: usize) -> Result<Buffer> {
        self.device
            .newBufferWithLength_options(bytes.max(16), MTLResourceOptions::StorageModeShared)
            .context("GPU allocation failed")
    }

    pub(crate) fn upload<T: Copy>(&self, data: &[T]) -> Result<Buffer> {
        let start = NonNull::from(data).cast::<c_void>();
        // SAFETY: the pointer and length describe `data`, which is copied.
        let buffer = unsafe {
            self.device.newBufferWithBytes_length_options(
                start,
                size_of_val(data),
                MTLResourceOptions::StorageModeShared,
            )
        };
        buffer.context("GPU allocation failed")
    }
}

pub(crate) type Encoder = ProtocolObject<dyn MTLComputeCommandEncoder>;

/// Which trellis table a matrix uses.
#[derive(Clone, Copy)]
pub enum Table {
    Expert = 0,
    Vocab = 1,
}

/// Matrix multiplies for every weight format.
pub(crate) struct Multiplier<'a> {
    /// Mapped weight files. The first is Neutrino-2's.
    files: Vec<(&'a Container, Buffer)>,
    /// By rate, from 4 to 8, then by width.
    pub(crate) trellis: Vec<[Pipeline; WIDTHS.len()]>,
    /// Trellis tables, by [`Table`].
    pub(crate) tables: [Buffer; 2],
    /// By bits, from 3 to 5, with the levels of every pair of codes.
    grouped: Vec<([Pipeline; WIDTHS.len()], Buffer)>,
    /// The same with several SIMD groups for each block of rows, for few inputs.
    grouped_shared: Vec<[Pipeline; WIDTHS.len()]>,
    /// Most bytes of threadgroup memory.
    most_memory: usize,
}

impl<'a> Multiplier<'a> {
    pub(crate) fn new(gpu: &Gpu, c: &'a Container) -> Result<Self> {
        let grouped = [Format::Nf3, Format::Nf4, Format::Nf5].map(|format| -> Result<_> {
            let (bits, levels) = (format.bits(), format.level_bits());
            // An index holds two low codes, then two high bits if codes are split.
            let low = if bits == 4 { 4 } else { bits - 1 };
            let code = |i: usize, n: usize| (i >> (n * low) & ((1 << low) - 1)) | (i >> (2 * low + n) & 1) << low;
            let pairs: Vec<[u16; 2]> = (0..1 << (2 * bits))
                .map(|i| [levels[code(i, 0)], levels[code(i, 1)]])
                .collect();
            Ok((gpu.pipelines("grouped_mul", 0, bits)?, gpu.upload(&pairs)?))
        });
        Ok(Self {
            files: vec![(c, gpu.map(c)?)],
            trellis: (4..=8)
                .map(|rate| gpu.pipelines("trellis_mul", rate, 0))
                .collect::<Result<_>>()?,
            tables: [
                gpu.upload(c.tensor("exp_lut_i8")?.1)?,
                gpu.upload(c.tensor("vocab_lut_i8")?.1)?,
            ],
            grouped: grouped.into_iter().collect::<Result<_>>()?,
            grouped_shared: (3..=5)
                .map(|bits| gpu.pipelines("grouped_shared", 0, bits))
                .collect::<Result<_>>()?,
            most_memory: gpu.device.maxThreadgroupMemoryLength(),
        })
    }

    /// Multiplier for Majorana-1: only builds grouped-NF4 pipelines when an optional draft model is attached.
    pub(crate) fn for_majorana(gpu: &Gpu, with_draft: bool) -> Result<Self> {
        let dummy = [0u8; 16];
        let (grouped, grouped_shared) = if with_draft {
            let grouped = [Format::Nf3, Format::Nf4, Format::Nf5].map(|format| -> Result<_> {
                let (bits, levels) = (format.bits(), format.level_bits());
                let low = if bits == 4 { 4 } else { bits - 1 };
                let code = |i: usize, n: usize| (i >> (n * low) & ((1 << low) - 1)) | (i >> (2 * low + n) & 1) << low;
                let pairs: Vec<[u16; 2]> = (0..1 << (2 * bits))
                    .map(|i| [levels[code(i, 0)], levels[code(i, 1)]])
                    .collect();
                Ok((gpu.pipelines("grouped_mul", 0, bits)?, gpu.upload(&pairs)?))
            });
            let grouped_shared = (3..=5)
                .map(|bits| gpu.pipelines("grouped_shared", 0, bits))
                .collect::<Result<_>>()?;
            (grouped.into_iter().collect::<Result<_>>()?, grouped_shared)
        } else {
            (Vec::new(), Vec::new())
        };
        Ok(Self {
            files: Vec::new(),
            trellis: Vec::new(),
            tables: [gpu.upload(&dummy)?, gpu.upload(&dummy)?],
            grouped,
            grouped_shared,
            most_memory: gpu.device.maxThreadgroupMemoryLength(),
        })
    }

    /// Allow matrices from another file.
    pub(crate) fn add_file(&mut self, gpu: &Gpu, c: &'a Container) -> Result<()> {
        self.files.push((c, gpu.map(c)?));
        Ok(())
    }

    /// Neutrino-2's mapped weight file.
    pub(crate) fn weights(&self) -> &Buffer {
        &self.files[0].1
    }

    /// Which mapped file a slice is in, and where it starts, in bytes.
    pub(crate) fn locate(&self, slice: &[u8]) -> Result<(&Buffer, usize)> {
        let offset = |c: &Container| (slice.as_ptr() as usize).wrapping_sub(c.bytes().as_ptr() as usize);
        let file = self.files.iter().find(|(c, _)| offset(c) < c.bytes().len());
        let (c, buffer) = file.context("weights aren't in a mapped file")?;
        ensure!(offset(c).is_multiple_of(16), "misaligned weights");
        Ok((buffer, offset(c)))
    }

    /// Encode `out = m * x` for `count` inputs, `x_stride` values apart. Outputs follow each other.
    /// Buffers come with byte offsets; `x` is f16, the others f32.
    ///
    /// With few inputs, whole rows keep a few SIMD groups busy for long, while most of the GPU has nothing to do. Up
    /// to `shares` SIMD groups then share each block of rows of a grouped matrix, with the same results.
    ///
    /// # Safety
    /// The buffers must be large enough, and must stay alive until the GPU is done.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn encode(
        &self,
        encoder: &Encoder,
        m: &Matrix,
        table: Table,
        x: (&Buffer, usize),
        x_stride: usize,
        count: usize,
        scales: (&Buffer, usize),
        out: (&Buffer, usize),
        shares: usize,
    ) -> Result<()> {
        let (plain, lookup, parts) = match (m.rate(), m.format()) {
            (Some(rate), _) => (&self.trellis[rate - 4], &self.tables[table as usize], m.cols() / CHUNK),
            (_, Some(format)) => {
                let (pipelines, pairs) = &self.grouped[format.bits() - 3];
                (pipelines, pairs, m.cols() / format.group())
            }
            _ => bail!("unknown matrix format"),
        };
        let pipelines = m
            .format()
            .map_or(plain, |format| &self.grouped_shared[format.bits() - 3]);
        // A threadgroup can only have so many threads, and keeps a sum for each group, row and input.
        let memory = |width: usize| parts * width * LANES * 4;
        let simd_groups = |n: usize| {
            let most = pipelines[n].maxTotalThreadsPerThreadgroup() / LANES;
            let fits = m.format().is_some() && memory(WIDTHS[n]) <= self.most_memory;
            if !fits {
                return 1;
            }
            // No more SIMD groups than have something to do.
            let share = parts.div_ceil(shares.min(most).max(1));
            parts.div_ceil(share)
        };
        let (weights, offset) = self.locate(m.payload())?;
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(weights), offset, 0);
            encoder.setBuffer_offset_atIndex(Some(scales.0), scales.1, 2);
            encoder.setBuffer_offset_atIndex(Some(lookup), 0, 4);
        }
        let mut done = 0;
        for (n, width) in WIDTHS.into_iter().enumerate() {
            let groups = (count - done) / width;
            if groups == 0 {
                continue;
            }
            let simd_groups = simd_groups(n);
            // The last two are only for shared blocks: groups for each SIMD group, and how many of those there are.
            let params = [
                parts as u32,
                x_stride as u32,
                m.rows() as u32,
                parts.div_ceil(simd_groups) as u32,
                simd_groups as u32,
            ];
            // SAFETY: the bytes are copied.
            unsafe { encoder.setBytes_length_atIndex(NonNull::from(&params).cast(), size_of_val(&params), 5) };
            if simd_groups > 1 {
                encoder.setComputePipelineState(&pipelines[n]);
                // SAFETY: at most what the device allows.
                unsafe { encoder.setThreadgroupMemoryLength_atIndex(memory(width).next_multiple_of(16), 0) };
            } else {
                encoder.setComputePipelineState(&plain[n]);
            }
            unsafe {
                encoder.setBuffer_offset_atIndex(Some(x.0), x.1 + done * x_stride * 2, 1);
                encoder.setBuffer_offset_atIndex(Some(out.0), out.1 + done * m.rows() * 4, 3);
            }
            encoder.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: m.rows() / LANES,
                    height: groups,
                    depth: 1,
                },
                MTLSize {
                    width: LANES * simd_groups,
                    height: 1,
                    depth: 1,
                },
            );
            done += groups * width;
        }
        Ok(())
    }

    /// Encode a single-input `Format::Nf4` product from an explicit GPU payload buffer (used for Majorana draft head).
    ///
    /// # Safety
    /// The buffers must be large enough and stay alive until the GPU is done.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn encode_nf4(
        &self,
        encoder: &Encoder,
        payload: &Buffer,
        rows: usize,
        cols: usize,
        x: (&Buffer, usize),
        scales: (&Buffer, usize),
        out: (&Buffer, usize),
    ) {
        let (plain, lookup) = &self.grouped[Format::Nf4.bits() - 3];
        let parts = cols / Format::Nf4.group();
        let params = [parts as u32, cols as u32, rows as u32, parts as u32, 1u32];
        // SAFETY: buffers outlive command buffer wait; params are copied by value.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(payload), 0, 0);
            encoder.setBuffer_offset_atIndex(Some(x.0), x.1, 1);
            encoder.setBuffer_offset_atIndex(Some(scales.0), scales.1, 2);
            encoder.setBuffer_offset_atIndex(Some(out.0), out.1, 3);
            encoder.setBuffer_offset_atIndex(Some(lookup), 0, 4);
            encoder.setBytes_length_atIndex(NonNull::from(&params).cast(), size_of_val(&params), 5);
        }
        encoder.setComputePipelineState(&plain[WIDTHS.len() - 1]);
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: rows / LANES,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: LANES,
                height: 1,
                depth: 1,
            },
        );
    }
}

/// Matrices that can be multiplied at the same time.
type Step<'a> = Vec<(&'a Matrix<'a>, Table)>;

/// Time one token's worth of matrix multiplies on the GPU and CPU, and check they agree.
pub fn bench(c: &Container) -> Result<()> {
    let gpu = Gpu::new()?;
    let multiplier = Multiplier::new(&gpu, c)?;
    let model = Model::load(c)?;
    let x: Vec<f32> = (0..3072).map(|i| (i as f32 * 0.37).sin()).collect();
    let x_buffer = gpu.upload(&x.iter().map(|&x| f16::from_f32(x)).collect::<Vec<_>>())?;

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
        "{:12} {:>7} {:>9} {:>9} {:>9} {:>9}  worst difference",
        "", "GB", "GPU best", "median", "CPU best", "median"
    );
    let parts = [
        ("experts", experts),
        ("attention", attention),
        ("output layer", head),
        ("everything", everything),
    ];
    for (name, steps) in parts {
        bench_steps(&gpu, &multiplier, &model, name, &steps, (&x, &x_buffer))?;
    }
    Ok(())
}

fn bench_steps(
    gpu: &Gpu,
    multiplier: &Multiplier,
    model: &Model,
    name: &str,
    steps: &[Step],
    (x, x_buffer): (&[f32], &Buffer),
) -> Result<()> {
    let all: Step = steps.iter().flatten().copied().collect();
    let scales = gpu.upload(&all.iter().flat_map(|(m, _)| m.scales()).copied().collect::<Vec<f32>>())?;
    let rows: usize = all.iter().map(|(m, _)| m.rows()).sum();
    let out = gpu.upload(&vec![0f32; rows])?;
    let median = |times: &mut Vec<f64>| {
        times.sort_by(f64::total_cmp);
        (times[0] * 1e3, times[times.len() / 2] * 1e3)
    };

    let mut times = Vec::new();
    for _ in 0..8 {
        let commands = gpu.queue.commandBuffer().context("no command buffer")?;
        let encoder = commands
            .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
            .context("no encoder")?;
        let (mut scale_at, mut out_at) = (0, 0);
        for step in steps {
            for &(m, table) in step {
                // SAFETY: the buffers were sized for these matrices and outlive the wait below.
                unsafe {
                    multiplier.encode(
                        &encoder,
                        m,
                        table,
                        (x_buffer, 0),
                        0,
                        1,
                        (&scales, scale_at),
                        (&out, out_at),
                        1,
                    )?;
                }
                scale_at += m.scales().len() * 4;
                out_at += m.rows() * 4;
            }
            // The next step depends on this one, as in the real model.
            encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        }
        encoder.endEncoding();
        commands.commit();
        commands.waitUntilCompleted();
        if let Some(error) = commands.error() {
            return Err(anyhow!("GPU error: {}", error.localizedDescription()));
        }
        times.push(commands.GPUEndTime() - commands.GPUStartTime());
    }
    let gpu_time = median(&mut times);

    let books = [&model.codebook, &model.vocab_codebook];
    let inputs: Vec<Input> = [1152, 2304, 3072].iter().map(|&n| Input::new(&x[..n])).collect();
    let input = |m: &Matrix| {
        &inputs[[1152, 2304, 3072]
            .iter()
            .position(|&n| n == m.cols())
            .expect("known width")]
    };
    let mut results = Vec::new();
    let mut times = Vec::new();
    for _ in 0..3 {
        results.clear();
        let start = Instant::now();
        for step in steps {
            let jobs: Vec<_> = step.iter().map(|&(m, _)| (m, vec![input(m)])).collect();
            results.extend(mul_all(&jobs, books[step[0].1 as usize]).into_iter().flatten());
        }
        times.push(start.elapsed().as_secs_f64());
    }
    let cpu_time = median(&mut times);

    // SAFETY: the GPU has finished writing, and the buffer holds this many floats.
    let mut got = unsafe { std::slice::from_raw_parts(out.contents().cast::<f32>().as_ptr(), rows) };
    let mut worst = 0f32;
    for want in &results {
        let part;
        (part, got) = got.split_at(want.len());
        ensure!(part.iter().all(|x| x.is_finite()), "GPU results aren't finite");
        let size = (want.iter().map(|w| w * w).sum::<f32>() / want.len() as f32).sqrt();
        worst = want
            .iter()
            .zip(part)
            .map(|(w, g)| (w - g).abs() / size)
            .fold(worst, f32::max);
    }
    let bytes: usize = all.iter().map(|(m, _)| m.payload().len()).sum();
    let times = [gpu_time.0, gpu_time.1, cpu_time.0, cpu_time.1]
        .map(|t| format!("{t:6.1} ms"))
        .join(" ");
    println!("{name:12} {:7.2} {times}  {worst:.1e}", bytes as f64 / 1e9);
    ensure!(worst < 1e-4, "the GPU and CPU disagree");
    Ok(())
}
