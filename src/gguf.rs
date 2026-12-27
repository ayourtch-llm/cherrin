//! Reader for GGUF v2/v3 weight files (used by Majorana-1).
//!
//! Layout: 4-byte `"GGUF"` magic, version, tensor count, metadata KV count, metadata entries,
//! tensor descriptors, alignment padding, then tensor payloads at offsets relative to the data start.

use std::{collections::HashMap, fs::File, io::Read, path::Path};

use anyhow::{Context, Result, bail, ensure};
use half::{bf16, f16};
use memmap2::Mmap;

const MAGIC: &[u8; 4] = b"GGUF";
const DEFAULT_ALIGNMENT: usize = 32;
/// Skip loading huge metadata arrays (such as the 200K-entry tokenizer vocabulary) into memory.
const MAX_STORED_ARRAY: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    F32,
    F16,
    I8,
    I16,
    I32,
    BF16,
    Other(u32),
}

impl GgmlType {
    fn from_u32(id: u32) -> Self {
        match id {
            0 => Self::F32,
            1 => Self::F16,
            24 => Self::I8,
            25 => Self::I16,
            26 => Self::I32,
            30 => Self::BF16,
            other => Self::Other(other),
        }
    }

    pub fn element_size(self) -> Option<usize> {
        match self {
            Self::F32 | Self::I32 => Some(4),
            Self::F16 | Self::BF16 | Self::I16 => Some(2),
            Self::I8 => Some(1),
            Self::Other(_) => None,
        }
    }
}

#[derive(Debug, Clone)]
pub enum MetaValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    U64(u64),
    I64(i64),
    F64(f64),
    Array(Vec<MetaValue>),
    SkippedArray(usize),
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// GGML dimension order (`ne[0]` is the fastest-varying / inner dimension).
    pub dims: Vec<usize>,
    pub dtype: GgmlType,
    /// Byte offset from the start of the file.
    pub offset: usize,
    pub nbytes: usize,
}

pub struct Gguf {
    pub version: u32,
    pub metadata: HashMap<String, MetaValue>,
    pub tensors: Vec<TensorInfo>,
    index: HashMap<String, usize>,
    map: Mmap,
}

/// Checks whether a file starts with the `"GGUF"` magic bytes.
pub fn is_gguf(path: &Path) -> Result<bool> {
    let mut file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut magic = [0u8; 4];
    Ok(file.read_exact(&mut magic).is_ok() && &magic == MAGIC)
}

impl Gguf {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        // SAFETY: the mapping is read-only; the weight file must not be truncated while in use.
        let map = unsafe { Mmap::map(&file)? };
        let (version, metadata, tensors) = parse_header(&map)?;
        let mut index = HashMap::with_capacity(tensors.len());
        for (i, t) in tensors.iter().enumerate() {
            if index.insert(t.name.clone(), i).is_some() {
                bail!("duplicate GGUF tensor {}", t.name);
            }
        }
        Ok(Self {
            version,
            metadata,
            tensors,
            index,
            map,
        })
    }

    pub fn file_len(&self) -> usize {
        self.map.len()
    }

    pub fn bytes(&self) -> &[u8] {
        &self.map
    }

    pub fn contains(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    pub fn tensor(&self, name: &str) -> Result<(&TensorInfo, &[u8])> {
        let info = &self.tensors[*self.index.get(name).with_context(|| format!("no GGUF tensor {name}"))?];
        let bytes = self
            .map
            .get(info.offset..info.offset + info.nbytes)
            .with_context(|| format!("{name} is past the end of the GGUF file"))?;
        Ok((info, bytes))
    }

    /// Reads an F32, F16, or BF16 tensor widened to f32.
    pub fn floats(&self, name: &str) -> Result<Vec<f32>> {
        let (info, bytes) = self.tensor(name)?;
        Ok(match info.dtype {
            GgmlType::F32 => bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect(),
            GgmlType::F16 => bytes
                .chunks_exact(2)
                .map(|b| f16::from_le_bytes([b[0], b[1]]).to_f32())
                .collect(),
            GgmlType::BF16 => bytes
                .chunks_exact(2)
                .map(|b| bf16::from_le_bytes([b[0], b[1]]).to_f32())
                .collect(),
            other => bail!("{name} has type {other:?}, expected F32, F16, or BF16"),
        })
    }

    pub fn i32s(&self, name: &str) -> Result<Vec<i32>> {
        let (info, bytes) = self.tensor(name)?;
        ensure!(
            info.dtype == GgmlType::I32,
            "{name} has type {:?}, expected I32",
            info.dtype
        );
        Ok(bytes
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect())
    }

    pub fn meta_str(&self, key: &str) -> Option<&str> {
        match self.metadata.get(key)? {
            MetaValue::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn meta_u32(&self, key: &str) -> Option<u32> {
        match self.metadata.get(key)? {
            MetaValue::U32(v) => Some(*v),
            MetaValue::I32(v) => u32::try_from(*v).ok(),
            MetaValue::U64(v) => u32::try_from(*v).ok(),
            _ => None,
        }
    }

    pub fn meta_f32(&self, key: &str) -> Option<f32> {
        match self.metadata.get(key)? {
            MetaValue::F32(v) => Some(*v),
            MetaValue::F64(v) => Some(*v as f32),
            _ => None,
        }
    }

    /// Reads the per-weight `(rot_in, rot_out)` block table stored by Syzygy's Majorana converter.
    pub fn trellis_rotations(&self) -> Result<HashMap<String, (usize, usize)>> {
        let names = match self.metadata.get("trellis.weight_names") {
            Some(MetaValue::Array(list)) => list,
            _ => bail!("missing trellis.weight_names metadata"),
        };
        let rot_in = match self.metadata.get("trellis.rot_in") {
            Some(MetaValue::Array(list)) => list,
            _ => bail!("missing trellis.rot_in metadata"),
        };
        let rot_out = match self.metadata.get("trellis.rot_out") {
            Some(MetaValue::Array(list)) => list,
            _ => bail!("missing trellis.rot_out metadata"),
        };
        ensure!(
            names.len() == rot_in.len() && names.len() == rot_out.len(),
            "trellis rotation metadata length mismatch"
        );
        let as_usize = |v: &MetaValue| -> Result<usize> {
            match v {
                MetaValue::I32(n) => usize::try_from(*n).context("negative trellis rotation block"),
                MetaValue::U32(n) => Ok(*n as usize),
                MetaValue::I64(n) => usize::try_from(*n).context("negative trellis rotation block"),
                MetaValue::U64(n) => usize::try_from(*n).context("trellis rotation block overflow"),
                other => bail!("unexpected rotation metadata type {other:?}"),
            }
        };
        let mut out = HashMap::with_capacity(names.len());
        for ((name, ri), ro) in names.iter().zip(rot_in).zip(rot_out) {
            let MetaValue::String(name) = name else {
                bail!("trellis.weight_names entry is not a string");
            };
            out.insert(name.clone(), (as_usize(ri)?, as_usize(ro)?));
        }
        Ok(out)
    }
}

struct Cursor<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, at: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.at.checked_add(n).context("GGUF offset overflow")?;
        let slice = self.bytes.get(self.at..end).context("truncated GGUF header")?;
        self.at = end;
        Ok(slice)
    }

    fn skip(&mut self, n: usize) -> Result<()> {
        let end = self.at.checked_add(n).context("GGUF offset overflow")?;
        ensure!(end <= self.bytes.len(), "truncated GGUF header");
        self.at = end;
        Ok(())
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into()?))
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }

    fn i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into()?))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?))
    }

    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into()?))
    }

    fn string(&mut self) -> Result<String> {
        let len = usize::try_from(self.u64()?).context("GGUF string too long")?;
        let raw = self.take(len)?;
        Ok(String::from_utf8_lossy(raw).into_owned())
    }

    fn skip_string(&mut self) -> Result<()> {
        let len = usize::try_from(self.u64()?).context("GGUF string too long")?;
        self.skip(len)
    }

    fn scalar_size(ty: u32) -> Option<usize> {
        match ty {
            0 | 1 | 7 => Some(1),
            2 | 3 => Some(2),
            4..=6 => Some(4),
            10..=12 => Some(8),
            _ => None,
        }
    }

    fn value(&mut self, ty: u32) -> Result<MetaValue> {
        Ok(match ty {
            0 => MetaValue::U8(self.u8()?),
            1 => MetaValue::I8(self.u8()? as i8),
            2 => MetaValue::U16(self.u16()?),
            3 => MetaValue::I16(self.u16()? as i16),
            4 => MetaValue::U32(self.u32()?),
            5 => MetaValue::I32(self.i32()?),
            6 => MetaValue::F32(self.f32()?),
            7 => MetaValue::Bool(self.u8()? != 0),
            8 => MetaValue::String(self.string()?),
            9 => {
                let elem_ty = self.u32()?;
                let len = usize::try_from(self.u64()?).context("GGUF array too long")?;
                if len > MAX_STORED_ARRAY {
                    if let Some(size) = Self::scalar_size(elem_ty) {
                        self.skip(len.checked_mul(size).context("GGUF array size overflow")?)?;
                    } else if elem_ty == 8 {
                        for _ in 0..len {
                            self.skip_string()?;
                        }
                    } else {
                        for _ in 0..len {
                            let _ = self.value(elem_ty)?;
                        }
                    }
                    MetaValue::SkippedArray(len)
                } else {
                    let mut items = Vec::with_capacity(len);
                    for _ in 0..len {
                        items.push(self.value(elem_ty)?);
                    }
                    MetaValue::Array(items)
                }
            }
            10 => MetaValue::U64(self.u64()?),
            11 => MetaValue::I64(self.u64()? as i64),
            12 => MetaValue::F64(f64::from_le_bytes(self.take(8)?.try_into()?)),
            other => bail!("unsupported GGUF metadata type {other}"),
        })
    }
}

fn parse_header(bytes: &[u8]) -> Result<(u32, HashMap<String, MetaValue>, Vec<TensorInfo>)> {
    let mut cur = Cursor::new(bytes);
    let magic = cur.take(4)?;
    ensure!(magic == MAGIC, "not a GGUF file (bad magic {magic:?})");
    let version = cur.u32()?;
    ensure!(matches!(version, 2 | 3), "unsupported GGUF version {version}");
    let n_tensors = usize::try_from(cur.u64()?).context("too many GGUF tensors")?;
    let n_kv = usize::try_from(cur.u64()?).context("too many GGUF metadata keys")?;

    let mut metadata = HashMap::with_capacity(n_kv);
    for _ in 0..n_kv {
        let key = cur.string()?;
        let ty = cur.u32()?;
        let val = cur.value(ty)?;
        metadata.insert(key, val);
    }

    let alignment = match metadata.get("general.alignment") {
        Some(MetaValue::U32(a)) if *a > 0 => *a as usize,
        Some(MetaValue::I32(a)) if *a > 0 => *a as usize,
        _ => DEFAULT_ALIGNMENT,
    };
    ensure!(
        alignment.is_power_of_two(),
        "GGUF alignment {alignment} is not a power of two"
    );

    let mut raw_tensors = Vec::with_capacity(n_tensors);
    for _ in 0..n_tensors {
        let name = cur.string()?;
        let ndims = cur.u32()? as usize;
        ensure!(ndims <= 8, "{name}: too many dimensions ({ndims})");
        let mut dims = Vec::with_capacity(ndims);
        for _ in 0..ndims {
            dims.push(usize::try_from(cur.u64()?).context("GGUF dimension overflow")?);
        }
        let dtype = GgmlType::from_u32(cur.u32()?);
        let rel_offset = usize::try_from(cur.u64()?).context("GGUF tensor offset overflow")?;
        raw_tensors.push((name, dims, dtype, rel_offset));
    }

    let data_start = cur.at.checked_add(alignment - 1).context("GGUF header too large")? & !(alignment - 1);
    let mut tensors = Vec::with_capacity(n_tensors);
    for (name, dims, dtype, rel_offset) in raw_tensors {
        let elems = dims.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d));
        let nbytes = match (elems, dtype.element_size()) {
            (Some(n), Some(sz)) => n.checked_mul(sz).with_context(|| format!("{name}: size overflow"))?,
            (None, _) => bail!("{name}: shape {dims:?} overflows"),
            (_, None) => 0,
        };
        let offset = data_start
            .checked_add(rel_offset)
            .with_context(|| format!("{name}: offset overflow"))?;
        if nbytes > 0 {
            let end = offset
                .checked_add(nbytes)
                .with_context(|| format!("{name}: end overflow"))?;
            ensure!(
                end <= bytes.len(),
                "{name}: payload [{offset}..{end}) exceeds file size {}",
                bytes.len()
            );
        }
        tensors.push(TensorInfo {
            name,
            dims,
            dtype,
            offset,
            nbytes,
        });
    }

    Ok((version, metadata, tensors))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn build_gguf() -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(MAGIC);
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&3u64.to_le_bytes()); // 3 tensors
        buf.extend_from_slice(&4u64.to_le_bytes()); // 4 KV entries

        // general.architecture = "inkling2_loop"
        push_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut buf, "inkling2_loop");

        // trellis.weight_names = ["blk.0.attn_q.weight"]
        push_str(&mut buf, "trellis.weight_names");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        push_str(&mut buf, "blk.0.attn_q.weight");

        // trellis.rot_in = [768]
        push_str(&mut buf, "trellis.rot_in");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&5u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&768i32.to_le_bytes());

        // trellis.rot_out = [3072]
        push_str(&mut buf, "trellis.rot_out");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&5u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&3072i32.to_le_bytes());

        // Tensor 0: f32 [2] at rel_offset 0
        push_str(&mut buf, "a");
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());

        // Tensor 1: f16 [2] at rel_offset 32
        push_str(&mut buf, "b");
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&32u64.to_le_bytes());

        // Tensor 2: bf16 [2] at rel_offset 64
        push_str(&mut buf, "c");
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        buf.extend_from_slice(&30u32.to_le_bytes());
        buf.extend_from_slice(&64u64.to_le_bytes());

        while !buf.len().is_multiple_of(32) {
            buf.push(0);
        }
        let data_start = buf.len();
        buf.resize(data_start + 96, 0);
        buf[data_start..data_start + 4].copy_from_slice(&1.25f32.to_le_bytes());
        buf[data_start + 4..data_start + 8].copy_from_slice(&(-2.5f32).to_le_bytes());
        buf[data_start + 32..data_start + 34].copy_from_slice(&f16::from_f32(3.5).to_le_bytes());
        buf[data_start + 34..data_start + 36].copy_from_slice(&f16::from_f32(-0.5).to_le_bytes());
        buf[data_start + 64..data_start + 66].copy_from_slice(&bf16::from_f32(4.0).to_le_bytes());
        buf[data_start + 66..data_start + 68].copy_from_slice(&bf16::from_f32(-1.5).to_le_bytes());
        buf
    }

    #[test]
    fn parses_header_metadata_and_tensors() {
        let raw = build_gguf();
        let (ver, meta, tensors) = parse_header(&raw).unwrap();
        assert_eq!(ver, 3);
        assert!(matches!(meta.get("general.architecture"), Some(MetaValue::String(s)) if s == "inkling2_loop"));
        assert_eq!(tensors.len(), 3);
        assert_eq!(tensors[0].dtype, GgmlType::F32);
        assert_eq!(tensors[1].dtype, GgmlType::F16);
        assert_eq!(tensors[2].dtype, GgmlType::BF16);

        // Write to a temp file and exercise Gguf::open, floats(), and trellis_rotations().
        let path = std::env::temp_dir().join(format!("cherrin_gguf_test_{}.gguf", std::process::id()));
        std::fs::write(&path, &raw).unwrap();
        let g = Gguf::open(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(g.meta_str("general.architecture"), Some("inkling2_loop"));
        assert_eq!(g.floats("a").unwrap(), vec![1.25, -2.5]);
        assert_eq!(g.floats("b").unwrap(), vec![3.5, -0.5]);
        assert_eq!(g.floats("c").unwrap(), vec![4.0, -1.5]);
        let rots = g.trellis_rotations().unwrap();
        assert_eq!(rots.get("blk.0.attn_q.weight"), Some(&(768, 3072)));
    }

    #[test]
    fn rejects_bad_gguf() {
        assert!(parse_header(b"NOPE").is_err());
        let raw = build_gguf();
        assert!(parse_header(&raw[..raw.len() - 30]).is_err());
    }
}
