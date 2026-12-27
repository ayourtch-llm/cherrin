//! Reader for Fermion's `FV51MAC1` weight container.
//!
//! Layout: 8-byte magic, little-endian u64 header length, JSON header, then
//! tensor payloads at absolute file offsets.

use std::{collections::HashMap, fs::File, path::Path};

use anyhow::{Context, Result, bail, ensure};
use half::f16;
use memmap2::Mmap;
use serde::Deserialize;

const MAGIC: &[u8; 8] = b"FV51MAC1";
const FORMAT: &str = "fermion_v51_mac_v1";
/// The draft model has the same layout.
const DRAFT_MAGIC: &[u8; 8] = b"FEAG3M01";
pub const DRAFT_FORMAT: &str = "fermion_v51_eagle3_v2_nf4_mac_v2";
/// Composable LoRA cartridges share the same container layout.
const LORA_MAGIC: &[u8; 8] = b"CHRLORA1";
pub const LORA_FORMAT: &str = "cherrin_lora_v1";
/// Post-hoc CPU-mmap Engram memory cartridges share the same container layout.
const ENGRAM_MAGIC: &[u8; 8] = b"CHRENGR1";
pub const ENGRAM_FORMAT: &str = "cherrin_engram_v1";
const PREFIX: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Deserialize)]
pub enum DType {
    #[serde(rename = "<f4")]
    F32,
    #[serde(rename = "<f2")]
    F16,
    #[serde(rename = "<u8", alias = "<i8")]
    U64,
    #[serde(rename = "<u4", alias = "<i4")]
    U32,
    #[serde(rename = "|u1")]
    U8,
    #[serde(rename = "|i1")]
    I8,
}

impl DType {
    pub fn size(self) -> usize {
        match self {
            DType::U64 => 8,
            DType::F32 | DType::U32 => 4,
            DType::F16 => 2,
            DType::U8 | DType::I8 => 1,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Entry {
    pub name: String,
    pub offset: usize,
    pub nbytes: usize,
    pub dtype: DType,
    pub shape: Vec<usize>,
}

#[derive(Debug, Deserialize)]
pub struct Header {
    pub format: String,
    pub config: serde_json::Value,
    #[serde(default)]
    pub attn_bits: HashMap<String, u8>,
    pub entries: Vec<Entry>,
}

impl Header {
    /// Parse the header from the start of a container; `bytes` may be a prefix of the file.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        ensure!(bytes.len() >= PREFIX, "file too short for a header");
        let format = match &bytes[..8] {
            magic if magic == MAGIC => FORMAT,
            magic if magic == DRAFT_MAGIC => DRAFT_FORMAT,
            magic if magic == LORA_MAGIC => LORA_FORMAT,
            magic if magic == ENGRAM_MAGIC => ENGRAM_FORMAT,
            magic => bail!("bad magic {magic:?}"),
        };
        let len = usize::try_from(u64::from_le_bytes(bytes[8..PREFIX].try_into()?))?;
        let end = PREFIX.checked_add(len).context("header length overflows")?;
        let json = bytes.get(PREFIX..end).context("truncated header")?;
        let header: Header = serde_json::from_slice(json).context("invalid header JSON")?;
        ensure!(header.format == format, "unsupported format {:?}", header.format);
        header.validate(end)?;
        Ok(header)
    }

    /// Check that sizes match shapes and that no payloads overlap.
    fn validate(&self, header_end: usize) -> Result<()> {
        let mut spans = Vec::with_capacity(self.entries.len());
        for e in &self.entries {
            let want = e.shape.iter().try_fold(e.dtype.size(), |n, &d| n.checked_mul(d));
            ensure!(
                want == Some(e.nbytes),
                "{}: size {} does not match shape {:?}",
                e.name,
                e.nbytes,
                e.shape
            );
            let end = e
                .offset
                .checked_add(e.nbytes)
                .with_context(|| format!("{}: offset overflows", e.name))?;
            spans.push((e.offset, end, &e.name));
        }
        spans.sort_unstable();
        let (mut prev_end, mut prev) = (header_end, "header");
        for (start, end, name) in spans {
            ensure!(start >= prev_end, "{name} overlaps {prev}");
            (prev_end, prev) = (end, name);
        }
        Ok(())
    }

    /// File size implied by the last payload.
    pub fn required_len(&self) -> usize {
        self.entries.iter().map(|e| e.offset + e.nbytes).max().unwrap_or(0)
    }
}

pub struct Container {
    pub header: Header,
    index: HashMap<String, usize>,
    map: Mmap,
}

impl Container {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        // SAFETY: the mapping is read-only; the weight file must not be truncated while in use.
        let map = unsafe { Mmap::map(&file)? };
        let header = Header::parse(&map)?;
        let mut index = HashMap::with_capacity(header.entries.len());
        for (i, e) in header.entries.iter().enumerate() {
            if index.insert(e.name.clone(), i).is_some() {
                bail!("duplicate tensor {}", e.name);
            }
        }
        Ok(Self { header, index, map })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    /// The whole mapped file.
    pub fn bytes(&self) -> &[u8] {
        &self.map
    }

    pub fn file_len(&self) -> usize {
        self.map.len()
    }

    /// Raw little-endian bytes of a tensor. Fails if the file is incomplete at that point.
    pub fn tensor(&self, name: &str) -> Result<(&Entry, &[u8])> {
        let e = &self.header.entries[*self.index.get(name).with_context(|| format!("no tensor {name}"))?];
        let bytes = self.map.get(e.offset..e.offset + e.nbytes);
        Ok((
            e,
            bytes.with_context(|| format!("{name} is past the end of the file (incomplete download?)"))?,
        ))
    }
}

impl Container {
    /// A floating-point tensor, widened to f32.
    pub fn floats(&self, name: &str) -> Result<Vec<f32>> {
        let (e, bytes) = self.tensor(name)?;
        Ok(match e.dtype {
            DType::F32 => bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect(),
            DType::F16 => bytes
                .chunks_exact(2)
                .map(|b| f16::from_le_bytes([b[0], b[1]]).to_f32())
                .collect(),
            other => bail!("{name} has type {other:?}, expected floats"),
        })
    }

    pub fn u32s(&self, name: &str) -> Result<Vec<u32>> {
        let (e, bytes) = self.tensor(name)?;
        ensure!(e.dtype == DType::U32, "{name} has type {:?}, expected u32", e.dtype);
        Ok(bytes
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(entries: &str) -> Vec<u8> {
        let json = format!(r#"{{"format":"fermion_v51_mac_v1","config":{{}},"attn_bits":{{}},"entries":[{entries}]}}"#);
        [MAGIC.as_slice(), &(json.len() as u64).to_le_bytes(), json.as_bytes()].concat()
    }

    #[test]
    fn parses_entries() {
        let h = Header::parse(&file(
            r#"{"name":"a","offset":4096,"nbytes":12,"dtype":"<f2","shape":[2,3]}"#,
        ))
        .unwrap();
        assert_eq!(h.entries[0].dtype, DType::F16);
        assert_eq!(h.required_len(), 4108);
    }

    #[test]
    fn rejects_malformed_files() {
        assert!(Header::parse(b"FV51MAC1").is_err());
        assert!(Header::parse(b"NOTMAGIC\0\0\0\0\0\0\0\0").is_err());
        let good = file("");
        assert!(Header::parse(&good[..good.len() - 1]).is_err());
        let wrong_size = r#"{"name":"a","offset":4096,"nbytes":11,"dtype":"<f2","shape":[2,3]}"#;
        assert!(Header::parse(&file(wrong_size)).is_err());
        let overlap = r#"{"name":"a","offset":4096,"nbytes":8,"dtype":"|u1","shape":[8]},{"name":"b","offset":4100,"nbytes":8,"dtype":"|u1","shape":[8]}"#;
        assert!(Header::parse(&file(overlap)).is_err());
    }
}
