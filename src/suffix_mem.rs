//! HashMem-inspired rolling-suffix speculative drafter (`CHRCSM01`).
//!
//! Indexes token sequences from codebases, documentation, and live session tool results into a
//! bounded-memory CPU suffix table that proposes multi-token continuations in microseconds with
//! zero GPU VRAM. Every drafted token is verified by the base model in [`crate::guess::check`],
//! so replies stay 100% bit-identical whether corpus drafting is enabled or off.
//!
//! Two complementary lookup tiers:
//! 1. **Verbatim long-suffix spans (`L ∈ {16, 12, 8, 6}`)**: 64-bit FNV-1a hash pointing to the
//!    most recent position in the backing token buffer, verified byte-for-token against the actual
//!    suffix slice (zero hash-collision noise).
//! 2. **Statistical `HashMem` rollout (`L ∈ {5, 4, 3}`)**: inline top-4 `(token_id, count)` table
//!    per suffix hash, rolling forward token-by-token while cumulative empirical confidence stays
//!    `>= sure` (the same confidence criterion `src/guess.rs` uses for the neural draft head).

use std::{
    collections::HashMap,
    fs,
    io::{Read, Write},
    path::Path,
};

use anyhow::{Context, Result, bail, ensure};
use tokenizers::Tokenizer;

use crate::{
    chat::END_OF_REPLY,
    guess::{CpuDrafter, MOST},
    vision::FIRST_PICTURE_TOKEN,
};

const MAGIC: &[u8; 8] = b"CHRCSM01";
const VERSION: u32 = 1;

/// Verbatim suffix lengths probed from longest to shortest (L>=8 gives high MoE precision).
const LONG_LENS: [usize; 3] = [16, 12, 8];
/// Statistical rollout suffix lengths probed from longest to shortest (L=3 is too noisy for 128-expert MoE).
const STAT_LENS: [usize; 2] = [5, 4];
/// Maximum statistical rollout length per speculative step.
const MAX_STAT_ROLLOUT: usize = 6;
/// Default token cap per live drafter (~8 MB token buffer, keeping long-running servers bounded).
pub const DEFAULT_MAX_TOKENS: usize = 2_000_000;
/// Default source-byte cap when auto-indexing a workspace directory.
pub const DEFAULT_DIR_MAX_BYTES: usize = 4 * 1024 * 1024;
/// Minimum count required before trusting a statistical HashMem transition (high precision for MoE).
const MIN_STAT_COUNT: u32 = 5;
/// Minimum cumulative empirical confidence for statistical rollouts (avoids wasted MoE expert loads).
const MIN_STAT_CONFIDENCE: f32 = 0.80;

const SKIP_DIRS: &[&str] = &[
    ".git",
    "target",
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    "dist",
    "build",
    "models",
    "model",
];

/// Compact inline top-4 next-token frequency counter for short suffixes (zero heap allocation).
#[derive(Clone, Copy, Default, Debug)]
struct SmallTop4 {
    entries: [(u32, u32); 4],
    total: u32,
}

impl SmallTop4 {
    fn record(&mut self, token: u32) {
        self.total = self.total.saturating_add(1);
        for (tok, cnt) in &mut self.entries {
            if *cnt == 0 {
                *tok = token;
                *cnt = 1;
                return;
            }
            if *tok == token {
                *cnt = cnt.saturating_add(1);
                return;
            }
        }
        // Replace the lowest-count slot when saturated (Space-Saving heavy-hitter update).
        let mut min_idx = 0;
        for i in 1..4 {
            if self.entries[i].1 < self.entries[min_idx].1 {
                min_idx = i;
            }
        }
        if self.entries[min_idx].1 <= 1 {
            self.entries[min_idx] = (token, 1);
        }
    }

    fn best(&self) -> Option<(u32, f32, u32)> {
        if self.total == 0 {
            return None;
        }
        let mut best_tok = 0u32;
        let mut best_cnt = 0u32;
        for &(tok, cnt) in &self.entries {
            if cnt > best_cnt {
                best_tok = tok;
                best_cnt = cnt;
            }
        }
        if best_cnt == 0 {
            None
        } else {
            Some((best_tok, best_cnt as f32 / self.total as f32, best_cnt))
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct IngestStats {
    pub files: usize,
    pub bytes: usize,
    pub tokens: usize,
}

/// Rolling-suffix speculative drafter supporting both offline corpus indexes and live session ingestion.
#[derive(Clone, Debug)]
pub struct SuffixDrafter {
    tokens: Vec<u32>,
    /// Maps `(length_tag, fnv1a_hash)` -> end index `pos` in `tokens` (where `tokens[pos]` is the
    /// first continuation token after the suffix).
    verbatim: HashMap<u64, u32>,
    /// Maps `(length_tag, fnv1a_hash)` -> compact empirical next-token distribution.
    stats: HashMap<u64, SmallTop4>,
    max_tokens: usize,
}

impl Default for SuffixDrafter {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_TOKENS)
    }
}

impl SuffixDrafter {
    pub fn new(max_tokens: usize) -> Self {
        Self {
            tokens: Vec::new(),
            verbatim: HashMap::new(),
            stats: HashMap::new(),
            max_tokens: max_tokens.max(1024),
        }
    }

    pub fn token_count(&self) -> usize {
        self.tokens.len()
    }

    pub fn verbatim_entries(&self) -> usize {
        self.verbatim.len()
    }

    pub fn stat_entries(&self) -> usize {
        self.stats.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Clear all indexed tokens and hash tables.
    pub fn clear(&mut self) {
        self.tokens.clear();
        self.verbatim.clear();
        self.stats.clear();
    }

    /// Append `slice` (separated by an internal boundary sentinel so distinct documents/turns never
    /// bridge false N-grams) and update both verbatim and statistical tables.
    pub fn ingest(&mut self, slice: &[u32]) {
        if slice.len() < 4 {
            return;
        }
        // Keep memory strictly bounded: when exceeding `max_tokens`, retain the newest half and rebuild.
        if self.tokens.len().saturating_add(slice.len() + 1) > self.max_tokens {
            let keep = (self.max_tokens / 2).min(self.tokens.len());
            let tail = self.tokens[self.tokens.len() - keep..].to_vec();
            self.tokens = tail;
            self.rebuild_tables();
            if slice.len() + 1 > self.max_tokens {
                let start = slice.len() - (self.max_tokens - 1);
                self.tokens.clear();
                self.verbatim.clear();
                self.stats.clear();
                self.ingest_raw(&slice[start..]);
                return;
            }
        }
        self.ingest_raw(slice);
    }

    fn ingest_raw(&mut self, slice: &[u32]) {
        if !self.tokens.is_empty() {
            // Separator prevents cross-document / cross-turn suffix bleed.
            self.tokens.push(END_OF_REPLY);
        }
        let start = self.tokens.len();
        self.tokens.extend_from_slice(slice);
        self.index_range(start, self.tokens.len());
    }

    fn rebuild_tables(&mut self) {
        self.verbatim.clear();
        self.stats.clear();
        let len = self.tokens.len();
        self.index_range(0, len);
    }

    fn index_range(&mut self, start: usize, end: usize) {
        // Every index `pos` in `start..end` is the continuation token immediately following `tokens[pos-l..pos]`.
        for pos in start..end {
            let next_tok = self.tokens[pos];
            if is_unpredictable(next_tok) {
                continue;
            }
            for &l in &LONG_LENS {
                if pos >= start + l {
                    let suffix = &self.tokens[pos - l..pos];
                    if !suffix.iter().any(|&t| is_unpredictable(t)) {
                        self.verbatim.insert(hash_suffix(l, suffix), pos as u32);
                    }
                }
            }
            for &l in &STAT_LENS {
                if pos >= start + l {
                    let suffix = &self.tokens[pos - l..pos];
                    if !suffix.iter().any(|&t| is_unpredictable(t)) {
                        self.stats.entry(hash_suffix(l, suffix)).or_default().record(next_tok);
                    }
                }
            }
        }
    }

    /// Propose up to `most` continuation tokens following `context`.
    ///
    /// Returns `(guesses, is_strong_verbatim)` where `is_strong_verbatim` is true when a verified
    /// long-suffix verbatim match produced the draft.
    pub fn draft(&self, context: &[u32], most: usize, least: usize, sure: f32) -> (Vec<u32>, bool) {
        if most == 0 || self.tokens.is_empty() || context.len() < least {
            return (Vec::new(), false);
        }
        let cap = most.min(MOST);

        // Tier 1: Longest verified verbatim suffix match (L = 16 -> 6).
        for &l in &LONG_LENS {
            if l < least || context.len() < l {
                continue;
            }
            let tail = &context[context.len() - l..];
            if let Some(&pos_u32) = self.verbatim.get(&hash_suffix(l, tail)) {
                let pos = pos_u32 as usize;
                if pos >= l && pos < self.tokens.len() && &self.tokens[pos - l..pos] == tail {
                    // Scale proposed count with matched suffix length, mirroring `guess::repeated`.
                    let want = (l + 1 - least).min(cap).min(self.tokens.len() - pos);
                    let mut out = Vec::with_capacity(want);
                    for &tok in &self.tokens[pos..pos + want] {
                        if is_unpredictable(tok) {
                            break;
                        }
                        out.push(tok);
                    }
                    if !out.is_empty() {
                        return (out, true);
                    }
                }
            }
        }

        // Tier 2: High-precision HashMem statistical rollout (L = 5 -> 4, >=80% cumulative confidence).
        let stat_sure = sure.max(MIN_STAT_CONFIDENCE);
        let stat_cap = cap.min(MAX_STAT_ROLLOUT);
        let mut scratch: Vec<u32> = context[context.len().saturating_sub(8)..].to_vec();
        let mut out = Vec::with_capacity(stat_cap);
        let mut cum_prob = 1.0f32;

        for _ in 0..stat_cap {
            let mut picked: Option<(u32, f32)> = None;
            for &l in &STAT_LENS {
                if l < least || scratch.len() < l {
                    continue;
                }
                let tail = &scratch[scratch.len() - l..];
                if let Some(counter) = self.stats.get(&hash_suffix(l, tail))
                    && let Some((tok, prob, cnt)) = counter.best()
                    && cnt >= MIN_STAT_COUNT
                    && !is_unpredictable(tok)
                {
                    picked = Some((tok, prob));
                    break;
                }
            }
            let Some((tok, prob)) = picked else {
                break;
            };
            cum_prob *= prob;
            if cum_prob < stat_sure {
                break;
            }
            out.push(tok);
            scratch.push(tok);
        }

        (out, false)
    }

    /// Save the raw indexed token stream in compact `CHRCSM01` format.
    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
        }
        let mut f = fs::File::create(path).with_context(|| format!("creating {}", path.display()))?;
        f.write_all(MAGIC)?;
        f.write_all(&VERSION.to_le_bytes())?;
        f.write_all(&(self.tokens.len() as u64).to_le_bytes())?;
        let mut buf = Vec::with_capacity(self.tokens.len() * 4);
        for &tok in &self.tokens {
            buf.extend_from_slice(&tok.to_le_bytes());
        }
        f.write_all(&buf)?;
        Ok(())
    }

    /// Load a `CHRCSM01` suffix index from disk and rebuild the in-memory hash tables.
    pub fn load(path: &Path) -> Result<Self> {
        let mut f = fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let mut header = [0u8; 20];
        f.read_exact(&mut header)
            .with_context(|| format!("reading header of {}", path.display()))?;
        ensure!(
            &header[0..8] == MAGIC,
            "{}: not a CHRCSM01 suffix index",
            path.display()
        );
        let ver = u32::from_le_bytes(header[8..12].try_into().unwrap());
        ensure!(ver == VERSION, "{}: unsupported CHRCSM01 version {ver}", path.display());
        let count = u64::from_le_bytes(header[12..20].try_into().unwrap()) as usize;
        let mut raw = vec![0u8; count * 4];
        f.read_exact(&mut raw)
            .with_context(|| format!("reading {count} tokens from {}", path.display()))?;
        let mut tokens = Vec::with_capacity(count);
        for chunk in raw.chunks_exact(4) {
            tokens.push(u32::from_le_bytes(chunk.try_into().unwrap()));
        }
        let mut drafter = Self::new(count.max(DEFAULT_MAX_TOKENS));
        drafter.tokens = tokens;
        drafter.rebuild_tables();
        Ok(drafter)
    }

    /// Load either a saved `.csm` index OR tokenize a UTF-8 file / source directory on the fly.
    pub fn load_or_index(path: &Path, tokenizer: &Tokenizer, max_bytes: usize) -> Result<(Self, IngestStats)> {
        if path.is_file() && is_csm_file(path) {
            let d = Self::load(path)?;
            let stats = IngestStats {
                files: 1,
                bytes: fs::metadata(path).map(|m| m.len() as usize).unwrap_or(0),
                tokens: d.token_count(),
            };
            return Ok((d, stats));
        }
        let mut d = Self::default();
        let stats = d.ingest_path(path, tokenizer, max_bytes)?;
        Ok((d, stats))
    }

    /// Recursively tokenize UTF-8 source/text files under `path` up to `max_bytes`.
    pub fn ingest_path(&mut self, path: &Path, tokenizer: &Tokenizer, max_bytes: usize) -> Result<IngestStats> {
        let mut files = Vec::new();
        collect_text_files(path, &mut files)?;
        files.sort();
        let mut stats = IngestStats::default();
        for file in files {
            if stats.bytes >= max_bytes {
                break;
            }
            let Ok(meta) = fs::metadata(&file) else {
                continue;
            };
            let len = meta.len() as usize;
            if len == 0 || len > 2 * 1024 * 1024 || stats.bytes + len > max_bytes {
                continue;
            }
            let Ok(raw) = fs::read(&file) else {
                continue;
            };
            // Skip binary files quickly (NUL byte check) and non-UTF8 blobs.
            if raw.contains(&0) {
                continue;
            }
            let Ok(text) = std::str::from_utf8(&raw) else {
                continue;
            };
            let enc = tokenizer
                .encode(text, false)
                .map_err(|e| anyhow::anyhow!("tokenizing {}: {e}", file.display()))?;
            let ids = enc.get_ids();
            if ids.len() >= 4 {
                self.ingest(ids);
                stats.files += 1;
                stats.bytes += len;
                stats.tokens += ids.len();
            }
        }
        Ok(stats)
    }
}

impl CpuDrafter for SuffixDrafter {
    fn draft(&self, context: &[u32], most: usize, least: usize, sure: f32) -> (Vec<u32>, bool) {
        SuffixDrafter::draft(self, context, most, least, sure)
    }

    fn ingest(&mut self, tokens: &[u32]) {
        SuffixDrafter::ingest(self, tokens);
    }
}

fn is_csm_file(path: &Path) -> bool {
    let Ok(mut f) = fs::File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic).is_ok() && &magic == MAGIC
}

fn collect_text_files(path: &Path, out: &mut Vec<std::path::PathBuf>) -> Result<()> {
    if path.is_file() {
        out.push(path.to_path_buf());
        return Ok(());
    }
    if !path.is_dir() {
        bail!("path not found: {}", path.display());
    }
    for entry in fs::read_dir(path).with_context(|| format!("reading {}", path.display()))? {
        let entry = entry?;
        let p = entry.path();
        let name = entry.file_name();
        let name_s = name.to_string_lossy();
        if p.is_dir() {
            if SKIP_DIRS.contains(&name_s.as_ref()) || name_s.starts_with('.') {
                continue;
            }
            collect_text_files(&p, out)?;
        } else if p.is_file() {
            // Skip obvious binary / archive / weight extensions before reading.
            let skip_ext = p
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| {
                    matches!(
                        e.to_ascii_lowercase().as_str(),
                        "weights"
                            | "gguf"
                            | "safetensors"
                            | "pt"
                            | "bin"
                            | "png"
                            | "jpg"
                            | "jpeg"
                            | "gif"
                            | "webp"
                            | "pdf"
                            | "zip"
                            | "gz"
                            | "tar"
                            | "csm"
                            | "lora"
                            | "engram"
                            | "session"
                            | "lock"
                    )
                })
                .unwrap_or(false);
            if !skip_ext {
                out.push(p);
            }
        }
    }
    Ok(())
}

#[inline]
fn is_unpredictable(tok: u32) -> bool {
    tok == END_OF_REPLY || tok >= FIRST_PICTURE_TOKEN
}

#[inline]
fn hash_suffix(len: usize, tokens: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325 ^ (len as u64).wrapping_mul(0x9e3779b97f4a7c15);
    for &t in tokens {
        h ^= t as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verbatim_long_suffix_drafts_exact_continuation() {
        let mut d = SuffixDrafter::default();
        let seq: Vec<u32> = (100..140).collect();
        d.ingest(&seq);

        // 12-token suffix should hit the L=12 verbatim tier and emit up to 12+1-3 = 10 tokens.
        let ctx: Vec<u32> = (100..112).collect();
        let (guesses, strong) = d.draft(&ctx, 15, 3, 0.5);
        assert!(strong);
        assert_eq!(guesses, (112..122).collect::<Vec<_>>());
    }

    #[test]
    fn statistical_hashmem_rollout_uses_empirical_confidence() {
        let mut d = SuffixDrafter::default();
        // Repeat a 4-token prefix followed deterministically by [50, 51, 52] six times.
        for _ in 0..6 {
            d.ingest(&[9, 10, 11, 12, 50, 51, 52, 99]);
        }
        // Add noisy branches after 52 so cumulative confidence drops below 0.80 after 52.
        for noise in [88, 77, 66, 55] {
            d.ingest(&[9, 10, 11, 12, 50, 51, 52, noise]);
        }

        let (guesses, strong) = d.draft(&[9, 10, 11, 12], 8, 3, 0.5);
        assert!(!strong);
        // 50, 51, 52 each have 100% empirical probability; token after 52 is 6/10 = 0.60 < 0.80 so rollout stops!
        assert_eq!(guesses, vec![50, 51, 52]);
    }

    #[test]
    fn separate_ingests_do_not_bridge_across_documents() {
        let mut d = SuffixDrafter::default();
        d.ingest(&[1, 2, 3, 4, 5, 6]);
        d.ingest(&[7, 8, 9, 10, 11, 12]);
        let (guesses, _) = d.draft(&[4, 5, 6], 8, 3, 0.5);
        assert!(guesses.is_empty());
    }

    #[test]
    fn save_and_load_round_trip_preserves_drafts() {
        let mut d = SuffixDrafter::default();
        let seq: Vec<u32> = (200..250).collect();
        d.ingest(&seq);
        let path = std::env::temp_dir().join(format!("cherrin_csm_test_{}.csm", std::process::id()));
        d.save(&path).unwrap();
        let loaded = SuffixDrafter::load(&path).unwrap();
        let _ = fs::remove_file(&path);

        assert_eq!(loaded.token_count(), d.token_count());
        let ctx: Vec<u32> = (200..216).collect();
        assert_eq!(loaded.draft(&ctx, 15, 3, 0.5), d.draft(&ctx, 15, 3, 0.5));
    }

    #[test]
    fn bounded_max_tokens_compacts_cleanly() {
        let mut d = SuffixDrafter::new(1024);
        for k in 0..20u32 {
            let chunk: Vec<u32> = (0..100).map(|i| k * 1000 + i + 10).collect();
            d.ingest(&chunk);
        }
        assert!(d.token_count() <= 1024);
        // Most recent chunk must still draft cleanly.
        let recent_ctx: Vec<u32> = (0..16).map(|i| 19 * 1000 + i + 10).collect();
        let (guesses, strong) = d.draft(&recent_ctx, 15, 3, 0.5);
        assert!(strong);
        assert_eq!(guesses[0], 19 * 1000 + 26);
    }
}
