//! Post-hoc CPU-`mmap` Engram memory cartridges (`CHRENGR1`).
//!
//! Stores sparse N-gram keyed `(key, value)` hidden-state memory vectors in host RAM via `mmap`
//! (zero GPU VRAM for the table regardless of size). Before each GPU/CPU step, N-gram suffixes
//! of the incoming tokens are looked up in `O(1)` time on CPU; at the cartridge's `inject_run`,
//! a cosine-similarity context gate blends matched memory deltas into the hidden state without
//! CPU<->GPU stalls or breaking batch-size bit-identicality.

use std::{
    path::Path,
    sync::{Arc, RwLock},
};

use anyhow::{Context, Result, bail, ensure};
use half::f16;

use crate::{
    container::{Container, DType, ENGRAM_FORMAT},
    expert::HIDDEN,
    model::{LAYERS, LOOP, PASSES},
};

const ENGRAM_MAGIC: &[u8; 8] = b"CHRENGR1";
/// Maximum supported N-gram length (and therefore 3 trailing history tokens across batch edges).
pub const MAX_NGRAM: usize = 4;
/// Number of preceding token IDs needed to compute all N-grams up to [`MAX_NGRAM`].
pub const TOKEN_HISTORY: usize = MAX_NGRAM - 1;
/// Total layer runs in `inkling2_loop` (`inject_run` may be `0..=TOTAL_RUNS`).
pub const TOTAL_RUNS: usize = LAYERS + (PASSES - 1) * (LOOP.end - LOOP.start);
/// Linear-probing window per hash table lookup.
const PROBE_LIMIT: usize = 8;

/// Header configuration of a `CHRENGR1` cartridge.
#[derive(Clone, Debug, PartialEq)]
pub struct EngramConfig {
    /// Which layer run boundary to inject at: `0` = input embedding, `1..=48` = after run `r - 1`.
    pub inject_run: usize,
    /// Minimum N-gram length (`1..=MAX_NGRAM`).
    pub ngram_min: usize,
    /// Maximum N-gram length (`ngram_min..=MAX_NGRAM`).
    pub ngram_max: usize,
    /// Power-of-two slot count in the hash table.
    pub buckets: usize,
    /// Cosine-similarity gate temperature (`sigmoid(cos * gate_temp + gate_bias)`).
    pub gate_temp: f32,
    /// Cosine-similarity gate bias.
    pub gate_bias: f32,
}

impl Default for EngramConfig {
    fn default() -> Self {
        Self {
            // Run 48 = right after the final full-attention layer L23 (empirically best for one-shot recall).
            inject_run: TOTAL_RUNS,
            ngram_min: 2,
            ngram_max: 4,
            buckets: 1024,
            gate_temp: 12.0,
            gate_bias: -6.0,
        }
    }
}

impl EngramConfig {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.inject_run <= TOTAL_RUNS,
            "engram inject_run {} out of range (0..={TOTAL_RUNS})",
            self.inject_run
        );
        ensure!(
            (1..=MAX_NGRAM).contains(&self.ngram_min) && (self.ngram_min..=MAX_NGRAM).contains(&self.ngram_max),
            "engram ngram range {}..={} must be within 1..={MAX_NGRAM}",
            self.ngram_min,
            self.ngram_max
        );
        ensure!(
            self.buckets > 0 && self.buckets.is_power_of_two(),
            "engram buckets ({}) must be a power of two",
            self.buckets
        );
        ensure!(
            self.gate_temp.is_finite() && self.gate_bias.is_finite(),
            "engram gate parameters must be finite"
        );
        Ok(())
    }
}

/// Deterministic, non-zero 64-bit hash of a token N-gram (`0` is reserved for empty slots).
pub fn ngram_hash(tokens: &[u32]) -> u64 {
    let mut h = (tokens.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xbf58_476d_1ce4_e5b9;
    for &t in tokens {
        h ^= u64::from(t).wrapping_add(0x9e37_79b9_7f4a_7c15);
        h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        h ^= h >> 31;
    }
    if h == 0 { 1 } else { h }
}

/// Zero-copy `mmap`-backed view of a `CHRENGR1` cartridge in host RAM (0 bytes GPU VRAM).
#[derive(Clone, Copy)]
pub struct Engram<'a> {
    pub config: &'a EngramConfig,
    tags: &'a [u8],
    keys: &'a [u8],
    values: &'a [u8],
}

/// Owned metadata + zero-copy slices backed by a `Container`.
#[derive(Clone)]
pub struct EngramView<'a> {
    pub config: EngramConfig,
    tags: &'a [u8],
    keys: &'a [u8],
    values: &'a [u8],
    pub fingerprint: u64,
}

impl<'a> EngramView<'a> {
    /// Validate and map a `CHRENGR1` container with zero heap copy of the table.
    pub fn from_container(c: &'a Container, scale: f32) -> Result<Self> {
        ensure!(
            c.header.format == ENGRAM_FORMAT,
            "this isn't an Engram cartridge ({ENGRAM_FORMAT}), but {:?}",
            c.header.format
        );
        ensure!(scale.is_finite(), "engram scale must be finite");
        let cfg = &c.header.config;
        let get_usize = |k: &str, def: usize| -> Result<usize> {
            match cfg.get(k) {
                Some(v) => v
                    .as_u64()
                    .map(|n| n as usize)
                    .with_context(|| format!("invalid engram config.{k}")),
                None => Ok(def),
            }
        };
        let get_f32 = |k: &str, def: f32| -> Result<f32> {
            match cfg.get(k) {
                Some(v) => v
                    .as_f64()
                    .map(|n| n as f32)
                    .with_context(|| format!("invalid engram config.{k}")),
                None => Ok(def),
            }
        };

        let (tags_e, tags) = c.tensor("engram.tags")?;
        let (keys_e, keys) = c.tensor("engram.keys")?;
        let (vals_e, values) = c.tensor("engram.values")?;
        ensure!(tags_e.dtype == DType::U64, "engram.tags must have dtype <u8");
        ensure!(keys_e.dtype == DType::F16, "engram.keys must have dtype <f2");
        ensure!(vals_e.dtype == DType::F16, "engram.values must have dtype <f2");
        ensure!(tags_e.shape.len() == 1, "engram.tags must be 1D");
        let buckets = tags_e.shape[0];
        ensure!(
            keys_e.shape == [buckets, HIDDEN] && vals_e.shape == [buckets, HIDDEN],
            "engram keys/values shapes {:?}/{:?} must be [{buckets}, {HIDDEN}]",
            keys_e.shape,
            vals_e.shape
        );

        let def = EngramConfig::default();
        let config = EngramConfig {
            inject_run: get_usize("inject_run", def.inject_run)?,
            ngram_min: get_usize("ngram_min", def.ngram_min)?,
            ngram_max: get_usize("ngram_max", def.ngram_max)?,
            buckets,
            gate_temp: get_f32("gate_temp", def.gate_temp)?,
            gate_bias: get_f32("gate_bias", def.gate_bias)?,
        };
        config.validate()?;

        // Mix container prefix + length + scale into FNV-1a digest for session/cache isolation.
        let eff_scale = if scale == 0.0 { 0.0f32 } else { scale };
        let bytes = c.bytes();
        let sample = &bytes[..bytes.len().min(1 << 20)];
        let fingerprint = sample
            .iter()
            .copied()
            .chain((bytes.len() as u64).to_le_bytes())
            .chain(eff_scale.to_bits().to_le_bytes())
            .fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
                (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
            });

        Ok(Self {
            config,
            tags,
            keys,
            values,
            fingerprint,
        })
    }

    pub fn as_ref(&self) -> Engram<'_> {
        Engram {
            config: &self.config,
            tags: self.tags,
            keys: self.keys,
            values: self.values,
        }
    }

    /// Count non-empty slots in the mapped table.
    pub fn populated_slots(&self) -> usize {
        self.tags
            .chunks_exact(8)
            .filter(|b| u64::from_le_bytes((*b).try_into().expect("8 bytes")) != 0)
            .count()
    }
}

impl Engram<'_> {
    fn tag_at(&self, slot: usize) -> u64 {
        let b = &self.tags[slot * 8..slot * 8 + 8];
        u64::from_le_bytes(b.try_into().expect("8 bytes"))
    }

    fn lookup_slot(&self, hash: u64) -> Option<usize> {
        let mask = self.config.buckets - 1;
        let base = (hash as usize) & mask;
        for step in 0..PROBE_LIMIT.min(self.config.buckets) {
            let slot = (base + step) & mask;
            let tag = self.tag_at(slot);
            if tag == 0 {
                return None;
            }
            if tag == hash {
                return Some(slot);
            }
        }
        None
    }

    fn add_row_f16(src: &[u8], slot: usize, dst: &mut [f32]) {
        let row = &src[slot * HIDDEN * 2..(slot + 1) * HIDDEN * 2];
        for (d, pair) in dst.iter_mut().zip(row.chunks_exact(2)) {
            *d += f16::from_le_bytes([pair[0], pair[1]]).to_f32();
        }
    }

    /// Look up all matching N-grams (`ngram_min..=ngram_max`) ending at each token in `tokens`,
    /// given the up-to-[`TOKEN_HISTORY`] preceding token IDs in `history` (oldest first).
    ///
    /// Writes per-token averaged `key` (`[tokens, HIDDEN]`), `value` (`[tokens, HIDDEN]`), and
    /// `mask` (`scale` on hit, `0.0` on miss) in fixed N-gram order so results are bit-identical
    /// regardless of batch splitting. Returns the number of hit tokens.
    pub fn prefetch_batch(
        &self,
        history: &[u32],
        tokens: &[u32],
        scale: f32,
        out_keys: &mut [f32],
        out_values: &mut [f32],
        out_masks: &mut [f32],
    ) -> usize {
        let n_tok = tokens.len();
        debug_assert!(out_keys.len() >= n_tok * HIDDEN);
        debug_assert!(out_values.len() >= n_tok * HIDDEN);
        debug_assert!(out_masks.len() >= n_tok);

        let keep = history.len().min(TOKEN_HISTORY);
        let prefix = &history[history.len() - keep..];
        let mut window = [0u32; MAX_NGRAM];
        let mut hits = 0usize;

        for t in 0..n_tok {
            let k_dst = &mut out_keys[t * HIDDEN..(t + 1) * HIDDEN];
            let v_dst = &mut out_values[t * HIDDEN..(t + 1) * HIDDEN];
            k_dst.fill(0.0);
            v_dst.fill(0.0);

            if scale == 0.0 {
                out_masks[t] = 0.0;
                continue;
            }

            let available = keep + t + 1;
            let mut matched = 0usize;
            for n in self.config.ngram_min..=self.config.ngram_max {
                if n > available {
                    break;
                }
                for (i, slot) in window.iter_mut().enumerate().take(n) {
                    let abs = keep + t + 1 - n + i;
                    *slot = if abs < keep { prefix[abs] } else { tokens[abs - keep] };
                }
                let h = ngram_hash(&window[..n]);
                if let Some(slot) = self.lookup_slot(h) {
                    Self::add_row_f16(self.keys, slot, k_dst);
                    Self::add_row_f16(self.values, slot, v_dst);
                    matched += 1;
                }
            }

            if matched > 0 {
                if matched > 1 {
                    let inv = 1.0 / matched as f32;
                    k_dst.iter_mut().for_each(|x| *x *= inv);
                    v_dst.iter_mut().for_each(|x| *x *= inv);
                }
                out_masks[t] = scale;
                hits += 1;
            } else {
                out_masks[t] = 0.0;
            }
        }
        hits
    }
}

/// CPU reference implementation of the cosine-similarity context gate (`h += mask * alpha * v`).
/// Matches the Metal and CUDA `apply_engram` kernels.
pub fn apply_engram_cpu(hidden: &mut [f32], key: &[f32], value: &[f32], mask: f32, gate_temp: f32, gate_bias: f32) {
    if mask == 0.0 {
        return;
    }
    let (mut hh, mut kk, mut hk) = (0.0f32, 0.0f32, 0.0f32);
    for i in 0..HIDDEN {
        let (h, k) = (hidden[i], key[i]);
        hh += h * h;
        kk += k * k;
        hk += h * k;
    }
    let alpha = if kk > 1e-12 {
        let cos = hk / ((hh + 1e-12).sqrt() * (kk + 1e-12).sqrt());
        let z = (cos * gate_temp + gate_bias).clamp(-40.0, 40.0);
        1.0 / (1.0 + (-z).exp())
    } else {
        1.0
    };
    let coeff = mask * alpha;
    for i in 0..HIDDEN {
        hidden[i] += coeff * value[i];
    }
}

/// Rolling token history tracked per session for bit-identical N-gram lookup across batches,
/// speculative `undo`, `checkpoint`/`rewind`, and saved sessions.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TokenTape {
    /// Recent token IDs, oldest first, capped to `TOKEN_HISTORY + MAX_UNDO`.
    tokens: Vec<u32>,
}

impl TokenTape {
    pub fn recent(&self) -> &[u32] {
        let keep = self.tokens.len().min(TOKEN_HISTORY);
        &self.tokens[self.tokens.len() - keep..]
    }

    pub fn push_batch(&mut self, batch: &[u32], max_keep: usize) {
        self.tokens.extend_from_slice(batch);
        if self.tokens.len() > max_keep {
            let drop = self.tokens.len() - max_keep;
            self.tokens.drain(..drop);
        }
    }

    pub fn undo(&mut self, count: usize) {
        let new_len = self.tokens.len().saturating_sub(count);
        self.tokens.truncate(new_len);
    }

    pub fn clear(&mut self) {
        self.tokens.clear();
    }

    /// Encode the last [`TOKEN_HISTORY`] tokens + count into a fixed 16-byte footer for saved sessions.
    pub fn to_footer(&self) -> [u8; 16] {
        let recent = self.recent();
        let mut out = [0u8; 16];
        out[..4].copy_from_slice(&(recent.len() as u32).to_le_bytes());
        for (i, &t) in recent.iter().enumerate() {
            out[4 + i * 4..8 + i * 4].copy_from_slice(&t.to_le_bytes());
        }
        out
    }

    /// Decode a 16-byte footer back into a [`TokenTape`].
    pub fn from_footer(bytes: &[u8; 16]) -> Result<Self> {
        let len = u32::from_le_bytes(bytes[..4].try_into().expect("4 bytes")) as usize;
        ensure!(len <= TOKEN_HISTORY, "corrupt engram token history length {len}");
        let mut tokens = Vec::with_capacity(len);
        for i in 0..len {
            tokens.push(u32::from_le_bytes(
                bytes[4 + i * 4..8 + i * 4].try_into().expect("4 bytes"),
            ));
        }
        Ok(Self { tokens })
    }
}

/// An attached Engram cartridge: either zero-copy `mmap`-backed (`Mapped`) or a live
/// wake-time mutable host-RAM table (`Live`) that supports online `< 1 s` updates.
#[derive(Clone)]
pub enum EngramSource<'a> {
    Mapped(EngramView<'a>),
    Live(Arc<RwLock<EngramBuilder>>),
}

impl<'a> EngramSource<'a> {
    pub fn config(&self) -> EngramConfig {
        match self {
            Self::Mapped(v) => v.config.clone(),
            Self::Live(b) => b.read().expect("engram lock").config.clone(),
        }
    }

    pub fn fingerprint(&self) -> u64 {
        match self {
            Self::Mapped(v) => v.fingerprint,
            Self::Live(b) => {
                let guard = b.read().expect("engram lock");
                guard.fingerprint()
            }
        }
    }

    pub fn prefetch_batch(
        &self,
        history: &[u32],
        tokens: &[u32],
        scale: f32,
        out_keys: &mut [f32],
        out_values: &mut [f32],
        out_masks: &mut [f32],
    ) -> usize {
        match self {
            Self::Mapped(v) => v
                .as_ref()
                .prefetch_batch(history, tokens, scale, out_keys, out_values, out_masks),
            Self::Live(b) => b
                .read()
                .expect("engram lock")
                .prefetch_batch(history, tokens, scale, out_keys, out_values, out_masks),
        }
    }
}

/// Summary of an offline `cherrin engram sleep` consolidation pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConsolidateStats {
    pub before_slots: usize,
    pub after_slots: usize,
    pub pruned_small: usize,
    pub clipped_large: usize,
    pub before_buckets: usize,
    pub after_buckets: usize,
}

/// Builder for creating, updating, and serializing `CHRENGR1` cartridges from `(ngram, key, value)` entries.
pub struct EngramBuilder {
    pub config: EngramConfig,
    tags: Vec<u64>,
    counts: Vec<u32>,
    keys: Vec<f32>,
    values: Vec<f32>,
    revision: u64,
}

impl EngramBuilder {
    pub fn new(mut config: EngramConfig) -> Result<Self> {
        config.buckets = config.buckets.max(16).next_power_of_two();
        config.validate()?;
        let n = config.buckets;
        Ok(Self {
            config,
            tags: vec![0; n],
            counts: vec![0; n],
            keys: vec![0.0; n * HIDDEN],
            values: vec![0.0; n * HIDDEN],
            revision: 0,
        })
    }

    /// Load an existing `CHRENGR1` file back into a mutable builder for online updates or sleep consolidation.
    pub fn from_file(path: &Path) -> Result<Self> {
        let c = Container::open(path).with_context(|| format!("opening engram {}", path.display()))?;
        let view = EngramView::from_container(&c, 1.0)?;
        let n = view.config.buckets;
        let mut tags = vec![0u64; n];
        let mut counts = vec![0u32; n];
        let mut keys = vec![0.0f32; n * HIDDEN];
        let mut values = vec![0.0f32; n * HIDDEN];
        for slot in 0..n {
            let tag = u64::from_le_bytes(view.tags[slot * 8..slot * 8 + 8].try_into().expect("8 bytes"));
            if tag == 0 {
                continue;
            }
            tags[slot] = tag;
            counts[slot] = 1;
            let k_src = &view.keys[slot * HIDDEN * 2..(slot + 1) * HIDDEN * 2];
            let v_src = &view.values[slot * HIDDEN * 2..(slot + 1) * HIDDEN * 2];
            let k_dst = &mut keys[slot * HIDDEN..(slot + 1) * HIDDEN];
            let v_dst = &mut values[slot * HIDDEN..(slot + 1) * HIDDEN];
            for (d, pair) in k_dst.iter_mut().zip(k_src.chunks_exact(2)) {
                *d = f16::from_le_bytes([pair[0], pair[1]]).to_f32();
            }
            for (d, pair) in v_dst.iter_mut().zip(v_src.chunks_exact(2)) {
                *d = f16::from_le_bytes([pair[0], pair[1]]).to_f32();
            }
        }
        Ok(Self {
            config: view.config,
            tags,
            counts,
            keys,
            values,
            revision: 1,
        })
    }

    /// Fingerprint reflecting both static config and live write revision (for session/cache isolation).
    pub fn fingerprint(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for v in [
            self.config.inject_run as u64,
            self.config.ngram_min as u64,
            self.config.ngram_max as u64,
            self.config.buckets as u64,
            u64::from(self.config.gate_temp.to_bits()),
            u64::from(self.config.gate_bias.to_bits()),
            self.revision,
        ] {
            for b in v.to_le_bytes() {
                h = (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
            }
        }
        h
    }

    pub fn revision(&self) -> u64 {
        self.revision
    }

    fn lookup_slot(&self, hash: u64) -> Option<usize> {
        let mask = self.config.buckets - 1;
        let base = (hash as usize) & mask;
        for step in 0..PROBE_LIMIT.min(self.config.buckets) {
            let slot = (base + step) & mask;
            let tag = self.tags[slot];
            if tag == 0 {
                return None;
            }
            if tag == hash {
                return Some(slot);
            }
        }
        None
    }

    /// Live host-RAM N-gram lookup, bit-identical to `Engram::prefetch_batch` on the serialized
    /// `CHRENGR1` file (rounding stored vectors through `f16` so wake-time recall matches cold `mmap`).
    pub fn prefetch_batch(
        &self,
        history: &[u32],
        tokens: &[u32],
        scale: f32,
        out_keys: &mut [f32],
        out_values: &mut [f32],
        out_masks: &mut [f32],
    ) -> usize {
        let n_tok = tokens.len();
        debug_assert!(out_keys.len() >= n_tok * HIDDEN);
        debug_assert!(out_values.len() >= n_tok * HIDDEN);
        debug_assert!(out_masks.len() >= n_tok);

        let keep = history.len().min(TOKEN_HISTORY);
        let prefix = &history[history.len() - keep..];
        let mut window = [0u32; MAX_NGRAM];
        let mut hits = 0usize;

        for t in 0..n_tok {
            let k_dst = &mut out_keys[t * HIDDEN..(t + 1) * HIDDEN];
            let v_dst = &mut out_values[t * HIDDEN..(t + 1) * HIDDEN];
            k_dst.fill(0.0);
            v_dst.fill(0.0);

            if scale == 0.0 {
                out_masks[t] = 0.0;
                continue;
            }

            let available = keep + t + 1;
            let mut matched = 0usize;
            for n in self.config.ngram_min..=self.config.ngram_max {
                if n > available {
                    break;
                }
                for (i, slot) in window.iter_mut().enumerate().take(n) {
                    let abs = keep + t + 1 - n + i;
                    *slot = if abs < keep { prefix[abs] } else { tokens[abs - keep] };
                }
                let h = ngram_hash(&window[..n]);
                if let Some(slot) = self.lookup_slot(h) {
                    let k_row = &self.keys[slot * HIDDEN..(slot + 1) * HIDDEN];
                    let v_row = &self.values[slot * HIDDEN..(slot + 1) * HIDDEN];
                    for i in 0..HIDDEN {
                        k_dst[i] += f16::from_f32(k_row[i]).to_f32();
                        v_dst[i] += f16::from_f32(v_row[i]).to_f32();
                    }
                    matched += 1;
                }
            }

            if matched > 0 {
                if matched > 1 {
                    let inv = 1.0 / matched as f32;
                    k_dst.iter_mut().for_each(|x| *x *= inv);
                    v_dst.iter_mut().for_each(|x| *x *= inv);
                }
                out_masks[t] = scale;
                hits += 1;
            } else {
                out_masks[t] = 0.0;
            }
        }
        hits
    }

    /// Insert contrasted hidden-state memory deltas (`h_with[pos] - h_base[pos]`) keyed by N-grams
    /// ending at every position `pos` in `start_pos..tokens.len()`. Returns the number of insertions.
    pub fn insert_contrast(
        &mut self,
        tokens: &[u32],
        h_base: &[Vec<f32>],
        h_with: &[Vec<f32>],
        start_pos: usize,
    ) -> Result<usize> {
        ensure!(
            tokens.len() == h_base.len() && tokens.len() == h_with.len(),
            "contrast length mismatch: tokens={}, h_base={}, h_with={}",
            tokens.len(),
            h_base.len(),
            h_with.len()
        );
        let mut inserted = 0usize;
        let mut delta = vec![0.0f32; HIDDEN];
        for pos in start_pos.min(tokens.len())..tokens.len() {
            let key = &h_base[pos];
            let with = &h_with[pos];
            ensure!(key.len() == HIDDEN && with.len() == HIDDEN, "hidden width mismatch");
            for i in 0..HIDDEN {
                delta[i] = with[i] - key[i];
            }
            for n in self.config.ngram_min..=self.config.ngram_max {
                if pos + 1 >= n {
                    self.insert(&tokens[pos + 1 - n..=pos], key, &delta)?;
                    inserted += 1;
                }
            }
        }
        Ok(inserted)
    }

    /// Sleep consolidation: prune dead/near-zero slots (`||value||_2 < min_value_norm`), clip
    /// anomalous outlier deltas (`||value||_2 > max_value_norm`), and rehash into the smallest
    /// power-of-two table keeping load factor `<= 50%` (eliminating probe fragmentation).
    pub fn consolidate(&mut self, min_value_norm: f32, max_value_norm: f32) -> Result<ConsolidateStats> {
        ensure!(
            min_value_norm >= 0.0 && min_value_norm.is_finite(),
            "--min-norm must be non-negative and finite"
        );
        ensure!(
            max_value_norm > 0.0 && max_value_norm.is_finite() && max_value_norm >= min_value_norm,
            "--max-norm must be positive, finite, and >= --min-norm"
        );
        let before_slots = self.len();
        let before_buckets = self.config.buckets;
        let mut pruned_small = 0usize;
        let mut clipped_large = 0usize;
        let mut kept: Vec<(u64, u32, Vec<f32>, Vec<f32>)> = Vec::with_capacity(before_slots);

        for slot in 0..before_buckets {
            let tag = self.tags[slot];
            if tag == 0 {
                continue;
            }
            let k_vec = self.keys[slot * HIDDEN..(slot + 1) * HIDDEN].to_vec();
            let mut v_vec = self.values[slot * HIDDEN..(slot + 1) * HIDDEN].to_vec();
            let norm = v_vec.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>().sqrt() as f32;
            if !norm.is_finite() || norm < min_value_norm {
                pruned_small += 1;
                continue;
            }
            if norm > max_value_norm {
                let scale = max_value_norm / norm;
                for v in &mut v_vec {
                    *v *= scale;
                }
                clipped_large += 1;
            }
            kept.push((tag, self.counts[slot].max(1), k_vec, v_vec));
        }

        let after_slots = kept.len();
        let mut target_buckets = (after_slots.saturating_mul(2)).max(16).next_power_of_two();
        loop {
            let mut new_tags = vec![0u64; target_buckets];
            let mut new_counts = vec![0u32; target_buckets];
            let mut new_keys = vec![0.0f32; target_buckets * HIDDEN];
            let mut new_values = vec![0.0f32; target_buckets * HIDDEN];
            let mask = target_buckets - 1;
            let mut fit_all = true;
            for (tag, count, k_vec, v_vec) in &kept {
                let base = (*tag as usize) & mask;
                let mut placed = false;
                for step in 0..PROBE_LIMIT.min(target_buckets) {
                    let slot = (base + step) & mask;
                    if new_tags[slot] == 0 {
                        new_tags[slot] = *tag;
                        new_counts[slot] = *count;
                        new_keys[slot * HIDDEN..(slot + 1) * HIDDEN].copy_from_slice(k_vec);
                        new_values[slot * HIDDEN..(slot + 1) * HIDDEN].copy_from_slice(v_vec);
                        placed = true;
                        break;
                    }
                }
                if !placed {
                    fit_all = false;
                    break;
                }
            }
            if fit_all {
                self.config.buckets = target_buckets;
                self.tags = new_tags;
                self.counts = new_counts;
                self.keys = new_keys;
                self.values = new_values;
                self.revision = self.revision.wrapping_add(1);
                return Ok(ConsolidateStats {
                    before_slots,
                    after_slots,
                    pruned_small,
                    clipped_large,
                    before_buckets,
                    after_buckets: target_buckets,
                });
            }
            target_buckets *= 2;
        }
    }

    pub fn len(&self) -> usize {
        self.tags.iter().filter(|&&t| t != 0).count()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn grow(&mut self) {
        let old_n = self.config.buckets;
        let new_n = old_n * 2;
        let mut new_tags = vec![0u64; new_n];
        let mut new_counts = vec![0u32; new_n];
        let mut new_keys = vec![0.0f32; new_n * HIDDEN];
        let mut new_values = vec![0.0f32; new_n * HIDDEN];
        let mask = new_n - 1;
        for old_slot in 0..old_n {
            let tag = self.tags[old_slot];
            if tag == 0 {
                continue;
            }
            let base = (tag as usize) & mask;
            let mut placed = false;
            for step in 0..new_n {
                let slot = (base + step) & mask;
                if new_tags[slot] == 0 {
                    new_tags[slot] = tag;
                    new_counts[slot] = self.counts[old_slot];
                    new_keys[slot * HIDDEN..(slot + 1) * HIDDEN]
                        .copy_from_slice(&self.keys[old_slot * HIDDEN..(old_slot + 1) * HIDDEN]);
                    new_values[slot * HIDDEN..(slot + 1) * HIDDEN]
                        .copy_from_slice(&self.values[old_slot * HIDDEN..(old_slot + 1) * HIDDEN]);
                    placed = true;
                    break;
                }
            }
            assert!(placed, "table resize failed");
        }
        self.config.buckets = new_n;
        self.tags = new_tags;
        self.counts = new_counts;
        self.keys = new_keys;
        self.values = new_values;
    }

    /// Insert or running-average a `(key, value)` memory entry for `ngram`.
    pub fn insert(&mut self, ngram: &[u32], key: &[f32], value: &[f32]) -> Result<()> {
        ensure!(
            (self.config.ngram_min..=self.config.ngram_max).contains(&ngram.len()),
            "ngram length {} outside {}..={}",
            ngram.len(),
            self.config.ngram_min,
            self.config.ngram_max
        );
        ensure!(
            key.len() == HIDDEN && value.len() == HIDDEN,
            "engram key/value length must be {HIDDEN}"
        );
        let hash = ngram_hash(ngram);
        loop {
            let mask = self.config.buckets - 1;
            let base = (hash as usize) & mask;
            for step in 0..PROBE_LIMIT.min(self.config.buckets) {
                let slot = (base + step) & mask;
                let tag = self.tags[slot];
                if tag == 0 {
                    self.tags[slot] = hash;
                    self.counts[slot] = 1;
                    self.keys[slot * HIDDEN..(slot + 1) * HIDDEN].copy_from_slice(key);
                    self.values[slot * HIDDEN..(slot + 1) * HIDDEN].copy_from_slice(value);
                    self.revision = self.revision.wrapping_add(1);
                    return Ok(());
                }
                if tag == hash {
                    let prev = self.counts[slot] as f32;
                    let next = prev + 1.0;
                    self.counts[slot] += 1;
                    let k_dst = &mut self.keys[slot * HIDDEN..(slot + 1) * HIDDEN];
                    let v_dst = &mut self.values[slot * HIDDEN..(slot + 1) * HIDDEN];
                    for i in 0..HIDDEN {
                        k_dst[i] = (k_dst[i] * prev + key[i]) / next;
                        v_dst[i] = (v_dst[i] * prev + value[i]) / next;
                    }
                    self.revision = self.revision.wrapping_add(1);
                    return Ok(());
                }
            }
            self.grow();
        }
    }

    /// Write an atomic, 16-byte-aligned `CHRENGR1` container file.
    pub fn write(&self, path: &Path) -> Result<()> {
        self.config.validate()?;
        ensure!(!self.is_empty(), "cannot write an empty Engram cartridge");
        let n = self.config.buckets;
        let tags_bytes: Vec<u8> = self.tags.iter().flat_map(|v| v.to_le_bytes()).collect();
        let keys_bytes: Vec<u8> = self.keys.iter().flat_map(|&v| f16::from_f32(v).to_le_bytes()).collect();
        let vals_bytes: Vec<u8> = self
            .values
            .iter()
            .flat_map(|&v| f16::from_f32(v).to_le_bytes())
            .collect();

        let specs = [
            ("engram.tags", "<u8", vec![n], tags_bytes),
            ("engram.keys", "<f2", vec![n, HIDDEN], keys_bytes),
            ("engram.values", "<f2", vec![n, HIDDEN], vals_bytes),
        ];

        let mut header = serde_json::json!({
            "format": ENGRAM_FORMAT,
            "config": {
                "inject_run": self.config.inject_run,
                "ngram_min": self.config.ngram_min,
                "ngram_max": self.config.ngram_max,
                "buckets": self.config.buckets,
                "gate_temp": self.config.gate_temp,
                "gate_bias": self.config.gate_bias,
            },
            "entries": specs.iter().map(|(name, dtype, shape, bytes)| serde_json::json!({
                "name": name,
                "offset": 0usize,
                "nbytes": bytes.len(),
                "dtype": dtype,
                "shape": shape,
            })).collect::<Vec<_>>()
        });
        let mut raw_header = serde_json::to_vec(&header)?;
        let mut base = (16 + raw_header.len()).next_multiple_of(16);
        loop {
            let mut off = base;
            for (idx, (_, _, _, bytes)) in specs.iter().enumerate() {
                header["entries"][idx]["offset"] = serde_json::json!(off);
                off = (off + bytes.len()).next_multiple_of(16);
            }
            raw_header = serde_json::to_vec(&header)?;
            let next_base = (16 + raw_header.len()).next_multiple_of(16);
            if next_base == base {
                break;
            }
            base = next_base;
        }

        let total_len = base
            + specs
                .iter()
                .map(|(_, _, _, b)| b.len().next_multiple_of(16))
                .sum::<usize>();
        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(ENGRAM_MAGIC);
        out.extend_from_slice(&(raw_header.len() as u64).to_le_bytes());
        out.extend_from_slice(&raw_header);
        out.resize(base, 0);
        for (_, _, _, bytes) in specs {
            out.extend_from_slice(&bytes);
            let pad = out.len().next_multiple_of(16);
            out.resize(pad, 0);
        }

        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
        }
        let tmp = path.with_extension(format!("partial.{}", std::process::id()));
        std::fs::write(&tmp, &out).with_context(|| format!("writing {}", tmp.display()))?;
        std::fs::rename(&tmp, path).with_context(|| format!("renaming {} -> {}", tmp.display(), path.display()))?;
        Ok(())
    }
}

/// Summary returned by [`inspect`].
#[derive(Debug)]
pub struct InspectReport {
    pub file_bytes: usize,
    pub config: EngramConfig,
    pub populated: usize,
    pub mean_key_norm: f64,
    pub mean_value_norm: f64,
}

pub fn inspect(path: &Path) -> Result<InspectReport> {
    let c = Container::open(path).with_context(|| format!("opening engram {}", path.display()))?;
    let view = EngramView::from_container(&c, 1.0)?;
    let (mut populated, mut key_norm_sum, mut val_norm_sum) = (0usize, 0.0f64, 0.0f64);
    for slot in 0..view.config.buckets {
        let tag = u64::from_le_bytes(view.tags[slot * 8..slot * 8 + 8].try_into().expect("8 bytes"));
        if tag == 0 {
            continue;
        }
        populated += 1;
        let row_norm = |buf: &[u8]| -> f64 {
            let row = &buf[slot * HIDDEN * 2..(slot + 1) * HIDDEN * 2];
            row.chunks_exact(2)
                .map(|b| f64::from(f16::from_le_bytes([b[0], b[1]]).to_f32()).powi(2))
                .sum::<f64>()
                .sqrt()
        };
        key_norm_sum += row_norm(view.keys);
        val_norm_sum += row_norm(view.values);
    }
    let denom = populated.max(1) as f64;
    Ok(InspectReport {
        file_bytes: c.file_len(),
        config: view.config,
        populated,
        mean_key_norm: key_norm_sum / denom,
        mean_value_norm: val_norm_sum / denom,
    })
}

/// One fact/prompt pair for one-shot forward-only `cherrin engram build` or live wake-time learning.
#[derive(Debug, serde::Deserialize)]
pub struct BuildEntry {
    /// Context fact prepended during the teacher pass (optional when `--context` is supplied).
    #[serde(default)]
    pub fact: String,
    /// Query/trigger text evaluated both with and without `fact` (also accepts `"query"` alias).
    #[serde(alias = "query")]
    pub prompt: String,
    /// Optional answer continuation: when provided, N-grams are also anchored across `response[..len-1]`
    /// so multi-token answers receive O(1) memory guidance throughout generation.
    #[serde(default)]
    pub response: String,
    /// Optional number of trailing prompt tokens to anchor N-grams on (default: `4`).
    #[serde(default = "default_tail_tokens")]
    pub tail_tokens: usize,
}

fn default_tail_tokens() -> usize {
    4
}

/// Parse a JSONL file of [`BuildEntry`] lines (blank lines and `#` comments ignored).
pub fn parse_build_jsonl(text: &str) -> Result<Vec<BuildEntry>> {
    parse_build_jsonl_with_context(text, None)
}

/// Parse a JSONL file of [`BuildEntry`] lines, falling back to `default_fact` when `"fact"` is omitted.
pub fn parse_build_jsonl_with_context(text: &str, default_fact: Option<&str>) -> Result<Vec<BuildEntry>> {
    let mut entries = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut entry: BuildEntry =
            serde_json::from_str(trimmed).with_context(|| format!("invalid JSONL on line {}", idx + 1))?;
        if entry.fact.is_empty() {
            entry.fact = default_fact
                .with_context(|| format!("line {}: missing `fact` (or pass --context)", idx + 1))?
                .to_string();
        }
        ensure!(
            !entry.fact.is_empty() && !entry.prompt.is_empty(),
            "line {}: `fact` and `prompt` must be non-empty",
            idx + 1
        );
        entries.push(entry);
    }
    if entries.is_empty() {
        bail!("build file contains no fact/prompt entries");
    }
    Ok(entries)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builder_write_mmap_lookup_and_gate_round_trip() {
        let path = std::env::temp_dir().join(format!("cherrin-engram-unit-{}.weights", std::process::id()));
        let cfg = EngramConfig {
            inject_run: 42,
            ngram_min: 2,
            ngram_max: 3,
            buckets: 32,
            gate_temp: 12.0,
            gate_bias: -6.0,
        };
        let mut b = EngramBuilder::new(cfg.clone()).unwrap();
        let key: Vec<f32> = (0..HIDDEN).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }).collect();
        let val: Vec<f32> = (0..HIDDEN).map(|i| (i % 7) as f32 * 0.25).collect();
        b.insert(&[100, 200], &key, &val).unwrap();
        b.insert(&[100, 200, 300], &key, &val).unwrap();
        b.write(&path).unwrap();

        let report = inspect(&path).unwrap();
        assert_eq!(report.populated, 2);
        assert_eq!(report.config, cfg);
        assert!(report.mean_key_norm > 40.0 && report.mean_value_norm > 10.0);

        let c = Container::open(&path).unwrap();
        let view = EngramView::from_container(&c, 1.0).unwrap();
        let engram = view.as_ref();

        // Check batch-split invariance: `[100, 200, 300, 999]` all-at-once vs 1 token at a time!
        let seq = [100u32, 200, 300, 999];
        let mut k_all = vec![0.0; seq.len() * HIDDEN];
        let mut v_all = vec![0.0; seq.len() * HIDDEN];
        let mut m_all = vec![0.0; seq.len()];
        let hits = engram.prefetch_batch(&[], &seq, 0.75, &mut k_all, &mut v_all, &mut m_all);
        assert_eq!(hits, 2); // token 1 ([100,200]) and token 2 ([100,200,300]); token 0 & 3 miss!
        assert_eq!(m_all, vec![0.0, 0.75, 0.75, 0.0]);

        let mut tape = TokenTape::default();
        for (idx, &tok) in seq.iter().enumerate() {
            let mut k1 = vec![0.0; HIDDEN];
            let mut v1 = vec![0.0; HIDDEN];
            let mut m1 = [0.0f32; 1];
            engram.prefetch_batch(tape.recent(), &[tok], 0.75, &mut k1, &mut v1, &mut m1);
            tape.push_batch(&[tok], TOKEN_HISTORY + 16);
            assert_eq!(m1[0], m_all[idx]);
            assert_eq!(k1, k_all[idx * HIDDEN..(idx + 1) * HIDDEN]);
            assert_eq!(v1, v_all[idx * HIDDEN..(idx + 1) * HIDDEN]);
        }

        // Context gate: matching context opens gate (~0.9975); orthogonal context closes gate (~0.0025)!
        let mut h_match = key.clone();
        apply_engram_cpu(
            &mut h_match,
            &k_all[HIDDEN..2 * HIDDEN],
            &v_all[HIDDEN..2 * HIDDEN],
            1.0,
            12.0,
            -6.0,
        );
        let delta_match = (h_match[1] - key[1]).abs();

        let orth: Vec<f32> = (0..HIDDEN).map(|i| if i < HIDDEN / 2 { 1.0 } else { -1.0 }).collect();
        let mut h_orth = orth.clone();
        apply_engram_cpu(
            &mut h_orth,
            &k_all[HIDDEN..2 * HIDDEN],
            &v_all[HIDDEN..2 * HIDDEN],
            1.0,
            12.0,
            -6.0,
        );
        let delta_orth = (h_orth[1] - orth[1]).abs();
        assert!(
            delta_match > 0.24 && delta_orth < 0.002,
            "gate failed: match={delta_match}, orth={delta_orth}"
        );

        // Footer round-trip.
        let footer = tape.to_footer();
        let restored = TokenTape::from_footer(&footer).unwrap();
        assert_eq!(restored.recent(), &[200, 300, 999]);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn builder_grows_cleanly_on_many_entries() {
        let mut b = EngramBuilder::new(EngramConfig {
            buckets: 16,
            ngram_min: 1,
            ngram_max: 2,
            ..EngramConfig::default()
        })
        .unwrap();
        let z = vec![0.0f32; HIDDEN];
        for i in 0..100u32 {
            b.insert(&[i, i + 1], &z, &z).unwrap();
        }
        assert_eq!(b.len(), 100);
        assert!(b.config.buckets >= 128);
    }

    #[test]
    fn live_prefetch_matches_mmap_and_sleep_consolidates() {
        let path = std::env::temp_dir().join(format!("cherrin-engram-live-{}.weights", std::process::id()));
        let cfg = EngramConfig {
            inject_run: 48,
            ngram_min: 2,
            ngram_max: 3,
            buckets: 256,
            gate_temp: 12.0,
            gate_bias: -6.0,
        };
        let mut b = EngramBuilder::new(cfg).unwrap();
        let k_good: Vec<f32> = (0..HIDDEN).map(|i| ((i % 13) as f32 - 6.0) * 0.25).collect();
        let v_good: Vec<f32> = (0..HIDDEN).map(|i| ((i % 5) as f32 - 2.0) * 0.2).collect();
        let v_tiny = vec![1e-4f32; HIDDEN];
        let v_huge = vec![10.0f32; HIDDEN]; // ||v||_2 = 480 >> max_norm

        b.insert(&[10, 20], &k_good, &v_good).unwrap();
        b.insert(&[30, 40], &k_good, &v_tiny).unwrap();
        b.insert(&[50, 60], &k_good, &v_huge).unwrap();
        b.write(&path).unwrap();

        // Live prefetch must match cold mmap bit-for-bit!
        let c = Container::open(&path).unwrap();
        let mapped = EngramView::from_container(&c, 1.0).unwrap();
        let seq = [10u32, 20, 30, 40, 50, 60];
        let (mut k1, mut v1, mut m1) = (
            vec![0.0; seq.len() * HIDDEN],
            vec![0.0; seq.len() * HIDDEN],
            vec![0.0; seq.len()],
        );
        let (mut k2, mut v2, mut m2) = (
            vec![0.0; seq.len() * HIDDEN],
            vec![0.0; seq.len() * HIDDEN],
            vec![0.0; seq.len()],
        );
        assert_eq!(b.prefetch_batch(&[], &seq, 1.0, &mut k1, &mut v1, &mut m1), 3);
        assert_eq!(
            mapped
                .as_ref()
                .prefetch_batch(&[], &seq, 1.0, &mut k2, &mut v2, &mut m2),
            3
        );
        assert_eq!(k1, k2);
        assert_eq!(v1, v2);
        assert_eq!(m1, m2);

        // Reload from file + consolidate: prunes v_tiny, clips v_huge to 20.0, shrinks buckets 256 -> 16!
        let mut reloaded = EngramBuilder::from_file(&path).unwrap();
        let stats = reloaded.consolidate(0.5, 20.0).unwrap();
        assert_eq!(stats.before_slots, 3);
        assert_eq!(stats.after_slots, 2);
        assert_eq!(stats.pruned_small, 1);
        assert_eq!(stats.clipped_large, 1);
        assert_eq!(stats.before_buckets, 256);
        assert_eq!(stats.after_buckets, 16);

        let _ = std::fs::remove_file(&path);
    }
}
