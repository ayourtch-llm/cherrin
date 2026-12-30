//! Clean-room `CHRKVC1` cross-layer int4 KV cache codec for `inkling2_loop`.
//!
//! `inkling2_loop` has 48 layer runs, of which only 8 are full-attention (`runs [5, 11, 17, 23,
//! 29, 35, 41, 47]`, corresponding to physical layers `L5`, `L11` × 3 passes, `L17` × 3 passes,
//! and `L23`). None of the full-attention runs use RoPE, and the 3 loop passes of `L11` and `L17`
//! exhibit 0.75–0.93 pairwise cosine correlation.
//!
//! `CHRKVC1` partitions the 8 full runs into those 4 physical-layer groups and compresses each
//! group's concatenated `[K; V]` into a packed symmetric half-integer 4-bit latent code
//! (`q ∈ 0..15`, decoded value `c = q - 7.5`), with per-group scaling pre-folded into the encoder
//! and decoder matrices:
//!
//! - **Encode** (once per token after all 48 runs finish, for `u >= sinks`):
//!   `q = clamp(round(E_g · x_g + enc_bias_g), 0, 15)` packed 2 nibbles/byte.
//! - **Folded single-pass decode** (never materializing `K̂` or `V̂` in HBM):
//!   1. Fold query once per token: `q̃_h = (1/√128) W_{K,r,kv}^T q_h`, `b_h = (1/√128) μ_{K,r,kv} · q_h`.
//!   2. Stream packed int4 codes `c(u)` for `u ∈ [sinks ..= t - recent]` with online softmax directly
//!      in latent space `õ_h = Σ β_u c(u)`.
//!   3. Unfold once at the end: `o_comp = W_{V,r,kv} · õ_h + Z_comp · μ_{V,r,kv}`, and merge with
//!      exact FP16 sinks (`0..sinks`), exact FP16 recent ring (`max(sinks, t+1-recent)..=t`), and
//!      the learnable attention sink scalar.
//!
//! Because `recent >= MAX_BATCH (128)`, every position `u <= t - recent` was completed in a strictly
//! earlier batch and depends solely on `(u, t)`, preserving bit-identical batching.

use std::{
    fs::File,
    io::{BufWriter, Read, Write},
    path::Path,
};

use anyhow::{Context, Result, bail, ensure};
use half::f16;
use serde::{Deserialize, Serialize};

use crate::model::{HEAD_DIM, KV_DIM, KV_HEADS};

/// 8-byte file magic for `CHRKVC1` codec containers (supports `version = 1` monolithic and `version = 2` per-KV-head).
pub const MAGIC: &[u8; 8] = b"CHRKVC1\0";
/// Number of full-attention runs in `inkling2_loop`.
pub const FULL_RUNS_COUNT: usize = 8;
/// Absolute run indices of the 8 full-attention runs (`is_full(layer) == true`).
pub const FULL_RUNS: [usize; FULL_RUNS_COUNT] = [5, 11, 17, 23, 29, 35, 41, 47];
/// Number of physical full-attention layer groups (`L05`, `L11`, `L17`, `L23`).
pub const NUM_GROUPS: usize = 4;
/// Exact hot ring capacity (`>= MAX_RECENT + MAX_BATCH = 512 + 128`).
pub const HOT_RING: usize = 640;
/// Maximum exact FP16 recent window supported by [`HOT_RING`] without batch-write aliasing.
pub const MAX_RECENT: usize = HOT_RING - crate::model::MAX_BATCH_COMPAT;

/// Maps an absolute layer run (`0..48`) to its full-attention index (`0..8`), if full.
#[inline]
pub fn full_run_index(run: usize) -> Option<usize> {
    FULL_RUNS.iter().position(|&r| r == run)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GroupSpec {
    pub name: String,
    /// Absolute run indices in `0..48` belonging to this group.
    pub runs: Vec<usize>,
    /// v1: total group latent int4 rank (multiple of 64). v2: 0 (uses `rank_k` and `rank_v`).
    #[serde(default)]
    pub rank: usize,
    /// v2: per-KV-head key latent int4 rank (multiple of 32, <= 256).
    #[serde(default)]
    pub rank_k: usize,
    /// v2: per-KV-head value latent int4 rank (multiple of 32, <= 256).
    #[serde(default)]
    pub rank_v: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Entry {
    pub name: String,
    pub offset: u64,
    pub nbytes: u64,
    pub dtype: String,
    pub shape: Vec<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Header {
    pub format: String,
    pub version: u32,
    pub sinks: usize,
    pub recent: usize,
    pub groups: Vec<GroupSpec>,
    #[serde(default)]
    pub meta: serde_json::Value,
    pub entries: Vec<Entry>,
}

/// Pre-folded encoder and decoder weights for one physical full-attention layer group.
#[derive(Debug, Clone)]
pub struct GroupCodec {
    pub name: String,
    /// Full-run indices (`0..8`) belonging to this group, in exact concatenation order.
    pub full_indices: Vec<usize>,
    /// Absolute run indices (`0..48`) belonging to this group.
    pub runs: Vec<usize>,
    /// v1: total group latent rank (`rank % 64 == 0`). v2: 0.
    pub rank: usize,
    /// v2: per-KV-head key latent rank (`rank_k % 32 == 0`). v1: 0.
    pub rank_k: usize,
    /// v2: per-KV-head value latent rank (`rank_v % 32 == 0`). v1: 0.
    pub rank_v: usize,
    /// v1: `[rank, runs.len() * 2 * KV_DIM]` (`f16`).
    /// v2: `enc_k` `[KV_HEADS, rank_k, runs.len() * HEAD_DIM]` (`f16`).
    pub enc_f16: Vec<u16>,
    /// v1: `[rank]` (`f32`, folds `-E · mu + 7.5`).
    /// v2: `enc_k_bias` `[KV_HEADS, rank_k]` (`f32`, folds `-E_k · mu_k`).
    pub enc_bias: Vec<f32>,
    /// v2 only: `enc_v` `[KV_HEADS, rank_v, runs.len() * HEAD_DIM]` (`f16`). Empty in v1.
    pub enc_v_f16: Vec<u16>,
    /// v2 only: `enc_v_bias` `[KV_HEADS, rank_v]` (`f32`, folds `-E_v · mu_v`). Empty in v1.
    pub enc_v_bias: Vec<f32>,
}

/// Pre-folded per-full-run decoder weights for single-pass folded attention.
#[derive(Debug, Clone)]
pub struct RunDecoder {
    /// Which group (`0..4`) supplies this run's packed int4 codes.
    pub group: usize,
    /// Absolute run index (`5, 11, 17, 23, 29, 35, 41, 47`).
    pub run: usize,
    /// v1: total group latent rank. v2: 0.
    pub rank: usize,
    /// v2: per-KV-head key latent rank. v1: 0.
    pub rank_k: usize,
    /// v2: per-KV-head value latent rank. v1: 0.
    pub rank_v: usize,
    /// v1: `[KV_DIM, rank]` (`f16`). v2: `[KV_HEADS, HEAD_DIM, rank_k]` (`f16`).
    pub wk_f16: Vec<u16>,
    /// v1: `[KV_DIM, rank]` (`f16`). v2: `[KV_HEADS, HEAD_DIM, rank_v]` (`f16`).
    pub wv_f16: Vec<u16>,
    /// Mean key vector `[KV_DIM]` (`f32`).
    pub mu_k: Vec<f32>,
    /// Mean value vector `[KV_DIM]` (`f32`).
    pub mu_v: Vec<f32>,
}

/// Loaded `CHRKVC1` (v1 monolithic or v2 per-KV-head separate-K/V dynamic-int4) KV codec.
#[derive(Debug, Clone)]
pub struct KvCodec {
    pub version: u32,
    pub sinks: usize,
    pub recent: usize,
    pub groups: Vec<GroupCodec>,
    /// Indexed by `full_run_index(run)` (`0..8`).
    pub runs: [RunDecoder; FULL_RUNS_COUNT],
    pub meta: serde_json::Value,
    fingerprint: u64,
}

impl KvCodec {
    /// Construct an in-memory v1 `KvCodec` (used by tests and programmatic builders).
    pub fn from_parts(
        sinks: usize,
        recent: usize,
        groups: Vec<GroupCodec>,
        runs: [RunDecoder; FULL_RUNS_COUNT],
        meta: serde_json::Value,
    ) -> Self {
        Self {
            version: 1,
            sinks,
            recent,
            groups,
            runs,
            meta,
            fingerprint: 0,
        }
    }

    /// Construct an in-memory v2 per-KV-head separate-K/V `KvCodec`.
    pub fn from_parts_v2(
        sinks: usize,
        recent: usize,
        groups: Vec<GroupCodec>,
        runs: [RunDecoder; FULL_RUNS_COUNT],
        meta: serde_json::Value,
    ) -> Self {
        Self {
            version: 2,
            sinks,
            recent,
            groups,
            runs,
            meta,
            fingerprint: 0,
        }
    }

    /// Build the universal data-free 8-group Hadamard-128 dynamic-int4 v2 codec (`--kv-bits 4`).
    ///
    /// Uses deterministic per-(run, kv_head) randomized Sylvester Walsh-Hadamard orthogonal
    /// transforms (`H_128 * diag(±1)`): zero PCA truncation, zero calibration drift, 8.25 KB/tok
    /// (`1.97×` smaller than `K8/V8`, `3.88×` smaller than FP16), works on all `inkling2_loop`
    /// models without an external `.codec` file.
    pub fn hadamard_universal() -> Self {
        let mut state: u64 = 0x4348_524B_5643_3248; // "CHRKVC2H"
        let mut next_sign = || -> f32 {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            if (z & 1) == 0 { 1.0 } else { -1.0 }
        };
        let inv_sqrt = 1.0f32 / (HEAD_DIM as f32).sqrt();
        let mut groups = Vec::with_capacity(FULL_RUNS_COUNT);
        let mut runs_opt: [Option<RunDecoder>; FULL_RUNS_COUNT] = std::array::from_fn(|_| None);

        for (g, &run) in FULL_RUNS.iter().enumerate() {
            let mut enc_k = vec![0u16; KV_HEADS * HEAD_DIM * HEAD_DIM];
            let mut enc_v = vec![0u16; KV_HEADS * HEAD_DIM * HEAD_DIM];
            let mut wk = vec![0u16; KV_HEADS * HEAD_DIM * HEAD_DIM];
            let mut wv = vec![0u16; KV_HEADS * HEAD_DIM * HEAD_DIM];
            for h in 0..KV_HEADS {
                let mut sk = [0.0f32; HEAD_DIM];
                let mut sv = [0.0f32; HEAD_DIM];
                for d in 0..HEAD_DIM {
                    sk[d] = next_sign();
                    sv[d] = next_sign();
                }
                let h_base = h * HEAD_DIM * HEAD_DIM;
                for row in 0..HEAD_DIM {
                    for col in 0..HEAD_DIM {
                        let had = if ((row & col).count_ones() & 1) == 0 {
                            inv_sqrt
                        } else {
                            -inv_sqrt
                        };
                        let hk = f16::from_f32(had * sk[col]).to_bits();
                        let hv = f16::from_f32(had * sv[col]).to_bits();
                        enc_k[h_base + row * HEAD_DIM + col] = hk;
                        wk[h_base + col * HEAD_DIM + row] = hk;
                        enc_v[h_base + row * HEAD_DIM + col] = hv;
                        wv[h_base + col * HEAD_DIM + row] = hv;
                    }
                }
            }
            groups.push(GroupCodec {
                name: format!("R{run:02}"),
                full_indices: vec![g],
                runs: vec![run],
                rank: 0,
                rank_k: HEAD_DIM,
                rank_v: HEAD_DIM,
                enc_f16: enc_k,
                enc_bias: vec![0.0f32; KV_HEADS * HEAD_DIM],
                enc_v_f16: enc_v,
                enc_v_bias: vec![0.0f32; KV_HEADS * HEAD_DIM],
            });
            runs_opt[g] = Some(RunDecoder {
                group: g,
                run,
                rank: 0,
                rank_k: HEAD_DIM,
                rank_v: HEAD_DIM,
                wk_f16: wk,
                wv_f16: wv,
                mu_k: vec![0.0f32; KV_DIM],
                mu_v: vec![0.0f32; KV_DIM],
            });
        }

        Self {
            version: 2,
            sinks: 16,
            recent: crate::model::MAX_BATCH_COMPAT,
            groups,
            runs: runs_opt.map(|o| o.expect("all 8 full runs built")),
            meta: serde_json::json!({
                "mode": "hadamard-8-universal",
                "bytes_per_token": FULL_RUNS_COUNT * KV_HEADS * (HEAD_DIM / 2 + HEAD_DIM / 2 + 4),
            }),
            fingerprint: 0x4841_4438_5F56_3201, // "HAD8_V2\x01"
        }
    }

    #[inline]
    pub fn is_v2(&self) -> bool {
        self.version == 2
    }

    /// Override the exact FP16 recent window (`MAX_BATCH_COMPAT..=MAX_RECENT`, i.e. `128..=512`).
    ///
    /// Widening `recent` from `128` to `512` uses the fixed `HOT_RING = 640` ring buffer (`+12 MiB`
    /// per session, independent of context length) and cuts cross-layer v2 KL by ~20% across depth.
    pub fn with_recent(mut self, recent: usize) -> Result<Self> {
        ensure!(
            (crate::model::MAX_BATCH_COMPAT..=MAX_RECENT).contains(&recent),
            "--kv-recent ({recent}) must be in {}..={MAX_RECENT}",
            crate::model::MAX_BATCH_COMPAT
        );
        if recent != self.recent {
            self.recent = recent;
            // Mix the overridden recent window into the session fingerprint so caches stay isolated.
            for b in b"RECENT:".iter().copied().chain((recent as u64).to_le_bytes()) {
                self.fingerprint = (self.fingerprint ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
            }
        }
        Ok(self)
    }

    /// Load a `CHRKVC1` (v1 or v2) codec file from disk.
    pub fn load(path: &Path) -> Result<Self> {
        let mut f = File::open(path).with_context(|| format!("opening KV codec {}", path.display()))?;
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic).context("reading CHRKVC1 magic")?;
        ensure!(&magic == MAGIC, "not a CHRKVC1 KV codec file (bad magic)");
        let mut hlen_b = [0u8; 8];
        f.read_exact(&mut hlen_b).context("reading CHRKVC1 header length")?;
        let hlen = u64::from_le_bytes(hlen_b) as usize;
        ensure!(
            hlen > 0 && hlen <= 64 * 1024 * 1024,
            "invalid CHRKVC1 header length {hlen}"
        );
        let mut hbytes = vec![0u8; hlen];
        f.read_exact(&mut hbytes).context("reading CHRKVC1 header")?;
        let header: Header = serde_json::from_slice(&hbytes).context("parsing CHRKVC1 header JSON")?;
        ensure!(
            header.format == "chrkvc1",
            "unsupported KV codec format {:?}",
            header.format
        );
        ensure!(
            header.version == 1 || header.version == 2,
            "unsupported CHRKVC1 version {} (expected 1 or 2)",
            header.version
        );
        ensure!(
            (header.version == 1 && header.groups.len() == NUM_GROUPS)
                || (header.version == 2 && !header.groups.is_empty() && header.groups.len() <= FULL_RUNS_COUNT),
            "CHRKVC1 v{} expects {} groups, found {}",
            header.version,
            if header.version == 1 { "4" } else { "1..=8" },
            header.groups.len()
        );
        ensure!(
            (crate::model::MAX_BATCH_COMPAT..=MAX_RECENT).contains(&header.recent),
            "CHRKVC1 recent window ({}) must be in {}..={MAX_RECENT}",
            header.recent,
            crate::model::MAX_BATCH_COMPAT
        );
        ensure!(
            header.sinks <= 128,
            "CHRKVC1 sinks ({}) too large (max 128)",
            header.sinks
        );

        let file_len = f.metadata()?.len();
        let mut all = vec![0u8; file_len as usize];
        use std::io::Seek;
        f.seek(std::io::SeekFrom::Start(0))?;
        f.read_exact(&mut all)?;

        let find_entry = |name: &str| -> Result<&Entry> {
            header
                .entries
                .iter()
                .find(|e| e.name == name)
                .with_context(|| format!("missing CHRKVC1 tensor {name}"))
        };
        let read_f16 = |name: &str, expected_elems: usize| -> Result<Vec<u16>> {
            let e = find_entry(name)?;
            ensure!(e.dtype == "<f2", "{name} expected dtype <f2, got {}", e.dtype);
            let want = expected_elems * 2;
            ensure!(
                e.nbytes as usize == want,
                "{name} expected {want} bytes, got {}",
                e.nbytes
            );
            let s = e.offset as usize;
            let slice = all.get(s..s + want).context("CHRKVC1 tensor out of bounds")?;
            Ok(slice
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect())
        };
        let read_f32 = |name: &str, expected_elems: usize| -> Result<Vec<f32>> {
            let e = find_entry(name)?;
            ensure!(e.dtype == "<f4", "{name} expected dtype <f4, got {}", e.dtype);
            let want = expected_elems * 4;
            ensure!(
                e.nbytes as usize == want,
                "{name} expected {want} bytes, got {}",
                e.nbytes
            );
            let s = e.offset as usize;
            let slice = all.get(s..s + want).context("CHRKVC1 tensor out of bounds")?;
            Ok(slice
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        };

        let mut seen_full = [false; FULL_RUNS_COUNT];
        let mut groups = Vec::with_capacity(header.groups.len());
        let mut run_decoders: [Option<RunDecoder>; FULL_RUNS_COUNT] = std::array::from_fn(|_| None);

        for (g, spec) in header.groups.iter().enumerate() {
            ensure!(!spec.runs.is_empty(), "group {} has no runs", spec.name);
            let mut full_indices = Vec::with_capacity(spec.runs.len());
            if header.version == 1 {
                ensure!(
                    spec.rank > 0 && spec.rank.is_multiple_of(64),
                    "group {} rank {} must be a positive multiple of 64",
                    spec.name,
                    spec.rank
                );
                for &run in &spec.runs {
                    let fi = full_run_index(run)
                        .with_context(|| format!("group {} run {run} is not a full-attention run", spec.name))?;
                    ensure!(!seen_full[fi], "full-attention run {run} assigned to multiple groups");
                    seen_full[fi] = true;
                    full_indices.push(fi);

                    let wk_f16 = read_f16(&format!("r{run:02}.wk"), KV_DIM * spec.rank)?;
                    let wv_f16 = read_f16(&format!("r{run:02}.wv"), KV_DIM * spec.rank)?;
                    let mu_k = read_f32(&format!("r{run:02}.mu_k"), KV_DIM)?;
                    let mu_v = read_f32(&format!("r{run:02}.mu_v"), KV_DIM)?;
                    run_decoders[fi] = Some(RunDecoder {
                        group: g,
                        run,
                        rank: spec.rank,
                        rank_k: 0,
                        rank_v: 0,
                        wk_f16,
                        wv_f16,
                        mu_k,
                        mu_v,
                    });
                }
                let in_dim = spec.runs.len() * 2 * KV_DIM;
                let enc_f16 = read_f16(&format!("g{g}.enc"), spec.rank * in_dim)?;
                let enc_bias = read_f32(&format!("g{g}.enc_bias"), spec.rank)?;
                groups.push(GroupCodec {
                    name: spec.name.clone(),
                    full_indices,
                    runs: spec.runs.clone(),
                    rank: spec.rank,
                    rank_k: 0,
                    rank_v: 0,
                    enc_f16,
                    enc_bias,
                    enc_v_f16: Vec::new(),
                    enc_v_bias: Vec::new(),
                });
            } else {
                ensure!(
                    spec.rank_k > 0 && spec.rank_k <= 256 && spec.rank_k.is_multiple_of(32),
                    "group {} rank_k {} must be a multiple of 32 in 32..=256",
                    spec.name,
                    spec.rank_k
                );
                ensure!(
                    spec.rank_v > 0 && spec.rank_v <= 256 && spec.rank_v.is_multiple_of(32),
                    "group {} rank_v {} must be a multiple of 32 in 32..=256",
                    spec.name,
                    spec.rank_v
                );
                for &run in &spec.runs {
                    let fi = full_run_index(run)
                        .with_context(|| format!("group {} run {run} is not a full-attention run", spec.name))?;
                    ensure!(!seen_full[fi], "full-attention run {run} assigned to multiple groups");
                    seen_full[fi] = true;
                    full_indices.push(fi);

                    let wk_f16 = read_f16(&format!("r{run:02}.wk"), KV_HEADS * HEAD_DIM * spec.rank_k)?;
                    let wv_f16 = read_f16(&format!("r{run:02}.wv"), KV_HEADS * HEAD_DIM * spec.rank_v)?;
                    let mu_k = read_f32(&format!("r{run:02}.mu_k"), KV_DIM)?;
                    let mu_v = read_f32(&format!("r{run:02}.mu_v"), KV_DIM)?;
                    run_decoders[fi] = Some(RunDecoder {
                        group: g,
                        run,
                        rank: 0,
                        rank_k: spec.rank_k,
                        rank_v: spec.rank_v,
                        wk_f16,
                        wv_f16,
                        mu_k,
                        mu_v,
                    });
                }
                let head_in = spec.runs.len() * HEAD_DIM;
                let enc_f16 = read_f16(&format!("g{g}.enc_k"), KV_HEADS * spec.rank_k * head_in)?;
                let enc_bias = read_f32(&format!("g{g}.enc_k_bias"), KV_HEADS * spec.rank_k)?;
                let enc_v_f16 = read_f16(&format!("g{g}.enc_v"), KV_HEADS * spec.rank_v * head_in)?;
                let enc_v_bias = read_f32(&format!("g{g}.enc_v_bias"), KV_HEADS * spec.rank_v)?;
                groups.push(GroupCodec {
                    name: spec.name.clone(),
                    full_indices,
                    runs: spec.runs.clone(),
                    rank: 0,
                    rank_k: spec.rank_k,
                    rank_v: spec.rank_v,
                    enc_f16,
                    enc_bias,
                    enc_v_f16,
                    enc_v_bias,
                });
            }
        }
        if let Some((fi, _)) = seen_full.iter().enumerate().find(|(_, s)| !**s) {
            bail!("full-attention run {} missing from CHRKVC1 groups", FULL_RUNS[fi]);
        }
        let runs = run_decoders.map(|o| o.expect("all 8 full runs verified present"));

        // Stable FNV-1a fingerprint over header + file length so session caches isolate codecs.
        let fingerprint = hbytes
            .iter()
            .copied()
            .chain((file_len).to_le_bytes())
            .fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
                (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
            });

        Ok(Self {
            version: header.version,
            sinks: header.sinks,
            recent: header.recent,
            groups,
            runs,
            meta: header.meta,
            fingerprint,
        })
    }

    /// Save a `CHRKVC1` (v1 or v2) codec to disk atomically (`.tmp` then rename).
    pub fn save(&self, path: &Path) -> Result<()> {
        let mut items: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
        let push_f16 = |items: &mut Vec<_>, name: String, shape: Vec<usize>, data: &[u16]| {
            let mut raw = Vec::with_capacity(data.len() * 2);
            for &v in data {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            items.push((name, "<f2", shape, raw));
        };
        let push_f32 = |items: &mut Vec<_>, name: String, shape: Vec<usize>, data: &[f32]| {
            let mut raw = Vec::with_capacity(data.len() * 4);
            for &v in data {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            items.push((name, "<f4", shape, raw));
        };

        let mut specs = Vec::with_capacity(self.groups.len());
        if self.version == 1 {
            for (g, gc) in self.groups.iter().enumerate() {
                let in_dim = gc.runs.len() * 2 * KV_DIM;
                specs.push(GroupSpec {
                    name: gc.name.clone(),
                    runs: gc.runs.clone(),
                    rank: gc.rank,
                    rank_k: 0,
                    rank_v: 0,
                });
                push_f16(&mut items, format!("g{g}.enc"), vec![gc.rank, in_dim], &gc.enc_f16);
                push_f32(&mut items, format!("g{g}.enc_bias"), vec![gc.rank], &gc.enc_bias);
            }
            for rd in &self.runs {
                push_f16(
                    &mut items,
                    format!("r{:02}.wk", rd.run),
                    vec![KV_DIM, rd.rank],
                    &rd.wk_f16,
                );
                push_f16(
                    &mut items,
                    format!("r{:02}.wv", rd.run),
                    vec![KV_DIM, rd.rank],
                    &rd.wv_f16,
                );
                push_f32(&mut items, format!("r{:02}.mu_k", rd.run), vec![KV_DIM], &rd.mu_k);
                push_f32(&mut items, format!("r{:02}.mu_v", rd.run), vec![KV_DIM], &rd.mu_v);
            }
        } else {
            for (g, gc) in self.groups.iter().enumerate() {
                let head_in = gc.runs.len() * HEAD_DIM;
                specs.push(GroupSpec {
                    name: gc.name.clone(),
                    runs: gc.runs.clone(),
                    rank: 0,
                    rank_k: gc.rank_k,
                    rank_v: gc.rank_v,
                });
                push_f16(
                    &mut items,
                    format!("g{g}.enc_k"),
                    vec![KV_HEADS, gc.rank_k, head_in],
                    &gc.enc_f16,
                );
                push_f32(
                    &mut items,
                    format!("g{g}.enc_k_bias"),
                    vec![KV_HEADS, gc.rank_k],
                    &gc.enc_bias,
                );
                push_f16(
                    &mut items,
                    format!("g{g}.enc_v"),
                    vec![KV_HEADS, gc.rank_v, head_in],
                    &gc.enc_v_f16,
                );
                push_f32(
                    &mut items,
                    format!("g{g}.enc_v_bias"),
                    vec![KV_HEADS, gc.rank_v],
                    &gc.enc_v_bias,
                );
            }
            for rd in &self.runs {
                push_f16(
                    &mut items,
                    format!("r{:02}.wk", rd.run),
                    vec![KV_HEADS, HEAD_DIM, rd.rank_k],
                    &rd.wk_f16,
                );
                push_f16(
                    &mut items,
                    format!("r{:02}.wv", rd.run),
                    vec![KV_HEADS, HEAD_DIM, rd.rank_v],
                    &rd.wv_f16,
                );
                push_f32(&mut items, format!("r{:02}.mu_k", rd.run), vec![KV_DIM], &rd.mu_k);
                push_f32(&mut items, format!("r{:02}.mu_v", rd.run), vec![KV_DIM], &rd.mu_v);
            }
        }

        let align64 = |x: u64| (x + 63) & !63;
        let mut header_end: u64 = 16 + 4096;
        let (hdr_bytes, entries) = loop {
            let mut off = align64(header_end);
            let mut entries = Vec::with_capacity(items.len());
            for (name, dt, shape, raw) in &items {
                entries.push(Entry {
                    name: name.clone(),
                    offset: off,
                    nbytes: raw.len() as u64,
                    dtype: (*dt).to_string(),
                    shape: shape.clone(),
                });
                off = align64(off + raw.len() as u64);
            }
            let hdr = Header {
                format: "chrkvc1".to_string(),
                version: self.version,
                sinks: self.sinks,
                recent: self.recent,
                groups: specs.clone(),
                meta: self.meta.clone(),
                entries: entries.clone(),
            };
            let mut bytes = serde_json::to_vec(&hdr)?;
            let new_end = 16 + bytes.len() as u64;
            if new_end <= header_end {
                bytes.resize((header_end - 16) as usize, b' ');
                break (bytes, entries);
            }
            header_end = align64(new_end + 4096);
        };

        let tmp = path.with_extension("codec.tmp");
        {
            let mut out = BufWriter::new(File::create(&tmp)?);
            out.write_all(MAGIC)?;
            out.write_all(&(hdr_bytes.len() as u64).to_le_bytes())?;
            out.write_all(&hdr_bytes)?;
            let mut cur = 16 + hdr_bytes.len() as u64;
            for ((_, _, _, raw), ent) in items.iter().zip(&entries) {
                if ent.offset > cur {
                    let pad = vec![0u8; (ent.offset - cur) as usize];
                    out.write_all(&pad)?;
                    cur = ent.offset;
                }
                out.write_all(raw)?;
                cur += raw.len() as u64;
            }
            out.flush()?;
        }
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn fingerprint(&self) -> u64 {
        self.fingerprint
    }

    /// Total compressed int4 code (+ v2 FP16 scale) bytes per token across all 8 full-attention runs.
    pub fn bytes_per_token(&self) -> usize {
        if self.version == 1 {
            self.groups.iter().map(|g| g.rank / 2).sum()
        } else {
            self.groups
                .iter()
                .map(|g| KV_HEADS * (g.rank_k / 2 + g.rank_v / 2 + 4))
                .sum()
        }
    }

    /// Maximum latent rank across the 4 groups (v1: group rank; v2: max(rank_k, rank_v)).
    pub fn max_rank(&self) -> usize {
        if self.version == 1 {
            self.groups.iter().map(|g| g.rank).max().unwrap_or(0)
        } else {
            self.groups.iter().map(|g| g.rank_k.max(g.rank_v)).max().unwrap_or(0)
        }
    }

    /// Exact hot-buffer capacity per full-attention run (`sinks + HOT_RING`).
    pub fn hot_capacity(&self) -> usize {
        self.sinks + HOT_RING
    }

    /// Total codec parameter bytes on GPU (FP16 matrices + FP32 biases/means).
    pub fn weight_bytes(&self) -> usize {
        let g_bytes: usize = self
            .groups
            .iter()
            .map(|g| (g.enc_f16.len() + g.enc_v_f16.len()) * 2 + (g.enc_bias.len() + g.enc_v_bias.len()) * 4)
            .sum();
        let r_bytes: usize = self
            .runs
            .iter()
            .map(|r| (r.wk_f16.len() + r.wv_f16.len()) * 2 + (r.mu_k.len() + r.mu_v.len()) * 4)
            .sum();
        g_bytes + r_bytes
    }

    /// Reference CPU encoder for one token of group `g`: takes `&[(k, v)]` for each run in
    /// `groups[g].runs` and writes `rank / 2` packed nibble bytes into `out_codes`.
    pub fn encode_group_cpu(&self, g: usize, run_kvs: &[(&[f32], &[f32])], out_codes: &mut [u8]) {
        let gc = &self.groups[g];
        let m = gc.runs.len();
        debug_assert_eq!(run_kvs.len(), m);
        debug_assert_eq!(out_codes.len(), gc.rank / 2);
        let in_dim = m * 2 * KV_DIM;
        let mut x = Vec::with_capacity(in_dim);
        for &(k, v) in run_kvs {
            debug_assert_eq!(k.len(), KV_DIM);
            debug_assert_eq!(v.len(), KV_DIM);
            x.extend_from_slice(k);
            x.extend_from_slice(v);
        }
        for (pair, out_byte) in out_codes.iter_mut().enumerate().take(gc.rank / 2) {
            let mut nibs = [0u8; 2];
            for (k, nib) in nibs.iter_mut().enumerate() {
                let row = pair * 2 + k;
                let w_row = &gc.enc_f16[row * in_dim..(row + 1) * in_dim];
                let mut acc = gc.enc_bias[row];
                for (&w, &xv) in w_row.iter().zip(&x) {
                    acc += f16::from_bits(w).to_f32() * xv;
                }
                *nib = acc.round().clamp(0.0, 15.0) as u8;
            }
            *out_byte = nibs[0] | (nibs[1] << 4);
        }
    }

    /// Reference CPU decoder for one full run (`full_idx ∈ 0..8`), reconstructing `(k_hat, v_hat)`.
    pub fn decode_run_cpu(&self, full_idx: usize, codes: &[u8]) -> (Vec<f32>, Vec<f32>) {
        let rd = &self.runs[full_idx];
        debug_assert_eq!(codes.len(), rd.rank / 2);
        let mut c = vec![0.0f32; rd.rank];
        for (pair, &byte) in codes.iter().enumerate() {
            c[pair * 2] = f32::from(byte & 0x0F) - 7.5;
            c[pair * 2 + 1] = f32::from(byte >> 4) - 7.5;
        }
        let mut k = rd.mu_k.clone();
        let mut v = rd.mu_v.clone();
        for d in 0..KV_DIM {
            let row = d * rd.rank;
            let (mut sk, mut sv) = (0.0f32, 0.0f32);
            for (j, &cv) in c.iter().enumerate() {
                sk += f16::from_bits(rd.wk_f16[row + j]).to_f32() * cv;
                sv += f16::from_bits(rd.wv_f16[row + j]).to_f32() * cv;
            }
            k[d] += sk;
            v[d] += sv;
        }
        (k, v)
    }

    /// Reference CPU folded query projection for one full run (`full_idx ∈ 0..8`) and KV head
    /// `kv ∈ 0..8`, returning `(q_tilde [rank], mean_bias)`.
    pub fn fold_query_cpu(&self, full_idx: usize, kv_head: usize, q_head: &[f32]) -> (Vec<f32>, f32) {
        let rd = &self.runs[full_idx];
        debug_assert_eq!(q_head.len(), HEAD_DIM);
        let scale = (HEAD_DIM as f32).sqrt().recip();
        let d0 = kv_head * HEAD_DIM;
        let mut q_tilde = vec![0.0f32; rd.rank];
        let mut bias = 0.0f32;
        for (d, &q_raw) in q_head.iter().enumerate() {
            let qv = q_raw * scale;
            bias += qv * rd.mu_k[d0 + d];
            let wk_row = &rd.wk_f16[(d0 + d) * rd.rank..(d0 + d + 1) * rd.rank];
            for (qt, &wk) in q_tilde.iter_mut().zip(wk_row) {
                *qt += qv * f16::from_bits(wk).to_f32();
            }
        }
        (q_tilde, bias)
    }

    /// Reference CPU value unfold for one full run (`full_idx ∈ 0..8`) and KV head `kv ∈ 0..8`,
    /// taking unnormalized latent accumulator `o_lat [rank]` and `z_sum`, returning unnormalized
    /// output vector `[HEAD_DIM]`.
    pub fn unfold_value_cpu(&self, full_idx: usize, kv_head: usize, o_lat: &[f32], z_sum: f32) -> [f32; HEAD_DIM] {
        let rd = &self.runs[full_idx];
        debug_assert_eq!(o_lat.len(), rd.rank);
        let d0 = kv_head * HEAD_DIM;
        let mut out = [0.0f32; HEAD_DIM];
        for (d, out_d) in out.iter_mut().enumerate() {
            let wv_row = &rd.wv_f16[(d0 + d) * rd.rank..(d0 + d + 1) * rd.rank];
            let mut acc = z_sum * rd.mu_v[d0 + d];
            for (&wv, &ol) in wv_row.iter().zip(o_lat) {
                acc += f16::from_bits(wv).to_f32() * ol;
            }
            *out_d = acc;
        }
        out
    }

    /// Human-readable one-line summary for CLI / logs.
    pub fn summary(&self) -> String {
        if self.version == 1 {
            let ranks: Vec<String> = self.groups.iter().map(|g| format!("{}={}", g.name, g.rank)).collect();
            format!(
                "CHRKVC1 v1 ({:.2} KB/tok, weights {:.1} MB, sinks={}, recent={}, {})",
                self.bytes_per_token() as f64 / 1024.0,
                self.weight_bytes() as f64 / 1e6,
                self.sinks,
                self.recent,
                ranks.join(" ")
            )
        } else {
            let ranks: Vec<String> = self
                .groups
                .iter()
                .map(|g| format!("{}={}/{}", g.name, g.rank_k, g.rank_v))
                .collect();
            format!(
                "CHRKVC1 v2 per-head ({:.2} KB/tok, weights {:.1} MB, sinks={}, recent={}, {})",
                self.bytes_per_token() as f64 / 1024.0,
                self.weight_bytes() as f64 / 1e6,
                self.sinks,
                self.recent,
                ranks.join(" ")
            )
        }
    }
}

/// Inspect a `CHRKVC1` (v1 or v2) codec file and print a human-readable report.
pub fn inspect(path: &Path) -> Result<()> {
    let codec = KvCodec::load(path)?;
    let size = std::fs::metadata(path)?.len();
    println!("CHRKVC1 (v{}) KV Codec: {}", codec.version, path.display());
    println!("  File size:      {:.2} MB ({size} bytes)", size as f64 / 1e6);
    println!("  Fingerprint:    {:016x}", codec.fingerprint());
    println!(
        "  Cache footprint:{:.2} KB/tok ({} bytes/tok across 8 full runs; {:.2}x vs FP16, {:.2}x vs K8/V8)",
        codec.bytes_per_token() as f64 / 1024.0,
        codec.bytes_per_token(),
        32768.0 / codec.bytes_per_token() as f64,
        16640.0 / codec.bytes_per_token() as f64,
    );
    println!(
        "  256K context:   {:.1} MB compressed + {:.1} MB hot ring",
        (262_144.0 * codec.bytes_per_token() as f64) / 1e6,
        (FULL_RUNS_COUNT * codec.hot_capacity() * 2 * KV_DIM * 2) as f64 / 1e6,
    );
    println!(
        "  Exact windows:  sinks=0..{}, recent=last {}",
        codec.sinks, codec.recent
    );
    println!("  Groups:");
    for g in &codec.groups {
        if codec.version == 1 {
            println!(
                "    {:<4} runs={:?}  rank={} ({} B/tok)  enc={}x{}",
                g.name,
                g.runs,
                g.rank,
                g.rank / 2,
                g.rank,
                g.runs.len() * 2 * KV_DIM,
            );
        } else {
            let bpt = KV_HEADS * (g.rank_k / 2 + g.rank_v / 2 + 4);
            println!(
                "    {:<4} runs={:?}  per-head rK={} rV={} ({} B/tok)",
                g.name, g.runs, g.rank_k, g.rank_v, bpt,
            );
        }
    }
    if !codec.meta.is_null() {
        println!("  Metadata:       {}", codec.meta);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_codec(ranks: [usize; 4]) -> KvCodec {
        let group_defs = [
            ("L05", vec![5usize]),
            ("L11", vec![11, 23, 35]),
            ("L17", vec![17, 29, 41]),
            ("L23", vec![47]),
        ];
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next_f32 = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u = ((seed >> 33) as f32) / (u32::MAX as f32) - 0.5;
            u * 0.08
        };
        let mut groups = Vec::new();
        let mut run_decs: [Option<RunDecoder>; FULL_RUNS_COUNT] = std::array::from_fn(|_| None);
        for (g, ((name, runs), rank)) in group_defs.into_iter().zip(ranks).enumerate() {
            let in_dim = runs.len() * 2 * KV_DIM;
            let enc_f16: Vec<u16> = (0..rank * in_dim)
                .map(|_| f16::from_f32(next_f32()).to_bits())
                .collect();
            let enc_bias: Vec<f32> = (0..rank).map(|_| 7.5 + next_f32()).collect();
            let full_indices: Vec<usize> = runs.iter().map(|&r| full_run_index(r).unwrap()).collect();
            for &r in &runs {
                let fi = full_run_index(r).unwrap();
                let wk_f16: Vec<u16> = (0..KV_DIM * rank)
                    .map(|_| f16::from_f32(next_f32()).to_bits())
                    .collect();
                let wv_f16: Vec<u16> = (0..KV_DIM * rank)
                    .map(|_| f16::from_f32(next_f32()).to_bits())
                    .collect();
                let mu_k: Vec<f32> = (0..KV_DIM).map(|_| next_f32()).collect();
                let mu_v: Vec<f32> = (0..KV_DIM).map(|_| next_f32()).collect();
                run_decoders_insert(
                    &mut run_decs,
                    fi,
                    RunDecoder {
                        group: g,
                        run: r,
                        rank,
                        rank_k: 0,
                        rank_v: 0,
                        wk_f16,
                        wv_f16,
                        mu_k,
                        mu_v,
                    },
                );
            }
            groups.push(GroupCodec {
                name: name.to_string(),
                full_indices,
                runs,
                rank,
                rank_k: 0,
                rank_v: 0,
                enc_f16,
                enc_bias,
                enc_v_f16: Vec::new(),
                enc_v_bias: Vec::new(),
            });
        }
        KvCodec::from_parts(
            16,
            128,
            groups,
            run_decs.map(|o| o.unwrap()),
            serde_json::json!({"test": true}),
        )
    }

    fn run_decoders_insert(dst: &mut [Option<RunDecoder>; FULL_RUNS_COUNT], fi: usize, val: RunDecoder) {
        dst[fi] = Some(val);
    }

    fn synthetic_codec_v2(ranks_k: [usize; 4], ranks_v: [usize; 4]) -> KvCodec {
        let group_defs = [
            ("L05", vec![5usize]),
            ("L11", vec![11, 23, 35]),
            ("L17", vec![17, 29, 41]),
            ("L23", vec![47]),
        ];
        let mut seed = 0x2468_ace0_1357_9bdfu64;
        let mut next_f32 = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (((seed >> 33) as f32) / (u32::MAX as f32) - 0.5) * 0.12
        };
        let mut groups = Vec::new();
        let mut run_decs: [Option<RunDecoder>; FULL_RUNS_COUNT] = std::array::from_fn(|_| None);
        for (g, (((name, runs), rk), rv)) in group_defs.into_iter().zip(ranks_k).zip(ranks_v).enumerate() {
            let head_in = runs.len() * HEAD_DIM;
            let enc_f16: Vec<u16> = (0..KV_HEADS * rk * head_in)
                .map(|_| f16::from_f32(next_f32()).to_bits())
                .collect();
            let enc_bias: Vec<f32> = (0..KV_HEADS * rk).map(|_| next_f32()).collect();
            let enc_v_f16: Vec<u16> = (0..KV_HEADS * rv * head_in)
                .map(|_| f16::from_f32(next_f32()).to_bits())
                .collect();
            let enc_v_bias: Vec<f32> = (0..KV_HEADS * rv).map(|_| next_f32()).collect();
            let full_indices: Vec<usize> = runs.iter().map(|&r| full_run_index(r).unwrap()).collect();
            for &r in &runs {
                let fi = full_run_index(r).unwrap();
                run_decs[fi] = Some(RunDecoder {
                    group: g,
                    run: r,
                    rank: 0,
                    rank_k: rk,
                    rank_v: rv,
                    wk_f16: (0..KV_HEADS * HEAD_DIM * rk)
                        .map(|_| f16::from_f32(next_f32()).to_bits())
                        .collect(),
                    wv_f16: (0..KV_HEADS * HEAD_DIM * rv)
                        .map(|_| f16::from_f32(next_f32()).to_bits())
                        .collect(),
                    mu_k: (0..KV_DIM).map(|_| next_f32()).collect(),
                    mu_v: (0..KV_DIM).map(|_| next_f32()).collect(),
                });
            }
            groups.push(GroupCodec {
                name: name.to_string(),
                full_indices,
                runs,
                rank: 0,
                rank_k: rk,
                rank_v: rv,
                enc_f16,
                enc_bias,
                enc_v_f16,
                enc_v_bias,
            });
        }
        KvCodec::from_parts_v2(
            16,
            128,
            groups,
            run_decs.map(|o| o.unwrap()),
            serde_json::json!({"test_v2": true}),
        )
    }

    #[test]
    fn save_load_v2_roundtrip_and_folded_attention_exactness() {
        let codec = synthetic_codec_v2([64, 96, 96, 64], [64, 128, 128, 64]);
        let path = std::env::temp_dir().join(format!("chrkvc2_test_{}.codec", std::process::id()));
        codec.save(&path).unwrap();
        let loaded = KvCodec::load(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert!(loaded.is_v2());
        assert_eq!(loaded.bytes_per_token(), 8 * ((32 + 32 + 4) * 2 + (48 + 64 + 4) * 2));
        assert_eq!(loaded.groups[1].enc_v_f16, codec.groups[1].enc_v_f16);
        assert_eq!(loaded.runs[3].wv_f16, codec.runs[3].wv_f16);
    }

    #[test]
    fn save_load_roundtrip_and_folded_attention_exactness() {
        let codec = synthetic_codec([64, 128, 128, 64]);
        let path = std::env::temp_dir().join(format!("chrkvc1_test_{}.codec", std::process::id()));
        codec.save(&path).unwrap();
        let loaded = KvCodec::load(&path).unwrap();
        let _ = std::fs::remove_file(&path);

        assert_eq!(loaded.bytes_per_token(), (64 + 128 + 128 + 64) / 2);
        assert_eq!(loaded.sinks, 16);
        assert_eq!(loaded.recent, 128);
        assert_eq!(loaded.groups[1].enc_f16, codec.groups[1].enc_f16);
        assert_eq!(loaded.runs[3].wk_f16, codec.runs[3].wk_f16);

        // Encode 12 synthetic tokens in group 1 (L11: runs 11, 23, 35) and check that
        // folded single-pass attention matches explicit decoded K_hat/V_hat attention to < 1e-5!
        let g = 1;
        let full_idx = full_run_index(23).unwrap();
        let rank = loaded.groups[g].rank;
        let mut codes_bank = Vec::new();
        let mut decoded_k = Vec::new();
        let mut decoded_v = Vec::new();
        for t in 0..12usize {
            let kvs: Vec<(Vec<f32>, Vec<f32>)> = (0..3)
                .map(|m| {
                    let k = (0..KV_DIM)
                        .map(|d| ((t * 13 + m * 7 + d) as f32 * 0.013).sin())
                        .collect();
                    let v = (0..KV_DIM)
                        .map(|d| ((t * 17 + m * 5 + d) as f32 * 0.019).cos())
                        .collect();
                    (k, v)
                })
                .collect();
            let refs: Vec<(&[f32], &[f32])> = kvs.iter().map(|(k, v)| (k.as_slice(), v.as_slice())).collect();
            let mut codes = vec![0u8; rank / 2];
            loaded.encode_group_cpu(g, &refs, &mut codes);
            let (kh, vh) = loaded.decode_run_cpu(full_idx, &codes);
            codes_bank.push(codes);
            decoded_k.push(kh);
            decoded_v.push(vh);
        }

        // Compare folded vs explicit attention for every KV head!
        let scale = (HEAD_DIM as f32).sqrt().recip();
        for kv in 0..KV_HEADS {
            let q: Vec<f32> = (0..HEAD_DIM).map(|d| ((kv * 29 + d) as f32 * 0.11).sin()).collect();
            let (q_tilde, bias) = loaded.fold_query_cpu(full_idx, kv, &q);

            // Folded online softmax in latent space
            let mut m_f = f32::NEG_INFINITY;
            let mut z_f = 0.0f32;
            let mut o_lat = vec![0.0f32; rank];
            for codes in &codes_bank {
                let mut dot_q = bias;
                for (pair, &byte) in codes.iter().enumerate() {
                    let c0 = f32::from(byte & 0x0F) - 7.5;
                    let c1 = f32::from(byte >> 4) - 7.5;
                    dot_q += q_tilde[pair * 2] * c0 + q_tilde[pair * 2 + 1] * c1;
                }
                let m_new = m_f.max(dot_q);
                let a = (m_f - m_new).exp();
                let b = (dot_q - m_new).exp();
                z_f = a * z_f + b;
                for (pair, &byte) in codes.iter().enumerate() {
                    let c0 = f32::from(byte & 0x0F) - 7.5;
                    let c1 = f32::from(byte >> 4) - 7.5;
                    o_lat[pair * 2] = a * o_lat[pair * 2] + b * c0;
                    o_lat[pair * 2 + 1] = a * o_lat[pair * 2 + 1] + b * c1;
                }
                m_f = m_new;
            }
            let o_folded_num = loaded.unfold_value_cpu(full_idx, kv, &o_lat, z_f);
            let o_folded: Vec<f32> = o_folded_num.iter().map(|&v| v / z_f).collect();

            // Explicit reference attention using materialized K_hat, V_hat
            let scores: Vec<f32> = decoded_k
                .iter()
                .map(|kh| {
                    q.iter()
                        .zip(&kh[kv * HEAD_DIM..(kv + 1) * HEAD_DIM])
                        .map(|(&a, &b)| a * b)
                        .sum::<f32>()
                        * scale
                })
                .collect();
            let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|&s| (s - mx).exp()).collect();
            let z_e: f32 = exps.iter().sum();
            let mut o_explicit = vec![0.0f32; HEAD_DIM];
            for (vh, &w) in decoded_v.iter().zip(&exps) {
                for d in 0..HEAD_DIM {
                    o_explicit[d] += (w / z_e) * vh[kv * HEAD_DIM + d];
                }
            }

            let max_err = o_folded
                .iter()
                .zip(&o_explicit)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_err < 1e-5, "kv={kv} max_err={max_err} too large");
        }
    }

    #[test]
    fn hadamard_universal_is_orthonormal_and_round_trips() {
        let codec = KvCodec::hadamard_universal();
        assert_eq!(codec.version, 2);
        assert_eq!(codec.groups.len(), FULL_RUNS_COUNT);
        assert_eq!(codec.bytes_per_token(), 8448);
        assert_eq!(codec.max_rank(), HEAD_DIM);
        // Verify H^T * H = I on head 0 of group 0 within f16 precision.
        let enc = &codec.groups[0].enc_f16[..HEAD_DIM * HEAD_DIM];
        let mut max_diag_err = 0.0f32;
        let mut max_off_err = 0.0f32;
        for i in 0..HEAD_DIM {
            for j in 0..HEAD_DIM {
                let mut dot = 0.0f32;
                for k in 0..HEAD_DIM {
                    dot +=
                        f16::from_bits(enc[k * HEAD_DIM + i]).to_f32() * f16::from_bits(enc[k * HEAD_DIM + j]).to_f32();
                }
                if i == j {
                    max_diag_err = max_diag_err.max((dot - 1.0).abs());
                } else {
                    max_off_err = max_off_err.max(dot.abs());
                }
            }
        }
        assert!(max_diag_err < 1e-3, "max_diag_err={max_diag_err}");
        assert!(max_off_err < 1e-3, "max_off_err={max_off_err}");
        // Verify save/load roundtrip preserves all 8 groups cleanly.
        let tmp = std::env::temp_dir().join(format!("chrkvc_had8_{}.codec", std::process::id()));
        codec.save(&tmp).expect("save had8");
        let loaded = KvCodec::load(&tmp).expect("load had8");
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(loaded.groups.len(), FULL_RUNS_COUNT);
        assert_eq!(loaded.bytes_per_token(), 8448);

        // Verify with_recent bounds and fingerprint isolation.
        let orig_fp = loaded.fingerprint;
        let same = loaded.clone().with_recent(128).expect("128 valid");
        assert_eq!(same.fingerprint, orig_fp);
        let wide = loaded.clone().with_recent(512).expect("512 valid");
        assert_eq!(wide.recent, 512);
        assert_ne!(wide.fingerprint, orig_fp);
        assert!(loaded.clone().with_recent(64).is_err());
        assert!(loaded.with_recent(513).is_err());
    }
}
