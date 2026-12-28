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

use crate::model::{HEAD_DIM, KV_DIM};

/// 8-byte file magic for `CHRKVC1` codec containers.
pub const MAGIC: &[u8; 8] = b"CHRKVC1\0";
/// Number of full-attention runs in `inkling2_loop`.
pub const FULL_RUNS_COUNT: usize = 8;
/// Absolute run indices of the 8 full-attention runs (`is_full(layer) == true`).
pub const FULL_RUNS: [usize; FULL_RUNS_COUNT] = [5, 11, 17, 23, 29, 35, 41, 47];
/// Number of physical full-attention layer groups (`L05`, `L11`, `L17`, `L23`).
pub const NUM_GROUPS: usize = 4;
/// Exact hot ring capacity (`>= recent + MAX_BATCH = 128 + 128`).
pub const HOT_RING: usize = 256;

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
    /// Number of 4-bit latent coordinates per token for this group (must be a multiple of 64).
    pub rank: usize,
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
    /// Latent int4 code dimension (`rank % 64 == 0`).
    pub rank: usize,
    /// Encoder matrix `[rank, runs.len() * 2 * KV_DIM]` stored as `f16` (row-major).
    /// Already folds `(1/sd) * wt * U / step`.
    pub enc_f16: Vec<u16>,
    /// Encoder bias `[rank]` (`f32`), already folds `-E · mu + 7.5`.
    pub enc_bias: Vec<f32>,
}

/// Pre-folded per-full-run decoder weights for single-pass folded attention.
#[derive(Debug, Clone)]
pub struct RunDecoder {
    /// Which group (`0..4`) supplies this run's packed int4 codes.
    pub group: usize,
    /// Absolute run index (`5, 11, 17, 23, 29, 35, 41, 47`).
    pub run: usize,
    /// Latent int4 code dimension (equals `groups[group].rank`).
    pub rank: usize,
    /// Key decoder `[KV_DIM, rank]` (`[KV_HEADS, HEAD_DIM, rank]`) as `f16`, folding `step`.
    pub wk_f16: Vec<u16>,
    /// Value decoder `[KV_DIM, rank]` (`[KV_HEADS, HEAD_DIM, rank]`) as `f16`, folding `step`.
    pub wv_f16: Vec<u16>,
    /// Mean key vector `[KV_DIM]` (`f32`).
    pub mu_k: Vec<f32>,
    /// Mean value vector `[KV_DIM]` (`f32`).
    pub mu_v: Vec<f32>,
}

/// Loaded `CHRKVC1` cross-layer int4 KV codec.
#[derive(Debug, Clone)]
pub struct KvCodec {
    pub sinks: usize,
    pub recent: usize,
    pub groups: Vec<GroupCodec>,
    /// Indexed by `full_run_index(run)` (`0..8`).
    pub runs: [RunDecoder; FULL_RUNS_COUNT],
    pub meta: serde_json::Value,
    fingerprint: u64,
}

impl KvCodec {
    /// Construct an in-memory `KvCodec` (used by tests and programmatic builders).
    pub fn from_parts(
        sinks: usize,
        recent: usize,
        groups: Vec<GroupCodec>,
        runs: [RunDecoder; FULL_RUNS_COUNT],
        meta: serde_json::Value,
    ) -> Self {
        Self {
            sinks,
            recent,
            groups,
            runs,
            meta,
            fingerprint: 0,
        }
    }

    /// Load a `CHRKVC1` codec file from disk.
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
        ensure!(header.version == 1, "unsupported CHRKVC1 version {}", header.version);
        ensure!(
            header.groups.len() == NUM_GROUPS,
            "CHRKVC1 expects {NUM_GROUPS} groups, found {}",
            header.groups.len()
        );
        ensure!(
            header.recent >= crate::model::MAX_BATCH_COMPAT,
            "CHRKVC1 recent window ({}) must be >= {}",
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
        let mut groups = Vec::with_capacity(NUM_GROUPS);
        let mut run_decoders: [Option<RunDecoder>; FULL_RUNS_COUNT] = std::array::from_fn(|_| None);

        for (g, spec) in header.groups.iter().enumerate() {
            ensure!(
                spec.rank > 0 && spec.rank.is_multiple_of(64),
                "group {} rank {} must be a positive multiple of 64",
                spec.name,
                spec.rank
            );
            ensure!(!spec.runs.is_empty(), "group {} has no runs", spec.name);
            let mut full_indices = Vec::with_capacity(spec.runs.len());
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
                enc_f16,
                enc_bias,
            });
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
            sinks: header.sinks,
            recent: header.recent,
            groups,
            runs,
            meta: header.meta,
            fingerprint,
        })
    }

    /// Save a `CHRKVC1` codec to disk atomically (`.tmp` then rename).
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
        for (g, gc) in self.groups.iter().enumerate() {
            let in_dim = gc.runs.len() * 2 * KV_DIM;
            specs.push(GroupSpec {
                name: gc.name.clone(),
                runs: gc.runs.clone(),
                rank: gc.rank,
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
                version: 1,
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

    /// Total compressed int4 code bytes per token across all 8 full-attention runs.
    pub fn bytes_per_token(&self) -> usize {
        self.groups.iter().map(|g| g.rank / 2).sum()
    }

    /// Maximum latent rank across the 4 groups.
    pub fn max_rank(&self) -> usize {
        self.groups.iter().map(|g| g.rank).max().unwrap_or(0)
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
            .map(|g| g.enc_f16.len() * 2 + g.enc_bias.len() * 4)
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
        let ranks: Vec<String> = self.groups.iter().map(|g| format!("{}={}", g.name, g.rank)).collect();
        format!(
            "CHRKVC1 ({:.2} KB/tok, weights {:.1} MB, sinks={}, recent={}, {})",
            self.bytes_per_token() as f64 / 1024.0,
            self.weight_bytes() as f64 / 1e6,
            self.sinks,
            self.recent,
            ranks.join(" ")
        )
    }
}

/// Inspect a `CHRKVC1` codec file and print a human-readable report.
pub fn inspect(path: &Path) -> Result<()> {
    let codec = KvCodec::load(path)?;
    let size = std::fs::metadata(path)?.len();
    println!("CHRKVC1 KV Codec: {}", path.display());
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
        println!(
            "    {:<4} runs={:?}  rank={} ({} B/tok)  enc={}x{}",
            g.name,
            g.runs,
            g.rank,
            g.rank / 2,
            g.rank,
            g.runs.len() * 2 * KV_DIM,
        );
    }
    if !codec.meta.is_null() {
        println!("  Metadata:       {}", codec.meta);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::KV_HEADS;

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
                run_decs[fi] = Some(RunDecoder {
                    group: g,
                    run: r,
                    rank,
                    wk_f16,
                    wv_f16,
                    mu_k,
                    mu_v,
                });
            }
            groups.push(GroupCodec {
                name: name.to_string(),
                full_indices,
                runs,
                rank,
                enc_f16,
                enc_bias,
            });
        }
        KvCodec {
            sinks: 16,
            recent: 128,
            groups,
            runs: run_decs.map(|o| o.unwrap()),
            meta: serde_json::json!({"test": true}),
            fingerprint: 0,
        }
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
}
