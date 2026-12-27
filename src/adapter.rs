//! Composable `CHRLORA1` LoRA cartridge tools: container writer, inspector,
//! weight-space composer (with exact thin-QR + SVD rank compression), and
//! closed-form Woodbury ridge-SVD context-to-LoRA distillation.

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, anyhow, bail, ensure};
use half::f16;

use crate::{
    container::{Container, LORA_FORMAT},
    expert::HIDDEN,
    model::{LAYERS, Q_DIM},
};

const LORA_MAGIC: &[u8; 8] = b"CHRLORA1";

/// Attention projection targeted by a LoRA pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Target {
    Q,
    O,
}

impl Target {
    pub fn name(self) -> &'static str {
        match self {
            Self::Q => "q",
            Self::O => "o",
        }
    }

    pub fn rows(self) -> usize {
        match self {
            Self::Q => Q_DIM,
            Self::O => HIDDEN,
        }
    }

    pub fn cols(self) -> usize {
        match self {
            Self::Q => HIDDEN,
            Self::O => Q_DIM,
        }
    }
}

/// One low-rank matrix pair `A * B` with shapes `[rows, rank]` and `[rank, cols]`.
#[derive(Clone, Debug)]
pub struct LoRaPair {
    pub a: Vec<f32>,
    pub b: Vec<f32>,
    pub rank: usize,
}

impl LoRaPair {
    pub fn new(a: Vec<f32>, b: Vec<f32>, rows: usize, cols: usize, rank: usize) -> Result<Self> {
        ensure!(rank > 0, "LoRA rank must be positive");
        ensure!(
            a.len() == rows * rank && b.len() == rank * cols,
            "LoRA pair shape mismatch: expected ({rows}x{rank}, {rank}x{cols}), got ({}, {})",
            a.len(),
            b.len()
        );
        Ok(Self { a, b, rank })
    }

    /// Exact Frobenius norm `||scale * A * B||_F` in `O((rows + cols) * rank^2)` time
    /// using `||A B||_F^2 = tr((A^T A)(B B^T))`.
    pub fn effective_frobenius(&self, rows: usize, cols: usize, scale: f32) -> f64 {
        let r = self.rank;
        let mut ata = vec![0.0f64; r * r];
        for row in 0..rows {
            let ar = &self.a[row * r..(row + 1) * r];
            for i in 0..r {
                let ai = f64::from(ar[i]);
                for j in i..r {
                    ata[i * r + j] += ai * f64::from(ar[j]);
                }
            }
        }
        for i in 0..r {
            for j in 0..i {
                ata[i * r + j] = ata[j * r + i];
            }
        }
        let mut bbt = vec![0.0f64; r * r];
        for i in 0..r {
            let bi = &self.b[i * cols..(i + 1) * cols];
            for j in i..r {
                let bj = &self.b[j * cols..(j + 1) * cols];
                let dot: f64 = bi.iter().zip(bj).map(|(&x, &y)| f64::from(x) * f64::from(y)).sum();
                bbt[i * r + j] = dot;
                bbt[j * r + i] = dot;
            }
        }
        let trace: f64 = ata.iter().zip(&bbt).map(|(&x, &y)| x * y).sum();
        trace.max(0.0).sqrt() * f64::from(scale.abs())
    }
}

/// An in-memory `CHRLORA1` cartridge.
#[derive(Clone, Debug)]
pub struct Cartridge {
    pub rank: usize,
    pub alpha: f32,
    pub targets: BTreeMap<(usize, Target), LoRaPair>,
}

impl Cartridge {
    /// Effective header scale `alpha / rank` (1.0 when header omits them).
    pub fn header_scale(&self) -> f32 {
        if self.rank > 0 {
            self.alpha / self.rank as f32
        } else {
            1.0
        }
    }

    /// Load and validate a `CHRLORA1` container into memory.
    pub fn from_container(c: &Container) -> Result<Self> {
        ensure!(
            c.header.format == LORA_FORMAT,
            "this isn't a LoRA adapter ({LORA_FORMAT}), but {:?}",
            c.header.format
        );
        let mut keys: std::collections::BTreeSet<(usize, Target)> = std::collections::BTreeSet::new();
        for e in &c.header.entries {
            let (layer, target) = parse_tensor_name(&e.name)?;
            keys.insert((layer, target));
        }
        ensure!(!keys.is_empty(), "adapter contains no tensors");

        let mut targets = BTreeMap::new();
        let mut max_rank = 0usize;
        for (layer, target) in keys {
            let t = target.name();
            let a_name = format!("L{layer:02}.attn.{t}.lora_A");
            let b_name = format!("L{layer:02}.attn.{t}.lora_B");
            let (a_entry, _) = c.tensor(&a_name)?;
            let (b_entry, _) = c.tensor(&b_name)?;
            ensure!(
                a_entry.shape.len() == 2 && b_entry.shape.len() == 2,
                "{a_name}/{b_name} must be 2D"
            );
            let (rows, cols) = (target.rows(), target.cols());
            let (a_rows, rank) = (a_entry.shape[0], a_entry.shape[1]);
            let (b_rank, b_cols) = (b_entry.shape[0], b_entry.shape[1]);
            ensure!(
                a_rows == rows && b_cols == cols && rank == b_rank && rank > 0,
                "{a_name}/{b_name} shape mismatch: got {:?} and {:?}, expected [{rows}, r] and [r, {cols}]",
                a_entry.shape,
                b_entry.shape
            );
            let pair = LoRaPair::new(c.floats(&a_name)?, c.floats(&b_name)?, rows, cols, rank)?;
            max_rank = max_rank.max(rank);
            targets.insert((layer, target), pair);
        }

        let rank = c
            .header
            .config
            .get("rank")
            .and_then(|v| v.as_u64())
            .map(|r| r as usize)
            .unwrap_or(max_rank);
        let alpha = c
            .header
            .config
            .get("alpha")
            .and_then(|v| v.as_f64())
            .map(|a| a as f32)
            .unwrap_or(rank as f32);
        ensure!(alpha.is_finite() && rank > 0, "invalid adapter alpha/rank in header");
        Ok(Self { rank, alpha, targets })
    }

    pub fn open(path: &Path) -> Result<Self> {
        let c = Container::open(path).with_context(|| format!("opening adapter {}", path.display()))?;
        Self::from_container(&c)
    }

    /// Serialize this cartridge to a 16-byte-aligned `<f2` (`f16`) `CHRLORA1` file atomically.
    pub fn write(&self, path: &Path) -> Result<()> {
        ensure!(!self.targets.is_empty(), "cannot write an empty LoRA cartridge");
        ensure!(self.alpha.is_finite() && self.rank > 0, "invalid adapter alpha/rank");

        let mut specs: Vec<(String, [usize; 2], Vec<u8>)> = Vec::with_capacity(self.targets.len() * 2);
        for (&(layer, target), pair) in &self.targets {
            ensure!(layer < LAYERS, "layer {layer} out of range");
            let (rows, cols) = (target.rows(), target.cols());
            ensure!(
                pair.rank > 0 && pair.a.len() == rows * pair.rank && pair.b.len() == pair.rank * cols,
                "invalid dimensions for L{layer:02}.attn.{}",
                target.name()
            );
            let t = target.name();
            let a_bytes: Vec<u8> = pair.a.iter().flat_map(|&v| f16::from_f32(v).to_le_bytes()).collect();
            let b_bytes: Vec<u8> = pair.b.iter().flat_map(|&v| f16::from_f32(v).to_le_bytes()).collect();
            specs.push((format!("L{layer:02}.attn.{t}.lora_A"), [rows, pair.rank], a_bytes));
            specs.push((format!("L{layer:02}.attn.{t}.lora_B"), [pair.rank, cols], b_bytes));
        }

        let mut header = serde_json::json!({
            "format": LORA_FORMAT,
            "config": {
                "rank": self.rank,
                "alpha": self.alpha,
            },
            "entries": specs.iter().map(|(name, shape, bytes)| serde_json::json!({
                "name": name,
                "offset": 0usize,
                "nbytes": bytes.len(),
                "dtype": "<f2",
                "shape": shape,
            })).collect::<Vec<_>>()
        });
        // Converge absolute payload offsets after JSON length stabilizes.
        let mut raw_header = serde_json::to_vec(&header)?;
        let mut base = (16 + raw_header.len()).next_multiple_of(16);
        loop {
            let mut off = base;
            for (idx, (_, _, bytes)) in specs.iter().enumerate() {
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
                .map(|(_, _, b)| b.len().next_multiple_of(16))
                .sum::<usize>();
        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(LORA_MAGIC);
        out.extend_from_slice(&(raw_header.len() as u64).to_le_bytes());
        out.extend_from_slice(&raw_header);
        out.resize(base, 0);
        for (_, _, bytes) in specs {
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

    pub fn param_count(&self) -> usize {
        self.targets.values().map(|p| p.a.len() + p.b.len()).sum()
    }

    /// Create a zero-initialized `CHRLORA1` cartridge with `rank` across `(layers, kinds)`
    /// (exact zero delta on initial load, ready for in-place GPU low-rank updates).
    pub fn zeros(rank: usize, layers: &[usize], kinds: &[Target]) -> Result<Self> {
        ensure!(rank > 0, "rank must be positive");
        ensure!(!layers.is_empty(), "layers cannot be empty");
        ensure!(!kinds.is_empty(), "target kinds cannot be empty");
        let mut targets = BTreeMap::new();
        for &layer in layers {
            ensure!(layer < LAYERS, "layer {layer} out of bounds");
            for &target in kinds {
                targets.insert(
                    (layer, target),
                    LoRaPair {
                        a: vec![0.0f32; target.rows() * rank],
                        b: vec![0.0f32; rank * target.cols()],
                        rank,
                    },
                );
            }
        }
        Ok(Self {
            rank,
            alpha: rank as f32,
            targets,
        })
    }
}

/// Parse `--adapter FILE[:SCALE]` into `(path, scale)`.
///
/// If the full string already exists on disk (e.g. a filename containing `:`), it is treated literally
/// with scale `1.0`. Otherwise, a trailing `:FLOAT` (with no path separators) is parsed as the scale.
pub fn parse_spec(spec: &str) -> Result<(PathBuf, f32)> {
    ensure!(!spec.is_empty(), "--adapter path can't be empty");
    if Path::new(spec).exists() {
        return Ok((PathBuf::from(spec), 1.0));
    }
    if let Some((path, raw_scale)) = spec.rsplit_once(':')
        && !path.is_empty()
        && !raw_scale.contains('/')
        && !raw_scale.contains('\\')
        && !(path.len() == 1 && path.as_bytes()[0].is_ascii_alphabetic())
    {
        let scale: f32 = raw_scale
            .parse()
            .map_err(|_| anyhow!("invalid adapter scale {raw_scale:?} in {spec:?}"))?;
        ensure!(scale.is_finite(), "adapter scale in {spec:?} must be finite");
        return Ok((PathBuf::from(path), scale));
    }
    Ok((PathBuf::from(spec), 1.0))
}

fn parse_tensor_name(name: &str) -> Result<(usize, Target)> {
    let Some(rest) = name.strip_prefix('L') else {
        bail!("unsupported adapter tensor {name:?}");
    };
    let Some((layer_str, suffix)) = rest.split_once(".attn.") else {
        bail!("unsupported adapter tensor {name:?}");
    };
    let layer: usize = layer_str
        .parse()
        .map_err(|_| anyhow!("invalid layer index in adapter tensor {name:?}"))?;
    ensure!(layer < LAYERS, "layer {layer} out of range in {name:?}");
    let target = match suffix {
        "q.lora_A" | "q.lora_B" => Target::Q,
        "o.lora_A" | "o.lora_B" => Target::O,
        _ => bail!("unsupported adapter target {name:?} (supported: q, o)"),
    };
    Ok((layer, target))
}

/// Per-target summary returned by [`inspect`].
#[derive(Debug)]
pub struct TargetSummary {
    pub layer: usize,
    pub target: Target,
    pub rank: usize,
    pub norm_a: f64,
    pub norm_b: f64,
    pub norm_delta: f64,
}

/// Summary of an inspected `CHRLORA1` file.
#[derive(Debug)]
pub struct InspectReport {
    pub file_bytes: usize,
    pub rank: usize,
    pub alpha: f32,
    pub params: usize,
    pub targets: Vec<TargetSummary>,
}

pub fn inspect(path: &Path) -> Result<InspectReport> {
    let c = Container::open(path).with_context(|| format!("opening adapter {}", path.display()))?;
    let file_bytes = c.file_len();
    let cart = Cartridge::from_container(&c)?;
    let scale = cart.header_scale();
    let l2 = |v: &[f32]| v.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>().sqrt();
    let targets = cart
        .targets
        .iter()
        .map(|(&(layer, target), pair)| TargetSummary {
            layer,
            target,
            rank: pair.rank,
            norm_a: l2(&pair.a),
            norm_b: l2(&pair.b),
            norm_delta: pair.effective_frobenius(target.rows(), target.cols(), scale),
        })
        .collect();
    Ok(InspectReport {
        file_bytes,
        rank: cart.rank,
        alpha: cart.alpha,
        params: cart.param_count(),
        targets,
    })
}

/// Statistics from [`compose`].
#[derive(Debug)]
pub struct ComposeStats {
    pub input_count: usize,
    pub target_count: usize,
    pub max_input_rank_sum: usize,
    pub max_output_rank: usize,
    pub retained_energy: f64,
}

/// Compose `sum_k scale_k * adapter_k` into a single `CHRLORA1` cartridge.
///
/// Scales may be negative (task-vector subtraction). When `max_rank` is set and a target's combined
/// rank exceeds `max_rank`, performs an exact thin-QR + tiny `r_sum x r_sum` SVD re-compression to
/// the optimal rank-`max_rank` approximation (Eckart-Young-Mirsky) in `O((rows + cols) * r_sum^2)`.
pub fn compose(inputs: &[(Cartridge, f32)], max_rank: Option<usize>) -> Result<(Cartridge, ComposeStats)> {
    ensure!(!inputs.is_empty(), "compose needs at least one input adapter");
    if let Some(r) = max_rank {
        ensure!(r > 0, "--rank must be positive");
    }

    // Group contributing scaled pairs per (layer, target).
    let mut grouped: BTreeMap<(usize, Target), Vec<LoRaPair>> = BTreeMap::new();
    for (cart, cli_scale) in inputs {
        ensure!(cli_scale.is_finite(), "adapter scale must be finite");
        let eff = *cli_scale * cart.header_scale();
        if eff == 0.0 {
            continue;
        }
        for (&key, pair) in &cart.targets {
            let scaled_a: Vec<f32> = pair.a.iter().map(|&v| v * eff).collect();
            grouped.entry(key).or_default().push(LoRaPair {
                a: scaled_a,
                b: pair.b.clone(),
                rank: pair.rank,
            });
        }
    }
    ensure!(!grouped.is_empty(), "all input adapters had zero effective weight");

    let mut targets = BTreeMap::new();
    let mut max_in_sum = 0usize;
    let mut max_out_rank = 0usize;
    let mut total_energy = 0.0f64;
    let mut kept_energy = 0.0f64;

    for ((layer, target), parts) in grouped {
        let (rows, cols) = (target.rows(), target.cols());
        let r_sum: usize = parts.iter().map(|p| p.rank).sum();
        max_in_sum = max_in_sum.max(r_sum);

        // Concatenate A horizontally `[rows, r_sum]` and B vertically `[r_sum, cols]`.
        let mut a_cat = Vec::with_capacity(rows * r_sum);
        for row in 0..rows {
            for p in &parts {
                a_cat.extend_from_slice(&p.a[row * p.rank..(row + 1) * p.rank]);
            }
        }
        let mut b_cat = Vec::with_capacity(r_sum * cols);
        for p in &parts {
            b_cat.extend_from_slice(&p.b);
        }

        let pair = match max_rank {
            Some(r_keep) if r_sum > r_keep => {
                let (compressed, kept, total) = svd_compress_low_rank(&a_cat, &b_cat, rows, cols, r_sum, r_keep);
                kept_energy += kept;
                total_energy += total;
                compressed
            }
            _ => {
                let p = LoRaPair::new(a_cat, b_cat, rows, cols, r_sum)?;
                let f = p.effective_frobenius(rows, cols, 1.0);
                kept_energy += f * f;
                total_energy += f * f;
                p
            }
        };
        max_out_rank = max_out_rank.max(pair.rank);
        targets.insert((layer, target), pair);
    }

    let retained_energy = if total_energy > 1e-18 {
        (kept_energy / total_energy).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let cart = Cartridge {
        rank: max_out_rank,
        alpha: max_out_rank as f32,
        targets,
    };
    let stats = ComposeStats {
        input_count: inputs.len(),
        target_count: cart.targets.len(),
        max_input_rank_sum: max_in_sum,
        max_output_rank: max_out_rank,
        retained_energy,
    };
    Ok((cart, stats))
}

/// Optimal rank-`r_keep` re-compression of `A * B` (`[rows, r_sum] * [r_sum, cols]`)
/// via two thin Modified-Gram-Schmidt QR factorizations and a tiny `r_sum x r_sum` Jacobi SVD.
/// Returns `(pair, kept_energy_sq, total_energy_sq)`.
fn svd_compress_low_rank(
    a: &[f32],
    b: &[f32],
    rows: usize,
    cols: usize,
    r_sum: usize,
    r_keep: usize,
) -> (LoRaPair, f64, f64) {
    // 1. Thin QR of A (`rows x r_sum`): A = Q_a * R_a.
    let (q_a, r_a) = thin_qr_columns(a, rows, r_sum);
    // 2. Thin QR of B^T (`cols x r_sum`): B^T = Q_b * R_b  =>  B = R_b^T * Q_b^T.
    let mut bt = vec![0.0f32; cols * r_sum];
    for k in 0..r_sum {
        for c in 0..cols {
            bt[c * r_sum + k] = b[k * cols + c];
        }
    }
    let (q_b, r_b) = thin_qr_columns(&bt, cols, r_sum);

    // 3. Core matrix M = R_a * R_b^T (`r_sum x r_sum`).
    let mut m = vec![0.0f64; r_sum * r_sum];
    for i in 0..r_sum {
        for j in 0..r_sum {
            let mut sum = 0.0;
            for k in 0..r_sum {
                sum += r_a[i * r_sum + k] * r_b[j * r_sum + k];
            }
            m[i * r_sum + j] = sum;
        }
    }

    // 4. Exact SVD of M (`r_sum x r_sum`): M = U * diag(S) * V^T.
    let (u, s, v) = svd_square(&m, r_sum);
    let total_sq: f64 = s.iter().map(|&sv| sv * sv).sum();
    let keep = r_keep.min(r_sum);
    let kept_sq: f64 = s[..keep].iter().map(|&sv| sv * sv).sum();

    // 5. Reconstruct A_new = Q_a * U_k * diag(sqrt(S_k))  and  B_new = diag(sqrt(S_k)) * V_k^T * Q_b^T.
    let mut a_new = vec![0.0f32; rows * keep];
    let mut b_new = vec![0.0f32; keep * cols];
    for k in 0..keep {
        let root_s = s[k].max(0.0).sqrt();
        if root_s == 0.0 {
            continue;
        }
        // Row of A_new column k: sum_j Q_a[row, j] * U[j, k] * sqrt(s_k).
        for row in 0..rows {
            let mut acc = 0.0;
            let qa_row = &q_a[row * r_sum..(row + 1) * r_sum];
            for j in 0..r_sum {
                acc += qa_row[j] * u[j * r_sum + k];
            }
            a_new[row * keep + k] = (acc * root_s) as f32;
        }
        // Row k of B_new: sum_j sqrt(s_k) * V[j, k] * Q_b[col, j].
        let b_row = &mut b_new[k * cols..(k + 1) * cols];
        for col in 0..cols {
            let mut acc = 0.0;
            let qb_row = &q_b[col * r_sum..(col + 1) * r_sum];
            for j in 0..r_sum {
                acc += qb_row[j] * v[j * r_sum + k];
            }
            b_row[col] = (acc * root_s) as f32;
        }
    }

    (
        LoRaPair {
            a: a_new,
            b: b_new,
            rank: keep,
        },
        kept_sq,
        total_sq,
    )
}

/// Two-pass Modified Gram-Schmidt thin QR of an `[m, n]` row-major matrix (`m >= n`).
/// Returns `(Q [m, n], R [n, n])` in f64. Rank-deficient columns safely produce zero columns in `Q`.
fn thin_qr_columns(mat: &[f32], m: usize, n: usize) -> (Vec<f64>, Vec<f64>) {
    // Store columns contiguously during orthogonalization for cache locality.
    let mut cols: Vec<Vec<f64>> = (0..n)
        .map(|j| (0..m).map(|i| f64::from(mat[i * n + j])).collect())
        .collect();
    let mut r = vec![0.0f64; n * n];

    for j in 0..n {
        let mut v = std::mem::take(&mut cols[j]);
        // Two passes of MGS keep orthogonality near machine epsilon even on ill-conditioned inputs.
        for _ in 0..2 {
            for (i, qi) in cols[..j].iter().enumerate() {
                let dot: f64 = qi.iter().zip(&v).map(|(&a, &b)| a * b).sum();
                r[i * n + j] += dot;
                for (vi, &qij) in v.iter_mut().zip(qi) {
                    *vi -= dot * qij;
                }
            }
        }
        let norm = v.iter().map(|&x| x * x).sum::<f64>().sqrt();
        r[j * n + j] = norm;
        if norm > 1e-13 {
            let inv = 1.0 / norm;
            for vi in &mut v {
                *vi *= inv;
            }
        } else {
            v.fill(0.0);
        }
        cols[j] = v;
    }

    let mut q = vec![0.0f64; m * n];
    for j in 0..n {
        for i in 0..m {
            q[i * n + j] = cols[j][i];
        }
    }
    (q, r)
}

/// Exact SVD of a small `n x n` matrix `M = U * diag(S) * V^T` via cyclic Jacobi eigendecomposition
/// of the symmetric matrix `M^T M`. Singular values are returned in descending order.
fn svd_square(m: &[f64], n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    // Build symmetric Gram matrix G = M^T * M.
    let mut g = vec![0.0f64; n * n];
    for i in 0..n {
        for j in i..n {
            let mut sum = 0.0;
            for k in 0..n {
                sum += m[k * n + i] * m[k * n + j];
            }
            g[i * n + j] = sum;
            g[j * n + i] = sum;
        }
    }
    // V starts as identity and accumulates Jacobi rotations.
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }

    // Cyclic Jacobi sweeps converge quadratically to machine precision in ~10-20 sweeps.
    let max_sweeps = 64;
    for _ in 0..max_sweeps {
        let mut off_norm = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let gpq = g[p * n + q];
                off_norm += gpq * gpq;
                if gpq.abs() <= 1e-15 {
                    continue;
                }
                let gpp = g[p * n + p];
                let gqq = g[q * n + q];
                let tau = (gqq - gpp) / (2.0 * gpq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                g[p * n + p] = gpp - t * gpq;
                g[q * n + q] = gqq + t * gpq;
                g[p * n + q] = 0.0;
                g[q * n + p] = 0.0;

                for k in 0..n {
                    if k != p && k != q {
                        let gkp = g[k * n + p];
                        let gkq = g[k * n + q];
                        g[k * n + p] = c * gkp - s * gkq;
                        g[p * n + k] = g[k * n + p];
                        g[k * n + q] = s * gkp + c * gkq;
                        g[q * n + k] = g[k * n + q];
                    }
                    let vkp = v[k * n + p];
                    let vkq = v[k * n + q];
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
        if off_norm.sqrt() <= 1e-14 {
            break;
        }
    }

    // Sort eigenpairs by descending singular value.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| g[b * n + b].total_cmp(&g[a * n + a]));

    let mut s_vals = vec![0.0f64; n];
    let mut v_sorted = vec![0.0f64; n * n];
    let mut u = vec![0.0f64; n * n];
    for (col, &idx) in order.iter().enumerate() {
        let sv = g[idx * n + idx].max(0.0).sqrt();
        s_vals[col] = sv;
        for row in 0..n {
            v_sorted[row * n + col] = v[row * n + idx];
        }
        if sv > 1e-12 {
            let inv = 1.0 / sv;
            for row in 0..n {
                let mut acc = 0.0;
                for k in 0..n {
                    acc += m[row * n + k] * v_sorted[k * n + col];
                }
                u[row * n + col] = acc * inv;
            }
        }
    }
    (u, s_vals, v_sorted)
}

/// Parse a layer range specification such as `"18..24"`, `"0..24"`, or `"6,12,18"`.
pub fn parse_layers(spec: &str) -> Result<Vec<usize>> {
    let s = spec.trim();
    ensure!(!s.is_empty(), "--layers cannot be empty");
    if let Some((start, end)) = s.split_once("..") {
        let a: usize = start.parse().map_err(|_| anyhow!("invalid layer start {start:?}"))?;
        let b: usize = end.parse().map_err(|_| anyhow!("invalid layer end {end:?}"))?;
        ensure!(a < b && b <= LAYERS, "layer range {a}..{b} out of bounds (0..{LAYERS})");
        return Ok((a..b).collect());
    }
    let mut out = Vec::new();
    for part in s.split(',') {
        let idx: usize = part
            .trim()
            .parse()
            .map_err(|_| anyhow!("invalid layer index {part:?}"))?;
        ensure!(idx < LAYERS, "layer {idx} out of bounds (0..{LAYERS})");
        if !out.contains(&idx) {
            out.push(idx);
        }
    }
    out.sort_unstable();
    ensure!(!out.is_empty(), "--layers produced no layers");
    Ok(out)
}

/// Deterministic splitmix64 PRNG (used by synthetic tests).
#[derive(Clone, Copy)]
pub struct SplitMix64(u64);

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Standard-normal approximation via sum of 6 uniforms (zero extra deps, finite, zero mean, unit var).
    pub fn next_normal(&mut self) -> f32 {
        let mut sum = 0.0f64;
        for _ in 0..6 {
            let u = ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
            sum += u;
        }
        ((sum - 3.0) * std::f64::consts::SQRT_2) as f32
    }
}

/// One context-to-LoRA distillation ("Sleep" Knowledge Seeding) example:
/// the frozen base teacher reads `context + query + response`, while the adapted student
/// reads only `query + response` and minimizes forward KL against the teacher's distributions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DistillExample {
    pub context: String,
    pub query: String,
    pub response: String,
}

/// Parse a JSONL file of `{"context": "...", "query": "...", "response": "..."}` entries.
///
/// If a line omits `"context"`, `default_context` is used (if provided). `"response"` may be
/// omitted or empty when teacher responses are auto-generated.
pub fn parse_distill_jsonl(text: &str, default_context: Option<&str>) -> Result<Vec<DistillExample>> {
    let mut out = Vec::new();
    for (idx, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        let val: serde_json::Value =
            serde_json::from_str(line).with_context(|| format!("invalid JSON on line {}", idx + 1))?;
        let obj = val
            .as_object()
            .with_context(|| format!("line {} must be a JSON object", idx + 1))?;
        let context = match obj.get("context").and_then(|v| v.as_str()) {
            Some(s) => s.to_string(),
            None => default_context
                .with_context(|| format!("line {} missing \"context\" (or pass --context)", idx + 1))?
                .to_string(),
        };
        let query = obj.get("query").and_then(|v| v.as_str()).unwrap_or("").to_string();
        let response = obj.get("response").and_then(|v| v.as_str()).unwrap_or("").to_string();
        ensure!(!context.is_empty(), "line {} has an empty \"context\" field", idx + 1);
        ensure!(
            !query.is_empty() || !response.is_empty(),
            "line {} must provide a non-empty \"query\" or \"response\"",
            idx + 1
        );
        out.push(DistillExample {
            context,
            query,
            response,
        });
    }
    ensure!(!out.is_empty(), "distillation JSONL contained no examples");
    Ok(out)
}

/// Sparse top-K teacher probability distribution for one supervised token position, plus the
/// residual tail probability mass outside the top-K support so `KL(p || p) == 0.0` exactly.
#[derive(Clone, Debug)]
pub struct TeacherDist {
    /// `(token_id, prob)` sorted by descending full-vocab probability (`sum + tail_prob == 1.0`).
    pub probs: Vec<(u32, f32)>,
    /// Residual probability mass outside `probs` (`1.0 - sum(probs)`).
    pub tail_prob: f64,
    /// Coarse-grained teacher entropy `-sum p_i ln(p_i) - tail_prob ln(tail_prob)` in nats.
    pub entropy: f64,
    /// Optional ground-truth next token for optional CE blending.
    pub target_token: Option<u32>,
}

impl TeacherDist {
    /// Extract a top-`top_k` teacher distribution with exact tail mass from raw vocabulary `logits`
    /// at `temperature` (> 0). Always includes `target_token` if supplied.
    pub fn from_logits(logits: &[f32], top_k: usize, temperature: f32, target_token: Option<u32>) -> Result<Self> {
        ensure!(!logits.is_empty(), "teacher logits cannot be empty");
        ensure!(top_k > 0, "--top-k must be positive");
        ensure!(
            temperature > 0.0 && temperature.is_finite(),
            "--temperature must be positive and finite"
        );
        let inv_t = 1.0 / f64::from(temperature);
        let k = top_k.min(logits.len());

        // Maintain a small sorted top-k buffer (k <= ~256) in one linear pass over the vocab.
        let mut best: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
        let mut min_val = f32::NEG_INFINITY;
        let mut max_val = f32::NEG_INFINITY;
        for (idx, &v) in logits.iter().enumerate() {
            if v > max_val {
                max_val = v;
            }
            if best.len() < k || v > min_val {
                let pos = best.partition_point(|&(_, x)| x > v);
                best.insert(pos, (idx as u32, v));
                if best.len() > k {
                    best.pop();
                }
                if best.len() == k {
                    min_val = best[k - 1].1;
                }
            }
        }
        if let Some(tok) = target_token {
            ensure!((tok as usize) < logits.len(), "target token {tok} out of vocab range");
            if !best.iter().any(|&(id, _)| id == tok) {
                best.push((tok, logits[tok as usize]));
            }
        }

        let max_scaled = f64::from(max_val) * inv_t;
        let full_sum: f64 = logits.iter().map(|&v| (f64::from(v) * inv_t - max_scaled).exp()).sum();
        ensure!(full_sum > 0.0 && full_sum.is_finite(), "non-finite teacher softmax");
        let log_z = full_sum.ln() + max_scaled;

        let mut weights: Vec<(u32, f64)> = best
            .into_iter()
            .map(|(id, v)| (id, (f64::from(v) * inv_t - log_z).exp()))
            .collect();
        weights.sort_by(|a, b| b.1.total_cmp(&a.1));

        let mut head_sum = 0.0f64;
        let mut entropy = 0.0f64;
        let probs: Vec<(u32, f32)> = weights
            .into_iter()
            .map(|(id, p)| {
                head_sum += p;
                if p > 0.0 {
                    entropy -= p * p.ln();
                }
                (id, p as f32)
            })
            .collect();
        let tail_prob = (1.0 - head_sum).max(0.0);
        if tail_prob > 1e-12 {
            entropy -= tail_prob * tail_prob.ln();
        }
        Ok(Self {
            probs,
            tail_prob,
            entropy,
            target_token,
        })
    }
}

/// Cached teacher distributions for one bare student sequence.
#[derive(Clone, Debug)]
pub struct DistillTarget {
    /// Bare student input tokens (`query + response[..len-1]`, or `query` if single-step).
    pub student_tokens: Vec<u32>,
    /// Index in `student_tokens` corresponding to `dists[0]`.
    pub start_pos: usize,
    /// Teacher distributions for positions `start_pos .. start_pos + dists.len()`.
    pub dists: Vec<TeacherDist>,
}

/// Mean forward KL divergence `KL(p_teacher || q_student)` (in nats, scaled by `T^2`) over all
/// supervised positions in `target`.
pub fn kl_divergence(student_logits: &[Vec<f32>], target: &DistillTarget, temperature: f32) -> f64 {
    if target.dists.is_empty() {
        return 0.0;
    }
    let inv_t = 1.0 / f64::from(temperature);
    let t_sq = f64::from(temperature) * f64::from(temperature);
    let mut kl_sum = 0.0f64;
    let mut n = 0usize;

    for (offset, td) in target.dists.iter().enumerate() {
        let pos = target.start_pos + offset;
        let Some(row) = student_logits.get(pos) else {
            break;
        };
        let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let max_scaled = f64::from(max_v) * inv_t;
        let log_sum_t = row
            .iter()
            .map(|&x| (f64::from(x) * inv_t - max_scaled).exp())
            .sum::<f64>()
            .ln()
            + max_scaled;

        let mut cross = 0.0f64;
        let mut q_head_sum = 0.0f64;
        for &(tok, p) in &td.probs {
            let log_q = f64::from(row[tok as usize]) * inv_t - log_sum_t;
            cross -= f64::from(p) * log_q;
            q_head_sum += log_q.exp();
        }
        if td.tail_prob > 1e-12 {
            let q_tail = (1.0 - q_head_sum).max(1e-12);
            cross -= td.tail_prob * q_tail.ln();
        }
        // Clamp tiny negative floating-point rounding below 0 when student == teacher.
        let kl = (cross - td.entropy).max(0.0) * t_sq;
        kl_sum += kl;
        n += 1;
    }
    if n == 0 {
        return 0.0;
    }
    kl_sum / n as f64
}

/// Tokenized teacher and bare-student alignment produced by [`align_distill_tokens`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AlignedDistill {
    pub teacher_tokens: Vec<u32>,
    pub student_tokens: Vec<u32>,
    pub start_pos: usize,
    pub target_tokens: Vec<Option<u32>>,
}

/// Align tokenized `(context, query, response)` slices into teacher and bare-student inputs.
///
/// Teacher logits at `context.len() + start_pos + k` and student logits at `start_pos + k`
/// predict the exact same next token `target_tokens[k]`.
pub fn align_distill_tokens(context_ids: &[u32], query_ids: &[u32], response_ids: &[u32]) -> Result<AlignedDistill> {
    let (student_tokens, start_pos, target_tokens) = if !query_ids.is_empty() && !response_ids.is_empty() {
        let mut s = Vec::with_capacity(query_ids.len() + response_ids.len() - 1);
        s.extend_from_slice(query_ids);
        s.extend_from_slice(&response_ids[..response_ids.len() - 1]);
        let targets = response_ids.iter().copied().map(Some).collect();
        (s, query_ids.len() - 1, targets)
    } else if !query_ids.is_empty() {
        (query_ids.to_vec(), query_ids.len() - 1, vec![None])
    } else if response_ids.len() >= 2 {
        let s = response_ids[..response_ids.len() - 1].to_vec();
        let targets = response_ids[1..].iter().copied().map(Some).collect();
        (s, 0, targets)
    } else {
        bail!("distillation example must have a non-empty query or at least 2 response tokens");
    };

    let mut teacher_tokens = Vec::with_capacity(context_ids.len() + student_tokens.len());
    teacher_tokens.extend_from_slice(context_ids);
    teacher_tokens.extend_from_slice(&student_tokens);
    Ok(AlignedDistill {
        teacher_tokens,
        student_tokens,
        start_pos,
        target_tokens,
    })
}

/// Final run index (`0..48`) at which `layer` (`0..24`) executes in `inkling2_loop`.
/// Outer layers `0..6` and `18..24` execute once; looped layers `6..18` execute 3 times (pass 3 = `30..42`).
pub fn last_run_of_layer(layer: usize) -> Result<usize> {
    ensure!(layer < LAYERS, "layer {layer} out of range (0..{LAYERS})");
    Ok(if layer < 6 {
        layer
    } else if layer < 18 {
        30 + (layer - 6)
    } else {
        42 + (layer - 18)
    })
}

/// Exact causal inverse of `Convolution::next` in `finish_attention`:
/// `y[t, c] = ((1 + w3[c]) * x[t, c] + w2[c] * x[t-1, c] + w1[c] * x[t-2, c] + w0[c] * x[t-3, c]) / sqrt(5)`.
///
/// Maps post-convolution residual shifts `deltas[t][c]` back to the pre-convolution `attn.o`
/// shifts `dx[t][c]` needed before `attn_conv` so `conv(x + dx) - conv(x) == deltas`.
pub fn deconvolve_attn_conv(deltas: &[Vec<f32>], taps: &[f32]) -> Result<Vec<Vec<f32>>> {
    ensure!(
        taps.len() == HIDDEN * 4,
        "attn_conv length mismatch: got {}, expected {}",
        taps.len(),
        HIDDEN * 4
    );
    let sqrt5 = 5.0_f64.sqrt();
    let seq_len = deltas.len();
    let mut dx = vec![vec![0.0f64; HIDDEN]; seq_len];
    for c in 0..HIDDEN {
        let w0 = f64::from(taps[c * 4]);
        let w1 = f64::from(taps[c * 4 + 1]);
        let w2 = f64::from(taps[c * 4 + 2]);
        let a0 = 1.0 + f64::from(taps[c * 4 + 3]);
        // Tikhonov damping protects against any near-singular channel where 1 + w3 ~= 0.
        let inv_a0 = a0 / (a0 * a0 + 1e-4);
        for t in 0..seq_len {
            ensure!(
                deltas[t].len() == HIDDEN,
                "delta row {t} length {}, expected {HIDDEN}",
                deltas[t].len()
            );
            let mut past = 0.0;
            if t >= 1 {
                past += w2 * dx[t - 1][c];
            }
            if t >= 2 {
                past += w1 * dx[t - 2][c];
            }
            if t >= 3 {
                past += w0 * dx[t - 3][c];
            }
            dx[t][c] = (f64::from(deltas[t][c]) * sqrt5 - past) * inv_a0;
        }
    }
    Ok(dx
        .into_iter()
        .map(|row| row.into_iter().map(|v| v as f32).collect())
        .collect())
}

/// Solve symmetric positive-definite `G * X = B` in place via Cholesky (`G = L L^T`),
/// where `G` is `[k, k]` row-major and `B` is `[k, rhs_cols]` row-major.
fn cholesky_solve(g: &[f64], b: &mut [f64], k: usize, rhs_cols: usize) -> Result<()> {
    let mut l = vec![0.0f64; k * k];
    for i in 0..k {
        for j in 0..=i {
            let mut sum = g[i * k + j];
            for p in 0..j {
                sum -= l[i * k + p] * l[j * k + p];
            }
            if i == j {
                ensure!(sum > 1e-18, "ridge Gram matrix is not positive definite (diag={sum})");
                l[i * k + j] = sum.sqrt();
            } else {
                l[i * k + j] = sum / l[j * k + j];
            }
        }
    }
    // Forward substitution: L * Y = B.
    for i in 0..k {
        let diag = l[i * k + i];
        for r in 0..rhs_cols {
            let mut sum = b[i * rhs_cols + r];
            for p in 0..i {
                sum -= l[i * k + p] * b[p * rhs_cols + r];
            }
            b[i * rhs_cols + r] = sum / diag;
        }
    }
    // Back substitution: L^T * X = Y.
    for i in (0..k).rev() {
        let diag = l[i * k + i];
        for r in 0..rhs_cols {
            let mut sum = b[i * rhs_cols + r];
            for p in (i + 1)..k {
                sum -= l[p * k + i] * b[p * rhs_cols + r];
            }
            b[i * rhs_cols + r] = sum / diag;
        }
    }
    Ok(())
}

/// Closed-form activation-matching LoRA solver via Woodbury ridge regression + exact thin-QR/SVD:
///
/// Minimizes `||dW * X_task - dY_task||_F^2 + replay_weight * ||dW * X_replay||_F^2 + mu * ||dW||_F^2`
/// where `mu = ridge * mean_diag(U^T U)` and `U = [X_task, sqrt(replay_weight) * X_replay]`.
///
/// Uses the exact dual form `dW* = V (U^T U + mu I)^{-1} U^T` (solving a tiny `K x K` SPD system
/// where `K = N_task + N_replay`) and compresses the exact factored solution to rank `<= rank`.
/// Returns `(LoRaPair, retained_energy)`.
pub fn solve_closed_form_lora(
    x_task: &[Vec<f32>],
    dy_task: &[Vec<f32>],
    x_replay: &[Vec<f32>],
    replay_weight: f64,
    ridge: f64,
    rank: usize,
    target: Target,
) -> Result<(LoRaPair, f64)> {
    let (pair, retained, _) =
        solve_closed_form_lora_capped(x_task, dy_task, x_replay, replay_weight, ridge, None, rank, target)?;
    Ok((pair, retained))
}

/// Like [`solve_closed_form_lora`], with an optional Frobenius norm cap `max_norm` enforced by
/// adaptively increasing the ridge regularization `ridge` (damping only ill-conditioned directions
/// rather than uniformly shrinking the signal). Returns `(LoRaPair, retained_energy, eff_ridge)`.
#[allow(clippy::too_many_arguments)]
pub fn solve_closed_form_lora_capped(
    x_task: &[Vec<f32>],
    dy_task: &[Vec<f32>],
    x_replay: &[Vec<f32>],
    replay_weight: f64,
    ridge: f64,
    max_norm: Option<f64>,
    rank: usize,
    target: Target,
) -> Result<(LoRaPair, f64, f64)> {
    let (rows, cols) = (target.rows(), target.cols());
    ensure!(!x_task.is_empty(), "closed-form solver needs at least one task vector");
    ensure!(
        x_task.len() == dy_task.len(),
        "x_task ({}) and dy_task ({}) length mismatch",
        x_task.len(),
        dy_task.len()
    );
    ensure!(rank > 0, "rank must be positive");
    ensure!(ridge > 0.0 && ridge.is_finite(), "--ridge must be positive and finite");
    ensure!(
        replay_weight >= 0.0 && replay_weight.is_finite(),
        "--replay-weight must be non-negative and finite"
    );
    if let Some(cap) = max_norm {
        ensure!(cap > 0.0 && cap.is_finite(), "--max-norm must be positive and finite");
    }

    let n_task = x_task.len();
    let n_rep = if replay_weight > 0.0 { x_replay.len() } else { 0 };
    let k = n_task + n_rep;
    let rep_scale = replay_weight.sqrt();

    // Build U^T (`[k, cols]`): first `n_task` rows are X_task, next `n_rep` rows are sqrt(w)*X_replay.
    let mut ut = vec![0.0f32; k * cols];
    for (i, x) in x_task.iter().enumerate() {
        ensure!(x.len() == cols, "x_task[{i}] len {}, expected {cols}", x.len());
        ut[i * cols..(i + 1) * cols].copy_from_slice(x);
    }
    for (j, x) in x_replay.iter().take(n_rep).enumerate() {
        ensure!(x.len() == cols, "x_replay[{j}] len {}, expected {cols}", x.len());
        let dst = &mut ut[(n_task + j) * cols..(n_task + j + 1) * cols];
        for (d, &v) in dst.iter_mut().zip(x) {
            *d = (f64::from(v) * rep_scale) as f32;
        }
    }

    // Unregularized Gram matrix G0 = U^T U (`[k, k]`) and RHS V^T (`[k, rows]`) in f64.
    let mut g0 = vec![0.0f64; k * k];
    let mut diag_sum = 0.0f64;
    for i in 0..k {
        let ui = &ut[i * cols..(i + 1) * cols];
        for j in i..k {
            let uj = &ut[j * cols..(j + 1) * cols];
            let dot: f64 = ui.iter().zip(uj).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
            g0[i * k + j] = dot;
            g0[j * k + i] = dot;
        }
        diag_sum += g0[i * k + i];
    }
    let mean_diag = (diag_sum / k as f64).max(1e-6);

    let mut rhs0 = vec![0.0f64; k * rows];
    for (i, dy) in dy_task.iter().enumerate() {
        ensure!(dy.len() == rows, "dy_task[{i}] len {}, expected {rows}", dy.len());
        let dst = &mut rhs0[i * rows..(i + 1) * rows];
        for (d, &v) in dst.iter_mut().zip(dy) {
            *d = f64::from(v);
        }
    }

    let r_out = rank.min(k);
    let solve_at = |r_val: f64| -> Result<(LoRaPair, f64, f64)> {
        let mut g = g0.clone();
        let mu = r_val * mean_diag;
        for i in 0..k {
            g[i * k + i] += mu;
        }
        let mut rhs = rhs0.clone();
        cholesky_solve(&g, &mut rhs, k, rows)?;
        let mut c_mat = vec![0.0f32; rows * k];
        for row in 0..rows {
            for col in 0..k {
                c_mat[row * k + col] = rhs[col * rows + row] as f32;
            }
        }
        let (pair, kept_sq, total_sq) = svd_compress_low_rank(&c_mat, &ut, rows, cols, k, r_out);
        let retained = if total_sq > 1e-18 {
            (kept_sq / total_sq).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let norm = pair.effective_frobenius(rows, cols, 1.0);
        Ok((pair, retained, norm))
    };

    let (mut best_pair, mut best_ret, mut best_norm) = solve_at(ridge)?;
    let mut eff_ridge = ridge;
    if let Some(cap) = max_norm
        && best_norm > cap
    {
        // Bracket the smallest ridge that keeps ||dW||_F <= cap, then bisect in log-ridge space.
        let mut lo = ridge;
        let mut hi = ridge;
        for _ in 0..14 {
            hi *= 2.5;
            let (p, ret, n) = solve_at(hi)?;
            best_pair = p;
            best_ret = ret;
            best_norm = n;
            eff_ridge = hi;
            if n <= cap {
                break;
            }
            lo = hi;
        }
        if best_norm <= cap {
            for _ in 0..6 {
                let mid = (lo * hi).sqrt();
                let (p, ret, n) = solve_at(mid)?;
                if n <= cap {
                    best_pair = p;
                    best_ret = ret;
                    eff_ridge = mid;
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
        }
    }
    Ok((best_pair, best_ret, eff_ridge))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_cart(layer: usize, target: Target, rank: usize, alpha: f32, seed: u64) -> Cartridge {
        let mut rng = SplitMix64::new(seed);
        let (rows, cols) = (target.rows(), target.cols());
        let a: Vec<f32> = (0..rows * rank).map(|_| rng.next_normal() * 0.05).collect();
        let b: Vec<f32> = (0..rank * cols).map(|_| rng.next_normal() * 0.05).collect();
        let mut targets = BTreeMap::new();
        targets.insert((layer, target), LoRaPair { a, b, rank });
        Cartridge { rank, alpha, targets }
    }

    fn apply_cart(cart: &Cartridge, layer: usize, target: Target, x: &[f32]) -> Vec<f32> {
        let pair = &cart.targets[&(layer, target)];
        let (cols, r) = (target.cols(), pair.rank);
        let scale = f64::from(cart.header_scale());
        let z: Vec<f64> = pair
            .b
            .chunks_exact(cols)
            .map(|row| row.iter().zip(x).map(|(&b, &xv)| f64::from(b) * f64::from(xv)).sum())
            .collect();
        pair.a
            .chunks_exact(r)
            .map(|row| {
                let sum: f64 = row.iter().zip(&z).map(|(&a, &zv)| f64::from(a) * zv).sum();
                (sum * scale) as f32
            })
            .collect()
    }

    #[test]
    fn write_inspect_and_open_round_trip() {
        let path = std::env::temp_dir().join(format!("cherrin-adapter-rt-{}.weights", std::process::id()));
        let cart = synthetic_cart(6, Target::Q, 4, 8.0, 7);
        cart.write(&path).unwrap();

        let report = inspect(&path).unwrap();
        assert_eq!(report.rank, 4);
        assert_eq!(report.alpha, 8.0);
        assert_eq!(report.targets.len(), 1);
        assert_eq!(report.targets[0].layer, 6);
        assert_eq!(report.targets[0].target, Target::Q);
        assert!(report.targets[0].norm_delta > 0.0);

        let reloaded = Cartridge::open(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(reloaded.targets[&(6, Target::Q)].rank, 4);
    }

    #[test]
    fn compose_stacks_subtracts_and_svd_compresses_exactly() {
        let c1 = synthetic_cart(0, Target::O, 4, 8.0, 11);
        let c2 = synthetic_cart(0, Target::O, 6, 6.0, 29);

        // Lossless composition with subtraction (-0.5).
        let (stacked, stats) = compose(&[(c1.clone(), 0.75), (c2.clone(), -0.5)], None).unwrap();
        assert_eq!(stats.max_input_rank_sum, 10);
        assert_eq!(stats.max_output_rank, 10);
        assert!((stats.retained_energy - 1.0).abs() < 1e-6);

        let mut rng = SplitMix64::new(99);
        let x: Vec<f32> = (0..Target::O.cols()).map(|_| rng.next_normal()).collect();
        let y1 = apply_cart(&c1, 0, Target::O, &x);
        let y2 = apply_cart(&c2, 0, Target::O, &x);
        let y_want: Vec<f32> = y1.iter().zip(&y2).map(|(&a, &b)| 0.75 * a - 0.5 * b).collect();
        let y_stacked = apply_cart(&stacked, 0, Target::O, &x);
        for (a, b) in y_stacked.iter().zip(&y_want) {
            assert!((a - b).abs() < 1e-4, "stacked mismatch: {a} vs {b}");
        }

        // Exact self-cancellation: c1 * 1.0 + c1 * -1.0 compressed to rank 4 must have ~0 norm!
        let (cancelled, _) = compose(&[(c1.clone(), 1.0), (c1.clone(), -1.0)], Some(4)).unwrap();
        let y_zero = apply_cart(&cancelled, 0, Target::O, &x);
        let max_zero = y_zero.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        assert!(max_zero < 1e-5, "expected exact cancellation, got {max_zero}");

        // Exact rank-4 recovery when stacking two copies of a rank-4 adapter (rank_sum=8 -> rank=4).
        let (merged_same, same_stats) = compose(&[(c1.clone(), 0.4), (c1.clone(), 0.6)], Some(4)).unwrap();
        assert_eq!(same_stats.max_output_rank, 4);
        assert!(
            same_stats.retained_energy > 0.999999,
            "lost energy: {}",
            same_stats.retained_energy
        );
        let y_same = apply_cart(&merged_same, 0, Target::O, &x);
        for (a, b) in y_same.iter().zip(&y1) {
            assert!((a - b).abs() < 1e-4, "rank-4 SVD recovery mismatch: {a} vs {b}");
        }

        // Non-trivial compression (rank 10 -> rank 6) retains strictly more than 60% energy and matches truncated SVD.
        let (comp6, comp_stats) = compose(&[(c1, 0.75), (c2, -0.5)], Some(6)).unwrap();
        assert_eq!(comp_stats.max_output_rank, 6);
        assert!(
            comp_stats.retained_energy > 0.60 && comp_stats.retained_energy < 1.0,
            "unexpected retained energy: {}",
            comp_stats.retained_energy
        );
        let y_comp6 = apply_cart(&comp6, 0, Target::O, &x);
        let err: f64 = y_comp6
            .iter()
            .zip(&y_want)
            .map(|(&a, &b)| f64::from(a - b).powi(2))
            .sum::<f64>()
            .sqrt();
        let ref_norm: f64 = y_want.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>().sqrt();
        assert!(err < ref_norm, "compressed output did not approximate target");
    }

    #[test]
    fn parses_layers_and_specs() {
        assert_eq!(parse_layers("18..24").unwrap(), vec![18, 19, 20, 21, 22, 23]);
        assert_eq!(parse_layers("23, 6, 12, 6").unwrap(), vec![6, 12, 23]);
        assert!(parse_layers("0..25").is_err());
        assert!(parse_layers("10..5").is_err());
        assert_eq!(parse_spec("a.lora:0.5").unwrap(), (PathBuf::from("a.lora"), 0.5));
        assert_eq!(parse_spec("a.lora:-0.25").unwrap(), (PathBuf::from("a.lora"), -0.25));
        assert!(parse_spec("a.lora:bad").is_err());
    }

    #[test]
    fn distill_jsonl_alignment_and_kl_properties() {
        let raw = r#"
{"context": "Port is 47192.", "query": "Port?", "response": " 47192"}
{"query": "Host?", "response": " zephira"}
"#;
        let ex = parse_distill_jsonl(raw, Some("Host is zephira.")).unwrap();
        assert_eq!(ex.len(), 2);
        assert_eq!(ex[0].context, "Port is 47192.");
        assert_eq!(ex[1].context, "Host is zephira.");
        assert!(parse_distill_jsonl(raw, None).is_err());
        assert!(parse_distill_jsonl("not json", None).is_err());

        // Alignment check: query + response.
        let a1 = align_distill_tokens(&[1, 2], &[3, 4], &[5, 6, 7]).unwrap();
        assert_eq!(a1.teacher_tokens, vec![1, 2, 3, 4, 5, 6]);
        assert_eq!(a1.student_tokens, vec![3, 4, 5, 6]);
        assert_eq!(a1.start_pos, 1);
        assert_eq!(a1.target_tokens, vec![Some(5), Some(6), Some(7)]);

        // Alignment check: empty query (plain continuation mode).
        let a2 = align_distill_tokens(&[1, 2], &[], &[5, 6, 7]).unwrap();
        assert_eq!(a2.teacher_tokens, vec![1, 2, 5, 6]);
        assert_eq!(a2.student_tokens, vec![5, 6]);
        assert_eq!(a2.start_pos, 0);
        assert_eq!(a2.target_tokens, vec![Some(6), Some(7)]);

        // KL(p || p) == 0 when top_k covers the vocabulary, strictly > 0 when perturbed.
        let row = vec![1.0f32, 3.0, -0.5, 2.0, 0.0];
        let td = TeacherDist::from_logits(&row, 5, 1.0, Some(2)).unwrap();
        let sum_p: f32 = td.probs.iter().map(|&(_, p)| p).sum();
        assert!((sum_p - 1.0).abs() < 1e-6);
        let dt = DistillTarget {
            student_tokens: vec![10],
            start_pos: 0,
            dists: vec![td],
        };
        let self_kl = kl_divergence(std::slice::from_ref(&row), &dt, 1.0);
        assert!(self_kl < 1e-6, "expected ~0 self-KL, got {self_kl}");

        let shifted = vec![1.0f32, 0.5, -0.5, 2.5, 0.0];
        let shifted_kl = kl_divergence(std::slice::from_ref(&shifted), &dt, 1.0);
        assert!(shifted_kl > 0.1, "expected positive KL on shift, got {shifted_kl}");

        // Target token outside top-2 must still be included in teacher support, and self-KL == 0
        // even when top_k < vocab_size thanks to exact tail_prob accounting!
        let td_top2 = TeacherDist::from_logits(&row, 2, 1.0, Some(2)).unwrap();
        assert!(td_top2.probs.iter().any(|&(id, _)| id == 2));
        assert!(td_top2.tail_prob > 0.0);
        let dt_top2 = DistillTarget {
            student_tokens: vec![10],
            start_pos: 0,
            dists: vec![td_top2],
        };
        assert!(kl_divergence(std::slice::from_ref(&row), &dt_top2, 1.0) < 1e-6);
    }

    #[test]
    fn deconvolve_attn_conv_inverts_forward_convolution_exactly() {
        let mut rng = SplitMix64::new(303);
        let taps: Vec<f32> = (0..HIDDEN * 4).map(|_| rng.next_normal() * 0.15).collect();
        let seq_len = 8;
        let x_true: Vec<Vec<f32>> = (0..seq_len)
            .map(|_| (0..HIDDEN).map(|_| rng.next_normal()).collect())
            .collect();

        // Forward Convolution::next: y[t, c] = ((1 + w3) x[t] + w2 x[t-1] + w1 x[t-2] + w0 x[t-3]) / sqrt(5).
        let inv_sqrt5 = 1.0 / 5.0_f64.sqrt();
        let mut y = vec![vec![0.0f32; HIDDEN]; seq_len];
        for c in 0..HIDDEN {
            let (w0, w1, w2, w3) = (
                f64::from(taps[c * 4]),
                f64::from(taps[c * 4 + 1]),
                f64::from(taps[c * 4 + 2]),
                f64::from(taps[c * 4 + 3]),
            );
            for t in 0..seq_len {
                let mut sum = (1.0 + w3) * f64::from(x_true[t][c]);
                if t >= 1 {
                    sum += w2 * f64::from(x_true[t - 1][c]);
                }
                if t >= 2 {
                    sum += w1 * f64::from(x_true[t - 2][c]);
                }
                if t >= 3 {
                    sum += w0 * f64::from(x_true[t - 3][c]);
                }
                y[t][c] = (sum * inv_sqrt5) as f32;
            }
        }

        let x_rec = deconvolve_attn_conv(&y, &taps).unwrap();
        let mut max_err = 0.0f32;
        for (a, b) in x_true.iter().zip(&x_rec) {
            for (&u, &v) in a.iter().zip(b) {
                max_err = max_err.max((u - v).abs());
            }
        }
        assert!(max_err < 1e-2, "deconvolution error too large: {max_err}");
        assert_eq!(last_run_of_layer(0).unwrap(), 0);
        assert_eq!(last_run_of_layer(6).unwrap(), 30);
        assert_eq!(last_run_of_layer(23).unwrap(), 47);
    }

    #[test]
    fn closed_form_lora_matches_targets_and_suppresses_replay() {
        let mut rng = SplitMix64::new(404);
        let (rows, cols) = (Target::O.rows(), Target::O.cols());
        let x_task: Vec<Vec<f32>> = (0..4).map(|_| (0..cols).map(|_| rng.next_normal()).collect()).collect();
        let dy_task: Vec<Vec<f32>> = (0..4)
            .map(|_| (0..rows).map(|_| rng.next_normal() * 0.5).collect())
            .collect();
        let x_replay: Vec<Vec<f32>> = (0..6).map(|_| (0..cols).map(|_| rng.next_normal()).collect()).collect();

        let (pair, retained) = solve_closed_form_lora(&x_task, &dy_task, &x_replay, 4.0, 1e-4, 4, Target::O).unwrap();
        assert_eq!(pair.rank, 4);
        assert!(
            retained > 0.999,
            "rank-4 task span should retain ~100% energy: {retained}"
        );

        let mut targets = BTreeMap::new();
        targets.insert((23, Target::O), pair);
        let cart = Cartridge {
            rank: 4,
            alpha: 4.0,
            targets,
        };

        // Task vectors must reconstruct dy_task tightly.
        for (x, dy) in x_task.iter().zip(&dy_task) {
            let got = apply_cart(&cart, 23, Target::O, x);
            let err_sq: f64 = got.iter().zip(dy).map(|(&a, &b)| f64::from(a - b).powi(2)).sum();
            let ref_sq: f64 = dy.iter().map(|&b| f64::from(b).powi(2)).sum();
            assert!(
                (err_sq / ref_sq).sqrt() < 0.02,
                "task reconstruction error too high: {}",
                (err_sq / ref_sq).sqrt()
            );
        }
        // Replay vectors must stay near zero.
        for x in &x_replay {
            let got = apply_cart(&cart, 23, Target::O, x);
            let norm = got.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt();
            assert!(norm < 0.25, "replay suppression failed: ||dW x_rep|| = {norm}");
        }

        // Norm-capped adaptive ridge must strictly enforce ||dW||_F <= max_norm.
        let uncapped_norm = cart.targets[&(23, Target::O)].effective_frobenius(rows, cols, 1.0);
        let cap = uncapped_norm * 0.5;
        let (capped, _, eff_ridge) =
            solve_closed_form_lora_capped(&x_task, &dy_task, &x_replay, 4.0, 1e-4, Some(cap), 4, Target::O).unwrap();
        let capped_norm = capped.effective_frobenius(rows, cols, 1.0);
        assert!(
            capped_norm <= cap * 1.01 && capped_norm >= cap * 0.85,
            "capped norm {capped_norm} should sit tightly below {cap}"
        );
        assert!(eff_ridge > 1e-4, "expected adaptive ridge increase, got {eff_ridge}");
    }
}
