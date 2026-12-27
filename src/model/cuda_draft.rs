//! The draft model with CUDA. `draft.rs` is the Metal version, and `docs/NOTES.md` says how it works.
//!
//! Neutrino-2 checks all guesses, so mistakes here cost time but can't change replies. Unlike the Metal version, this
//! also picks tokens on the GPU, as copying all scores takes longer than computing them if there are few PCIe lanes.

use super::*;
use crate::chat::END_OF_REPLY;

const DRAFT_LAYERS: usize = 3;
const INNER: usize = 9216;
/// How far back each layer sees, and how many tokens it stores. That leaves room for a batch, for guesses, and for
/// going back a little.
const DRAFT_WINDOWS: [usize; DRAFT_LAYERS] = [1024, 8192, 1024];
const DRAFT_RINGS: [usize; DRAFT_LAYERS] = [2048, 9216, 2048];
/// Warps that share the attention, for each key and value head.
const DRAFT_SPLITS: usize = 32;
/// Layer runs that end a pass. The draft model sees their states, and the final one.
const TAPS: [usize; 3] = [17, 29, 41];
/// Tokens it can guess: as many as the output layer's first tier has, then the special ones.
const DRAFT_ROWS: usize = 32768;

// Parameter blocks, matching the structs in cherrin.cu.

#[repr(C)]
struct DraftFuse {
    taps: [Address; 4],
    tap_norms: [Address; 4],
    weights: Address,
    norms: [Address; 4],
    outs: [Address; 4],
}

#[repr(C)]
struct DraftBegin {
    embedding: Address,
    from: Address,
    norm: Address,
    gate: Address,
    bias: Address,
    state: Address,
}

#[repr(C)]
struct DraftNorm {
    x: Address,
    add: Address,
    norm: Address,
    out: Address,
}

#[repr(C)]
struct DraftHeads {
    x: Address,
    values: Address,
    norm: Address,
    frequencies: Address,
    out: Address,
    keys: Address,
    position: u32,
    capacity: u32,
}

#[repr(C)]
struct DraftAttend {
    q: Address,
    keys: Address,
    sums: Address,
    scores: Address,
    out: Address,
    capacity: u32,
    first: u32,
    position: u32,
    splits: u32,
}

#[repr(C)]
struct DraftActivate {
    gate: Address,
    up: Address,
    out: Address,
}

#[repr(C)]
struct DraftPick {
    scores: Address,
    out: Address,
    count: u32,
    unused: u32,
}

/// A matrix, and where its scales are.
type Scaled<'a> = (Matrix<'a>, Address);

struct DraftLayer<'a> {
    q: Scaled<'a>,
    /// Keys and values, for the draft model's own tokens and for those Neutrino-2 has read.
    kv: [Scaled<'a>; 2],
    kv_read: [Scaled<'a>; 2],
    o: Scaled<'a>,
    gate: Scaled<'a>,
    up: Scaled<'a>,
    down: Scaled<'a>,
    in_norm: Address,
    post_norm: Address,
    q_norm: Address,
    k_norm: Address,
    k_norm_read: Address,
}

pub(super) struct Draft<'a> {
    layers: Vec<DraftLayer<'a>>,
    tap_norms: [Address; 4],
    fuse: Address,
    fuse_norms: [Address; 4],
    norm: Address,
    frequencies: Address,
    step_bias: Address,
    gate_read: Address,
    gate_own: Address,
    own_norm: Address,
    /// The token of each candidate in `draft_pick`.
    tokens: Vec<u32>,
    /// Optional NF4-packed 32K draft head `(payload, scales, padded_rows)` for Majorana-1.
    majorana_head: Option<(Buffer, Buffer, usize)>,
    at: DraftLayout,
    kernels: DraftKernels,
}

/// Positions in the activations.
struct DraftLayout {
    /// The final state of every token of a batch.
    last: u32,
    rotated_last: u32,
    /// Mixes of Neutrino-2's states, for each layer and for the input.
    mixes: [u32; 4],
    kv: [[u32; 2]; DRAFT_LAYERS],
    embedding: u32,
    state: u32,
    normed: u32,
    rotated: u32,
    q: u32,
    sums: u32,
    scores: u32,
    attended: u32,
    out: u32,
    gate: u32,
    up: u32,
    inner: u32,
    rows: u32,
    picked: u32,
}

struct DraftKernels {
    fuse: Kernel,
    begin: Kernel,
    norm: Kernel,
    query: Kernel,
    store: Kernel,
    attend: Kernel,
    attended: Kernel,
    activate: Kernel,
    pick: Kernel,
    rotate: Kernel,
}

/// What the draft model remembers of a session.
pub(super) struct DraftSession {
    cache: Buffer,
    /// It knows tokens from here on.
    start: usize,
    /// End of what was ever written, which says what is left of older tokens.
    written: usize,
    /// Which token of the last batch is the latest, if its state is still there.
    latest: Option<usize>,
}

impl DraftSession {
    /// Continue from another position, where Neutrino-2's states aren't known. With `keep`, what's known about
    /// earlier tokens is still right.
    pub(super) fn jump(&mut self, position: usize, keep: bool) {
        self.latest = None;
        if keep {
            self.start = self.start.min(position);
        } else {
            (self.start, self.written) = (position, position);
        }
    }

    pub(super) fn undo(&mut self, count: usize) {
        self.latest = self.latest.and_then(|n| n.checked_sub(count));
    }

    /// Where a layer's keys are. Its values follow.
    fn keys(&self, layer: usize) -> Address {
        self.cache.address() + (DRAFT_RINGS[..layer].iter().sum::<usize>() * KV_DIM * 4) as u64
    }
}

impl<'a> Draft<'a> {
    pub(super) fn new(
        gpu: &Gpu,
        c: &'a Container,
        source: &Source,
        w: &mut Weights,
        layout: &mut Layout,
    ) -> Result<Self> {
        ensure!(
            c.header.format == DRAFT_FORMAT,
            "this isn't a draft model, but {:?}",
            c.header.format
        );
        let mut add = |name: &str, len: usize| -> Result<Address> {
            let x = c.floats(name)?;
            ensure!(x.len() == len, "{name} has {} values instead of {len}", x.len());
            Ok(w.add(&x))
        };
        let mut layers = Vec::new();
        for i in 0..DRAFT_LAYERS {
            let mut matrix = |name: &str, rows: usize, cols: usize| -> Result<Scaled<'a>> {
                let (pay, sc) = (format!("E{i}.{name}.pay"), format!("E{i}.{name}.sc"));
                let m = Matrix::grouped(c.tensor(&pay)?.1, c.floats(&sc)?, rows, cols, Format::Nf4)?;
                let scales = add(&sc, m.scales().len())?;
                Ok((m, scales))
            };
            layers.push(DraftLayer {
                q: matrix("attn.q_proj", Q_DIM, HIDDEN)?,
                kv: [
                    matrix("attn.k_proj", KV_DIM, HIDDEN)?,
                    matrix("attn.v_proj", KV_DIM, HIDDEN)?,
                ],
                kv_read: [
                    matrix("attn.k_proj_ctx", KV_DIM, HIDDEN)?,
                    matrix("attn.v_proj_ctx", KV_DIM, HIDDEN)?,
                ],
                o: matrix("attn.o_proj", HIDDEN, Q_DIM)?,
                gate: matrix("mlp.gate_proj", INNER, HIDDEN)?,
                up: matrix("mlp.up_proj", INNER, HIDDEN)?,
                down: matrix("mlp.down_proj", HIDDEN, INNER)?,
                in_norm: add(&format!("E{i}.in_norm"), HIDDEN)?,
                post_norm: add(&format!("E{i}.post_norm"), HIDDEN)?,
                q_norm: add(&format!("E{i}.q_norm"), HEAD_DIM)?,
                k_norm: add(&format!("E{i}.k_norm"), HEAD_DIM)?,
                k_norm_read: add(&format!("E{i}.k_norm_ctx"), HEAD_DIM)?,
            });
        }
        let tap_norms = [
            add("tap_norm.0", HIDDEN)?,
            add("tap_norm.1", HIDDEN)?,
            add("tap_norm.2", HIDDEN)?,
            add("tap_norm.3", HIDDEN)?,
        ];
        let fuse_norms = [
            add("E0.dflare_norm", HIDDEN)?,
            add("E1.dflare_norm", HIDDEN)?,
            add("E2.dflare_norm", HIDDEN)?,
            add("input_dflare_norm", HIDDEN)?,
        ];
        let (fuse, norm) = (add("fuse_ch_weight", 16 * HIDDEN)?, add("norm.weight", HIDDEN)?);
        let (step_bias, own_norm) = (add("step_bias", HIDDEN)?, add("rec_norm", HIDDEN)?);
        let (gate_read, gate_own) = (add("gate_tgt", HIDDEN)?, add("gate_rec", HIDDEN)?);
        let half = HEAD_DIM / 2;
        let frequencies: Vec<f32> = (0..half).map(|i| 1e6f32.powf(-(i as f32) / half as f32)).collect();

        // For Neutrino-2, the draft model scores tier 0 plus special tokens directly.
        // For Majorana-1, pack the 32,826 draft vocab_ids rows into a compact 38 MB NF4 head once at startup.
        let (tokens, majorana_head, score_rows) = match source {
            Source::Neutrino(model) => {
                let head = &model.head;
                ensure!(head.tiers[0].rows() == DRAFT_ROWS, "unexpected output layer");
                let n_special = head.special.len() / HIDDEN;
                let special = head.row_of_token.len() - n_special;
                let mut tokens = vec![0; DRAFT_ROWS + n_special];
                for (token, &row) in head.row_of_token.iter().enumerate() {
                    let row = row as usize;
                    if row < DRAFT_ROWS {
                        tokens[row] = token as u32;
                    } else if row >= special {
                        tokens[DRAFT_ROWS + row - special] = token as u32;
                    }
                }
                let theirs = c.u32s("vocab_ids")?;
                ensure!(
                    super::compatible_draft_vocab(tokens.len(), &theirs, head.row_of_token.len()),
                    "the draft model is for another output layer"
                );
                let len = tokens.len();
                (tokens, None, len)
            }
            Source::Majorana(model) => {
                let tokens = c.u32s("vocab_ids")?;
                let (payload, scales, padded_rows) = model.head.pack_draft_nf4(&tokens, &model.lut)?;
                let head_buf = (gpu.upload(&payload)?, gpu.upload(&scales)?, padded_rows);
                (tokens, Some(head_buf), padded_rows)
            }
        };

        Ok(Self {
            layers,
            tap_norms,
            fuse,
            fuse_norms,
            norm,
            frequencies: w.add(&frequencies),
            step_bias,
            gate_read,
            gate_own,
            own_norm,
            at: DraftLayout::new(layout, score_rows),
            majorana_head,
            tokens,
            kernels: DraftKernels {
                fuse: gpu.kernel("draft_fuse")?,
                begin: gpu.kernel("draft_begin")?,
                norm: gpu.kernel("draft_norm")?,
                query: gpu.kernel("draft_query")?,
                store: gpu.kernel("draft_store")?,
                attend: gpu.kernel("draft_attend")?,
                attended: gpu.kernel("draft_attended")?,
                activate: gpu.kernel("draft_activate")?,
                pick: gpu.kernel("draft_pick")?,
                rotate: gpu.kernel("rotate_state")?,
            },
        })
    }

    pub(super) fn session(&self, gpu: &Gpu) -> Result<DraftSession> {
        Ok(DraftSession {
            cache: gpu.allocate(DRAFT_RINGS.iter().sum::<usize>() * KV_DIM * 4)?,
            start: 0,
            written: 0,
            latest: None,
        })
    }
}

impl DraftLayout {
    /// Add the draft model's activations to Neutrino-2's.
    fn new(layout: &mut Layout, rows: usize) -> Self {
        let mut space = Space(layout.floats);
        let out = Self {
            last: space.take(MAX_BATCH * HIDDEN),
            rotated_last: space.take(MAX_BATCH * HIDDEN),
            mixes: [0; 4].map(|_| space.take(MAX_BATCH * HIDDEN)),
            kv: [[0; 2]; DRAFT_LAYERS].map(|kv| kv.map(|_| space.take(MAX_BATCH * KV_DIM))),
            embedding: space.take(HIDDEN),
            state: space.take(HIDDEN),
            normed: space.take(HIDDEN),
            rotated: space.take(HIDDEN),
            q: space.take(Q_DIM),
            sums: space.take(DRAFT_SPLITS * Q_DIM),
            scores: space.take(DRAFT_SPLITS * HEADS * 2),
            attended: space.take(Q_DIM),
            out: space.take(HIDDEN),
            gate: space.take(INNER),
            up: space.take(INNER),
            inner: space.take(INNER),
            rows: space.take(rows),
            picked: space.take(2),
        };
        layout.floats = space.0;
        out
    }
}

impl GpuModel<'_> {
    /// Let the draft model see a batch that Neutrino-2 reads, once its layers are done.
    pub(super) fn launch_draft_read(&self, session: &GpuSession, states: &[u32], tokens: usize) -> Result<()> {
        let (Some(draft), Some(own)) = (&self.draft, &session.draft) else {
            return Ok(());
        };
        let at = &draft.at;
        self.launch_final(session, states, 0, tokens, at.last, at.rotated_last)?;
        let hidden = TAPS.map(|run| session.at(self.layout.hidden[run]));
        let fuse = DraftFuse {
            taps: [hidden[0], hidden[1], hidden[2], session.at(at.last)],
            tap_norms: draft.tap_norms,
            weights: draft.fuse,
            norms: draft.fuse_norms,
            outs: at.mixes.map(|mix| session.at(mix)),
        };
        self.launch(draft.kernels.fuse, &fuse, (tokens, 1, 1), THREADS)?;
        let mut jobs = Vec::new();
        for (i, layer) in draft.layers.iter().enumerate() {
            for ((m, scales), out) in layer.kv_read.iter().zip(at.kv[i]) {
                let x = session.at(at.mixes[i]);
                jobs.push(self.multiplier.job(m, x, *scales, session.at(out))?);
            }
        }
        self.launch_products(Table::Vocab, &jobs, tokens)?;
        for (i, layer) in draft.layers.iter().enumerate() {
            self.launch_draft_store(session, draft, own, i, layer.k_norm_read, session.position, tokens)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_draft_store(
        &self,
        session: &GpuSession,
        draft: &Draft,
        own: &DraftSession,
        i: usize,
        norm: Address,
        position: usize,
        tokens: usize,
    ) -> Result<()> {
        let store = DraftHeads {
            x: session.at(draft.at.kv[i][0]),
            values: session.at(draft.at.kv[i][1]),
            norm,
            frequencies: draft.frequencies,
            out: 0,
            keys: own.keys(i),
            position: position as u32,
            capacity: DRAFT_RINGS[i] as u32,
        };
        self.launch(draft.kernels.store, &store, (KV_HEADS / WARPS, tokens, 1), MUL_THREADS)
    }

    /// Guess up to `most` tokens after `token`, which comes next but hasn't been read yet. Stops when the guesses
    /// are together less likely than `sure`. Returns nothing if there's no draft model, or it lacks the latest state.
    pub fn draft(&self, session: &mut GpuSession, token: u32, most: usize, sure: f32) -> Result<Option<Vec<u32>>> {
        let Some(draft) = &self.draft else {
            return Ok(None);
        };
        let Some(latest) = session.draft.as_ref().and_then(|own| own.latest) else {
            return Ok(None);
        };
        let (mut out, mut token, mut chance) = (Vec::new(), token, 1.0);
        while out.len() < most {
            let embedding = match self.model {
                Source::Neutrino(model) => {
                    let embedding = model.embedding.get(token, &model.vocab_codebook)?;
                    weighted_norm(&embedding, &model.embed_norm)
                }
                Source::Majorana(model) => {
                    let embedding = model.embedding.get(token)?;
                    weighted_norm(&embedding, &model.embed_norm)
                }
            };
            session.activations.write(draft.at.embedding as usize * 4, &embedding)?;
            // Neutrino-2's states for the latest token, or later the draft model's own one.
            let first = out.is_empty();
            let begin = DraftBegin {
                embedding: session.at(draft.at.embedding),
                from: session.at(if first {
                    draft.at.mixes[3] + (latest * HIDDEN) as u32
                } else {
                    draft.at.state
                }),
                norm: if first { 0 } else { draft.own_norm },
                gate: if first { draft.gate_read } else { draft.gate_own },
                bias: draft.step_bias,
                state: session.at(draft.at.state),
            };
            self.launch(draft.kernels.begin, &begin, (1, 1, 1), THREADS)?;
            let position = session.position + out.len();
            let own = session.draft.as_mut().context("no draft session")?;
            own.written = own.written.max(position + 1);
            self.launch_draft_step(session, draft, position)?;
            let mut picked = [0u32; 2];
            session
                .activations
                .read_into(draft.at.picked as usize * 4, &mut picked)?;
            let next = *draft.tokens.get(picked[0] as usize).context("no such draft token")?;
            chance *= f32::from_bits(picked[1]);
            // A reply's end is never read, so don't guess it.
            if chance < sure || chance.is_nan() || next == END_OF_REPLY {
                break;
            }
            out.push(next);
            token = next;
        }
        Ok(Some(out))
    }

    fn launch_draft_step(&self, session: &GpuSession, draft: &Draft, position: usize) -> Result<()> {
        let own = session.draft.as_ref().context("no draft session")?;
        let (at, k) = (&draft.at, &draft.kernels);
        let on_gpu = |position: u32| session.at(position);
        let job = |(m, scales): &Scaled, x: u32, out: u32| self.multiplier.job(m, on_gpu(x), *scales, on_gpu(out));
        let norm = |norm: Address, adds: bool| {
            let params = DraftNorm {
                x: on_gpu(at.state),
                add: if adds { on_gpu(at.out) } else { 0 },
                norm,
                out: on_gpu(at.normed),
            };
            self.launch(k.norm, &params, (1, 1, 1), THREADS)
        };
        for (i, layer) in draft.layers.iter().enumerate() {
            norm(layer.in_norm, i > 0)?;
            let jobs = [
                job(&layer.q, at.normed, at.q)?,
                job(&layer.kv[0], at.normed, at.kv[i][0])?,
                job(&layer.kv[1], at.normed, at.kv[i][1])?,
            ];
            self.launch_products(Table::Vocab, &jobs, 1)?;
            let query = DraftHeads {
                x: on_gpu(at.q),
                values: 0,
                norm: layer.q_norm,
                frequencies: draft.frequencies,
                out: on_gpu(at.q),
                keys: 0,
                position: position as u32,
                capacity: 0,
            };
            self.launch(k.query, &query, (HEADS / WARPS, 1, 1), MUL_THREADS)?;
            self.launch_draft_store(session, draft, own, i, layer.k_norm, position, 1)?;
            // Later tokens may have replaced some, before going back to here.
            let first = position
                .saturating_sub(DRAFT_WINDOWS[i])
                .max(own.start)
                .max((own.written.max(position + 1)).saturating_sub(DRAFT_RINGS[i]));
            let attend = DraftAttend {
                q: on_gpu(at.q),
                keys: own.keys(i),
                sums: on_gpu(at.sums),
                scores: on_gpu(at.scores),
                out: on_gpu(at.attended),
                capacity: DRAFT_RINGS[i] as u32,
                first: first as u32,
                position: position as u32,
                splits: DRAFT_SPLITS as u32,
            };
            self.launch(k.attend, &attend, (KV_HEADS * DRAFT_SPLITS / WARPS, 1, 1), MUL_THREADS)?;
            self.launch(k.attended, &attend, (Q_DIM / THREADS, 1, 1), THREADS)?;
            self.launch_products(Table::Vocab, &[job(&layer.o, at.attended, at.out)?], 1)?;
            norm(layer.post_norm, true)?;
            let jobs = [job(&layer.gate, at.normed, at.gate)?, job(&layer.up, at.normed, at.up)?];
            self.launch_products(Table::Vocab, &jobs, 1)?;
            let activate = DraftActivate {
                gate: on_gpu(at.gate),
                up: on_gpu(at.up),
                out: on_gpu(at.inner),
            };
            self.launch(k.activate, &activate, (INNER / THREADS, 1, 1), THREADS)?;
            self.launch_products(Table::Vocab, &[job(&layer.down, at.inner, at.out)?], 1)?;
        }
        norm(draft.norm, true)?;
        if let Some((payload, scales, padded_rows)) = &draft.majorana_head {
            let head_job = Job::nf4(
                payload.address(),
                on_gpu(at.normed),
                scales.address(),
                on_gpu(at.rows),
                *padded_rows,
                HIDDEN,
            );
            self.launch_products(Table::Vocab, &[head_job], 1)?;
        } else {
            let special = draft.tokens.len() - DRAFT_ROWS;
            let rotate = Rotate {
                input: on_gpu(at.normed),
                rotation: self.head_rotation,
                rotated: on_gpu(at.rotated),
            };
            self.launch(k.rotate, &rotate, (1, 1, 1), THREADS)?;
            let head = &self.neutrino_model().head.tiers[0];
            let jobs = [
                self.multiplier
                    .job(head, on_gpu(at.rotated), self.head_scales[0], on_gpu(at.rows))?,
                Job::dense(
                    self.special,
                    on_gpu(at.normed),
                    HIDDEN,
                    on_gpu(at.rows + DRAFT_ROWS as u32),
                    special,
                ),
            ];
            self.launch_products(Table::Vocab, &jobs, 1)?;
        }
        let pick = DraftPick {
            scores: on_gpu(at.rows),
            out: on_gpu(at.picked),
            count: draft.tokens.len() as u32,
            unused: 0,
        };
        self.launch(k.pick, &pick, (1, 1, 1), THREADS)
    }

    /// Tell the draft model that a batch was read.
    pub(super) fn draft_read(&self, own: &mut DraftSession, position: usize, tokens: usize) {
        own.written = own.written.max(position + tokens);
        own.latest = Some(tokens - 1);
    }
}
