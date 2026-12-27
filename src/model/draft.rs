//! The draft model: three small layers that guess what comes next from Neutrino-2's own states.
//!
//! How its parts connect isn't documented. `docs/NOTES.md` says what was found out. Neutrino-2 checks all
//! guesses, so mistakes here cost time but can't change replies. That's also why this state isn't saved.

use super::*;
use crate::{chat::END_OF_REPLY, grouped::Format};

const DRAFT_LAYERS: usize = 3;
const INNER: usize = 9216;
/// How far back each layer sees, and how many tokens it stores. That leaves room for a batch, for guesses, and for
/// going back a little.
const DRAFT_WINDOWS: [usize; DRAFT_LAYERS] = [1024, 8192, 1024];
const DRAFT_RINGS: [usize; DRAFT_LAYERS] = [2048, 9216, 2048];
/// SIMD groups that share the attention, for each key and value head.
const DRAFT_SPLITS: usize = 16;
/// Layer runs that end a pass. The draft model sees their states, and the final one.
const TAPS: [usize; 3] = [17, 29, 41];
/// Tokens it can guess: as many as the output layer's first tier has, then the special ones.
const DRAFT_ROWS: usize = 32768;

#[repr(C)]
struct DraftFuse {
    taps: [u32; 4],
    tap_norms: [u32; 4],
    weights: u32,
    norms: [u32; 4],
    layers: [u32; DRAFT_LAYERS],
    input: u32,
}

#[repr(C)]
struct DraftNorm {
    x: u32,
    add: u32,
    adds: u32,
    norm: u32,
    out: u32,
    rotated: u32,
}

#[repr(C)]
struct DraftHeads {
    x: u32,
    values: u32,
    norm: u32,
    frequencies: u32,
    position: u32,
    heads: u32,
    out: u32,
    cache: u32,
    capacity: u32,
}

#[repr(C)]
struct DraftAttend {
    q: u32,
    cache: u32,
    capacity: u32,
    first: u32,
    position: u32,
    splits: u32,
    sums: u32,
    scores: u32,
    out: u32,
}

#[repr(C)]
struct DraftActivate {
    gate: u32,
    up: u32,
    out: u32,
}

#[repr(C)]
struct DraftPick {
    scores: u32,
    out: u32,
    count: u32,
    unused: u32,
}

/// A matrix, and where its scales are.
type Scaled<'a> = (Matrix<'a>, u32);

struct DraftLayer<'a> {
    q: Scaled<'a>,
    /// Keys and values, for the draft model's own tokens and for those Neutrino-2 has read.
    kv: [Scaled<'a>; 2],
    kv_read: [Scaled<'a>; 2],
    o: Scaled<'a>,
    gate: Scaled<'a>,
    up: Scaled<'a>,
    down: Scaled<'a>,
    in_norm: u32,
    post_norm: u32,
    q_norm: u32,
    k_norm: u32,
    k_norm_read: u32,
}

pub(super) struct Draft<'a> {
    layers: Vec<DraftLayer<'a>>,
    tap_norms: [u32; 4],
    fuse: u32,
    fuse_norms: [u32; 4],
    norm: u32,
    frequencies: u32,
    step_bias: Vec<f32>,
    gate_read: Vec<f32>,
    gate_own: Vec<f32>,
    own_norm: Vec<f32>,
    /// The token of each output candidate.
    tokens: Vec<u32>,
    /// Optional NF4-packed 32K draft head `(payload, scales_offset, padded_rows)` for Majorana-1.
    majorana_head: Option<(Buffer, u32, usize)>,
    at: DraftLayout,
    pipelines: DraftPipelines,
}

/// Positions in the activation buffers.
struct DraftLayout {
    /// The final state of every token of a batch.
    last: u32,
    input: u32,
    kv: [[u32; 2]; DRAFT_LAYERS],
    state: u32,
    q: u32,
    sums: u32,
    scores: u32,
    out: u32,
    gate: u32,
    up: u32,
    rows: u32,
    picked: u32,
    rotated_layers: [u32; DRAFT_LAYERS],
    rotated_last: u32,
    rotated_state: u32,
    rotated_o: u32,
    rotated_inner: u32,
}

struct DraftPipelines {
    fuse: Pipeline,
    norm: Pipeline,
    query: Pipeline,
    store: Pipeline,
    attend: Pipeline,
    attended: Pipeline,
    activate: Pipeline,
    pick: Pipeline,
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
}

/// Start of a layer's keys and values in the draft model's cache, in f16 values.
fn draft_cache_at(layer: usize) -> usize {
    DRAFT_RINGS[..layer].iter().sum::<usize>() * KV_DIM * 2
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
        let floats = |name: &str, len: usize| -> Result<Vec<f32>> {
            let x = c.floats(name)?;
            ensure!(x.len() == len, "{name} has {} values instead of {len}", x.len());
            Ok(x)
        };
        let mut layers = Vec::new();
        for i in 0..DRAFT_LAYERS {
            let mut matrix = |name: &str, rows: usize, cols: usize| -> Result<Scaled<'a>> {
                let (pay, sc) = (format!("E{i}.{name}.pay"), format!("E{i}.{name}.sc"));
                let m = Matrix::grouped(c.tensor(&pay)?.1, c.floats(&sc)?, rows, cols, Format::Nf4)?;
                let scales = w.float(m.scales());
                Ok((m, scales))
            };
            let layer = DraftLayer {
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
                in_norm: 0,
                post_norm: 0,
                q_norm: 0,
                k_norm: 0,
                k_norm_read: 0,
            };
            layers.push(DraftLayer {
                in_norm: w.float(&floats(&format!("E{i}.in_norm"), HIDDEN)?),
                post_norm: w.float(&floats(&format!("E{i}.post_norm"), HIDDEN)?),
                q_norm: w.float(&floats(&format!("E{i}.q_norm"), HEAD_DIM)?),
                k_norm: w.float(&floats(&format!("E{i}.k_norm"), HEAD_DIM)?),
                k_norm_read: w.float(&floats(&format!("E{i}.k_norm_ctx"), HEAD_DIM)?),
                ..layer
            });
        }
        let mut norm = |name: &str| anyhow::Ok(w.float(&floats(name, HIDDEN)?));
        let tap_norms = [
            norm("tap_norm.0")?,
            norm("tap_norm.1")?,
            norm("tap_norm.2")?,
            norm("tap_norm.3")?,
        ];
        let fuse_norms = [
            norm("E0.dflare_norm")?,
            norm("E1.dflare_norm")?,
            norm("E2.dflare_norm")?,
            norm("input_dflare_norm")?,
        ];
        let half = HEAD_DIM / 2;
        let frequencies: Vec<f32> = (0..half).map(|i| 1e6f32.powf(-(i as f32) / half as f32)).collect();

        // For Neutrino-2, the draft model scores tier 0 plus special tokens directly.
        // For Majorana-1, pack the 32,826 draft vocab_ids rows into a compact 38 MB NF4 head once at startup.
        let (tokens, majorana_head, score_rows) = match source {
            Source::Neutrino(model) => {
                let head = &model.head;
                ensure!(head.tiers[0].rows() == DRAFT_ROWS, "unexpected output layer");
                let special = head.row_of_token.len() - head.special.len() / HIDDEN;
                let mut tokens = vec![0; DRAFT_ROWS + head.special.len() / HIDDEN];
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
                let total_rows = tokens.len();
                (tokens, None, total_rows)
            }
            Source::Majorana(model) => {
                let tokens = c.u32s("vocab_ids")?;
                let (payload, scales, padded_rows) = model.head.pack_draft_nf4(&tokens, &model.lut)?;
                let head = (gpu.upload(&payload)?, w.float(&scales), padded_rows);
                (tokens, Some(head), padded_rows)
            }
        };

        let build = |name: &str| gpu.pipeline(name, 0, 0, 1);
        Ok(Self {
            layers,
            tap_norms,
            fuse: w.float(&floats("fuse_ch_weight", 16 * HIDDEN)?),
            fuse_norms,
            norm: w.float(&floats("norm.weight", HIDDEN)?),
            frequencies: w.float(&frequencies),
            step_bias: floats("step_bias", HIDDEN)?,
            gate_read: floats("gate_tgt", HIDDEN)?,
            gate_own: floats("gate_rec", HIDDEN)?,
            own_norm: floats("rec_norm", HIDDEN)?,
            tokens,
            majorana_head,
            at: DraftLayout::new(layout, score_rows),
            pipelines: DraftPipelines {
                fuse: build("draft_fuse")?,
                norm: build("draft_norm")?,
                query: build("draft_query")?,
                store: build("draft_store")?,
                attend: build("draft_attend")?,
                attended: build("draft_attended")?,
                activate: build("draft_activate")?,
                pick: build("draft_pick")?,
            },
        })
    }

    pub(super) fn session(&self, gpu: &Gpu) -> Result<DraftSession> {
        let bytes = draft_cache_at(DRAFT_LAYERS) * 2;
        let cache = gpu
            .device
            .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared);
        Ok(DraftSession {
            cache: cache.context("GPU allocation failed")?,
            start: 0,
            written: 0,
            latest: None,
        })
    }
}

impl DraftLayout {
    /// Add the draft model's activations to Neutrino-2's.
    fn new(layout: &mut Layout, trellis_rows: usize) -> Self {
        let (mut f, mut h) = (Space(layout.floats), Space(layout.halves));
        let out = Self {
            last: f.take(MAX_BATCH * HIDDEN),
            input: f.take(MAX_BATCH * HIDDEN),
            kv: [[0; 2]; DRAFT_LAYERS].map(|kv| kv.map(|_| f.take(MAX_BATCH * KV_DIM))),
            state: f.take(HIDDEN),
            q: f.take(Q_DIM),
            sums: f.take(DRAFT_SPLITS * Q_DIM),
            scores: f.take(DRAFT_SPLITS * HEADS * 2),
            out: f.take(HIDDEN),
            gate: f.take(INNER),
            up: f.take(INNER),
            rows: f.take(trellis_rows),
            picked: f.take(2),
            rotated_layers: [0; DRAFT_LAYERS].map(|_| h.take(MAX_BATCH * HIDDEN)),
            rotated_last: h.take(MAX_BATCH * HIDDEN),
            rotated_state: h.take(HIDDEN),
            rotated_o: h.take(Q_DIM),
            rotated_inner: h.take(INNER),
        };
        (layout.floats, layout.halves) = (f.0, h.0);
        out
    }
}

impl GpuModel<'_> {
    /// Let the draft model see a batch that Neutrino-2 reads, once its layers are done.
    pub(super) fn encode_draft_read(
        &self,
        encoder: &Encoder,
        session: &GpuSession,
        states: &[u32],
        tokens: usize,
    ) -> Result<()> {
        let (Some(draft), Some(own)) = (&self.draft, &session.draft) else {
            return Ok(());
        };
        let (at, p) = (&draft.at, &draft.pipelines);
        self.encode_final(encoder, states, 0, tokens, at.last, at.rotated_last);
        barrier(encoder);
        let hidden = TAPS.map(|run| self.layout.hidden[run]);
        let fuse = DraftFuse {
            taps: [hidden[0], hidden[1], hidden[2], at.last],
            tap_norms: draft.tap_norms,
            weights: draft.fuse,
            norms: draft.fuse_norms,
            layers: at.rotated_layers,
            input: at.input,
        };
        dispatch(encoder, &p.fuse, &fuse, (tokens, 1), THREADS);
        barrier(encoder);
        for (i, layer) in draft.layers.iter().enumerate() {
            // All layers' keys and values are multiplied at the same time.
            let together = DRAFT_LAYERS * 2 * KV_DIM / LANES;
            for ((m, scales), out) in layer.kv_read.iter().zip(at.kv[i]) {
                let x = at.rotated_layers[i];
                let shares = shares(together, tokens);
                self.encode_mul(encoder, session, m, Table::Vocab, x, tokens, *scales, out, shares)?;
            }
        }
        barrier(encoder);
        // SAFETY: the buffer outlives the command buffer. Nothing encoded after this uses Neutrino-2's cache.
        unsafe { encoder.setBuffer_offset_atIndex(Some(&own.cache), 0, 12) };
        for (i, layer) in draft.layers.iter().enumerate() {
            self.encode_draft_store(encoder, draft, i, layer.k_norm_read, session.position, tokens);
        }
        Ok(())
    }

    fn encode_draft_store(
        &self,
        encoder: &Encoder,
        draft: &Draft,
        i: usize,
        norm: u32,
        position: usize,
        tokens: usize,
    ) {
        let store = DraftHeads {
            x: draft.at.kv[i][0],
            values: draft.at.kv[i][1],
            norm,
            frequencies: draft.frequencies,
            position: position as u32,
            heads: KV_HEADS as u32,
            out: 0,
            cache: draft_cache_at(i) as u32,
            capacity: DRAFT_RINGS[i] as u32,
        };
        dispatch(encoder, &draft.pipelines.store, &store, (KV_HEADS, tokens), LANES);
    }

    /// Guess up to `most` tokens after `token`, which comes next but hasn't been read yet. Stops when the guesses
    /// are together less likely than `sure`. Returns nothing if there's no draft model, or it lacks the latest state.
    pub fn draft(&self, session: &mut GpuSession, token: u32, most: usize, sure: f32) -> Result<Option<Vec<u32>>> {
        let (Some(draft), Some(own)) = (&self.draft, &session.draft) else {
            return Ok(None);
        };
        let Some(latest) = own.latest else {
            return Ok(None);
        };
        // Neutrino-2's states for the latest token, or later the draft model's own one.
        let mut from = self.read(session, draft.at.input + (latest * HIDDEN) as u32, HIDDEN);
        from.iter_mut().zip(&draft.gate_read).for_each(|(x, g)| *x *= g);
        let (mut out, mut token, mut chance) = (Vec::new(), token, 1.0);
        while out.len() < most {
            let mut state = match self.model {
                Source::Neutrino(model) => {
                    let embedding = model.embedding.get(token, &model.vocab_codebook)?;
                    weighted_norm(&embedding, &model.embed_norm)
                }
                Source::Majorana(model) => {
                    let embedding = model.embedding.get(token)?;
                    weighted_norm(&embedding, &model.embed_norm)
                }
            };
            for ((x, from), bias) in state.iter_mut().zip(&from).zip(&draft.step_bias) {
                *x += from + bias;
            }
            // SAFETY: the GPU is idle between steps, and the layout reserves room for a state.
            unsafe {
                let to = session
                    .activations
                    .contents()
                    .cast::<f32>()
                    .add(draft.at.state as usize);
                to.copy_from_nonoverlapping(NonNull::from(&state[..]).cast(), HIDDEN);
            }
            let position = session.position + out.len();
            self.run(session, |encoder| {
                self.encode_draft_step(encoder, session, draft, position)
            })?;
            let own = session.draft.as_mut().context("no draft session")?;
            own.written = own.written.max(position + 1);
            let (next, probability) = self.draft_pick(session, draft);
            chance *= probability;
            // A reply's end is never read, so don't guess it.
            if chance < sure || next == END_OF_REPLY {
                break;
            }
            out.push(next);
            token = next;
            from = weighted_norm(&self.read(session, draft.at.state, HIDDEN), &draft.own_norm);
            from.iter_mut().zip(&draft.gate_own).for_each(|(x, g)| *x *= g);
        }
        Ok(Some(out))
    }

    /// The most likely token, and its probability among those the draft model knows.
    fn draft_pick(&self, session: &GpuSession, draft: &Draft) -> (u32, f32) {
        // SAFETY: the GPU is idle after `run`, and `draft.at.picked` holds 2 u32 words `(best_row, prob_bits)`.
        let picked = unsafe {
            let ptr = session
                .activations
                .contents()
                .cast::<u32>()
                .add(draft.at.picked as usize)
                .as_ptr();
            [*ptr, *ptr.add(1)]
        };
        (draft.tokens[picked[0] as usize], f32::from_bits(picked[1]))
    }

    fn encode_draft_step(&self, encoder: &Encoder, session: &GpuSession, draft: &Draft, position: usize) -> Result<()> {
        let own = session.draft.as_ref().context("no draft session")?;
        let (at, p) = (&draft.at, &draft.pipelines);
        // SAFETY: the buffer outlives the command buffer.
        unsafe { encoder.setBuffer_offset_atIndex(Some(&own.cache), 0, 12) };
        // `together` is how many blocks of 32 rows are multiplied at the same time.
        let mul = |(m, scales): &Scaled, x: u32, out: u32, together: usize| {
            self.encode_mul(
                encoder,
                session,
                m,
                Table::Vocab,
                x,
                1,
                *scales,
                out,
                shares(together, 1),
            )
        };
        let blocks = |matrices: &[&Scaled]| matrices.iter().map(|(m, _)| m.rows() / LANES).sum::<usize>();
        let norm = |norm: u32, adds: bool| {
            let params = DraftNorm {
                x: at.state,
                add: at.out,
                adds: u32::from(adds),
                norm,
                // The last one is also needed for special tokens.
                out: at.out,
                rotated: at.rotated_state,
            };
            dispatch(encoder, &p.norm, &params, (1, 1), THREADS);
            barrier(encoder);
        };
        for (i, layer) in draft.layers.iter().enumerate() {
            norm(layer.in_norm, i > 0);
            let together = blocks(&[&layer.q, &layer.kv[0], &layer.kv[1]]);
            mul(&layer.q, at.rotated_state, at.q, together)?;
            mul(&layer.kv[0], at.rotated_state, at.kv[i][0], together)?;
            mul(&layer.kv[1], at.rotated_state, at.kv[i][1], together)?;
            barrier(encoder);
            let query = DraftHeads {
                x: at.q,
                values: 0,
                norm: layer.q_norm,
                frequencies: draft.frequencies,
                position: position as u32,
                heads: HEADS as u32,
                out: at.q,
                cache: 0,
                capacity: 0,
            };
            dispatch(encoder, &p.query, &query, (HEADS, 1), LANES);
            self.encode_draft_store(encoder, draft, i, layer.k_norm, position, 1);
            barrier(encoder);
            // Later tokens may have replaced some, before going back to here.
            let first = position
                .saturating_sub(DRAFT_WINDOWS[i])
                .max(own.start)
                .max((own.written.max(position + 1)).saturating_sub(DRAFT_RINGS[i]));
            let attend = DraftAttend {
                q: at.q,
                cache: draft_cache_at(i) as u32,
                capacity: DRAFT_RINGS[i] as u32,
                first: first as u32,
                position: position as u32,
                splits: DRAFT_SPLITS as u32,
                sums: at.sums,
                scores: at.scores,
                out: at.rotated_o,
            };
            dispatch(encoder, &p.attend, &attend, (KV_HEADS, DRAFT_SPLITS), LANES);
            barrier(encoder);
            dispatch(encoder, &p.attended, &attend, (Q_DIM / 4 / LANES, 1), LANES);
            barrier(encoder);
            mul(&layer.o, at.rotated_o, at.out, blocks(&[&layer.o]))?;
            barrier(encoder);
            norm(layer.post_norm, true);
            let together = blocks(&[&layer.gate, &layer.up]);
            mul(&layer.gate, at.rotated_state, at.gate, together)?;
            mul(&layer.up, at.rotated_state, at.up, together)?;
            barrier(encoder);
            let activate = DraftActivate {
                gate: at.gate,
                up: at.up,
                out: at.rotated_inner,
            };
            dispatch(encoder, &p.activate, &activate, (INNER / 4 / LANES, 1), LANES);
            barrier(encoder);
            mul(&layer.down, at.rotated_inner, at.out, blocks(&[&layer.down]))?;
            barrier(encoder);
        }
        norm(draft.norm, true);
        if let Some((payload, scales, padded_rows)) = &draft.majorana_head {
            // SAFETY: buffers outlive the command buffer wait in `run`.
            unsafe {
                self.multiplier.encode_nf4(
                    encoder,
                    payload,
                    *padded_rows,
                    HIDDEN,
                    (&session.rotated, at.rotated_state as usize * 2),
                    (&self.floats, *scales as usize * 4),
                    (&session.activations, at.rows as usize * 4),
                );
            }
        } else {
            // SAFETY: threadgroup memory for one state.
            unsafe { encoder.setThreadgroupMemoryLength_atIndex(HIDDEN * 4, 0) };
            let rotate = Rotate {
                input: at.out,
                rotation: self.head_rotation,
                rotated: at.rotated_state,
            };
            dispatch(encoder, &self.pipelines.rotate_input, &rotate, (1, 1), THREADS);
            barrier(encoder);
            let (rows, scales) = (&self.neutrino_model().head.tiers[0], self.head_scales[0]);
            self.encode_mul(
                encoder,
                session,
                rows,
                Table::Vocab,
                at.rotated_state,
                1,
                scales,
                at.rows,
                1,
            )?;
            if self.head_dense_rows > 0 {
                dispatch(
                    encoder,
                    &self.pipelines.dense_mul_f32[0],
                    &DenseMul {
                        matrix: self.head_dense,
                        x: at.out,
                        cols: HIDDEN as u32,
                        rows: self.head_dense_rows as u32,
                        out: at.rows + DRAFT_ROWS as u32,
                        tokens: 1,
                    },
                    (self.head_dense_rows, 1),
                    LANES,
                );
            }
        }
        barrier(encoder);
        let pick = DraftPick {
            scores: at.rows,
            out: at.picked,
            count: draft.tokens.len() as u32,
            unused: 0,
        };
        dispatch(encoder, &p.pick, &pick, (1, 1), THREADS);
        Ok(())
    }

    /// Tell the draft model that a batch was read.
    pub(super) fn draft_read(&self, own: &mut DraftSession, position: usize, tokens: usize) {
        own.written = own.written.max(position + tokens);
        own.latest = Some(tokens - 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// How often guesses are right on the maths and story replies in `CHERRIN_TAPS`, and what they cost.
    #[test]
    #[ignore = "a tool for the draft model"]
    fn draft_accuracy() {
        let folder = std::path::PathBuf::from(std::env::var("CHERRIN_TAPS").unwrap());
        let c = Container::open(&crate::models::find_neutrino()).unwrap();
        let d = Container::open(&crate::models::find_draft()).unwrap();
        let model = Model::load(&c).unwrap();
        let gpu = GpuModel::with_draft(&c, &model, Some(&d)).unwrap();
        for name in ["maths", "prose"] {
            let tokens: Vec<u32> =
                serde_json::from_slice(&std::fs::read(folder.join(format!("{name}.json"))).unwrap()).unwrap();
            let prompt: usize = std::fs::read_to_string(folder.join(format!("{name}.prompt")))
                .unwrap()
                .parse()
                .unwrap();
            let mut session = gpu.session(tokens.len()).unwrap();
            gpu.forward(&mut session, &tokens[..prompt], false).unwrap();
            let (mut tried, mut right) = ([0; 8], [0; 8]);
            let (mut spent, mut made, mut steps, mut rows) = (0.0, 0, 0, Vec::new());
            for at in prompt..tokens.len().min(prompt + 250) {
                let clock = std::time::Instant::now();
                let guesses = gpu.draft(&mut session, tokens[at], 8, 0.0).unwrap().unwrap();
                spent += clock.elapsed().as_secs_f64() * 1e3;
                made += guesses.len();
                let ok = guesses
                    .iter()
                    .zip(&tokens[at + 1..])
                    .take_while(|(a, b)| a == b)
                    .count();
                for m in 0..8 {
                    tried[m] += usize::from(ok >= m);
                    right[m] += usize::from(ok > m);
                }
                steps += 1;
                rows.push(guesses);
                gpu.forward(&mut session, &tokens[at..=at], false).unwrap();
            }
            let shares: Vec<String> = right
                .iter()
                .zip(tried)
                .map(|(r, t)| format!("{:.0}%", 100.0 * *r as f64 / t as f64))
                .collect();
            println!(
                "LAB {name}: right by step {}, tokens per step {:.2}, {:.2} ms per guess",
                shares.join(" "),
                1.0 + right.iter().sum::<usize>() as f64 / steps as f64,
                spent / made as f64
            );
            std::fs::write(
                folder.join(format!("{name}.guesses.json")),
                serde_json::to_vec(&rows).unwrap(),
            )
            .unwrap();
        }
    }

    /// Save what the draft model is given, for replies in `CHERRIN_TAPS/*.json` (lists of tokens).
    #[test]
    #[ignore = "a tool for the draft model"]
    fn save_taps() {
        use std::io::Write;
        let folder = std::path::PathBuf::from(std::env::var("CHERRIN_TAPS").unwrap());
        let c = Container::open(&crate::models::find_neutrino()).unwrap();
        let model = Model::load(&c).unwrap();
        let gpu = GpuModel::new(&c, &model).unwrap();
        let write = |name: &str, x: &[f32]| {
            // SAFETY: floats have no padding.
            let bytes = unsafe { std::slice::from_raw_parts(x.as_ptr().cast::<u8>(), x.len() * 4) };
            std::fs::write(folder.join(name), bytes).unwrap();
        };
        // The output layer, one row per token, in the basis of the final state.
        let mut rows: Vec<Vec<f32>> = Vec::new();
        for (n, format) in [(1, crate::grouped::Format::Nf4), (2, crate::grouped::Format::Nf3)] {
            let (pay, sc) = (
                c.tensor(&format!("head.t{n}_pay")).unwrap().1,
                c.floats(&format!("head.t{n}_sc")).unwrap(),
            );
            let groups = HIDDEN / format.group();
            let block = 32 * pay.len() / sc.len();
            let levels = format.levels();
            for row in 0..sc.len() / groups {
                let mut out = vec![0.0; HIDDEN];
                for (g, out) in out.chunks_exact_mut(format.group()).enumerate() {
                    let b = row / 32 * groups + g;
                    let scale = sc[b * 32 + row % 32];
                    crate::grouped::decode_lane(&pay[b * block..][..block], row % 32, format, &levels, scale, out);
                }
                model.head.rotation.invert(&mut out);
                rows.push(out);
            }
        }
        let tail = model.head.tiers[2].rows();
        let exact = rows.len() + tail;
        println!(
            "LAB rows: {} decoded, {tail} skipped, {} exact",
            rows.len(),
            model.head.special.len() / HIDDEN
        );
        let ids = std::fs::read_to_string(folder.join("vocab_ids.txt")).unwrap();
        let mut skipped = 0;
        let mut dense = Vec::new();
        for id in ids.split_whitespace() {
            let row = model.head.row_of_token[id.parse::<usize>().unwrap()] as usize;
            if let Some(row) = rows.get(row) {
                dense.extend(row);
            } else if row >= exact {
                dense.extend(&model.head.special[(row - exact) * HIDDEN..][..HIDDEN]);
            } else {
                skipped += 1;
                dense.extend([0.0; HIDDEN]);
            }
        }
        println!("LAB draft tokens without a row: {skipped}");
        write("head.f32", &dense);
        for name in ["edit", "summary", "maths", "prose", "json"] {
            let tokens: Vec<u32> =
                serde_json::from_slice(&std::fs::read(folder.join(format!("{name}.json"))).unwrap()).unwrap();
            let mut session = gpu.session(tokens.len()).unwrap();
            let mut out = std::io::BufWriter::new(std::fs::File::create(folder.join(format!("{name}.taps"))).unwrap());
            let (mut picked, l) = (Vec::new(), &gpu.layout);
            for batch in tokens.chunks(MAX_BATCH) {
                for logits in gpu.forward_all(&mut session, batch).unwrap() {
                    picked.push(
                        (0..logits.len())
                            .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
                            .unwrap() as u32,
                    );
                }
                // Per token: the raw embedding, the state after each pass, and the final one.
                for t in 0..batch.len() {
                    let mut x = gpu.read(&session, l.embedding + (t * HIDDEN) as u32, HIDDEN);
                    for at in [l.hidden[17], l.hidden[29], l.hidden[41], l.last] {
                        x.extend(gpu.read(&session, at + (t * HIDDEN) as u32, HIDDEN));
                    }
                    for x in x {
                        out.write_all(&x.to_le_bytes()).unwrap();
                    }
                }
            }
            std::fs::write(
                folder.join(format!("{name}.picked.json")),
                serde_json::to_vec(&picked).unwrap(),
            )
            .unwrap();
            let right = picked.iter().zip(&tokens[1..]).filter(|(a, b)| a == b).count();
            println!("LAB {name}: {} tokens, {right} predicted", tokens.len());
        }
    }
}
