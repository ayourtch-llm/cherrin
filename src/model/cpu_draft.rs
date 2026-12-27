//! The draft model on the CPU: three small layers that guess what comes next from Neutrino-2's own states.
//!
//! `draft.rs` is the Metal version and `cuda_draft.rs` the CUDA one. How the parts connect isn't documented:
//! `docs/NOTES.md` says what was found out. Neutrino-2 checks all guesses, so mistakes here cost time but can't
//! change replies. Its matrices go through the same kernels as Neutrino-2's, on every processor.

use super::*;
use crate::{chat::END_OF_REPLY, container::DRAFT_FORMAT};

const DRAFT_LAYERS: usize = 3;
const INNER: usize = 9216;
/// How far back each layer sees, and how many tokens it stores. That leaves room for guesses.
const WINDOWS: [usize; DRAFT_LAYERS] = [1024, 8192, 1024];
const RINGS: [usize; DRAFT_LAYERS] = [2048, 9216, 2048];
/// Layer runs that end a pass. The draft model sees their states, and the final one.
pub(super) const TAPS: [usize; 3] = [17, 29, 41];
/// Tokens it can guess: as many as the output layer's first tier has, then the special ones.
const ROWS: usize = 32768;

struct DraftLayer<'a> {
    q: Matrix<'a>,
    /// Keys and values, for the draft model's own tokens and for those Neutrino-2 has read.
    kv: [Matrix<'a>; 2],
    kv_read: [Matrix<'a>; 2],
    o: Matrix<'a>,
    gate: Matrix<'a>,
    up: Matrix<'a>,
    down: Matrix<'a>,
    in_norm: Vec<f32>,
    post_norm: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    k_norm_read: Vec<f32>,
}

pub(super) struct Draft<'a> {
    layers: Vec<DraftLayer<'a>>,
    tap_norms: Vec<Vec<f32>>,
    /// How much of each of Neutrino-2's four states goes into each of four mixes: `[mix][state][HIDDEN]`.
    fuse: Vec<f32>,
    /// Norms of the mixes: one for each layer, then the one for the input.
    fuse_norms: Vec<Vec<f32>>,
    norm: Vec<f32>,
    frequencies: Vec<f32>,
    step_bias: Vec<f32>,
    gate_read: Vec<f32>,
    gate_own: Vec<f32>,
    own_norm: Vec<f32>,
    /// The token of each output row.
    tokens: Vec<u32>,
}

/// What the draft model remembers of a session. It isn't saved: a guess is only worth the time it saves.
#[derive(Clone)]
pub(super) struct DraftSession {
    /// For each layer, the keys of every position in its ring, normalized and turned, and the values.
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
    /// The input mix of each token of the latest batch that wasn't undone.
    inputs: Vec<Vec<f32>>,
}

impl DraftSession {
    pub(super) fn undo(&mut self, count: usize) {
        self.inputs.truncate(self.inputs.len().saturating_sub(count));
    }
}

/// Normalize one head of a query or key, and turn it by its position.
fn turn(head: &mut [f32], norm: &[f32], position: usize, frequencies: &[f32]) {
    let scale = (dot(head, head) / HEAD_DIM as f32 + EPS).sqrt().recip();
    head.iter_mut().zip(norm).for_each(|(x, n)| *x *= scale * n);
    let (first, second) = head.split_at_mut(HEAD_DIM / 2);
    for ((u, v), frequency) in first.iter_mut().zip(second).zip(frequencies) {
        let (sin, cos) = (position as f32 * frequency).sin_cos();
        (*u, *v) = (*u * cos - *v * sin, *v * cos + *u * sin);
    }
}

/// Several matrices times the same input, as one parallel step.
fn times<const N: usize>(matrices: [&Matrix; N], x: &Input, codebook: &Codebook) -> [Vec<f32>; N] {
    let products = mul_all(&matrices.map(|m| (m, vec![x])), codebook);
    let mut products = products.into_iter().flatten();
    std::array::from_fn(|_| products.next().unwrap_or_default())
}

impl<'a> Draft<'a> {
    pub(super) fn load(c: &'a Container, model: &Model) -> Result<Self> {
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
        let q_dim = HEADS * HEAD_DIM;
        let mut layers = Vec::new();
        for i in 0..DRAFT_LAYERS {
            let matrix = |name: &str, rows: usize, cols: usize| -> Result<Matrix<'a>> {
                let (pay, sc) = (format!("E{i}.{name}.pay"), format!("E{i}.{name}.sc"));
                Matrix::grouped(c.tensor(&pay)?.1, c.floats(&sc)?, rows, cols, Format::Nf4)
            };
            layers.push(DraftLayer {
                q: matrix("attn.q_proj", q_dim, HIDDEN)?,
                kv: [
                    matrix("attn.k_proj", KV_DIM, HIDDEN)?,
                    matrix("attn.v_proj", KV_DIM, HIDDEN)?,
                ],
                kv_read: [
                    matrix("attn.k_proj_ctx", KV_DIM, HIDDEN)?,
                    matrix("attn.v_proj_ctx", KV_DIM, HIDDEN)?,
                ],
                o: matrix("attn.o_proj", HIDDEN, q_dim)?,
                gate: matrix("mlp.gate_proj", INNER, HIDDEN)?,
                up: matrix("mlp.up_proj", INNER, HIDDEN)?,
                down: matrix("mlp.down_proj", HIDDEN, INNER)?,
                in_norm: floats(&format!("E{i}.in_norm"), HIDDEN)?,
                post_norm: floats(&format!("E{i}.post_norm"), HIDDEN)?,
                q_norm: floats(&format!("E{i}.q_norm"), HEAD_DIM)?,
                k_norm: floats(&format!("E{i}.k_norm"), HEAD_DIM)?,
                k_norm_read: floats(&format!("E{i}.k_norm_ctx"), HEAD_DIM)?,
            });
        }
        let norms = |names: [&str; 4]| {
            names
                .iter()
                .map(|name| floats(name, HIDDEN))
                .collect::<Result<Vec<_>>>()
        };
        let half = HEAD_DIM / 2;

        // Its tokens are the output layer's first tier, and the special ones after all the others.
        let head = &model.head;
        ensure!(head.tiers[0].rows() == ROWS, "unexpected output layer");
        let special = head.row_of_token.len() - head.special.len() / HIDDEN;
        let mut tokens = vec![0; ROWS + head.special.len() / HIDDEN];
        for (token, &row) in head.row_of_token.iter().enumerate() {
            let row = row as usize;
            if row < ROWS {
                tokens[row] = token as u32;
            } else if row >= special {
                tokens[ROWS + row - special] = token as u32;
            }
        }
        let theirs = c.u32s("vocab_ids")?;
        ensure!(
            super::compatible_draft_vocab(tokens.len(), &theirs, head.row_of_token.len()),
            "the draft model is for another output layer"
        );

        Ok(Self {
            layers,
            tap_norms: norms(["tap_norm.0", "tap_norm.1", "tap_norm.2", "tap_norm.3"])?,
            fuse: floats("fuse_ch_weight", 16 * HIDDEN)?,
            fuse_norms: norms([
                "E0.dflare_norm",
                "E1.dflare_norm",
                "E2.dflare_norm",
                "input_dflare_norm",
            ])?,
            norm: floats("norm.weight", HIDDEN)?,
            frequencies: (0..half).map(|i| 1e6f32.powf(-(i as f32) / half as f32)).collect(),
            step_bias: floats("step_bias", HIDDEN)?,
            gate_read: floats("gate_tgt", HIDDEN)?,
            gate_own: floats("gate_rec", HIDDEN)?,
            own_norm: floats("rec_norm", HIDDEN)?,
            tokens,
        })
    }

    pub(super) fn session(&self) -> DraftSession {
        // The system only gives memory to the parts that are written to.
        let rings = || RINGS.iter().map(|ring| vec![0.0; ring * KV_DIM]).collect();
        DraftSession {
            keys: rings(),
            values: rings(),
            inputs: Vec::new(),
        }
    }

    /// Normalize a layer's keys, turn them, and store them with the values.
    fn store(&self, own: &mut DraftSession, layer: usize, mut keys: Vec<f32>, values: &[f32], norm: &[f32], at: usize) {
        for head in keys.chunks_exact_mut(HEAD_DIM) {
            turn(head, norm, at, &self.frequencies);
        }
        let slot = at % RINGS[layer] * KV_DIM;
        own.keys[layer][slot..][..KV_DIM].copy_from_slice(&keys);
        own.values[layer][slot..][..KV_DIM].copy_from_slice(values);
    }

    /// Let the draft model see a batch that Neutrino-2 has read, of which the first token is at `position`.
    /// `states` are those after each pass and the final ones, as `[state][token]`.
    pub(super) fn read(&self, own: &mut DraftSession, position: usize, states: &[Vec<Vec<f32>>], codebook: &Codebook) {
        let tokens = states[0].len();
        // Four mixes of the four states for every token: one for each layer's keys and values, and one for the input.
        let mixes: Vec<Vec<Vec<f32>>> = pool::map(tokens, |t| {
            let mut mixes = vec![vec![0.0; HIDDEN]; 4];
            for (j, (state, norm)) in states.iter().zip(&self.tap_norms).enumerate() {
                let x = weighted_norm(&state[t], norm);
                for (k, mix) in mixes.iter_mut().enumerate() {
                    let weights = &self.fuse[(k * 4 + j) * HIDDEN..][..HIDDEN];
                    mix.iter_mut().zip(&x).zip(weights).for_each(|((m, x), w)| *m += x * w);
                }
            }
            let normed = mixes.iter().zip(&self.fuse_norms);
            normed.map(|(mix, norm)| weighted_norm(mix, norm)).collect()
        });
        let inputs: Vec<Vec<Input>> = pool::map(DRAFT_LAYERS, |i| mixes.iter().map(|m| Input::new(&m[i])).collect());
        let jobs: Vec<(&Matrix, Vec<&Input>)> = self
            .layers
            .iter()
            .zip(&inputs)
            .flat_map(|(layer, inputs)| layer.kv_read.iter().map(|m| (m, inputs.iter().collect())))
            .collect();
        let mut products = mul_all(&jobs, codebook).into_iter();
        for (i, layer) in self.layers.iter().enumerate() {
            let (keys, values) = (products.next().unwrap_or_default(), products.next().unwrap_or_default());
            for (t, (keys, values)) in keys.into_iter().zip(&values).enumerate() {
                self.store(own, i, keys, values, &layer.k_norm_read, position + t);
            }
        }
        own.inputs = mixes.into_iter().filter_map(|mut mix| mix.pop()).collect();
    }

    /// Guess up to `most` tokens after `token`, which comes next at `position` but hasn't been read yet. Stops when
    /// the guesses are together less likely than `sure`. Returns nothing without the latest token's state.
    pub(super) fn guess(
        &self,
        model: &Model,
        own: &mut DraftSession,
        position: usize,
        token: u32,
        most: usize,
        sure: f32,
    ) -> Result<Option<Vec<u32>>> {
        let Some(latest) = own.inputs.last() else {
            return Ok(None);
        };
        // Neutrino-2's states for the latest token, or later the draft model's own one.
        let mut from: Vec<f32> = latest.iter().zip(&self.gate_read).map(|(x, g)| x * g).collect();
        let (mut out, mut token, mut chance) = (Vec::new(), token, 1.0);
        while out.len() < most {
            let embedding = model.embedding.get(token, &model.vocab_codebook)?;
            let mut state = weighted_norm(&embedding, &model.embed_norm);
            for ((x, from), bias) in state.iter_mut().zip(&from).zip(&self.step_bias) {
                *x += from + bias;
            }
            let (next, probability) = self.step(model, own, &mut state, position + out.len());
            chance *= probability;
            // A reply's end is never read, so don't guess it.
            if chance < sure || next == END_OF_REPLY {
                break;
            }
            out.push(next);
            token = next;
            from = weighted_norm(&state, &self.own_norm);
            from.iter_mut().zip(&self.gate_own).for_each(|(x, g)| *x *= g);
        }
        Ok(Some(out))
    }

    /// Run the layers on a token's `state`, and return the most likely next token with its probability among those
    /// the draft model knows.
    fn step(&self, model: &Model, own: &mut DraftSession, state: &mut [f32], position: usize) -> (u32, f32) {
        let add = |state: &mut [f32], more: &[f32]| state.iter_mut().zip(more).for_each(|(x, y)| *x += y);
        let codebook = &model.codebook;
        let mut out = Vec::new();
        for (i, layer) in self.layers.iter().enumerate() {
            add(state, &out);
            let x = Input::new(&weighted_norm(state, &layer.in_norm));
            let [mut q, keys, values] = times([&layer.q, &layer.kv[0], &layer.kv[1]], &x, codebook);
            for head in q.chunks_exact_mut(HEAD_DIM) {
                turn(head, &layer.q_norm, position, &self.frequencies);
            }
            self.store(own, i, keys, &values, &layer.k_norm, position);
            let attended = Input::new(&self.attend(own, i, &q, position));
            let [attended] = times([&layer.o], &attended, codebook);
            add(state, &attended);

            let x = Input::new(&weighted_norm(state, &layer.post_norm));
            let [gate, up] = times([&layer.gate, &layer.up], &x, codebook);
            let mut inner = vec![0.0; INNER];
            pool::for_each_chunk_mut(&mut inner, 768, |start, inner| {
                let pairs = gate[start..].iter().zip(&up[start..]);
                inner
                    .iter_mut()
                    .zip(pairs)
                    .for_each(|(x, (g, u))| *x = g / (1.0 + (-g).exp()) * u);
            });
            [out] = times([&layer.down], &Input::new(&inner), codebook);
        }
        add(state, &out);
        let last = weighted_norm(state, &self.norm);
        let rotated = Input::new(&model.head.rotation.rotated(&last));
        let [mut scores] = times([&model.head.tiers[0]], &rotated, &model.vocab_codebook);
        scores.extend(model.head.special.chunks_exact(HIDDEN).map(|w| dot(w, &last)));
        let best = (0..scores.len())
            .max_by(|&a, &b| scores[a].total_cmp(&scores[b]))
            .unwrap_or(0);
        let top = softcap(scores[best], LOGIT_SOFTCAP);
        // The cap brings scores closer together, but far less than this.
        let near = scores.iter().filter(|&&s| s > scores[best] - 25.0);
        let total: f32 = near.map(|&s| (softcap(s, LOGIT_SOFTCAP) - top).exp()).sum();
        (self.tokens[best], 1.0 / total)
    }

    /// Attention of the query at `position` over the tokens in the layer's window, itself included.
    fn attend(&self, own: &DraftSession, layer: usize, q: &[f32], position: usize) -> Vec<f32> {
        let first = position.saturating_sub(WINDOWS[layer]);
        let (keys, values) = (&own.keys[layer], &own.values[layer]);
        let mut out = vec![0.0; HEADS * HEAD_DIM];
        let mut heads: Vec<&mut [f32]> = out.chunks_exact_mut(HEAD_DIM).collect();
        pool::for_each_mut(&mut heads, |h, out| {
            let scale = (HEAD_DIM as f32).sqrt().recip();
            let q: Vec<f32> = q[h * HEAD_DIM..][..HEAD_DIM].iter().map(|x| x * scale).collect();
            let at = |t: usize| t % RINGS[layer] * KV_DIM + h / (HEADS / KV_HEADS) * HEAD_DIM;
            let mut weights: Vec<f32> = (first..=position)
                .map(|t| dot(&q, &keys[at(t)..][..HEAD_DIM]))
                .collect();
            softmax(&mut weights);
            for (t, w) in (first..=position).zip(weights) {
                let value = &values[at(t)..][..HEAD_DIM];
                out.iter_mut().zip(value).for_each(|(o, v)| *o += w * v);
            }
        });
        out
    }
}
