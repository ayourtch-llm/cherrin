//! Majorana-1 (`inkling2_loop` GGUF with Syzygy trellis quantization) CPU reference model.
//!
//! Shares all transformer math, attention, convolutions, message gates, block residuals, and
//! [`Session`] state with [`crate::model::Model`], replacing only weight loading and linear layers.

use std::collections::{BTreeMap, HashMap};

use anyhow::{Result, ensure};

use super::{
    BLOCK, ConvState, EXTENT, GATE_SOFTCAP, HEAD_DIM, HEADS, KERNEL, KV_DIM, KV_HEADS, LAYERS, LOG_SCALE_ALPHA,
    LOG_SCALE_FLOOR, LOGIT_SOFTCAP, LOOP, LayerState, MOST_UNDONE, MessageGate, PASSES, QK_CLIP, REL_CLIP, REL_DIM,
    ROUTE_SCALE, Session, TOP_K, Track, UP_SOFTCAP, add, attend_states, clip, dense, dense_par, is_full, rms_norm,
    sigmoid, softcap, softmax, weighted_norm,
};
use crate::{
    expert::{HIDDEN, INTERMEDIATE},
    gguf::Gguf,
    majorana::{MajoranaEmbedding, MajoranaHead, TrellisWeight, load_lut, rot_for},
    matrix::dot,
    pool,
};

const EXPERTS: usize = 128;

pub(crate) enum MajoranaConv<'a> {
    Fixed(Vec<f32>),
    Dynamic {
        /// `[KERNEL, KV_DIM]`, newest input first.
        fixed: Vec<f32>,
        /// Trellis-coded `[KV_HEADS * KERNEL, HIDDEN]` dynamic tap projection.
        project: Box<TrellisWeight<'a>>,
    },
}

impl<'a> MajoranaConv<'a> {
    fn load(
        g: &'a Gguf,
        rots: &HashMap<String, (usize, usize)>,
        layer: usize,
        which: &str,
        full: bool,
    ) -> Result<Self> {
        let raw = g.floats(&format!("blk.{layer}.attn_{which}_conv.weight"))?;
        ensure!(
            raw.len() == KV_DIM * KERNEL,
            "blk.{layer}.attn_{which}_conv.weight: unexpected size {}",
            raw.len()
        );
        if !full {
            return Ok(Self::Fixed(raw));
        }
        // GGUF stores [KV_DIM, KERNEL] oldest-first; ConvState::dynamic expects [KERNEL, KV_DIM] newest-first.
        let mut fixed = vec![0.0f32; KERNEL * KV_DIM];
        for c in 0..KV_DIM {
            for t in 0..KERNEL {
                fixed[t * KV_DIM + c] = raw[c * KERNEL + (KERNEL - 1 - t)];
            }
        }
        let base = format!("blk.{layer}.attn_{which}_conv_proj");
        let rot = rot_for(rots, &format!("{base}.weight"))?;
        let project = Box::new(TrellisWeight::load(g, &base, "", KV_HEADS * KERNEL, HIDDEN, 1, rot)?);
        Ok(Self::Dynamic { fixed, project })
    }

    fn apply(&self, state: &mut ConvState, x: &[f32], input: &[f32], lut: &[f32]) -> Vec<f32> {
        match self {
            Self::Fixed(weight) => state.fixed(x, weight),
            Self::Dynamic { fixed, project } => {
                let per_head = project.mul(&[input], lut).remove(0);
                state.dynamic(x, fixed, &per_head)
            }
        }
    }
}

pub(crate) struct MajoranaLayer<'a> {
    pub(crate) full: bool,
    pub(crate) log_scale_floor: f32,
    pub(crate) q: TrellisWeight<'a>,
    pub(crate) k: TrellisWeight<'a>,
    pub(crate) v: TrellisWeight<'a>,
    pub(crate) o: TrellisWeight<'a>,
    pub(crate) out_gate: TrellisWeight<'a>,
    pub(crate) rel: TrellisWeight<'a>,
    pub(crate) q_scale: Vec<f32>,
    pub(crate) rel_scale: Vec<f32>,
    /// `[EXTENT][REL_DIM]`, distance 0..EXTENT.
    pub(crate) rel_profiles: Vec<f32>,
    pub(crate) sink: Vec<f32>,
    pub(crate) k_conv: MajoranaConv<'a>,
    pub(crate) v_conv: MajoranaConv<'a>,
    pub(crate) attn_conv: Vec<f32>,
    pub(crate) mlp_conv: Vec<f32>,
    pub(crate) input_norms: Vec<Vec<f32>>,
    pub(crate) mlp_norm: Vec<f32>,
    pub(crate) attn_input: Vec<f32>,
    pub(crate) mlp_input: Vec<f32>,
    pub(crate) gates: Vec<MessageGate>,
    pub(crate) router: Vec<f32>,
    pub(crate) router_bias: Vec<f32>,
    pub(crate) gate_up: TrellisWeight<'a>,
    pub(crate) down: TrellisWeight<'a>,
}

impl<'a> MajoranaLayer<'a> {
    fn load(g: &'a Gguf, rots: &HashMap<String, (usize, usize)>, i: usize) -> Result<Self> {
        let full = is_full(i);
        let load_w = |suffix: &str, rows: usize, cols: usize, n_exp: usize| -> Result<TrellisWeight<'a>> {
            let base = format!("blk.{i}.{suffix}");
            let rot = rot_for(rots, &format!("{base}.weight"))?;
            TrellisWeight::load(g, &base, "", rows, cols, n_exp, rot)
        };
        let f = |suffix: &str| g.floats(&format!("blk.{i}.{suffix}"));
        let q_dim = HEADS * HEAD_DIM;
        let input_norms = if full {
            vec![
                f("attn_q_inp_norm.weight")?,
                f("attn_k_inp_norm.weight")?,
                f("attn_v_inp_norm.weight")?,
            ]
        } else {
            vec![f("attn_norm.weight")?]
        };
        let rel_profiles = f("attn_rel_bias.weight")?;
        ensure!(
            rel_profiles.len() == EXTENT * REL_DIM,
            "blk.{i}.attn_rel_bias.weight: unexpected size {}",
            rel_profiles.len()
        );
        let gates = if LOOP.contains(&i) {
            ["q", "k", "v", "ffn"]
                .iter()
                .map(|part| {
                    let p = format!("blk.{i}.loop_{part}_ctrl");
                    MessageGate::from_weights(
                        g.floats(&format!("{p}_down.weight"))?,
                        g.floats(&format!("{p}_forget.weight"))?,
                        g.floats(&format!("{p}_gain.weight"))?,
                        &p,
                    )
                })
                .collect::<Result<_>>()?
        } else {
            Vec::new()
        };
        let router_bias = if g.contains(&format!("blk.{i}.exp_probs_b.bias")) {
            f("exp_probs_b.bias")?
        } else {
            vec![0.0; EXPERTS]
        };
        Ok(Self {
            full,
            log_scale_floor: if full { LOG_SCALE_FLOOR } else { f32::INFINITY },
            q: load_w("attn_q", q_dim, HIDDEN, 1)?,
            k: load_w("attn_k", KV_DIM, HIDDEN, 1)?,
            v: load_w("attn_v", KV_DIM, HIDDEN, 1)?,
            o: load_w("attn_output", HIDDEN, q_dim, 1)?,
            out_gate: load_w("attn_gate", q_dim, HIDDEN, 1)?,
            rel: load_w("attn_rel", HEADS * REL_DIM, HIDDEN, 1)?,
            q_scale: f("attn_q_clip.weight")?,
            rel_scale: f("attn_rel_clip.weight")?,
            rel_profiles,
            sink: f("attn_sink_proj.weight")?,
            k_conv: MajoranaConv::load(g, rots, i, "k", full)?,
            v_conv: MajoranaConv::load(g, rots, i, "v", full)?,
            attn_conv: f("attn_post_conv.weight")?,
            mlp_conv: f("ffn_post_conv.weight")?,
            input_norms,
            mlp_norm: f("ffn_norm.weight")?,
            attn_input: if i == 0 {
                Vec::new()
            } else {
                f("attn_res_query.weight")?
            },
            mlp_input: f("ffn_res_query.weight")?,
            gates,
            router: f("ffn_gate_inp.weight")?,
            router_bias,
            gate_up: load_w("ffn_gate_up_exps", 2 * INTERMEDIATE, HIDDEN, EXPERTS)?,
            down: load_w("ffn_down_exps", HIDDEN, INTERMEDIATE, EXPERTS)?,
        })
    }

    fn attention_inputs(&self, blocks: &[Vec<f32>], hidden: &[f32], messages: Option<&[Vec<f32>]>) -> Vec<Vec<f32>> {
        let mut inputs: Vec<Vec<f32>> = if self.attn_input.is_empty() {
            vec![hidden.to_vec()]
        } else {
            let states: Vec<Vec<f32>> = blocks.iter().cloned().chain([hidden.to_vec()]).collect();
            self.attn_input
                .chunks_exact(HIDDEN)
                .map(|q| attend_states(&states, q))
                .collect()
        };
        if let Some(messages) = messages {
            let gated = (0..3).map(|i| self.gates[i].apply(&inputs[i % inputs.len()], &messages[i]));
            inputs = gated.collect();
        }
        let norms = self.input_norms.iter().cycle();
        inputs.iter().zip(norms).map(|(x, w)| weighted_norm(x, w)).collect()
    }

    fn attention(
        &self,
        state: &mut LayerState,
        inputs: &[Vec<Vec<f32>>],
        position: usize,
        lut: &[f32],
    ) -> Vec<Vec<f32>> {
        let tokens = inputs.len();
        let input = |t: usize, i: usize| &inputs[t][i % inputs[t].len()];
        let q_in: Vec<&[f32]> = (0..tokens).map(|t| input(t, 0).as_slice()).collect();
        let k_in: Vec<&[f32]> = (0..tokens).map(|t| input(t, 1).as_slice()).collect();
        let v_in: Vec<&[f32]> = (0..tokens).map(|t| input(t, 2).as_slice()).collect();

        let q = self.q.mul(&q_in, lut);
        let rel = self.rel.mul(&q_in, lut);
        let out_gate = self.out_gate.mul(&q_in, lut);
        let k = self.k.mul(&k_in, lut);
        let v = self.v.mul(&v_in, lut);

        let queries = pool::map_nested(tokens, |t| {
            let log_scale = 1.0 + LOG_SCALE_ALPHA * ((position + t + 1) as f32 / self.log_scale_floor).max(1.0).ln();
            let prepare = |mut x: Vec<f32>, scale: &[f32], dim: usize, limit: f32| {
                x.iter_mut().zip(scale).for_each(|(x, s)| *x *= s);
                for head in x.chunks_exact_mut(dim) {
                    clip(head, limit);
                    head.iter_mut().for_each(|x| *x *= log_scale);
                }
                x
            };
            let q = prepare(q[t].clone(), &self.q_scale, HEAD_DIM, QK_CLIP);
            let rel = prepare(rel[t].clone(), &self.rel_scale, REL_DIM, REL_CLIP);
            (q, rel, dense(&self.sink, input(t, 0)))
        });

        let before = state.keys.len() / KV_DIM;
        for t in 0..tokens {
            let mut k = self.k_conv.apply(&mut state.k_conv, &k[t], input(t, 1), lut);
            k.chunks_exact_mut(HEAD_DIM).for_each(|head| clip(head, QK_CLIP));
            let v = self.v_conv.apply(&mut state.v_conv, &v[t], input(t, 2), lut);
            state.keys.extend(k);
            state.values.extend(v.chunks_exact(HEAD_DIM).flat_map(rms_norm));
        }

        let mut out = vec![0.0; tokens * HEADS * HEAD_DIM];
        let mut heads: Vec<&mut [f32]> = out.chunks_exact_mut(HEAD_DIM).collect();
        pool::for_each_mut(&mut heads, |i, out| {
            let (token, h) = (i / HEADS, i % HEADS);
            let count = before + token + 1;
            let first = if self.full { 0 } else { count.saturating_sub(EXTENT) };
            let (q, rel, sinks) = &queries[token];
            let q = &q[h * HEAD_DIM..][..HEAD_DIM];
            let rel = &rel[h * REL_DIM..][..REL_DIM];
            let at = |t: usize| t * KV_DIM + h / (HEADS / KV_HEADS) * HEAD_DIM;
            let score = |t: usize| {
                let distance = count - 1 - t;
                let bias = if distance < EXTENT {
                    dot(rel, &self.rel_profiles[distance * REL_DIM..][..REL_DIM])
                } else {
                    0.0
                };
                dot(q, &state.keys[at(t)..][..HEAD_DIM]) / (HEAD_DIM as f32).sqrt() + bias
            };
            let mut weights: Vec<f32> = (first..count).map(score).chain([sinks[h]]).collect();
            softmax(&mut weights);
            for (t, w) in (first..count).zip(weights) {
                out.iter_mut()
                    .zip(&state.values[at(t)..][..HEAD_DIM])
                    .for_each(|(o, v)| *o += w * v);
            }
        });

        let mut out: Vec<&mut [f32]> = out.chunks_exact_mut(HEADS * HEAD_DIM).collect();
        pool::for_each_mut_nested(&mut out, |t, out| {
            pool::for_each_chunk_mut(out, 256, |start, out| {
                let gate = &out_gate[t][start..];
                out.iter_mut().zip(gate).for_each(|(o, g)| *o *= sigmoid(*g));
            })
        });
        let o_in: Vec<&[f32]> = out.iter().map(|v| &**v).collect();
        self.o.mul(&o_in, lut)
    }

    fn experts(&self, xs: &[Vec<f32>], forced: Option<&[usize]>, lut: &[f32]) -> (Vec<Vec<f32>>, f32) {
        struct Choice {
            picks: Vec<(usize, f32)>,
            regret: f32,
        }
        let routes: Vec<Choice> = pool::map_nested(xs.len(), |t| {
            let mut scores = dense_par(&self.router, &xs[t], 16);
            scores.iter_mut().for_each(|s| *s = sigmoid(*s));
            let mut order: Vec<usize> = (0..scores.len()).collect();
            order.sort_by(|&a, &b| (scores[b] + self.router_bias[b]).total_cmp(&(scores[a] + self.router_bias[a])));
            if let Some(forced) = forced {
                order.sort_by_key(|e| forced.iter().position(|f| f == e).unwrap_or(TOP_K));
            }
            let ranked = |e: &usize| scores[*e] + self.router_bias[*e];
            let worst = order[..TOP_K].iter().map(ranked).fold(f32::INFINITY, f32::min);
            let regret = order[TOP_K..].iter().map(ranked).fold(f32::NEG_INFINITY, f32::max) - worst;
            order.truncate(TOP_K);
            let total: f32 = order.iter().map(|&e| scores[e]).sum::<f32>() + 1e-20;
            let picks = order.iter().map(|&e| (e, scores[e] / total * ROUTE_SCALE)).collect();
            Choice { picks, regret }
        });

        let mut users: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
        for (t, Choice { picks, .. }) in routes.iter().enumerate() {
            for (rank, &(e, _)) in picks.iter().enumerate() {
                users.entry(e).or_default().push((t, rank));
            }
        }

        let mut parts: Vec<Vec<f32>> = Vec::with_capacity(xs.len() * TOP_K);
        for (&e, users) in &users {
            let in_refs: Vec<&[f32]> = users.iter().map(|&(t, _)| xs[t].as_slice()).collect();
            let gu = self.gate_up.mul_expert(e, &in_refs, lut);
            let inner: Vec<Vec<f32>> = gu
                .iter()
                .map(|v| {
                    let (gate, up) = v.split_at(INTERMEDIATE);
                    gate.iter()
                        .zip(up)
                        .map(|(&g, &u)| softcap(g, GATE_SOFTCAP) * sigmoid(g) * softcap(u, UP_SOFTCAP))
                        .collect()
                })
                .collect();
            let inner_refs: Vec<&[f32]> = inner.iter().map(Vec::as_slice).collect();
            parts.extend(self.down.mul_expert(e, &inner_refs, lut));
        }

        let mut places = vec![[0; TOP_K]; xs.len()];
        for (i, &(t, rank)) in users.values().flatten().enumerate() {
            places[t][rank] = i;
        }
        let out = pool::map(xs.len(), |t| {
            let mut out = vec![0.0; HIDDEN];
            for (&(_, weight), &i) in routes[t].picks.iter().zip(&places[t]) {
                out.iter_mut().zip(&parts[i]).for_each(|(o, x)| *o += weight * x);
            }
            out
        });
        let regret = routes.iter().map(|r| r.regret).fold(f32::NEG_INFINITY, f32::max);
        (out, regret)
    }
}

pub struct MajoranaModel<'a> {
    pub(crate) embedding: MajoranaEmbedding<'a>,
    pub(crate) embed_norm: Vec<f32>,
    pub(crate) layers: Vec<MajoranaLayer<'a>>,
    /// `[looped layers, 4, HIDDEN]`
    pub(crate) message_input: Vec<f32>,
    pub(crate) final_input: Vec<f32>,
    pub(crate) final_norm: Vec<f32>,
    pub(crate) head: MajoranaHead<'a>,
    pub(crate) lut: Vec<f32>,
}

impl<'a> MajoranaModel<'a> {
    pub fn load(g: &'a Gguf) -> Result<Self> {
        let arch = g.meta_str("general.architecture").unwrap_or("?");
        ensure!(arch == "inkling2_loop", "unsupported GGUF architecture {arch}");
        let vocab_unpadded = g.meta_u32("inkling2_loop.vocab_size_unpadded").unwrap_or(200_058) as usize;
        let rots = g.trellis_rotations()?;
        let (lut, _) = load_lut(g)?;
        let (head_rot_in, head_rot_out) = rot_for(&rots, "output.weight")?;
        let layers = pool::map(LAYERS, |i| MajoranaLayer::load(g, &rots, i))
            .into_iter()
            .collect::<Result<Vec<_>>>()?;
        let mut message_input = Vec::with_capacity(LOOP.len() * 4 * HIDDEN);
        for i in LOOP {
            let q = g.floats(&format!("blk.{i}.loop_msg_query.weight"))?;
            ensure!(q.len() == 4 * HIDDEN, "blk.{i}.loop_msg_query.weight: bad size");
            message_input.extend(q);
        }
        Ok(Self {
            embedding: MajoranaEmbedding::load(g, HIDDEN)?,
            embed_norm: g.floats("token_embd_norm.weight")?,
            layers,
            message_input,
            final_input: g.floats("output_res_query.weight")?,
            final_norm: g.floats("output_norm.weight")?,
            head: MajoranaHead::load(g, HIDDEN, vocab_unpadded, head_rot_in, head_rot_out)?,
            lut,
        })
    }

    pub fn session(&self) -> Session {
        Session::new_plain()
    }

    pub fn undo(&self, session: &mut Session, count: usize) {
        assert!(count <= session.position.min(MOST_UNDONE), "can't undo {count} tokens");
        session.position -= count;
        session.layers.iter_mut().for_each(|layer| layer.undo(count));
    }

    fn run_layer(
        &self,
        i: usize,
        state: &mut LayerState,
        position: usize,
        tokens: &mut [Track],
        messages: Option<&[Vec<Vec<f32>>]>,
    ) {
        let layer = &self.layers[i];
        let message = |t: usize| messages.map(|m| &m[t][..]);
        let inputs = pool::map_nested(tokens.len(), |t| {
            layer.attention_inputs(&tokens[t].blocks, &tokens[t].hidden, message(t))
        });
        let attended = layer.attention(state, &inputs, position, &self.lut);
        for (token, attended) in tokens.iter_mut().zip(attended) {
            let residual = state.attn_conv.fixed(&attended, &layer.attn_conv);
            if i.is_multiple_of(BLOCK) {
                token.blocks.push(std::mem::replace(&mut token.hidden, residual));
            } else {
                token.hidden = add(&token.hidden, &residual);
            }
        }
        let inputs = pool::map_nested(tokens.len(), |t| {
            let mut x = attend_states(&tokens[t].states(0), &layer.mlp_input);
            if let Some(message) = message(t) {
                x = layer.gates[3].apply(&x, &message[3]);
            }
            weighted_norm(&x, &layer.mlp_norm)
        });
        let (mixed, regret) = layer.experts(&inputs, state.forced_experts.as_deref(), &self.lut);
        state.expert_regret = regret;
        for (token, mixed) in tokens.iter_mut().zip(mixed) {
            token.hidden = add(&token.hidden, &state.mlp_conv.fixed(&mixed, &layer.mlp_conv));
        }
    }

    pub fn forward(&self, session: &mut Session, tokens: &[u32], want_logits: bool) -> Result<Option<Vec<f32>>> {
        let tracks = self.run_layers(session, tokens, |_| {})?;
        Ok(if want_logits {
            self.logits(&tracks[tracks.len() - 1..]).pop()
        } else {
            None
        })
    }

    pub fn forward_all(&self, session: &mut Session, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
        Ok(self.logits(&self.run_layers(session, tokens, |_| {})?))
    }

    fn finals(&self, tracks: &[Track]) -> Vec<Vec<f32>> {
        pool::map(tracks.len(), |t| {
            weighted_norm(
                &attend_states(&tracks[t].states(0), &self.final_input),
                &self.final_norm,
            )
        })
    }

    pub(crate) fn logits(&self, tracks: &[Track]) -> Vec<Vec<f32>> {
        let finals = self.finals(tracks);
        let mut logits = self.head.logits(&finals, &self.lut);
        pool::for_each_mut_nested(&mut logits, |_, l| {
            pool::for_each_chunk_mut(l, 8192, |_, l| {
                l.iter_mut().for_each(|x| *x = softcap(*x, LOGIT_SOFTCAP))
            })
        });
        logits
    }

    pub(crate) fn run_layers(
        &self,
        session: &mut Session,
        tokens: &[u32],
        mut after_layer: impl FnMut(&[Track]),
    ) -> Result<Vec<Track>> {
        ensure!(!tokens.is_empty(), "no tokens to process");
        let position = session.position;
        let embed = |t: usize| -> Result<Track> {
            let embedding = self.embedding.get(tokens[t])?;
            Ok(Track {
                hidden: weighted_norm(&embedding, &self.embed_norm),
                blocks: Vec::new(),
            })
        };
        let mut tracks: Vec<Track> = pool::map(tokens.len(), embed).into_iter().collect::<Result<_>>()?;
        let mut states = session.layers.iter_mut();
        let mut next = || states.next().expect("one state per layer run");

        for i in 0..LOOP.start {
            self.run_layer(i, next(), position, &mut tracks, None);
            after_layer(&tracks);
        }
        let start = tracks.clone();
        for pass in 0..PASSES {
            let previous: Option<Vec<Vec<Vec<f32>>>> = (pass > 0).then(|| {
                let skip = start[0].blocks.len() + 1;
                std::mem::replace(&mut tracks, start.clone())
                    .iter()
                    .map(|t| t.states(skip))
                    .collect()
            });
            for (n, i) in LOOP.enumerate() {
                let messages = previous.as_ref().map(|previous| {
                    let queries = &self.message_input[n * 4 * HIDDEN..][..4 * HIDDEN];
                    pool::map(tokens.len(), |t| {
                        queries
                            .chunks_exact(HIDDEN)
                            .map(|q| attend_states(&previous[t], q))
                            .collect()
                    })
                });
                self.run_layer(i, next(), position, &mut tracks, messages.as_deref());
                after_layer(&tracks);
            }
        }
        for i in LOOP.end..LAYERS {
            self.run_layer(i, next(), position, &mut tracks, None);
            after_layer(&tracks);
        }
        session.position += tokens.len();
        Ok(tracks)
    }
}
