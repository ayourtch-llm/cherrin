//! Pictures as input: the vision part of the base model, Inkling-2-Mini, which Neutrino-2 still understands.
//!
//! Each 40x40 pixels become one token. Four patches of 20x20 pixels go through 23 layers in which every patch
//! sees the whole picture, and are then merged into a vector that takes the place of the token's embedding.
use std::{collections::HashMap, fs::File, io::Cursor, ops::Range, path::Path};

use anyhow::{Context, Result, ensure};
use half::bf16;
use image::{DynamicImage, ImageDecoder, ImageReader, RgbImage, imageops};
use memmap2::Mmap;
use serde::Deserialize;

use crate::pool;

/// Width and height of the pixels in one token.
pub const TOKEN_PIXELS: usize = 40;
/// Length of the vector for one token.
pub const OUTPUT: usize = 2304;
const PATCH_PIXELS: usize = 20;
/// Patches per token.
pub(crate) const MERGED: usize = 4;
pub(crate) const HIDDEN: usize = 1024;
pub(crate) const MLP: usize = 4096;
pub(crate) const LAYERS: usize = 23;
pub(crate) const HEADS: usize = 16;
pub(crate) const HEAD: usize = HIDDEN / HEADS;
pub(crate) const PATCH_INPUTS: usize = PATCH_PIXELS * PATCH_PIXELS * 3;
/// The learned positions are a square with this side, which is stretched over the picture.
const SIDE: usize = 32;
const ROTATION_BASE: f32 = 10_000.0;
const NORM_EPS: f32 = 1e-5;

/// Bigger pictures are scaled down, since the time for one grows with the square of its size. Enough for a screenshot
/// of 1920x1080 pixels.
const MAX_TOKENS: usize = 1600;
/// The model card's limit for each side.
const MAX_SIDE: usize = 4096;

/// Tokens from here on stand for a part of a picture. The rest of the number is a hash of the picture and the place
/// in it, so whatever compares tokens to see if text is the same, such as the server's cache, also tells pictures
/// apart.
pub const FIRST_PICTURE_TOKEN: u32 = 1 << 31;

/// An RGB picture, row by row from the top.
#[derive(Clone, PartialEq)]
pub struct Picture {
    width: usize,
    height: usize,
    rgb: Vec<u8>,
}

impl Picture {
    pub fn new(width: usize, height: usize, rgb: Vec<u8>) -> Result<Self> {
        ensure!(width > 0 && height > 0, "the picture is empty");
        ensure!(
            width.checked_mul(height).and_then(|n| n.checked_mul(3)) == Some(rgb.len()),
            "a {width}x{height} picture can't have {} bytes",
            rgb.len()
        );
        Ok(Self { width, height, rgb })
    }

    /// Read a PNG, JPEG, GIF (its first frame) or WebP file, and scale it down if it's too big for the model.
    pub fn decode(file: &[u8]) -> Result<Self> {
        let reader = ImageReader::new(Cursor::new(file)).with_guessed_format()?;
        ensure!(reader.format().is_some(), "it isn't a PNG, JPEG, GIF or WebP file");
        let mut decoder = reader.into_decoder()?;
        // Cameras often store pictures sideways, with a note.
        let orientation = decoder.orientation()?;
        let mut image = DynamicImage::from_decoder(decoder)?;
        image.apply_orientation(orientation);
        let image = if image.color().has_alpha() {
            over_checkerboard(&image)
        } else {
            image.into_rgb8()
        };
        let (width, height) = (image.width(), image.height());
        let fits = fitting(width as usize, height as usize);
        let image = if fits == (width as usize, height as usize) {
            image
        } else {
            imageops::resize(&image, fits.0 as u32, fits.1 as u32, imageops::FilterType::Lanczos3)
        };
        Self::new(fits.0, fits.1, image.into_raw())
    }

    /// Rows and columns of tokens.
    fn grid(&self) -> (usize, usize) {
        (self.height.div_ceil(TOKEN_PIXELS), self.width.div_ceil(TOKEN_PIXELS))
    }

    pub fn tokens(&self) -> usize {
        let (rows, columns) = self.grid();
        rows * columns
    }

    /// What stands for this picture in a text.
    pub fn token_ids(&self) -> Vec<u32> {
        let mix = |x: u64| {
            let x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            let x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^ (x >> 31)
        };
        let size = [self.width as u64, self.height as u64].map(u64::to_le_bytes);
        // FNV-1a.
        let hash = size
            .iter()
            .flatten()
            .chain(&self.rgb)
            .fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
                (h ^ u64::from(*b)).wrapping_mul(0x100_0000_01b3)
            });
        (0..self.tokens() as u64)
            .map(|i| FIRST_PICTURE_TOKEN | mix(hash.wrapping_add(i.wrapping_mul(0x9E37_79B9_7F4A_7C15))) as u32)
            .collect()
    }

    /// The pixels of one patch from -1 to 1, and slightly less beyond the edges.
    fn patch(&self, row: usize, column: usize) -> impl Iterator<Item = f32> {
        let at = move |y: usize, x: usize, channel: usize| {
            let inside = y < self.height && x < self.width;
            let value = inside.then(|| self.rgb[(y * self.width + x) * 3 + channel]);
            (value.map_or(-1.0, f32::from) / 255.0 - 0.5) / 0.5
        };
        let (top, left) = (row * PATCH_PIXELS, column * PATCH_PIXELS);
        (0..PATCH_PIXELS * PATCH_PIXELS * 3).map(move |i| {
            let (pixel, channel) = (i / 3, i % 3);
            at(top + pixel / PATCH_PIXELS, left + pixel % PATCH_PIXELS, channel)
        })
    }
}

/// The largest size with the same shape that is within the limits.
fn fitting(width: usize, height: usize) -> (usize, usize) {
    let fits =
        |w: usize, h: usize| w.max(h) <= MAX_SIDE && w.div_ceil(TOKEN_PIXELS) * h.div_ceil(TOKEN_PIXELS) <= MAX_TOKENS;
    if fits(width, height) {
        return (width, height);
    }
    let longest = width.max(height);
    let scaled = |side: usize| {
        let scale = |x: usize| (x * side / longest).max(1);
        (scale(width), scale(height))
    };
    let sides = (1..=MAX_SIDE.min(longest)).rev().map(scaled);
    { sides }.find(|&(w, h)| fits(w, h)).unwrap_or((1, 1))
}

/// Show what's behind transparent pixels as squares in two greys, which is what the model was trained with.
fn over_checkerboard(image: &DynamicImage) -> RgbImage {
    let image = image.to_rgba8();
    RgbImage::from_fn(image.width(), image.height(), |x, y| {
        let [rgb @ .., alpha] = image.get_pixel(x, y).0.map(u32::from);
        let behind = if (x / 8 + y / 8) % 2 == 0 { 204 } else { 153 };
        image::Rgb(rgb.map(|c| ((c * alpha + behind * (255 - alpha) + 127) / 255) as u8))
    })
}

impl std::fmt::Debug for Picture {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "Picture({}x{})", self.width, self.height)
    }
}

#[derive(Deserialize)]
struct Tensor {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

/// Byte offsets (in `u16` elements from the start of the safetensors file) for one ViT layer's BF16 tensors.
#[cfg(any(target_os = "macos", target_os = "linux"))]
#[derive(Clone, Copy)]
pub(crate) struct LayerOffsets {
    pub ln_1_w: usize,
    pub ln_1_b: usize,
    pub q_w: usize,
    pub q_b: usize,
    pub k_w: usize,
    pub k_b: usize,
    pub v_w: usize,
    pub v_b: usize,
    pub out_w: usize,
    pub out_b: usize,
    pub ls_1: usize,
    pub ln_2_w: usize,
    pub ln_2_b: usize,
    pub fc_w: usize,
    pub fc_b: usize,
    pub proj_w: usize,
    pub proj_b: usize,
    pub ls_2: usize,
}

/// Validated `u16` element offsets from `Vision::bytes()` for all BF16 vision tensors used on GPU.
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub(crate) struct Offsets {
    pub patch_embed_w: usize,
    pub ln_pre_w: usize,
    pub ln_pre_b: usize,
    pub layers: Vec<LayerOffsets>,
    pub proj_in_w: usize,
    pub proj_out_w: usize,
}

/// CPU-prepared per-picture inputs (pixels, stretched 2D position embeddings, and 2D RoPE cos/sin pairs).
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub(crate) struct Inputs {
    pub tokens: usize,
    /// `1 + tokens * MERGED` (CLS row + patch rows).
    pub rows: usize,
    /// `[rows - 1, PATCH_INPUTS]` normalized patch pixels.
    pub pixels: Vec<f32>,
    /// `[rows, HIDDEN]` CLS + stretched 2D position embeddings to add after patch projection.
    pub pos_embed: Vec<f32>,
    /// `[rows, HEAD]` interleaved `(cos, sin)` pairs for 2D RoPE.
    pub angles: Vec<f32>,
}

/// The weights, which are read from the file whenever a picture comes.
pub struct Vision {
    map: Mmap,
    /// Where the tensors' data starts.
    start: usize,
    tensors: HashMap<String, Tensor>,
}

impl Vision {
    /// Raw mapped bytes of the safetensors file (page-aligned at offset 0 for zero-copy Metal mapping).
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    pub(crate) fn bytes(&self) -> &[u8] {
        &self.map
    }

    /// Validated `u16` element offset of a BF16 tensor from `self.bytes().as_ptr()`.
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    fn bf16_offset(&self, name: &str, shape: &[usize]) -> Result<usize> {
        let slice = self.tensor(name, shape)?;
        let byte_off = (slice.as_ptr() as usize) - (self.map.as_ptr() as usize);
        ensure!(byte_off.is_multiple_of(2), "{name} is not 2-byte aligned");
        Ok(byte_off / 2)
    }

    /// Validated BF16 offsets for all tensors needed by the GPU vision encoder.
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    pub(crate) fn offsets(&self) -> Result<Offsets> {
        let mut layers = Vec::with_capacity(LAYERS);
        for layer in 0..LAYERS {
            let name = |part: &str| format!("backbone.layers.{layer}.{part}");
            layers.push(LayerOffsets {
                ln_1_w: self.bf16_offset(&name("ln_1.weight"), &[HIDDEN])?,
                ln_1_b: self.bf16_offset(&name("ln_1.bias"), &[HIDDEN])?,
                q_w: self.bf16_offset(&name("self_attn.q_proj.weight"), &[HIDDEN, HIDDEN])?,
                q_b: self.bf16_offset(&name("self_attn.q_proj.bias"), &[HIDDEN])?,
                k_w: self.bf16_offset(&name("self_attn.k_proj.weight"), &[HIDDEN, HIDDEN])?,
                k_b: self.bf16_offset(&name("self_attn.k_proj.bias"), &[HIDDEN])?,
                v_w: self.bf16_offset(&name("self_attn.v_proj.weight"), &[HIDDEN, HIDDEN])?,
                v_b: self.bf16_offset(&name("self_attn.v_proj.bias"), &[HIDDEN])?,
                out_w: self.bf16_offset(&name("self_attn.out_proj.weight"), &[HIDDEN, HIDDEN])?,
                out_b: self.bf16_offset(&name("self_attn.out_proj.bias"), &[HIDDEN])?,
                ls_1: self.bf16_offset(&name("ls_1.gamma"), &[HIDDEN])?,
                ln_2_w: self.bf16_offset(&name("ln_2.weight"), &[HIDDEN])?,
                ln_2_b: self.bf16_offset(&name("ln_2.bias"), &[HIDDEN])?,
                fc_w: self.bf16_offset(&name("mlp.c_fc.weight"), &[MLP, HIDDEN])?,
                fc_b: self.bf16_offset(&name("mlp.c_fc.bias"), &[MLP])?,
                proj_w: self.bf16_offset(&name("mlp.c_proj.weight"), &[HIDDEN, MLP])?,
                proj_b: self.bf16_offset(&name("mlp.c_proj.bias"), &[HIDDEN])?,
                ls_2: self.bf16_offset(&name("ls_2.gamma"), &[HIDDEN])?,
            });
        }
        Ok(Offsets {
            patch_embed_w: self.bf16_offset("backbone.embeddings.patch_embedding.weight", &[HIDDEN, PATCH_INPUTS])?,
            ln_pre_w: self.bf16_offset("backbone.ln_pre.weight", &[HIDDEN])?,
            ln_pre_b: self.bf16_offset("backbone.ln_pre.bias", &[HIDDEN])?,
            layers,
            proj_in_w: self.bf16_offset("proj_in.weight", &[MLP, HIDDEN * MERGED])?,
            proj_out_w: self.bf16_offset("proj_out.weight", &[OUTPUT, MLP])?,
        })
    }

    /// Extracts normalized patch pixels, stretched 2D position embeddings, and 2D RoPE angles on the CPU.
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    pub(crate) fn prepare_inputs(&self, picture: &Picture) -> Result<Inputs> {
        let (rows_grid, columns) = picture.grid();
        let tokens = rows_grid * columns;
        let places: Vec<(usize, usize)> = (0..tokens * MERGED)
            .map(|i| {
                let (token, part) = (i / MERGED, i % MERGED);
                (token / columns * 2 + part / 2, token % columns * 2 + part % 2)
            })
            .collect();
        let pixels = pool::map(places.len(), |i| {
            picture.patch(places[i].0, places[i].1).collect::<Vec<_>>()
        })
        .concat();
        let positions = self.floats("backbone.embeddings.position_embedding", &[SIDE * SIDE, HIDDEN])?;
        let class = self.floats("backbone.embeddings.class_embedding", &[HIDDEN])?;
        let class_position = self.floats("backbone.embeddings.cls_position_embedding", &[HIDDEN])?;
        let rows = 1 + places.len();
        let mut pos_embed = vec![0.0f32; rows * HIDDEN];
        for (dst, (a, b)) in pos_embed[..HIDDEN].iter_mut().zip(class.iter().zip(&class_position)) {
            *dst = a + b;
        }
        each_row(&mut pos_embed[HIDDEN..], HIDDEN, |i, row| {
            let (vertical, horizontal) = (stretch(places[i].0, rows_grid * 2), stretch(places[i].1, columns * 2));
            for (j, dst) in row.iter_mut().enumerate() {
                let mut position = 0.0;
                for (r, a) in vertical {
                    for (c, b) in horizontal {
                        position += positions[(r * SIDE + c) * HIDDEN + j] * (a * b);
                    }
                }
                *dst = position;
            }
        });
        let mut angles = Vec::with_capacity(rows * HEAD);
        for (r, c) in std::iter::once((0, 0)).chain(places.iter().map(|&(r, c)| (r + 1, c + 1))) {
            for (cos, sin) in rotation((r, c)) {
                angles.push(cos);
                angles.push(sin);
            }
        }
        Ok(Inputs {
            tokens,
            rows,
            pixels,
            pos_embed,
            angles,
        })
    }
    /// Open a safetensors file with the tensors of `model.visual`.
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        // SAFETY: the mapping is read-only; the file must not be truncated while in use.
        let map = unsafe { Mmap::map(&file)? };
        let length = map.first_chunk().context("the vision file is too short")?;
        let start = usize::try_from(u64::from_le_bytes(*length))?.checked_add(8);
        let header = start.and_then(|start| map.get(8..start));
        let mut header: HashMap<String, serde_json::Value> =
            serde_json::from_slice(header.context("the vision file is incomplete")?)?;
        header.remove("__metadata__");
        let tensors = header.into_iter().map(|(k, v)| Ok((k, serde_json::from_value(v)?)));
        Ok(Self {
            tensors: tensors.collect::<Result<_>>()?,
            start: 8 + usize::try_from(u64::from_le_bytes(*length))?,
            map,
        })
    }

    fn tensor(&self, name: &str, shape: &[usize]) -> Result<&[[u8; 2]]> {
        let tensor = self.tensors.get(&format!("model.visual.{name}"));
        let tensor = tensor.with_context(|| format!("the vision file has no {name}"))?;
        ensure!(
            tensor.dtype == "BF16" && tensor.shape == shape,
            "{name} has an unexpected type or shape"
        );
        let [from, to] = tensor.data_offsets;
        let bytes = self.map[self.start..].get(from..to);
        let (values, _) = bytes.context("the vision file is incomplete")?.as_chunks();
        ensure!(
            values.len() == shape.iter().product::<usize>(),
            "{name} has the wrong size"
        );
        Ok(values)
    }

    fn floats(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        Ok(self.tensor(name, shape)?.iter().map(|b| float(*b)).collect())
    }

    /// Multiply rows of `inputs` values by a weight matrix.
    fn linear(&self, name: &str, x: &[f32], [outputs, inputs]: [usize; 2]) -> Result<Vec<f32>> {
        let weights = self.tensor(&format!("{name}.weight"), &[outputs, inputs])?;
        Ok(Columns::new(outputs, inputs, |o, i| float(weights[o * inputs + i])).times(x))
    }

    fn linear_with_bias(&self, name: &str, x: &[f32], shape: [usize; 2]) -> Result<Vec<f32>> {
        let bias = self.floats(&format!("{name}.bias"), &shape[..1])?;
        let mut out = self.linear(name, x, shape)?;
        each_row(&mut out, shape[0], |_, row| {
            row.iter_mut().zip(&bias).for_each(|(y, b)| *y += b)
        });
        Ok(out)
    }

    fn norm(&self, name: &str, x: &[f32]) -> Result<Vec<f32>> {
        let weight = self.floats(&format!("{name}.weight"), &[HIDDEN])?;
        let bias = self.floats(&format!("{name}.bias"), &[HIDDEN])?;
        let mut out = x.to_vec();
        each_row(&mut out, HIDDEN, |_, row| {
            let mean = (row.iter().map(|&x| f64::from(x)).sum::<f64>() / HIDDEN as f64) as f32;
            let squares = row.iter().map(|&x| f64::from(x - mean).powi(2)).sum::<f64>();
            let scale = 1.0 / ((squares / HIDDEN as f64) as f32 + NORM_EPS).sqrt();
            for ((x, w), b) in row.iter_mut().zip(&weight).zip(&bias) {
                *x = (*x - mean) * scale * w + b;
            }
        });
        Ok(out)
    }

    /// One vector of [`OUTPUT`] values for each token, row by row.
    pub fn encode(&self, picture: &Picture) -> Result<Vec<f32>> {
        let (rows, columns) = picture.grid();
        // Patches of the same token are together.
        let places: Vec<(usize, usize)> = (0..rows * columns * MERGED)
            .map(|i| {
                let (token, part) = (i / MERGED, i % MERGED);
                (token / columns * 2 + part / 2, token % columns * 2 + part % 2)
            })
            .collect();

        let pixels = pool::map(places.len(), |i| {
            picture.patch(places[i].0, places[i].1).collect::<Vec<_>>()
        });
        let inputs = PATCH_PIXELS * PATCH_PIXELS * 3;
        let patches = self.linear(
            "backbone.embeddings.patch_embedding",
            &pixels.concat(),
            [HIDDEN, inputs],
        )?;
        let positions = self.floats("backbone.embeddings.position_embedding", &[SIDE * SIDE, HIDDEN])?;
        // The first row isn't a patch, but a place for the layers to note things.
        let class = self.floats("backbone.embeddings.class_embedding", &[HIDDEN])?;
        let class_position = self.floats("backbone.embeddings.cls_position_embedding", &[HIDDEN])?;
        let mut x: Vec<f32> = class.iter().zip(&class_position).map(|(a, b)| a + b).collect();
        x.extend(patches);
        each_row(&mut x[HIDDEN..], HIDDEN, |i, row| {
            let (vertical, horizontal) = (stretch(places[i].0, rows * 2), stretch(places[i].1, columns * 2));
            for (j, x) in row.iter_mut().enumerate() {
                let mut position = 0.0;
                for (r, a) in vertical {
                    for (c, b) in horizontal {
                        position += positions[(r * SIDE + c) * HIDDEN + j] * (a * b);
                    }
                }
                *x += position;
            }
        });

        let angles: Vec<[(f32, f32); HEAD / 2]> = [(0, 0)]
            .into_iter()
            .chain(places.iter().map(|(r, c)| (r + 1, c + 1)))
            .map(rotation)
            .collect();
        let mut x = self.norm("backbone.ln_pre", &x)?;
        for layer in 0..LAYERS {
            let name = |part: &str| format!("backbone.layers.{layer}.{part}");
            let attended = self.attention(&name("self_attn"), &self.norm(&name("ln_1"), &x)?, &angles)?;
            self.add_scaled(&mut x, &attended, &name("ls_1.gamma"))?;
            let mut wide = self.linear_with_bias(&name("mlp.c_fc"), &self.norm(&name("ln_2"), &x)?, [MLP, HIDDEN])?;
            each_row(&mut wide, MLP, |_, row| gelu(row));
            let mixed = self.linear_with_bias(&name("mlp.c_proj"), &wide, [HIDDEN, MLP])?;
            self.add_scaled(&mut x, &mixed, &name("ls_2.gamma"))?;
        }
        let mut merged = self.linear("proj_in", &x[HIDDEN..], [MLP, HIDDEN * MERGED])?;
        each_row(&mut merged, MLP, |_, row| gelu(row));
        self.linear("proj_out", &merged, [OUTPUT, MLP])
    }

    fn add_scaled(&self, x: &mut [f32], more: &[f32], scale: &str) -> Result<()> {
        let scale = self.floats(scale, &[HIDDEN])?;
        each_row(x, HIDDEN, |i, row| {
            for ((x, y), s) in row.iter_mut().zip(&more[i * HIDDEN..]).zip(&scale) {
                *x += s * y;
            }
        });
        Ok(())
    }

    fn attention(&self, name: &str, x: &[f32], angles: &[[(f32, f32); HEAD / 2]]) -> Result<Vec<f32>> {
        let project = |part: &str| self.linear_with_bias(&format!("{name}.{part}"), x, [HIDDEN, HIDDEN]);
        let (mut queries, mut keys, values) = (project("q_proj")?, project("k_proj")?, project("v_proj")?);
        for rotated in [&mut queries, &mut keys] {
            each_row(rotated, HIDDEN, |i, row| {
                for head in row.chunks_exact_mut(HEAD) {
                    for (pair, (cos, sin)) in head.as_chunks_mut::<2>().0.iter_mut().zip(&angles[i]) {
                        *pair = [pair[0] * cos - pair[1] * sin, pair[1] * cos + pair[0] * sin];
                    }
                }
            });
        }
        let count = angles.len();
        let of_head = |all: &[f32], head: usize, i: usize| all[i * HIDDEN + head * HEAD..][..HEAD].to_vec();
        let heads = pool::map(HEADS, |head| {
            let keys = Columns::new(count, HEAD, |i, j| keys[i * HIDDEN + head * HEAD + j]);
            let values = Columns::new(HEAD, count, |j, i| values[i * HIDDEN + head * HEAD + j]);
            (keys, values)
        });
        // A few rows at a time, since all scores of a big picture together would take gigabytes.
        let block = block(count);
        let groups: Vec<Range<usize>> = (0..count).step_by(block).map(|i| i..count.min(i + block)).collect();
        let attended = pool::map(groups.len(), |g| {
            let rows = groups[g].clone();
            let mut out = vec![0.0; rows.len() * HIDDEN];
            for (head, (keys, values)) in heads.iter().enumerate() {
                let queries: Vec<f32> = rows.clone().flat_map(|i| of_head(&queries, head, i)).collect();
                let mut scores = vec![0.0; rows.len() * count];
                keys.times_block(&queries, &mut scores);
                scores.chunks_exact_mut(count).for_each(softmax);
                let mut mixed = vec![0.0; rows.len() * HEAD];
                values.times_block(&scores, &mut mixed);
                for (out, mixed) in out.chunks_exact_mut(HIDDEN).zip(mixed.chunks_exact(HEAD)) {
                    out[head * HEAD..][..HEAD].copy_from_slice(mixed);
                }
            }
            out
        });
        self.linear_with_bias(&format!("{name}.out_proj"), &attended.concat(), [HIDDEN, HIDDEN])
    }
}

fn float(bytes: [u8; 2]) -> f32 {
    bf16::from_le_bytes(bytes).to_f32()
}

fn each_row(x: &mut [f32], width: usize, f: impl Fn(usize, &mut [f32]) + Sync) {
    let mut rows: Vec<&mut [f32]> = x.chunks_exact_mut(width).collect();
    pool::for_each_mut(&mut rows, |i, row| f(i, row));
}

/// The two learned positions around a patch, when `count` patches cover the whole side, and their weights.
fn stretch(i: usize, count: usize) -> [(usize, f32); 2] {
    let at = (i as f32 + 0.5) * SIDE as f32 / count as f32 - 0.5;
    let part = at - at.floor();
    let clamp = |x: f32| x.clamp(0.0, SIDE as f32 - 1.0) as usize;
    [(clamp(at.floor()), 1.0 - part), (clamp(at.floor() + 1.0), part)]
}

/// Cosines and sines for a patch: the column turns the first half of each head, the row the second.
fn rotation((row, column): (usize, usize)) -> [(f32, f32); HEAD / 2] {
    std::array::from_fn(|i| {
        let half = HEAD / 4;
        let place = if i < half { column } else { row };
        let angle = place as f32 / ROTATION_BASE.powf((i % half) as f32 / half as f32);
        (angle.cos(), angle.sin())
    })
}

/// Rows that are multiplied together, and columns: as many as fit in the CPU's registers.
const ROWS: usize = 6;
const WIDTH: usize = 16;
/// Most rows for one thread at a time.
const BLOCK: usize = 8 * ROWS;

/// Rows for one thread at a time: at most [`BLOCK`], in a number of parts that all threads can share evenly. With
/// 17 parts for 12 threads, 7 of them would wait for the last 5 parts.
fn block(rows: usize) -> usize {
    let threads = pool::threads();
    rows.div_ceil(rows.div_ceil(threads * BLOCK) * threads).max(1)
}

/// `a * b + c`, rounded once where that is fast.
#[inline(always)]
fn multiply_add(a: f32, b: f32, c: f32) -> f32 {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

/// A matrix stored in groups of [`WIDTH`] outputs, in the order that products need them.
struct Columns {
    outputs: usize,
    inputs: usize,
    groups: Vec<Vec<[f32; WIDTH]>>,
}

impl Columns {
    /// `weight` is given an output and an input.
    fn new(outputs: usize, inputs: usize, weight: impl Fn(usize, usize) -> f32 + Sync) -> Self {
        let groups = pool::map(outputs.div_ceil(WIDTH), |g| {
            let at = |i, w| {
                if g * WIDTH + w < outputs {
                    weight(g * WIDTH + w, i)
                } else {
                    0.0
                }
            };
            (0..inputs).map(|i| std::array::from_fn(|w| at(i, w))).collect()
        });
        Self {
            outputs,
            inputs,
            groups,
        }
    }

    /// Multiply any number of rows, in parallel.
    fn times(&self, x: &[f32]) -> Vec<f32> {
        let rows = x.len() / self.inputs;
        let mut out = vec![0.0; rows * self.outputs];
        let mut parts: Vec<_> = out
            .chunks_mut(block(rows) * self.outputs)
            .zip(x.chunks(block(rows) * self.inputs))
            .collect();
        pool::for_each_mut(&mut parts, |_, (out, x)| self.times_block(x, out));
        out
    }

    /// Multiply rows on this thread. Each group of weights is used for all of them while it's in the cache.
    fn times_block(&self, x: &[f32], out: &mut [f32]) {
        for (g, group) in self.groups.iter().enumerate() {
            let columns = g * WIDTH..self.outputs.min((g + 1) * WIDTH);
            let few = x.chunks(ROWS * self.inputs).zip(out.chunks_mut(ROWS * self.outputs));
            for (x, out) in few {
                match x.len() / self.inputs {
                    1 => self.times_few::<1>(x, group, out, &columns),
                    2 => self.times_few::<2>(x, group, out, &columns),
                    3 => self.times_few::<3>(x, group, out, &columns),
                    4 => self.times_few::<4>(x, group, out, &columns),
                    5 => self.times_few::<5>(x, group, out, &columns),
                    _ => self.times_few::<ROWS>(x, group, out, &columns),
                }
            }
        }
    }

    fn times_few<const N: usize>(&self, x: &[f32], group: &[[f32; WIDTH]], out: &mut [f32], columns: &Range<usize>) {
        assert_eq!(x.len(), N * self.inputs);
        let rows: [&[f32]; N] = std::array::from_fn(|r| &x[r * self.inputs..][..self.inputs]);
        let sums = sums_of_products(&rows, group);
        for (sums, out) in sums.iter().zip(out.chunks_exact_mut(self.outputs)) {
            out[columns.clone()].copy_from_slice(&sums[..columns.len()]);
        }
    }
}

/// For each row, the sums over all inputs of that input times its weights.
#[cfg(not(target_arch = "aarch64"))]
fn sums_of_products<const N: usize>(rows: &[&[f32]; N], weights: &[[f32; WIDTH]]) -> [[f32; WIDTH]; N] {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: the CPU has both.
        return unsafe { sums_of_products_avx2(rows, weights) };
    }
    let mut sums = [[0.0f32; WIDTH]; N];
    for (i, weights) in weights.iter().enumerate() {
        for (sums, row) in sums.iter_mut().zip(rows) {
            let x = row[i];
            for (sum, w) in sums.iter_mut().zip(weights) {
                *sum = multiply_add(x, *w, *sum);
            }
        }
    }
    sums
}

/// The same with AVX2: the sums of six rows just fit in its registers, and each product is rounded once, as with NEON.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn sums_of_products_avx2<const N: usize>(rows: &[&[f32]; N], weights: &[[f32; WIDTH]]) -> [[f32; WIDTH]; N] {
    use std::arch::x86_64::*;
    assert!(rows.iter().all(|row| row.len() == weights.len()));
    let mut sums = [[_mm256_setzero_ps(); WIDTH / 8]; N];
    for (i, weights) in weights.iter().enumerate() {
        // SAFETY: loads stay within `weights`, and every row is as long as `weights`.
        unsafe {
            let weights: [_; WIDTH / 8] = std::array::from_fn(|v| _mm256_loadu_ps(weights.as_ptr().add(v * 8)));
            for r in 0..N {
                let x = _mm256_broadcast_ss(&*rows[r].as_ptr().add(i));
                for v in 0..WIDTH / 8 {
                    sums[r][v] = _mm256_fmadd_ps(weights[v], x, sums[r][v]);
                }
            }
        }
    }
    let mut out = [[0.0; WIDTH]; N];
    for (out, sums) in out.iter_mut().zip(&sums) {
        for (v, sum) in sums.iter().enumerate() {
            // SAFETY: a row of `out` has `WIDTH` elements.
            unsafe { _mm256_storeu_ps(out.as_mut_ptr().add(v * 8), *sum) };
        }
    }
    out
}

/// The same in NEON, since compilers don't keep all the sums in registers by themselves.
#[cfg(target_arch = "aarch64")]
fn sums_of_products<const N: usize>(rows: &[&[f32]; N], weights: &[[f32; WIDTH]]) -> [[f32; WIDTH]; N] {
    use std::arch::aarch64::*;
    assert!(rows.iter().all(|row| row.len() == weights.len()));
    // SAFETY: all 64-bit ARM CPUs have NEON. Loads and stores stay within `weights` and `out`, and every row is as
    // long as `weights`.
    unsafe {
        let mut sums = [[vdupq_n_f32(0.0); WIDTH / 4]; N];
        for (i, weights) in weights.iter().enumerate() {
            let weights: [_; WIDTH / 4] = std::array::from_fn(|v| vld1q_f32(weights.as_ptr().add(v * 4)));
            for r in 0..N {
                let x = vld1q_dup_f32(rows[r].as_ptr().add(i));
                for v in 0..WIDTH / 4 {
                    sums[r][v] = vfmaq_f32(sums[r][v], weights[v], x);
                }
            }
        }
        let mut out = [[0.0; WIDTH]; N];
        for (out, sums) in out.iter_mut().zip(&sums) {
            for (v, sum) in sums.iter().enumerate() {
                vst1q_f32(out.as_mut_ptr().add(v * 4), *sum);
            }
        }
        out
    }
}

/// `e^x` for `x` up to 0, with an error of a few units in the last place. Unlike `f32::exp`, compilers can
/// do several at once.
#[inline(always)]
fn exp(x: f32) -> f32 {
    let x = x.max(-87.0);
    let n = (x * std::f32::consts::LOG2_E).round_ties_even();
    // ln 2 in two parts, so that the remainder is precise.
    let r = multiply_add(n, 2.121_944_4e-4, multiply_add(n, -0.693_359_4, x));
    let mut sum = 1.0 / 5040.0;
    for c in [1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0] {
        sum = multiply_add(sum, r, c);
    }
    sum * f32::from_bits(((n as i32 + 127) << 23) as u32)
}

/// Turn a query's products with all keys into weights.
fn softmax(scores: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the CPU has it.
        return unsafe { softmax_avx2(scores) };
    }
    softmax_plain(scores)
}

#[inline(always)]
fn softmax_plain(scores: &mut [f32]) {
    let scale = 1.0 / (HEAD as f32).sqrt();
    let most = scores.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    scores.iter_mut().for_each(|s| *s = exp((*s - most) * scale));
    let total: f32 = scores.iter().sum();
    scores.iter_mut().for_each(|s| *s /= total);
}

/// The same steps, eight at a time: without AVX2, compilers can't even round several numbers at once.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn softmax_avx2(scores: &mut [f32]) {
    softmax_plain(scores)
}

/// `x` times the chance that a normally distributed number is below `x`.
fn gelu(row: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the CPU has it.
        return unsafe { gelu_avx2(row) };
    }
    gelu_plain(row)
}

#[inline(always)]
fn gelu_plain(row: &mut [f32]) {
    for x in row {
        // Abramowitz and Stegun 7.1.26, with an error below 1.5e-7.
        let z = x.abs() * std::f32::consts::FRAC_1_SQRT_2;
        let t = 1.0 / (1.0 + 0.327_591_1 * z);
        let mut sum = 1.061_405_4;
        for c in [-1.453_152_1, 1.421_413_8, -0.284_496_72, 0.254_829_6] {
            sum = multiply_add(sum, t, c);
        }
        let above = 0.5 * sum * t * exp(-z * z);
        *x *= if *x > 0.0 { 1.0 - above } else { above };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn gelu_avx2(row: &mut [f32]) {
    gelu_plain(row)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The same picture as in `tools/exploration/6_vision.py`.
    fn pattern(width: usize, height: usize) -> Picture {
        let value = |i: usize| {
            let (x, y, c) = (i / 3 % width, i / 3 / width, i % 3);
            ((x * (c + 1) * 3 + y * (3 - c) * 2) % 256) as u8
        };
        Picture::new(width, height, (0..width * height * 3).map(value).collect()).unwrap()
    }

    #[test]
    fn functions_are_precise() {
        for i in 0..2000 {
            let x = i as f32 * -0.04;
            assert!((exp(x) / x.exp() - 1.0).abs() < 1e-6, "exp({x})");
        }
        let mut x = [-3.0, -0.5, 0.0, 1.0, 9.0];
        gelu(&mut x);
        let right = [-0.004_049_694, -0.154_268_77, 0.0, 0.841_344_7, 9.0];
        assert!(x.iter().zip(right).all(|(a, b)| (a - b).abs() < 1e-6), "{x:?}");
    }

    /// Eight at a time gives the same bits as one by one.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn avx2_functions_match_the_plain_ones() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let random = |i: usize| (i as u32).wrapping_mul(2_654_435_761).rotate_left(13) as f32 / 1e8 - 20.0;
        let x: Vec<f32> = (0..1003).map(random).collect();
        let bits = |x: &[f32]| x.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let (mut plain, mut wide) = (x.clone(), x.clone());
        softmax_plain(&mut plain);
        // SAFETY: the CPU has it.
        unsafe { softmax_avx2(&mut wide) };
        assert_eq!(bits(&plain), bits(&wide));
        let (mut plain, mut wide) = (x.clone(), x);
        gelu_plain(&mut plain);
        // SAFETY: the CPU has it.
        unsafe { gelu_avx2(&mut wide) };
        assert_eq!(bits(&plain), bits(&wide));
    }

    /// The AVX2 kernel rounds each product once, like the plain loop does where that's fast.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn avx2_sums_are_rounded_once() {
        if !(std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")) {
            return;
        }
        let random = |i: usize| (i as u32).wrapping_mul(2_654_435_761).rotate_left(13) as f32 / 4e9 - 0.5;
        let weights: Vec<[f32; WIDTH]> = (0..77)
            .map(|i| std::array::from_fn(|w| random(i * WIDTH + w)))
            .collect();
        let rows: Vec<Vec<f32>> = (0..ROWS)
            .map(|r| (0..77).map(|i| random(9000 + r * 77 + i)).collect())
            .collect();
        let rows: [&[f32]; ROWS] = std::array::from_fn(|r| &rows[r][..]);
        // SAFETY: the CPU has both.
        let got = unsafe { sums_of_products_avx2(&rows, &weights) };
        for (got, row) in got.iter().zip(rows) {
            let mut right = [0.0f32; WIDTH];
            for (x, weights) in row.iter().zip(&weights) {
                right
                    .iter_mut()
                    .zip(weights)
                    .for_each(|(sum, w)| *sum = x.mul_add(*w, *sum));
            }
            assert_eq!(got.map(f32::to_bits), right.map(f32::to_bits));
        }
    }

    #[test]
    fn products_dont_depend_on_the_number_of_rows() {
        let (outputs, inputs) = (37, 23);
        let weight = |o: usize, i: usize| ((o * 31 + i * 17) % 101) as f32 / 101.0 - 0.5;
        let x: Vec<f32> = (0..14 * inputs).map(|i| (i % 97) as f32 / 97.0 - 0.4).collect();
        let matrix = Columns::new(outputs, inputs, weight);
        let all = matrix.times(&x);
        for (row, x) in x.chunks_exact(inputs).enumerate() {
            let one = matrix.times(x);
            assert_eq!(one, all[row * outputs..][..outputs]);
            let right: f32 = (0..inputs).map(|i| x[i] * weight(36, i)).sum();
            assert!((one[36] - right).abs() < 1e-5);
        }
    }

    #[test]
    fn files_are_decoded() {
        let encode = |image: DynamicImage, format| {
            let mut file = Cursor::new(Vec::new());
            image.write_to(&mut file, format).unwrap();
            file.into_inner()
        };
        let right = pattern(50, 30);
        let image = RgbImage::from_raw(50, 30, right.rgb.clone()).unwrap();
        let png = encode(image.clone().into(), image::ImageFormat::Png);
        assert!(Picture::decode(&png).unwrap() == right);
        let webp = encode(image.clone().into(), image::ImageFormat::WebP);
        assert!(Picture::decode(&webp).unwrap() == right);
        let jpeg = Picture::decode(&encode(image.into(), image::ImageFormat::Jpeg)).unwrap();
        assert_eq!((jpeg.width, jpeg.height), (50, 30));
        assert!(Picture::decode(&png[..png.len() / 2]).is_err());
        assert!(Picture::decode(b"BM, or something else").is_err());

        // Half transparent red over the light and the dark square.
        let clear = image::RgbaImage::from_pixel(16, 8, image::Rgba([255, 0, 0, 128]));
        let clear = Picture::decode(&encode(clear.into(), image::ImageFormat::Png)).unwrap();
        assert_eq!(
            (&clear.rgb[..3], &clear.rgb[24..27]),
            (&[230, 102, 102][..], &[204, 76, 76][..])
        );

        let long = encode(RgbImage::new(8192, 90).into(), image::ImageFormat::Png);
        let long = Picture::decode(&long).unwrap();
        assert_eq!((long.width, long.height), (4096, 45));
    }

    #[test]
    fn big_pictures_are_scaled_down() {
        assert_eq!(fitting(1920, 1080), (1920, 1080));
        assert_eq!(fitting(1600, 1600), (1600, 1600));
        assert_eq!(fitting(1601, 1601), (1600, 1600));
        assert_eq!(fitting(9000, 3), (4096, 1));
        let (width, height) = fitting(3840, 2160);
        assert!(width > 2000 && (width * 9).abs_diff(height * 16) < 16);
    }

    #[test]
    fn token_ids_tell_pictures_apart() {
        let ids = pattern(100, 70).token_ids();
        assert!(ids.len() == 6 && ids.iter().all(|&t| t >= FIRST_PICTURE_TOKEN));
        assert_eq!(ids, pattern(100, 70).token_ids());
        let mut other = pattern(100, 70);
        other.rgb[20_999] ^= 1;
        // The same pixels in another shape.
        let wide = Picture::new(70, 100, pattern(100, 70).rgb).unwrap();
        for other in [other.token_ids(), wide.token_ids()] {
            assert!(ids.iter().zip(&other).all(|(a, b)| a != b));
        }
    }

    #[test]
    fn pictures_are_padded_to_whole_tokens() {
        let picture = pattern(100, 70);
        assert_eq!(picture.tokens(), 6);
        let last: Vec<f32> = picture.patch(3, 5).collect();
        assert!(last.iter().all(|&x| x == (-1.0 / 255.0 - 0.5) / 0.5));
        assert!(Picture::new(2, 2, vec![0; 11]).is_err());
        assert!(Picture::new(0, 2, vec![]).is_err());
    }

    #[test]
    #[ignore = "needs the vision weights"]
    fn matches_the_reference() {
        let vision = Vision::open(&crate::models::find_vision()).unwrap();
        let out = vision.encode(&pattern(100, 70)).unwrap();
        let bytes = include_bytes!("../tests/reference/vision.f32");
        let right: Vec<f32> = bytes.as_chunks().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        assert_eq!(out.len(), right.len());
        let square = |x: f32| f64::from(x).powi(2);
        let wrong: f64 = out.iter().zip(&right).map(|(a, b)| square(a - b)).sum();
        let error = (wrong / right.iter().map(|&x| square(x)).sum::<f64>()).sqrt();
        println!("relative error {error:.2e}");
        assert!(error < 1e-4, "relative error {error}");
    }

    #[test]
    #[ignore = "needs the vision weights; prints times"]
    fn speed() {
        let vision = Vision::open(&crate::models::find_vision()).unwrap();
        for (width, height) in [(640, 480), (1280, 960)] {
            let (picture, start) = (pattern(width, height), std::time::Instant::now());
            vision.encode(&picture).unwrap();
            let seconds = start.elapsed().as_secs_f64();
            println!("{width}x{height}, {} tokens: {seconds:.2} s", picture.tokens());
        }
    }
}
