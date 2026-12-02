//! lokal-n1's image encoder (Inkling 2's: a ViT with 2-D rotary attention and a CLS row, then a 2x2 merge
//! into the text model's width), written against [`Ops`]; and how an image becomes its input.
//!
//! As the reference processor (vLLM's Inkling 2), an image is not resized: it is padded (with the value -1)
//! to whole 40x40-pixel cells, each cell is one prompt token, and each cell is 2x2 native 20x20 patches for
//! the encoder. Transparent images are first composited on a gray checkerboard. The patch values, the
//! interpolated position table and the rotary angles are computed here on the host in f32 with the
//! reference's roundings; the 23 layers run on the GPU. The encoder's matrices are 4-bit in the file
//! (group 32), the patch embedding bf16.

use super::ops::Ops;
use crate::backend::{Device, Ptr};
use crate::media::Picture;
use crate::models::weights::Weights;

/// Pixels per side of a prompt token's cell, and of a native patch.
const CELL: usize = 40;
const PATCH: usize = 20;
/// Values per native patch (py, px, channel).
const FEAT: usize = PATCH * PATCH * 3;
/// Encoder width, layers, MLP width, merge projection width, position table side.
const W: usize = 1024;
const LAYERS: usize = 23;
const MLP: usize = 4096;
const PROJ: usize = 4096;
const GRID: usize = 32;
const HEAD: usize = 64;
const EPS: f32 = 1e-5;
/// Rows of the patch embedding per launch (the grid's y limit).
const BMV_ROWS: usize = 65535;

/// CLIP normalization of the reference processor: `bf16((v / 255 - mean) / clip_std)`, then to [-1, 1] as
/// `bf16(2 * (x * std + mean) - 1)` (two slightly different stds, as there).
const MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
const CLIP_STD: [f32; 3] = [0.26862954, 0.2613026, 0.2757771];
const STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];

/// Prompt tokens of a w x h image.
pub fn tokens(w: usize, h: usize) -> usize { h.div_ceil(CELL) * w.div_ceil(CELL) }

/// f32 rounded to bf16 (nearest even), as f32.
fn rbf(x: f32) -> f32 {
    let u = x.to_bits();
    f32::from_bits((u.wrapping_add(0x7fff + ((u >> 16) & 1))) & 0xffff_0000)
}

fn f32_bytes(v: &[f32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_ne_bytes()).collect() }

/// RGB of a picture; transparent ones composited on the reference's checkerboard (8-pixel squares of 204 / 153).
fn rgb(p: &Picture) -> Vec<u8> {
    let mut out = Vec::with_capacity(p.w * p.h * 3);
    for y in 0..p.h {
        for x in 0..p.w {
            let px = &p.rgba[(y * p.w + x) * 4..][..4];
            if p.alpha {
                let bg: u32 = if (x / 8 + y / 8) % 2 == 0 { 204 } else { 153 };
                let a = px[3] as u32;
                for &c in &px[..3] {
                    out.push(((c as u32 * a + bg * (255 - a) + 127) / 255) as u8);
                }
            } else {
                out.extend_from_slice(&px[..3]);
            }
        }
    }
    out
}

/// The encoder's input values of raw pixel value v (-1: padding) in channel c.
fn normalize(v: f32, c: usize) -> f32 {
    let x = rbf((v / 255.0 - MEAN[c]) / CLIP_STD[c]);
    rbf(2.0 * (x * STD[c] + MEAN[c]) - 1.0)
}

/// Bilinear source coordinates (align_corners=False, clamped) of index i of `target` on a `GRID` side.
fn source(i: usize, target: usize) -> (usize, usize, f32, f32) {
    let coord = (GRID as f32 * (i as f32 + 0.5)) / target as f32 - 0.5;
    let coord = coord.min(GRID as f32 - 1.0).max(0.0);
    let s0 = coord.floor() as usize;
    let s1 = (s0 + 1).min(GRID - 1);
    let w1 = coord - s0 as f32;
    (s0, s1, 1.0 - w1, w1)
}

fn lerp(a: f32, b: f32, wa: f32, wb: f32) -> f32 { if wa >= wb { a.mul_add(wa, b * wb) } else { b.mul_add(wb, a * wa) } }

#[derive(Clone, Copy)]
struct Q4 {
    codes: Ptr,
    scale: Ptr,
    n: usize,
    k: usize,
}

struct Layer {
    ln1: (Ptr, Ptr),
    ln2: (Ptr, Ptr),
    ls1: Ptr,
    ls2: Ptr,
    qkv: [Q4; 3],
    qkv_b: Ptr,
    o: Q4,
    o_b: Ptr,
    fc: Q4,
    fc_b: Ptr,
    proj: Q4,
    proj_b: Ptr,
}

/// Buffers for images of up to `cap` encoder rows (kept for the next image, grown when one needs more).
struct Scratch {
    cap: usize,
    patches: Ptr,
    hidden: Ptr,
    normed: Ptr,
    qkv: Ptr,
    att: Ptr,
    o: Ptr,
    mlp: Ptr,
    cs: Ptr,
}

impl Scratch {
    fn ptrs(&self) -> [Ptr; 8] { [self.patches, self.hidden, self.normed, self.qkv, self.att, self.o, self.mlp, self.cs] }
}

pub struct Vision {
    patch_w: Ptr,
    /// position table [GRID * GRID, W] (host, bf16 values)
    pos: Vec<f32>,
    class: Vec<f32>,
    cls_pos: Vec<f32>,
    ln_pre: (Ptr, Ptr),
    layers: Vec<Layer>,
    proj_in: Q4,
    proj_out: Q4,
    /// the text model's width
    out: usize,
    /// inverse rotary frequencies of the 16 pairs per axis
    inv_freq: [f32; HEAD / 4],
    s: Option<Scratch>,
}

impl Vision {
    pub fn load(w: &Weights, gpu: &dyn Device, out: usize) -> crate::Result<Self> {
        let p = "model.visual.";
        let up = |name: &str| -> crate::Result<Ptr> { gpu.upload(w.bytes(&format!("{p}{name}"))?) };
        let q4 = |name: &str| -> crate::Result<Q4> {
            let (c, s) = (format!("{p}{name}.weight.codes4"), format!("{p}{name}.weight.scale"));
            let (cs, ss) = (w.shape(&c)?, w.shape(&s)?);
            let k = cs[1] * 2;
            if k / ss[1] != 32 {
                return Err(format!("{c}: expected 4-bit groups of 32").into());
            }
            Ok(Q4 { codes: gpu.upload(w.bytes(&c)?)?, scale: gpu.upload(w.bytes(&s)?)?, n: cs[0], k })
        };
        let ln = |name: &str| -> crate::Result<(Ptr, Ptr)> { Ok((up(&format!("{name}.weight"))?, up(&format!("{name}.bias"))?)) };
        let e = "backbone.embeddings.";
        if w.shape(&format!("{p}{e}patch_embedding.weight"))? != [W, FEAT] {
            return Err("model.visual: unexpected patch embedding".into());
        }
        // the position table, 4-bit in the file: expanded as the reference does (code - 8) * scale, to bf16
        let codes = w.bytes(&format!("{p}{e}position_embedding.codes4"))?;
        let scale = w.f32(&format!("{p}{e}position_embedding.scale"))?;
        let gs = W / 32;
        if codes.len() != GRID * GRID * W / 2 || scale.len() != GRID * GRID * gs {
            return Err("model.visual: unexpected position table".into());
        }
        let pos: Vec<f32> = (0..GRID * GRID * W)
            .map(|i| {
                let (r, j) = (i / W, i % W);
                let code = (codes[i / 2] >> ((j & 1) * 4)) & 15;
                rbf((code as f32 - 8.0) * scale[r * gs + j / 32])
            })
            .collect();
        let mut layers = Vec::with_capacity(LAYERS);
        for l in 0..LAYERS {
            let b = format!("backbone.layers.{l}.");
            let mut qkv_b = Vec::new();
            for m in ["q", "k", "v"] {
                qkv_b.extend_from_slice(w.bytes(&format!("{p}{b}self_attn.{m}_proj.bias"))?);
            }
            layers.push(Layer {
                ln1: ln(&format!("{b}ln_1"))?,
                ln2: ln(&format!("{b}ln_2"))?,
                ls1: up(&format!("{b}ls_1.gamma"))?,
                ls2: up(&format!("{b}ls_2.gamma"))?,
                qkv: [q4(&format!("{b}self_attn.q_proj"))?, q4(&format!("{b}self_attn.k_proj"))?, q4(&format!("{b}self_attn.v_proj"))?],
                qkv_b: gpu.upload(&qkv_b)?,
                o: q4(&format!("{b}self_attn.out_proj"))?,
                o_b: up(&format!("{b}self_attn.out_proj.bias"))?,
                fc: q4(&format!("{b}mlp.c_fc"))?,
                fc_b: up(&format!("{b}mlp.c_fc.bias"))?,
                proj: q4(&format!("{b}mlp.c_proj"))?,
                proj_b: up(&format!("{b}mlp.c_proj.bias"))?,
            });
        }
        let l0 = &layers[0];
        if l0.qkv.iter().any(|m| m.n != W || m.k != W) || l0.fc.n != MLP || l0.proj.k != MLP {
            return Err("model.visual: unexpected layer shapes".into());
        }
        let proj_in = q4("proj_in")?;
        let proj_out = q4("proj_out")?;
        if proj_in.k != 4 * W || proj_in.n != PROJ || proj_out.k != PROJ || proj_out.n != out {
            return Err("model.visual: unexpected merge projection".into());
        }
        // 10000^(-d / 64) for d = 0, 4, .., 60, in f64 then rounded (as the reference's constants)
        let inv_freq = std::array::from_fn(|i| 10000f64.powf(-((4 * i) as f64) / HEAD as f64) as f32);
        Ok(Self {
            patch_w: up(&format!("{e}patch_embedding.weight"))?,
            pos,
            class: w.f32(&format!("{p}{e}class_embedding"))?,
            cls_pos: w.f32(&format!("{p}{e}cls_position_embedding"))?,
            ln_pre: ln("backbone.ln_pre")?,
            layers,
            proj_in,
            proj_out,
            out,
            inv_freq,
            s: None,
        })
    }

    /// Scratch for t encoder rows.
    fn scratch(&mut self, dev: &dyn Device, t: usize) -> crate::Result<()> {
        if self.s.as_ref().is_some_and(|s| s.cap >= t) {
            return Ok(());
        }
        if let Some(old) = self.s.take() {
            for p in old.ptrs() {
                dev.free(p)?;
            }
        }
        let cap = t.next_multiple_of(256);
        // all or nothing: when one allocation fails, the ones made before it are given back
        let mut got = Vec::with_capacity(8);
        for n in [cap * FEAT, cap * W, cap * W, cap * 3 * W, cap * W, cap * W, cap * MLP, cap * HEAD] {
            match dev.alloc(n * 4) {
                Ok(p) => got.push(p),
                Err(e) => {
                    for p in got {
                        let _ = dev.free(p);
                    }
                    return Err(e);
                }
            }
        }
        let [patches, hidden, normed, qkv, att, o, mlp, cs] = got.try_into().map_err(|_| "vision scratch")?;
        self.s = Some(Scratch { cap, patches, hidden, normed, qkv, att, o, mlp, cs });
        Ok(())
    }

    /// The input embeddings of the image's prompt tokens: tokens(w, h) rows of the text model's width, in
    /// row-major cell order.
    pub fn encode(&mut self, g: &dyn Ops, dev: &dyn Device, pic: &Picture) -> crate::Result<Vec<f32>> {
        let (rows, cols) = (pic.h.div_ceil(CELL), pic.w.div_ceil(CELL));
        let (hn, wn) = (2 * rows, 2 * cols);
        let np = hn * wn;
        let t = np + 1;

        // patches: native patch (y, x) in row-major order, values (py, px, channel)
        let px = rgb(pic);
        let lut: Vec<[f32; 3]> = (0..257).map(|v| std::array::from_fn(|c| normalize(v as f32 - 1.0, c))).collect();
        let mut patches = vec![0f32; np * FEAT];
        for (i, row) in patches.chunks_exact_mut(FEAT).enumerate() {
            let (y, x) = (i / wn, i % wn);
            for py in 0..PATCH {
                for pxx in 0..PATCH {
                    let (iy, ix) = (y * PATCH + py, x * PATCH + pxx);
                    let f = (py * PATCH + pxx) * 3;
                    for c in 0..3 {
                        let v = if iy < pic.h && ix < pic.w { px[(iy * pic.w + ix) * 3 + c] as usize + 1 } else { 0 };
                        row[f + c] = lut[v][c];
                    }
                }
            }
        }
        // position rows: CLS, then the table resized (bilinear) to the hn x wn grid, rounded to bf16
        let mut pos = vec![0f32; t * W];
        pos[..W].copy_from_slice(&self.cls_pos);
        let ys: Vec<_> = (0..hn).map(|y| source(y, hn)).collect();
        let xs: Vec<_> = (0..wn).map(|x| source(x, wn)).collect();
        for i in 0..np {
            let ((y0, y1, wy0, wy1), (x0, x1, wx0, wx1)) = (ys[i / wn], xs[i % wn]);
            let row = |a: usize, b: usize| &self.pos[(a * GRID + b) * W..][..W];
            let (v00, v01, v10, v11) = (row(y0, x0), row(y0, x1), row(y1, x0), row(y1, x1));
            let out = &mut pos[(1 + i) * W..][..W];
            for d in 0..W {
                let top = lerp(v00[d], v01[d], wx0, wx1);
                let bottom = lerp(v10[d], v11[d], wx0, wx1);
                out[d] = rbf(lerp(top, bottom, wy0, wy1));
            }
        }
        // rotary angles: the first 16 pairs of a head turn with x + 1, the other 16 with y + 1 (CLS: 0)
        let mut cs = vec![0f32; t * HEAD];
        for r in 0..t {
            let (y, x) = if r == 0 { (0, 0) } else { ((r - 1) / wn + 1, (r - 1) % wn + 1) };
            for p in 0..HEAD / 2 {
                let at = if p < HEAD / 4 { x } else { y };
                let a = at as f32 * self.inv_freq[p % (HEAD / 4)];
                cs[(r * 32 + p) * 2] = (a as f64).cos() as f32;
                cs[(r * 32 + p) * 2 + 1] = (a as f64).sin() as f32;
            }
        }

        self.scratch(dev, t)?;
        let s = self.s.as_ref().unwrap();
        let fb = |rows: usize| (rows * W * 4) as u64;
        dev.write(s.patches, &f32_bytes(&patches))?;
        dev.write(s.att, &f32_bytes(&pos))?;
        dev.write(s.cs, &f32_bytes(&cs))?;
        // embeddings (in normed): row 0 the class embedding, the rest the patches' (bf16 matrix)
        dev.write(s.normed, &f32_bytes(&self.class))?;
        for r0 in (0..np).step_by(BMV_ROWS) {
            let n = (np - r0).min(BMV_ROWS);
            g.bmv(s.patches + (r0 * FEAT * 4) as u64, FEAT, self.patch_w, W, FEAT, s.normed + fb(1 + r0), W, n)?;
        }
        g.add(s.normed, s.att, s.o, t * W, true)?;
        g.layer_norm(s.o, self.ln_pre.0, self.ln_pre.1, s.hidden, t, W, EPS)?;
        g.layer_norm(s.hidden, self.layers[0].ln1.0, self.layers[0].ln1.1, s.normed, t, W, EPS)?;
        let mm = |x: Ptr, m: &Q4, y: Ptr, ldy: usize, rows: usize| g.q4mv(x, m.k, m.codes, m.scale, m.n, m.k, 32, y, ldy, 0, 0.0, rows);
        for (l, ly) in self.layers.iter().enumerate() {
            for (i, m) in ly.qkv.iter().enumerate() {
                mm(s.normed, m, s.qkv + (i * W * 4) as u64, 3 * W, t)?;
            }
            g.bias_gelu(s.qkv, ly.qkv_b, 3 * W, t, false)?;
            g.rope2d(s.qkv, s.cs, t)?;
            g.vis_attend(s.qkv, s.att, t)?;
            mm(s.att, &ly.o, s.o, W, t)?;
            g.bias_gelu(s.o, ly.o_b, W, t, false)?;
            g.scaled_resid(s.hidden, s.o, ly.ls1, ly.ln2.0, ly.ln2.1, s.normed, t, W, EPS)?;
            mm(s.normed, &ly.fc, s.mlp, MLP, t)?;
            g.bias_gelu(s.mlp, ly.fc_b, MLP, t, true)?;
            mm(s.mlp, &ly.proj, s.o, W, t)?;
            g.bias_gelu(s.o, ly.proj_b, W, t, false)?;
            let (nw, nb) = self.layers.get(l + 1).map(|n| n.ln1).unwrap_or((0, 0));
            g.scaled_resid(s.hidden, s.o, ly.ls2, nw, nb, s.normed, t, W, EPS)?;
        }
        // 2x2 merge (into att), then proj_out(gelu(proj_in(.))) into qkv
        let cells = rows * cols;
        g.merge2x2(s.hidden, s.att, rows, cols, W)?;
        mm(s.att, &self.proj_in, s.mlp, PROJ, cells)?;
        g.bias_gelu(s.mlp, 0, PROJ, cells, true)?;
        mm(s.mlp, &self.proj_out, s.qkv, self.out, cells)?;
        let mut b = vec![0u8; cells * self.out * 4];
        dev.read(s.qkv, &mut b)?;
        Ok(b.chunks_exact(4).map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]])).collect())
    }
}
