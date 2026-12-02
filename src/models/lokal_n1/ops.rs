//! The GPU operations lokal-n1's forward pass is written against, one implementation per platform
//! (`nvidia/`: CUDA kernels in nvidia/kernels.cu; planned: AMD through the same source, Apple silicon).
//!
//! Activations are f32 buffers; weights stay in the file's 2/3/4-bit formats. t = tokens; `pos` = a
//! device int holding the position of the first token (read on the device, so recorded sequences stay
//! valid).

use crate::backend::{Gpu, Ptr};

/// A 4-bit matrix (K = hidden, group 32) with its input and output, for [`Ops::q4seg`].
#[derive(Clone, Copy, Debug)]
pub struct Seg {
    pub codes: Ptr,
    pub scale: Ptr,
    pub x: Ptr,
    pub y: Ptr,
    pub n: usize,
}

/// Inputs of [`Ops::attn_prep`].
#[derive(Clone, Copy, Debug, Default)]
pub struct AttnPrep {
    pub qraw: Ptr, pub rraw: Ptr, pub q_scale: Ptr, pub r_scale: Ptr,
    pub kraw: Ptr, pub vraw: Ptr, pub kw: Ptr, pub vw: Ptr, pub kdyn: Ptr, pub vdyn: Ptr,
    pub ck: Ptr, pub cv: Ptr, pub kc: Ptr, pub vc: Ptr, pub q: Ptr, pub r: Ptr, pub pos: Ptr,
    pub ring: usize, pub full: bool,
}

/// One message controller (h, msg, down, forget, gain, out) for [`Ops::gates`].
pub type GateIo = [Ptr; 6];

/// One part of a layer's experts (3-bit or 2-bit), as the kernels read it.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Part {
    pub w13: Ptr,
    pub s13: Ptr,
    pub w2: Ptr,
    pub s2: Ptr,
}

#[allow(clippy::too_many_arguments)]
pub trait Ops: Send + Sync {
    fn embed(&self, ids: Ptr, codes: Ptr, scale: Ptr, norm: Ptr, out: Ptr, t: usize) -> crate::Result<()>;
    fn rms_w(&self, x: Ptr, w: Ptr, out: Ptr, t: usize, c: usize) -> crate::Result<()>;
    /// `norm` != 0 (m == 1): the output is RMS-normed with that weight and rounded to bf16.
    fn mix(&self, states: &[Ptr], q: Ptr, m: usize, out: Ptr, t: usize, norm: Ptr) -> crate::Result<()>;
    /// Up to 3 message controllers; z: scratch of at least g.len() * t * 64 floats (callers allocate 3 * t * 64).
    fn gates(&self, g: &[GateIo], z: Ptr, t: usize) -> crate::Result<()>;
    /// Up to 3 RMS norms with weights: (x, w, out).
    fn rms3(&self, n: &[(Ptr, Ptr, Ptr)], t: usize) -> crate::Result<()>;
    /// Several 4-bit matrices (K = hidden, group 32) with their own inputs, outputs bf16.
    fn q4seg(&self, segs: &[Seg], t: usize) -> crate::Result<()>;
    fn attn_prep(&self, a: &AttnPrep, t: usize) -> crate::Result<()>;
    fn q4mv(&self, x: Ptr, ldx: usize, codes: Ptr, scale: Ptr, n: usize, k: usize, group: usize, y: Ptr, ldy: usize,
            mode: i32, cap: f32, t: usize) -> crate::Result<()>;
    fn bmv(&self, x: Ptr, ldx: usize, w: Ptr, n: usize, k: usize, y: Ptr, ldy: usize, t: usize) -> crate::Result<()>;
    fn qr_prep(&self, qraw: Ptr, rraw: Ptr, qs: Ptr, rs: Ptr, full: bool, pos: Ptr, q: Ptr, r: Ptr, t: usize)
               -> crate::Result<()>;
    /// `add` != 0: out = add + bf16(conv), rounded to bf16 when `round`. `wt` != 0: x is the 8 experts' rows
    /// [t, 8, c] and the input is their bf16 weighted sum.
    fn sconv(&self, x: Ptr, w: Ptr, dyn_: Ptr, state: Ptr, out: Ptr, t: usize, c: usize, round: bool, add: Ptr, wt: Ptr)
             -> crate::Result<()>;
    fn kv_store(&self, k: Ptr, v: Ptr, kc: Ptr, vc: Ptr, pos: Ptr, ring: usize, t: usize) -> crate::Result<()>;
    fn attend(&self, q: Ptr, r: Ptr, proj: Ptr, hq: Ptr, sink_w: Ptr, gatev: Ptr, kc: Ptr, vc: Ptr, pos: Ptr,
              ring: usize, sliding: bool, out: Ptr, t: usize) -> crate::Result<()>;
    fn gate_mul(&self, o: Ptr, g: Ptr, n: usize) -> crate::Result<()>;
    fn add(&self, a: Ptr, b: Ptr, out: Ptr, n: usize, round: bool) -> crate::Result<()>;
    fn router(&self, x: Ptr, rw: Ptr, n: usize, scores: Ptr, t: usize) -> crate::Result<()>;
    fn topk(&self, scores: Ptr, bias: Ptr, n: usize, idx: Ptr, wt: Ptr, t: usize) -> crate::Result<()>;
    fn moe_up(&self, x: Ptr, idx: Ptr, np: usize, p: Part, e: Part, a: Ptr, t: usize) -> crate::Result<()>;
    /// Each chosen expert's down rows, unweighted: y8 [t, 8, hidden].
    fn moe_down8(&self, a: Ptr, idx: Ptr, np: usize, p: Part, e: Part, y8: Ptr, t: usize) -> crate::Result<()>;
    /// Experts for many tokens, grouped by expert (offs: n+1 ints, pairs: 8t ints, a: 8t*I, ypair: 8t*H scratch).
    /// `few`: few tokens per expert (writing several replies), else a prompt's tokens. `out` == 0: the weighted
    /// sum is left to the caller (ypair holds each pair's rows, as moe_down8's y8).
    fn moe_grouped(&self, x: Ptr, idx: Ptr, wt: Ptr, n: usize, np: usize, p: Part, e: Part, offs: Ptr, pairs: Ptr,
                   a: Ptr, ypair: Ptr, out: Ptr, t: usize, few: bool) -> crate::Result<()>;
    /// The index of the largest value of each of `rows` rows of z [rows, n] into out [rows].
    fn argmax(&self, z: Ptr, n: usize, out: Ptr, rows: usize) -> crate::Result<()>;

    /// Dense 4-bit matrices (group 32, inputs x[t * k]) for a few tokens, split over K; `part`: scratch of
    /// 4 * t * (sum of n) floats. Outputs bf16 like q4seg.
    /// `xh`: the segments' inputs are bf16 in fragment order (rms3h, attend_b's outh), else f32.
    fn q4seg_split(&self, segs: &[Seg], k: usize, part: Ptr, t: usize, xh: bool) -> crate::Result<()>;
    /// rms3 that also writes bf16 copies in fragment order: (x, w, out, outh).
    fn rms3h(&self, n: &[(Ptr, Ptr, Ptr, Ptr)], t: usize) -> crate::Result<()>;

    /// One dense 4-bit matrix (group 16 or 32, inputs x[t * k], outputs y[t * n]) for a few tokens, with tensor
    /// cores; mode 0: bf16, 2: f32 softcapped by `cap`.
    /// `xh` != 0: scratch of t * k bf16 for the input in fragment order (faster).
    fn q4_few(&self, seg: Seg, k: usize, group: usize, mode: i32, cap: f32, t: usize, xh: Ptr) -> crate::Result<()>;

    /// The experts when writing several replies: each pair's unweighted down rows into ypair (8t * H); xh: scratch
    /// of 2 * t * H bf16, ah: 8t * I bf16.
    fn moe_batch(&self, x: Ptr, xh: Ptr, idx: Ptr, n: usize, np: usize, p: Part, e: Part, offs: Ptr, pairs: Ptr,
                 ah: Ptr, ypair: Ptr, t: usize) -> crate::Result<()>;

    // Writing for several conversations at once: row t is one token of the conversation whose caches are
    // slot slots[t] (device ints) of the caches given, at position posb[t]. kvs / sts: one slot's size of the
    // k/v caches (bf16 values) and of the convolution states (floats).
    fn attn_prep_b(&self, a: &AttnPrep, slots: Ptr, posb: Ptr, kvs: usize, sts: usize, rows: usize) -> crate::Result<()>;
    fn attend_b(&self, q: Ptr, r: Ptr, proj: Ptr, hq: Ptr, sink_w: Ptr, gatev: Ptr, kc: Ptr, vc: Ptr, slots: Ptr,
                posb: Ptr, kvs: usize, ring: usize, sliding: bool, out: Ptr, outh: Ptr, rows: usize) -> crate::Result<()>;
    /// sconv with static taps, one step per row.
    fn sconv_b(&self, x: Ptr, w: Ptr, state: Ptr, slots: Ptr, sts: usize, out: Ptr, rows: usize, c: usize, round: bool,
               add: Ptr, wt: Ptr) -> crate::Result<()>;
}

/// lokal-n1's operations for the GPU found.
pub fn open(gpu: &Gpu) -> crate::Result<Box<dyn Ops>> {
    match gpu {
        Gpu::Cuda(c) => Ok(Box::new(super::nvidia::Nvidia::new(c.clone())?)),
    }
}
