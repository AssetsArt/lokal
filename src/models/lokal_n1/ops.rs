//! The GPU operations lokal-n1's forward pass and image encoder are written against, one implementation per platform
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
    /// bits of the full-attention k/v caches: 16 (bf16), 8 or 4 (rotated, see kernels.cu `kv_put`)
    pub kvb: usize,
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

/// The NVFP4 experts of a p4lb layer (kernels.cu, `struct P4`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct P4 {
    pub w13: Ptr,
    pub s13: Ptr,
    pub f13: Ptr,
    pub w2: Ptr,
    pub s2: Ptr,
    pub f2: Ptr,
}

/// The binary low-rank experts of a p4lb layer (kernels.cu, `struct Lb`); r13, r2: each path's rank.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Lb {
    pub u13: Ptr,
    pub v13: Ptr,
    pub h13: Ptr,
    pub g13: Ptr,
    pub l13: Ptr,
    pub u2: Ptr,
    pub v2: Ptr,
    pub h2: Ptr,
    pub g2: Ptr,
    pub l2: Ptr,
    /// g13 / g2 rearranged for the first products' weights (negated pairs per lane; 0: none, lb_scale_h then)
    pub g13p: Ptr,
    pub g2p: Ptr,
    pub r13: i64,
    pub r2: i64,
}

#[allow(clippy::too_many_arguments)]
pub trait Ops: Send + Sync {
    /// Prompt reading: the keys the next chunk's attention will see at most (position + chunk), so a backend can
    /// size its work (only a hint; the default ignores it).
    fn hint_keys(&self, _keys: usize) {}
    /// Whether prompts copy the matrices into another layout on first use (memory to keep free when sizing caches).
    fn copies_for_prompts(&self) -> bool { false }
    /// Frees those copies and makes no more (prompts then run on the backend's own kernels): when the caches need
    /// the memory. True when anything was given up.
    fn drop_copies(&self) -> crate::Result<bool> { Ok(false) }
    /// Whether a prompt's dense outputs may stay in the backend's own form (bf16 views the prompt kernels read);
    /// off for rows of several conversations, whose kernels read the f32 outputs.
    fn dense_views(&self, _on: bool) {}
    /// Whether the next rows are replies however many (verify steps): the backend then keeps its few-token kernels
    /// for the small steps (mix, gates, router) instead of its prompt kernels.
    fn reply_rows(&self, _on: bool) {}
    fn embed(&self, ids: Ptr, codes: Ptr, scale: Ptr, norm: Ptr, out: Ptr, t: usize) -> crate::Result<()>;
    fn rms_w(&self, x: Ptr, w: Ptr, out: Ptr, t: usize, c: usize) -> crate::Result<()>;
    /// `norm` != 0 (m == 1): the output is RMS-normed with that weight and rounded to bf16.
    /// The states are bf16 block states, except the last one when `last_f32` (the attention residual).
    fn mix(&self, states: &[Ptr], q: Ptr, m: usize, out: Ptr, t: usize, norm: Ptr, last_f32: bool) -> crate::Result<()>;
    /// y (f32) = x (a bf16 block state), n values.
    fn widen(&self, x: Ptr, y: Ptr, n: usize) -> crate::Result<()>;
    /// Up to 3 message controllers; z: scratch of at least g.len() * t * 64 floats (callers allocate 3 * t * 64).
    fn gates(&self, g: &[GateIo], z: Ptr, t: usize) -> crate::Result<()>;
    /// gates followed by the RMS norms of their outputs, (norm weight, out) per gate, in one pass when the backend
    /// can (the gates' own outputs are then not written); false: not done, call gates and rms3.
    fn gates_rms(&self, _g: &[GateIo], _z: Ptr, _n: &[(Ptr, Ptr)], _t: usize) -> crate::Result<bool> { Ok(false) }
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
    /// fmt: bit 1 `add` is bf16, bit 2 `out` is bf16 (block states), else f32.
    #[allow(clippy::too_many_arguments)]
    fn sconv(&self, x: Ptr, w: Ptr, dyn_: Ptr, state: Ptr, out: Ptr, t: usize, c: usize, round: bool, add: Ptr, wt: Ptr,
             fmt: u32) -> crate::Result<()>;
    fn kv_store(&self, k: Ptr, v: Ptr, kc: Ptr, vc: Ptr, pos: Ptr, ring: usize, t: usize) -> crate::Result<()>;
    /// kvb: the caches' bits (16 on sliding layers); kvs below: bytes of one slot's cache.
    fn attend(&self, q: Ptr, r: Ptr, proj: Ptr, hq: Ptr, sink_w: Ptr, gatev: Ptr, kc: Ptr, vc: Ptr, pos: Ptr,
              ring: usize, sliding: bool, out: Ptr, t: usize, kvb: usize) -> crate::Result<()>;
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
    /// The experts of a p4lb layer (NVFP4 ids < np, binary low-rank after), grouped by expert: each pair's
    /// unweighted down rows into ypair [8t, H] (the weighted sum is left to the caller, as moe_down8's y8).
    /// offs: n+1 ints, pairs: 8t ints, a: 8t*I floats, lbt: 8t * 2 * max(r13, r2) floats, lbx: 8t * 2 * H floats.
    fn moe_p4lb(&self, x: Ptr, idx: Ptr, n: usize, np: usize, p: P4, lb: Lb, offs: Ptr, pairs: Ptr, a: Ptr, lbt: Ptr,
                lbx: Ptr, ypair: Ptr, t: usize) -> crate::Result<()>;
    /// The experts of a p3lb layer (3-bit P experts as in lean files, ids < np; binary low-rank after): as
    /// moe_p4lb, each pair's unweighted down rows into ypair [8t, H]. `batch`: one token of each of t replies (xh, ah
    /// as for moe_batch). True: the experts' weighted sum (weights wt [t, 8]) is in y [t, H] instead.
    fn moe_p3lb(&self, x: Ptr, idx: Ptr, n: usize, np: usize, p: Part, lb: Lb, offs: Ptr, pairs: Ptr, a: Ptr, lbt: Ptr,
                lbx: Ptr, ypair: Ptr, t: usize, batch: Option<(Ptr, Ptr)>, wt: Ptr, y: Ptr) -> crate::Result<bool>;
    /// Copies n positions p0.. of k/v caches (rows of rb bytes per kv head, position p at p % ring) between rings.
    #[allow(clippy::too_many_arguments)]
    fn kv_copy(&self, sk: Ptr, sv: Ptr, sring: usize, dk: Ptr, dv: Ptr, dring: usize, p0: usize, n: usize, rb: usize)
               -> crate::Result<()>;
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
    // k/v caches (bf16 values) and of the convolution states (floats). seg != 0: some conversations have several
    // rows (a prompt read along with the replies); seg (device ints) holds nseg + 1 offsets into the row list that
    // follows them, one segment per conversation with its rows in position order (the convolutions walk them).
    #[allow(clippy::too_many_arguments)]
    /// hist != 0 (speculative verify): each segment's convolution history for conv_commit, k at hist, v at
    /// hist + hstride floats (kernels.cu attn_prep_b).
    fn attn_prep_b(&self, a: &AttnPrep, slots: Ptr, posb: Ptr, kvs: usize, sts: usize, rows: usize, seg: Ptr, nseg: usize,
                   hist: Ptr, hstride: usize) -> crate::Result<()>;
    /// far > 0 (long conversations): a full-attention layer's keys more than 1023 behind the rows are read by
    /// blocks split over them, the rows in groups of `far` of one conversation at consecutive positions.
    fn attend_b(&self, q: Ptr, r: Ptr, proj: Ptr, hq: Ptr, sink_w: Ptr, gatev: Ptr, kc: Ptr, vc: Ptr, slots: Ptr,
                posb: Ptr, kvs: usize, ring: usize, sliding: bool, out: Ptr, outh: Ptr, rows: usize, kvb: usize,
                far: usize) -> crate::Result<()>;
    /// Speculative verify: `convs` conversations of `per` rows each at consecutive positions (slots[c * per],
    /// posb[c * per]), attended with each tile of keys read once for a conversation's rows (kernels.cu attend_fa2).
    fn attend_conv(&self, q: Ptr, r: Ptr, proj: Ptr, hq: Ptr, sink_w: Ptr, gatev: Ptr, kc: Ptr, vc: Ptr, slots: Ptr,
                   posb: Ptr, kvs: usize, ring: usize, sliding: bool, out: Ptr, outh: Ptr, convs: usize, per: usize,
                   kvb: usize) -> crate::Result<()>;
    /// sconv with static taps, one step per row.
    #[allow(clippy::too_many_arguments)]
    fn sconv_b(&self, x: Ptr, w: Ptr, state: Ptr, slots: Ptr, sts: usize, out: Ptr, rows: usize, c: usize, round: bool,
               add: Ptr, wt: Ptr, fmt: u32, seg: Ptr, nseg: usize, hist: Ptr) -> crate::Result<()>;
    /// After a speculative verify: each convolution's state after the rows its conversation keeps (kernels.cu
    /// conv_commit; tab: ntab entries of (history, state, C, state stride)).
    fn conv_commit(&self, tab: Ptr, ntab: usize, slots: Ptr, keep: Ptr, nseg: usize) -> crate::Result<()>;

    // The DFlash2 draft (draft.rs): f32 buffers holding bf16 values.
    /// y [t, n] = bf16(x [t, k] . w [n, k]^T), w bf16; x bf16 when `xbf`; ldx / ldy row strides.
    /// part: scratch of nvidia::DF_PART floats for split-K partial sums (0: no split).
    fn df_mm(&self, x: Ptr, xbf: bool, ldx: usize, w: Ptr, n: usize, k: usize, y: Ptr, ldy: usize, t: usize, part: Ptr)
             -> crate::Result<()>;
    /// s = x (+ res when `add`); res = bf16(s); out = bf16(rms(s) * w); rows of H.
    fn df_rms(&self, x: Ptr, res: Ptr, w: Ptr, out: Ptr, t: usize, add: bool) -> crate::Result<()>;
    fn df_conv(&self, x: Ptr, coef: Ptr, side: usize, base: Ptr, out: Ptr, t: usize) -> crate::Result<()>;
    /// q may be 0 (keys only).
    fn df_qk(&self, q: Ptr, k: Ptr, qn: Ptr, kn: Ptr, pos: Ptr, t: usize) -> crate::Result<()>;
    fn df_kv_put(&self, k: Ptr, v: Ptr, rk: Ptr, rv: Ptr, slots: Ptr, pos: Ptr, layer: usize, ring: usize, t: usize)
                 -> crate::Result<()>;
    fn df_attend(&self, q: Ptr, kb: Ptr, vb: Ptr, rk: Ptr, rv: Ptr, bslot: Ptr, bpos: Ptr, layer: usize, ring: usize,
                 out: Ptr, blocks: usize) -> crate::Result<()>;
    fn df_swiglu(&self, g: Ptr, u: Ptr, out: Ptr, n: usize) -> crate::Result<()>;
    /// part: scratch of rows * 32 * 16 * 2 values.
    fn df_top16(&self, z: Ptr, ld: usize, v: usize, ids: Ptr, vals: Ptr, part: Ptr, rows: usize) -> crate::Result<()>;
    fn df_sel(&self, z: Ptr, cand: Ptr, vals: Ptr, anchor: Ptr, pcb: Ptr, scb: Ptr, s: Ptr, blocks: usize) -> crate::Result<()>;
    fn df_lse(&self, z: Ptr, ld: usize, v: usize, temps: Ptr, out: Ptr, rows: usize) -> crate::Result<()>;
    fn df_gather(&self, z: Ptr, ld: usize, idx: Ptr, out: Ptr, n: usize) -> crate::Result<()>;
    /// n samples, one block each: ex holds [row, nex, ids x 16] ints and par [max, T, threshold] per sample
    fn df_sample(&self, z: Ptr, ld: usize, v: usize, ex: Ptr, par: Ptr, out: Ptr, n: usize) -> crate::Result<()>;
    /// dst [t, 4 H] bf16, column block `which` = src [t, H] (f32 when `f32src`, else bf16).
    fn df_feat(&self, src: Ptr, f32src: bool, dst: Ptr, which: usize, t: usize) -> crate::Result<()>;
    fn df_rows(&self, src: Ptr, w: usize, idx: Ptr, dst: Ptr, n: usize) -> crate::Result<()>;

    // The image encoder (vision.rs): t rows of one image (a CLS row, then its 20x20-pixel patches), f32 buffers
    // holding bf16 values; width 1024, 16 heads of 64. Its matrices run on q4mv (4-bit) and bmv (bf16).
    /// LayerNorm with weight and bias (bf16), outputs rounded to bf16.
    fn layer_norm(&self, x: Ptr, w: Ptr, b: Ptr, out: Ptr, t: usize, c: usize, eps: f32) -> crate::Result<()>;
    /// In place on y [t, n]: y = bf16(y + b) when b != 0 (bf16 bias), then y = bf16(gelu(y)) when `gelu`.
    fn bias_gelu(&self, y: Ptr, b: Ptr, n: usize, t: usize, gelu: bool) -> crate::Result<()>;
    /// In place: 2-D rotary embedding of q and k in qkv [t, 3 * 1024] (pairs of neighbours), with cos and sin of
    /// each row's 32 pairs in cs [t, 32, 2]; rounded to bf16.
    fn rope2d(&self, qkv: Ptr, cs: Ptr, t: usize) -> crate::Result<()>;
    /// Attention of every row to every row (no mask), heads of 64, scale 1/8; qkv [t, 3 * 1024], out [t, 1024].
    fn vis_attend(&self, qkv: Ptr, out: Ptr, t: usize) -> crate::Result<()>;
    /// In place on h [t, c]: h = bf16(h + bf16(u * gamma)); then, when w != 0, normed = LayerNorm(h) with (w, b).
    fn scaled_resid(&self, h: Ptr, u: Ptr, gamma: Ptr, w: Ptr, b: Ptr, normed: Ptr, t: usize, c: usize, eps: f32)
                    -> crate::Result<()>;
    /// 2x2 merge of a rows x cols grid of merged cells: out[y * cols + x] = the c-wide rows 1 + (2y + dy) * 2cols +
    /// 2x + dx of `x` (row 0 is the CLS row) for (dy, dx) = (0, 0), (0, 1), (1, 0), (1, 1), side by side.
    fn merge2x2(&self, x: Ptr, out: Ptr, rows: usize, cols: usize, c: usize) -> crate::Result<()>;
}

/// lokal-n1's operations for the GPU found.
pub fn open(gpu: &Gpu) -> crate::Result<Box<dyn Ops>> {
    match gpu {
        Gpu::Cuda(c) => Ok(Box::new(super::nvidia::Nvidia::new(c.clone())?)),
    }
}
