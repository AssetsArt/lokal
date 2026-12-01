//! The GPU interface the model is written against.
//!
//! `n1.rs` (the lokal-n1 forward pass: layers, the three passes of the core,
//! caches) only calls the operations below, so a new GPU family is one new
//! implementation of [`Backend`]:
//!
//! - `cuda` (NVIDIA): kernels/n1.cu compiled at run time by NVRTC for the GPU found.
//! - planned: `hip` (AMD, the same kernel source through hipRTC, WARP = 64) and
//!   `metal` (Apple silicon, MSL ports of the same kernels).
//!
//! Memory is addressed by [`Ptr`], a device address (CUDA/HIP device pointers;
//! on Metal a buffer's GPU address). Activations are f32 buffers; weights stay
//! in the file's 2/3/4-bit formats.

pub mod cuda;
mod nvrtc;

pub type Ptr = u64;

/// A 4-bit matrix (K = hidden, group 32) with its input and output, for [`Backend::q4seg`].
#[derive(Clone, Copy, Debug)]
pub struct Seg {
    pub codes: Ptr,
    pub scale: Ptr,
    pub x: Ptr,
    pub y: Ptr,
    pub n: usize,
}

/// Inputs of [`Backend::attn_prep`].
#[derive(Clone, Copy, Debug, Default)]
pub struct AttnPrep {
    pub qraw: Ptr, pub rraw: Ptr, pub q_scale: Ptr, pub r_scale: Ptr,
    pub kraw: Ptr, pub vraw: Ptr, pub kw: Ptr, pub vw: Ptr, pub kdyn: Ptr, pub vdyn: Ptr,
    pub ck: Ptr, pub cv: Ptr, pub kc: Ptr, pub vc: Ptr, pub q: Ptr, pub r: Ptr, pub pos: Ptr,
    pub ring: usize, pub full: bool,
}

/// One message controller (h, msg, down, forget, gain, out) for [`Backend::gates`].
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

pub trait Backend: Send + Sync {
    fn describe(&self) -> String;
    fn free_memory(&self) -> (usize, usize);

    // memory
    fn alloc(&self, bytes: usize) -> crate::Result<Ptr>;
    fn upload(&self, data: &[u8]) -> crate::Result<Ptr>;
    fn write(&self, dst: Ptr, data: &[u8]) -> crate::Result<()>;
    fn read(&self, src: Ptr, out: &mut [u8]) -> crate::Result<()>;
    fn zero(&self, dst: Ptr, bytes: usize) -> crate::Result<()>;
    fn copy(&self, dst: Ptr, src: Ptr, bytes: usize) -> crate::Result<()>;
    fn sync(&self) -> crate::Result<()>;

    // replay of a recorded sequence of operations (CUDA graphs)
    fn begin_record(&self) -> crate::Result<()>;
    fn end_record(&self) -> crate::Result<usize>;
    fn replay(&self, id: usize) -> crate::Result<()>;

    // operations (see kernels/n1.cu for their exact meaning); t = tokens, `pos` = device int holding
    // the position of the first token (read on the device, so recorded sequences stay valid)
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
    #[allow(clippy::too_many_arguments)]
    fn gate(&self, h: Ptr, msg: Ptr, down: Ptr, fw: Ptr, gw: Ptr, out: Ptr, z: Ptr, t: usize) -> crate::Result<()> {
        self.gates(&[[h, msg, down, fw, gw, out]], z, t)
    }
    #[allow(clippy::too_many_arguments)]
    fn q4mv(&self, x: Ptr, ldx: usize, codes: Ptr, scale: Ptr, n: usize, k: usize, group: usize, y: Ptr, ldy: usize,
            mode: i32, cap: f32, t: usize) -> crate::Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn bmv(&self, x: Ptr, ldx: usize, w: Ptr, n: usize, k: usize, y: Ptr, ldy: usize, t: usize) -> crate::Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn qr_prep(&self, qraw: Ptr, rraw: Ptr, qs: Ptr, rs: Ptr, full: bool, pos: Ptr, q: Ptr, r: Ptr, t: usize)
               -> crate::Result<()>;
    #[allow(clippy::too_many_arguments)]
    /// `add` != 0: out = add + bf16(conv), rounded to bf16 when `round`. `wt` != 0: x is the 8 experts' rows
    /// [t, 8, c] and the input is their bf16 weighted sum.
    #[allow(clippy::too_many_arguments)]
    fn sconv(&self, x: Ptr, w: Ptr, dyn_: Ptr, state: Ptr, out: Ptr, t: usize, c: usize, round: bool, add: Ptr, wt: Ptr)
             -> crate::Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn kv_store(&self, k: Ptr, v: Ptr, kc: Ptr, vc: Ptr, pos: Ptr, ring: usize, t: usize) -> crate::Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn attend(&self, q: Ptr, r: Ptr, proj: Ptr, hq: Ptr, sink_w: Ptr, gatev: Ptr, kc: Ptr, vc: Ptr, pos: Ptr,
              ring: usize, sliding: bool, out: Ptr, t: usize) -> crate::Result<()>;
    fn gate_mul(&self, o: Ptr, g: Ptr, n: usize) -> crate::Result<()>;
    fn add(&self, a: Ptr, b: Ptr, out: Ptr, n: usize, round: bool) -> crate::Result<()>;
    fn router(&self, x: Ptr, rw: Ptr, n: usize, scores: Ptr, t: usize) -> crate::Result<()>;
    fn topk(&self, scores: Ptr, bias: Ptr, n: usize, idx: Ptr, wt: Ptr, t: usize) -> crate::Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn moe_up(&self, x: Ptr, idx: Ptr, np: usize, p: Part, e: Part, a: Ptr, t: usize) -> crate::Result<()>;
    /// Each chosen expert's down rows, unweighted: y8 [t, 8, hidden].
    #[allow(clippy::too_many_arguments)]
    fn moe_down8(&self, a: Ptr, idx: Ptr, np: usize, p: Part, e: Part, y8: Ptr, t: usize) -> crate::Result<()>;
    /// Experts for many tokens, grouped by expert (offs: n+1 ints, pairs: 8t ints, a: 8t*I, ypair: 8t*H scratch).
    #[allow(clippy::too_many_arguments)]
    fn moe_grouped(&self, x: Ptr, idx: Ptr, wt: Ptr, n: usize, np: usize, p: Part, e: Part, offs: Ptr, pairs: Ptr,
                   a: Ptr, ypair: Ptr, out: Ptr, t: usize) -> crate::Result<()>;
    fn argmax(&self, z: Ptr, n: usize, out: Ptr) -> crate::Result<()>;
}

/// The best backend on this machine.
pub fn open() -> crate::Result<Box<dyn Backend>> {
    match cuda::Cuda::open(0) {
        Ok(b) => Ok(Box::new(b)),
        Err(e) => Err(format!(
            "no supported GPU found (NVIDIA: {e}). lokal runs lokal-n1 on NVIDIA GPUs for now; AMD and Apple silicon are planned"
        )
        .into()),
    }
}
