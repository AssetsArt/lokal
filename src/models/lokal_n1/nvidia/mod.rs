//! lokal-n1 on NVIDIA GPUs: the kernels of kernels.cu, compiled by NVRTC for the GPU found, and how
//! each operation launches them.

use super::model::C;
use super::ops::{AttnPrep, GateIo, Ops, Part, Seg};
use crate::backend::cuda::{Args, Cuda, Kernels};
use crate::backend::Ptr;
use std::sync::Arc;

const SRC: &str = include_str!("kernels.cu");
const WARP: u32 = 32;
/// From this many tokens on, matrices run on tensor cores (sm_80+).
const MMA_MIN: usize = 16;

const KERNELS: &[&str] = &[
    "embed", "rms_w", "mix", "gate_z", "gate_out", "gate_out8", "rms3", "q4mv", "q4seg", "attn_prep", "attn_prep_par", "sconv_par", "conv_state", "attend_tile", "bmv", "qr_prep", "sconv", "kv_store", "attend", "gate_mul", "add",
    "router", "topk", "moe_up", "moe_down", "moe_down8", "moe_sort", "moe_up_g", "moe_down_g", "moe_sum", "q4seg_mma", "q4mm", "moe_up_mma", "moe_down_mma", "argmax",
];
/// Kernels with more than 48 KB of dynamic shared memory.
const BIG_SMEM: &[&str] = &["q4mv", "q4seg", "moe_down", "attend_tile"];

pub struct Nvidia {
    gpu: Arc<Cuda>,
    ks: Kernels,
}

impl Nvidia {
    pub fn new(gpu: Arc<Cuda>) -> crate::Result<Self> {
        let ks = gpu.kernels("lokal_n1", SRC, KERNELS, BIG_SMEM)?;
        Ok(Self { gpu, ks })
    }

    fn go(&self, k: &'static str, grid: (u32, u32, u32), block: u32, smem: u32, args: Args) -> crate::Result<()> {
        self.gpu.launch(&self.ks, k, grid, block, smem, args)
    }
}

trait PartArg {
    fn part(self, v: Part) -> Self;
}
impl PartArg for Args {
    fn part(self, v: Part) -> Self {
        let mut b = Vec::with_capacity(32);
        for x in [v.w13, v.s13, v.w2, v.s2] {
            b.extend_from_slice(&x.to_ne_bytes());
        }
        self.raw(b)
    }
}

fn div(a: usize, b: usize) -> u32 { a.div_ceil(b) as u32 }

/// Rows per warp for one token: as many as keep at least ~200 blocks of 8 warps (one wave on big GPUs).
fn rows_per_warp(n: usize) -> usize {
    [4, 2].into_iter().find(|&r| n / (8 * r) >= 200).unwrap_or(1)
}

impl Ops for Nvidia {
    fn embed(&self, ids: Ptr, codes: Ptr, scale: Ptr, norm: Ptr, out: Ptr, t: usize) -> crate::Result<()> {
        self.go("embed", (t as u32, 1, 1), 256, 0, Args::default().p(ids).p(codes).p(scale).p(norm).p(out))
    }

    fn rms_w(&self, x: Ptr, w: Ptr, out: Ptr, t: usize, c: usize) -> crate::Result<()> {
        self.go("rms_w", (t as u32, 1, 1), 256, 0, Args::default().p(x).p(w).p(out).i(c as i64))
    }

    fn mix(&self, states: &[Ptr], q: Ptr, m: usize, out: Ptr, t: usize, norm: Ptr) -> crate::Result<()> {
        assert!(!states.is_empty() && states.len() <= 6 && m <= 4 && (norm == 0 || m == 1));
        let mut a = Args::default();
        for i in 0..6 {
            a = a.p(*states.get(i).unwrap_or(&0));
        }
        self.go("mix", (t as u32, 1, 1), 768, 0, a.i(states.len() as i64).p(q).i(m as i64).p(out).i(t as i64).p(norm))
    }

    fn gates(&self, g: &[GateIo], z: Ptr, t: usize) -> crate::Result<()> {
        assert!(!g.is_empty() && g.len() <= 3);
        let mut b = Vec::new();
        for field in 0..6 {
            for i in 0..3 {
                b.extend_from_slice(&g.get(i).map(|x| x[field]).unwrap_or(0).to_ne_bytes());
            }
        }
        b.extend_from_slice(&z.to_ne_bytes());
        let rows = 256 / WARP as usize;
        let n = g.len() as u32;
        self.go("gate_z", (div(64, rows), n, t as u32), 256, 0, Args::default().raw(b.clone()).i(t as i64))?;
        if t >= MMA_MIN {
            let h = C.hidden;
            return self.go("gate_out8", (div(h, rows), n, div(t, 8)), 256, 0, Args::default().raw(b).i(t as i64));
        }
        self.go("gate_out", (div(C.hidden, rows), n, t as u32), 256, 0, Args::default().raw(b).i(t as i64))
    }

    fn rms3(&self, n: &[(Ptr, Ptr, Ptr)], t: usize) -> crate::Result<()> {
        assert!(!n.is_empty() && n.len() <= 3);
        let mut b = Vec::new();
        for f in 0..3 {
            for i in 0..3 {
                let v = n.get(i).map(|x| [x.0, x.1, x.2][f]).unwrap_or(0);
                b.extend_from_slice(&v.to_ne_bytes());
            }
        }
        self.go("rms3", (t as u32, n.len() as u32, 1), 768, 0, Args::default().raw(b))
    }

    fn q4seg(&self, segs: &[Seg], t: usize) -> crate::Result<()> {
        assert!(!segs.is_empty() && segs.len() <= 8);
        let rpw = if t == 1 { rows_per_warp(segs.iter().map(|s| s.n).sum()) } else { 1 };
        let rows = rpw * 256 / WARP as usize;
        let mut b = Vec::new();
        let mut total = 0u32;
        for i in 0..8 {
            let (sg, blocks) = match segs.get(i) {
                Some(sg) => (*sg, div(sg.n, rows)),
                None => (Seg { codes: 0, scale: 0, x: 0, y: 0, n: 0 }, 0),
            };
            total += blocks;
            for v in [sg.codes, sg.scale, sg.x, sg.y] {
                b.extend_from_slice(&v.to_ne_bytes());
            }
            b.extend_from_slice(&(sg.n as i32).to_ne_bytes());
            b.extend_from_slice(&(blocks as i32).to_ne_bytes());
        }
        b.extend_from_slice(&(segs.len() as i32).to_ne_bytes());
        b.extend_from_slice(&0i32.to_ne_bytes()); // struct padding to 8 bytes
        let h = C.hidden;
        if t >= MMA_MIN {
            // the same segment table with blocks counted in 64-row tiles
            let mut b2 = Vec::new();
            let mut total = 0u32;
            for i in 0..8 {
                let sg = segs.get(i).copied().unwrap_or(Seg { codes: 0, scale: 0, x: 0, y: 0, n: 0 });
                let blocks = div(sg.n, 64);
                total += blocks;
                for v in [sg.codes, sg.scale, sg.x, sg.y] {
                    b2.extend_from_slice(&v.to_ne_bytes());
                }
                b2.extend_from_slice(&(sg.n as i32).to_ne_bytes());
                b2.extend_from_slice(&(blocks as i32).to_ne_bytes());
            }
            b2.extend_from_slice(&(segs.len() as i32).to_ne_bytes());
            b2.extend_from_slice(&0i32.to_ne_bytes());
            return self.go("q4seg_mma", (total, div(t, 64), 1), 128, 0, Args::default().raw(b2).i(t as i64));
        }
        self.go("q4seg", (total, div(t, 8), 1), 256, (if t == 1 { h * 2 } else { 8 * h * 2 }) as u32, Args::default().raw(b).i(t as i64).i(rpw as i64))
    }

    fn attn_prep(&self, a: &AttnPrep, t: usize) -> crate::Result<()> {
        let c = &C;
        let mut b = Vec::new();
        for v in [a.qraw, a.rraw, a.q_scale, a.r_scale, a.kraw, a.vraw, a.kw, a.vw, a.kdyn, a.vdyn, a.ck, a.cv, a.kc,
                  a.vc, a.q, a.r, a.pos] {
            b.extend_from_slice(&v.to_ne_bytes());
        }
        b.extend_from_slice(&(a.ring as i32).to_ne_bytes());
        b.extend_from_slice(&(a.full as i32).to_ne_bytes());
        for f in [c.qk_clip, c.rel_clip, c.log_alpha, c.log_floor] {
            b.extend_from_slice(&f.to_ne_bytes());
        }
        if t >= MMA_MIN {
            self.go("attn_prep_par", (24 + 16, t as u32, 1), 128, 0, Args::default().raw(b).i(t as i64))?;
            self.go("conv_state", (div(1024, 128), 1, 1), 128, 0, Args::default().p(a.kraw).p(a.ck).i(t as i64).i(1024))?;
            return self.go("conv_state", (div(1024, 128), 1, 1), 128, 0, Args::default().p(a.vraw).p(a.cv).i(t as i64).i(1024));
        }
        self.go("attn_prep", (24 + 16, 1, 1), 128, 0, Args::default().raw(b).i(t as i64))
    }

    fn q4mv(&self, x: Ptr, ldx: usize, codes: Ptr, scale: Ptr, n: usize, k: usize, group: usize, y: Ptr, ldy: usize,
            mode: i32, cap: f32, t: usize) -> crate::Result<()> {
        let rpw = if t == 1 { rows_per_warp(n) } else { 1 };
        let rows = rpw * 256 / WARP as usize;
        assert!(k % 32 == 0 && (group == 16 || group == 32));
        if t >= MMA_MIN && group == 32 && mode == 0 && k % 64 == 0 {
            return self.go("q4mm", (div(n, 64), div(t, 64), 1), 128, 0,
                Args::default().p(x).i(ldx as i64).p(codes).p(scale).i(n as i64).i(k as i64).p(y).i(ldy as i64).i(t as i64));
        }
        self.go(
            "q4mv",
            (div(n, rows), div(t, 8), 1),
            256,
            (if t == 1 { k * 2 } else { 8 * k * 2 }) as u32,
            Args::default().p(x).i(ldx as i64).p(codes).p(scale).i(n as i64).i(k as i64).i(group as i64).p(y)
                .i(ldy as i64).i(mode as i64).f(cap).i(t as i64).i(rpw as i64),
        )
    }

    fn bmv(&self, x: Ptr, ldx: usize, w: Ptr, n: usize, k: usize, y: Ptr, ldy: usize, t: usize) -> crate::Result<()> {
        let rows = 256 / WARP as usize;
        self.go("bmv", (div(n, rows), t as u32, 1), 256, 0,
                Args::default().p(x).i(ldx as i64).p(w).i(n as i64).i(k as i64).p(y).i(ldy as i64))
    }

    fn qr_prep(&self, qraw: Ptr, rraw: Ptr, qs: Ptr, rs: Ptr, full: bool, pos: Ptr, q: Ptr, r: Ptr, t: usize)
               -> crate::Result<()> {
        let c = &C;
        self.go(
            "qr_prep",
            (t as u32, 1, 1),
            24 * WARP,
            0,
            Args::default().p(qraw).p(rraw).p(qs).p(rs).i(full as i64).p(pos).f(c.qk_clip).f(c.rel_clip)
                .f(c.log_alpha).f(c.log_floor).p(q).p(r),
        )
    }

    fn sconv(&self, x: Ptr, w: Ptr, dyn_: Ptr, state: Ptr, out: Ptr, t: usize, c: usize, round: bool, add: Ptr,
             wt: Ptr) -> crate::Result<()> {
        if t >= MMA_MIN && wt == 0 {
            self.go("sconv_par", (div(c, 128), t as u32, 1), 128, 0,
                    Args::default().p(x).p(w).p(dyn_).p(state).p(out).i(t as i64).i(c as i64).i(round as i64).p(add))?;
            return self.go("conv_state", (div(c, 128), 1, 1), 128, 0, Args::default().p(x).p(state).i(t as i64).i(c as i64));
        }
        self.go("sconv", (div(c, 128), 1, 1), 128, 0,
                Args::default().p(x).p(w).p(dyn_).p(state).p(out).i(t as i64).i(c as i64).i(round as i64).p(add).p(wt))
    }

    fn kv_store(&self, k: Ptr, v: Ptr, kc: Ptr, vc: Ptr, pos: Ptr, ring: usize, t: usize) -> crate::Result<()> {
        self.go("kv_store", (t as u32, 16, 1), WARP, 0,
                Args::default().p(k).p(v).p(kc).p(vc).p(pos).i(ring as i64).f(C.qk_clip))
    }

    fn attend(&self, q: Ptr, r: Ptr, proj: Ptr, hq: Ptr, sink_w: Ptr, gatev: Ptr, kc: Ptr, vc: Ptr, pos: Ptr,
              ring: usize, sliding: bool, out: Ptr, t: usize) -> crate::Result<()> {
        if t >= MMA_MIN {
            return self.go("attend_tile", (24, div(t, 16), 1), 256, 36 * 1024,
                Args::default().p(q).p(r).p(proj).p(hq).p(sink_w).p(gatev).p(kc).p(vc).p(pos).i(ring as i64)
                    .i(sliding as i64).p(out).i(t as i64));
        }
        self.go("attend", (24, t as u32, 1), 1024, 0,
                Args::default().p(q).p(r).p(proj).p(hq).p(sink_w).p(gatev).p(kc).p(vc).p(pos).i(ring as i64)
                    .i(sliding as i64).p(out))
    }

    fn gate_mul(&self, o: Ptr, g: Ptr, n: usize) -> crate::Result<()> {
        self.go("gate_mul", (div(n, 256), 1, 1), 256, 0, Args::default().p(o).p(g).i(n as i64))
    }

    fn add(&self, a: Ptr, b: Ptr, out: Ptr, n: usize, round: bool) -> crate::Result<()> {
        self.go("add", (div(n, 256), 1, 1), 256, 0, Args::default().p(a).p(b).p(out).i(n as i64).i(round as i64))
    }

    fn router(&self, x: Ptr, rw: Ptr, n: usize, scores: Ptr, t: usize) -> crate::Result<()> {
        self.go("router", (n as u32, t as u32, 1), 256, 0, Args::default().p(x).p(rw).i(n as i64).p(scores))
    }

    fn topk(&self, scores: Ptr, bias: Ptr, n: usize, idx: Ptr, wt: Ptr, t: usize) -> crate::Result<()> {
        self.go("topk", (t as u32, 1, 1), WARP, 0,
                Args::default().p(scores).p(bias).i(n as i64).f(C.route_scale).p(idx).p(wt))
    }

    fn moe_up(&self, x: Ptr, idx: Ptr, np: usize, p: Part, e: Part, a: Ptr, t: usize) -> crate::Result<()> {
        let c = &C;
        let rows = 256 / WARP as usize;
        self.go("moe_up", (div(c.inter, 2 * rows), 8, t as u32), 256, 0,
                Args::default().p(x).p(idx).i(np as i64).part(p).part(e).i(c.inter as i64).f(c.gate_cap).f(c.up_cap).p(a))
    }

    fn moe_down8(&self, a: Ptr, idx: Ptr, np: usize, p: Part, e: Part, y8: Ptr, t: usize) -> crate::Result<()> {
        let c = &C;
        let rows = 8 * 256 / WARP as usize;
        self.go("moe_down8", (div(c.hidden, rows), 8, t as u32), 256, 0,
                Args::default().p(a).p(idx).i(np as i64).part(p).part(e).i(c.inter as i64).p(y8))
    }

    fn moe_grouped(&self, x: Ptr, idx: Ptr, wt: Ptr, n: usize, np: usize, p: Part, e: Part, offs: Ptr, pairs: Ptr,
                   a: Ptr, ypair: Ptr, out: Ptr, t: usize) -> crate::Result<()> {
        let c = &C;
        let rows = 256 / WARP as usize;
        self.go("moe_sort", (1, 1, 1), 1024, 0, Args::default().p(idx).i(n as i64).i(t as i64).p(offs).p(pairs))?;
        if t >= MMA_MIN {
            self.go("moe_up_mma", (div(c.inter, 32), n as u32, 1), 128, 0,
                    Args::default().p(x).p(offs).p(pairs).i(np as i64).part(p).part(e).i(c.inter as i64).f(c.gate_cap).f(c.up_cap).p(a))?;
            self.go("moe_down_mma", (div(c.hidden, 64), n as u32, 1), 128, 0,
                    Args::default().p(a).p(offs).p(pairs).i(np as i64).part(p).part(e).i(c.inter as i64).p(ypair))?;
        } else {
            self.go("moe_up_g", (div(c.inter, rows), n as u32, 1), 256, 0,
                    Args::default().p(x).p(offs).p(pairs).i(np as i64).part(p).part(e).i(c.inter as i64).f(c.gate_cap).f(c.up_cap).p(a))?;
            self.go("moe_down_g", (div(c.hidden, rows), n as u32, 1), 256, 0,
                    Args::default().p(a).p(offs).p(pairs).i(np as i64).part(p).part(e).i(c.inter as i64).p(ypair))?;
        }
        self.go("moe_sum", (div(c.hidden, 256), t as u32, 1), 256, 0, Args::default().p(ypair).p(wt).p(out))
    }

    fn argmax(&self, z: Ptr, n: usize, out: Ptr) -> crate::Result<()> {
        self.go("argmax", (1, 1, 1), 1024, 0, Args::default().p(z).i(n as i64).p(out))
    }
}
