//! DFlash2 speculative drafting (incoai/Inkling-2-Mini-DFlash2, `--draft`): a 5-layer bidirectional drafter guesses
//! the next 7 tokens of a reply in one pass, the target checks them in one step of 8 rows per conversation, and keeps
//! the guesses its own sampler agrees with (chain rejection sampling: the replies are distributed as without drafting).
//!
//! The drafter reads, per earlier position, four target features (the partial block entering layer visits 5, 23 and
//! 41, and the final-norm output), projected to keys and values of its layers and kept per slot in a ring of the last
//! RING positions. It borrows the target's token table (with its norm) and LM head. Its own weights stay bf16.

use super::ops::Ops;
use crate::backend::{Device, Ptr};
use crate::models::weights::Weights;

/// Rows of a draft block: the anchor (the last sampled token) and BLOCK - 1 guesses.
pub const BLOCK: usize = 8;
/// Positions of the target's features kept per slot (the drafter looks back 2047).
pub const RING: usize = 2048;
pub const MASK: u32 = 200056;
pub const TOP: usize = 16;
const LAYERS: usize = 5;
const H: usize = 2304;
const QD: usize = 32 * 128;
const KVD: usize = 8 * 128;
const INTER: usize = 6912;
const RANK: usize = 256;
pub const FEAT: usize = 4 * H;

pub struct DLayer {
    pub ln_in: Ptr,
    pub ln_post: Ptr,
    pub q: Ptr,
    pub k: Ptr,
    pub v: Ptr,
    pub o: Ptr,
    pub qn: Ptr,
    pub kn: Ptr,
    pub att_base: Ptr,
    pub att_proj: Ptr,
    pub mlp_base: Ptr,
    pub mlp_proj: Ptr,
    pub gate: Ptr,
    pub up: Ptr,
    pub down: Ptr,
}

/// Draft weights, per-slot rings and scratch (block rows `tmax` = BLOCK x slots, context rows `cmax`).
pub struct Draft {
    pub fc: Ptr,
    pub hnorm: Ptr,
    pub norm: Ptr,
    pub hp: Ptr,
    pub pcb: Ptr,
    pub scb: Ptr,
    pub layers: Vec<DLayer>,
    pub rk: Ptr,
    pub rv: Ptr,
    pub tmax: usize,
    pub cmax: usize,
    // block rows
    pub ids: Ptr,
    pub pos: Ptr,
    pub bslot: Ptr,
    pub bpos: Ptr,
    pub anchor: Ptr,
    pub eh: Ptr,
    pub x: Ptr,
    pub res: Ptr,
    pub h: Ptr,
    pub hin: Ptr,
    pub coef: Ptr,
    pub q: Ptr,
    pub k: Ptr,
    pub v: Ptr,
    pub att: Ptr,
    pub o: Ptr,
    pub g: Ptr,
    pub u: Ptr,
    pub act: Ptr,
    pub hout: Ptr,
    pub cand: Ptr,
    pub vals: Ptr,
    pub z: Ptr,
    pub s: Ptr,
    /// df_top16's partial candidates
    pub tpart: Ptr,
    /// df_mm's split-K partial sums
    pub mmp: Ptr,
    // verify: gathered logits, (row, id) pairs, per-row temperature, log-sum-exp, and the batched samples
    // (tok: one token per conversation; ex: [row, nex, ids x TOP] ints and spar: [max, T, threshold] per sample)
    pub gidx: Ptr,
    pub gval: Ptr,
    pub temps: Ptr,
    pub lse: Ptr,
    pub tok: Ptr,
    pub ex: Ptr,
    pub spar: Ptr,
    // context rows
    pub y1: Ptr,
    pub ctx: Ptr,
    pub ck: Ptr,
    pub cv: Ptr,
    pub cres: Ptr,
    pub featc: Ptr,
    pub cidx: Ptr,
    pub cslot: Ptr,
    pub cpos: Ptr,
}

/// Bytes of one slot's rings.
pub fn ring_bytes() -> usize { 2 * LAYERS * RING * KVD * 2 }

impl Draft {
    /// The weights (scratch and rings come with `alloc`).
    pub fn load(dir: &std::path::Path, gpu: &dyn Device) -> crate::Result<Self> {
        let w = Weights::open(dir)?;
        let up = |name: &str, shape: &[usize]| -> crate::Result<Ptr> {
            let s = w.shape(name)?;
            if s != shape {
                return Err(format!("draft tensor {name}: shape {s:?}, expected {shape:?}").into());
            }
            gpu.upload(w.bytes(name)?)
        };
        let mut layers = Vec::with_capacity(LAYERS);
        for i in 0..LAYERS {
            let p = |n: &str| format!("layers.{i}.{n}");
            layers.push(DLayer {
                ln_in: up(&p("input_layernorm.weight"), &[H])?,
                ln_post: up(&p("post_attention_layernorm.weight"), &[H])?,
                q: up(&p("self_attn.q_proj.weight"), &[QD, H])?,
                k: up(&p("self_attn.k_proj.weight"), &[KVD, H])?,
                v: up(&p("self_attn.v_proj.weight"), &[KVD, H])?,
                o: up(&p("self_attn.o_proj.weight"), &[H, QD])?,
                qn: up(&p("self_attn.q_norm.weight"), &[128])?,
                kn: up(&p("self_attn.k_norm.weight"), &[128])?,
                att_base: up(&p("attention_conv.base_kernel"), &[2, 2, H])?,
                att_proj: up(&p("attention_conv.kernel_projection.weight"), &[576, H])?,
                mlp_base: up(&p("mlp_conv.base_kernel"), &[2, 2, H])?,
                mlp_proj: up(&p("mlp_conv.kernel_projection.weight"), &[576, H])?,
                gate: up(&p("mlp.gate_proj.weight"), &[INTER, H])?,
                up: up(&p("mlp.up_proj.weight"), &[INTER, H])?,
                down: up(&p("mlp.down_proj.weight"), &[H, INTER])?,
            });
        }
        let vocab_rows = w.shape("candidate_selector.predecessor_codebook")?[0];
        Ok(Self {
            fc: up("fc.weight", &[H, FEAT])?,
            hnorm: up("hidden_norm.weight", &[H])?,
            norm: up("norm.weight", &[H])?,
            hp: up("candidate_selector.hidden_projection.weight", &[RANK, H])?,
            pcb: up("candidate_selector.predecessor_codebook", &[vocab_rows, RANK])?,
            scb: up("candidate_selector.successor_codebook", &[vocab_rows, RANK])?,
            layers,
            rk: 0,
            rv: 0,
            tmax: 0,
            cmax: 0,
            ids: 0, pos: 0, bslot: 0, bpos: 0, anchor: 0, eh: 0, x: 0, res: 0, h: 0, hin: 0, coef: 0, q: 0, k: 0, v: 0,
            att: 0, o: 0, g: 0, u: 0, act: 0, hout: 0, cand: 0, vals: 0, z: 0, s: 0, tpart: 0, mmp: 0, gidx: 0, gval: 0, temps: 0, lse: 0, tok: 0,
            ex: 0, spar: 0, y1: 0, ctx: 0, ck: 0, cv: 0, cres: 0, featc: 0, cidx: 0, cslot: 0, cpos: 0,
        })
    }

    /// Rings for `slots` slots and scratch for their blocks and `cmax` context rows.
    pub fn alloc(&mut self, gpu: &dyn Device, slots: usize, cmax: usize) -> crate::Result<()> {
        let tmax = BLOCK * slots;
        let f = |n: usize| gpu.alloc(n * 4);
        let rb = ring_bytes() / 2;
        *self = Self {
            rk: gpu.alloc(slots * rb)?,
            rv: gpu.alloc(slots * rb)?,
            tmax,
            cmax,
            ids: f(tmax)?,
            pos: f(tmax)?,
            bslot: f(slots)?,
            bpos: f(slots)?,
            anchor: f(slots)?,
            eh: f(tmax * H / 2)?,
            x: f(tmax * H)?,
            res: f(tmax * H)?,
            h: f(tmax * H)?,
            hin: f(tmax * H)?,
            coef: f(tmax * 576)?,
            q: f(tmax * QD)?,
            k: f(tmax * KVD)?,
            v: f(tmax * KVD)?,
            att: f(tmax * QD)?,
            o: f(tmax * H)?,
            g: f(tmax * INTER)?,
            u: f(tmax * INTER)?,
            act: f(tmax * INTER)?,
            hout: f(tmax * H)?,
            cand: f(tmax * TOP)?,
            vals: f(tmax * TOP)?,
            z: f(tmax * RANK)?,
            s: f(slots * 7 * TOP * TOP)?,
            tpart: f(tmax * 32 * TOP * 2)?,
            mmp: f(super::nvidia::DF_PART)?,
            gidx: f(2 * tmax * (TOP + 1))?,
            gval: f(tmax * (TOP + 1))?,
            temps: f(tmax)?,
            lse: f(2 * tmax)?,
            tok: f(slots)?,
            ex: f(slots * (2 + TOP))?,
            spar: f(3 * slots)?,
            y1: f(cmax * H)?,
            ctx: f(cmax * H)?,
            ck: f(cmax * KVD)?,
            cv: f(cmax * KVD)?,
            cres: f(cmax * H)?,
            featc: f(tmax * FEAT / 2)?,
            cidx: f(tmax)?,
            cslot: f(cmax)?,
            cpos: f(cmax)?,
            layers: std::mem::take(&mut self.layers),
            ..*self
        };
        Ok(())
    }

    /// Writes the draft keys / values of n context rows: target features `feat` (bf16 rows of FEAT), their slots and
    /// positions (device ints).
    pub fn ctx(&self, g: &dyn Ops, feat: Ptr, n: usize, slots: Ptr, pos: Ptr) -> crate::Result<()> {
        let mut done = 0;
        while done < n {
            let m = (n - done).min(self.cmax);
            let off = |p: Ptr, b: usize| p + (done * b) as u64;
            g.df_mm(off(feat, FEAT * 2), true, FEAT, self.fc, H, FEAT, self.y1, H, m, self.mmp)?;
            g.df_rms(self.y1, self.cres, self.hnorm, self.ctx, m, false)?;
            for (i, l) in self.layers.iter().enumerate() {
                g.df_mm(self.ctx, false, H, l.k, KVD, H, self.ck, KVD, m, self.mmp)?;
                g.df_mm(self.ctx, false, H, l.v, KVD, H, self.cv, KVD, m, self.mmp)?;
                g.df_qk(0, self.ck, 0, l.kn, off(pos, 4), m)?;
                g.df_kv_put(self.ck, self.cv, self.rk, self.rv, off(slots, 4), off(pos, 4), i, RING, m)?;
            }
            done += m;
        }
        Ok(())
    }

    /// The draft pass of `blocks` blocks (ids / pos / bslot / bpos / anchor written; x = the rows' input embeddings):
    /// final-normed rows in `hout`.
    pub fn forward(&self, g: &dyn Ops, blocks: usize) -> crate::Result<()> {
        let t = blocks * BLOCK;
        for (i, l) in self.layers.iter().enumerate() {
            // x: the previous layer's output (or the embeddings); res: the residual stream
            g.df_rms(self.x, self.res, l.ln_in, self.h, t, i > 0)?;
            g.df_mm(self.h, false, H, l.att_proj, 576, H, self.coef, 576, t, self.mmp)?;
            g.df_conv(self.h, self.coef, 0, l.att_base, self.hin, t)?;
            g.df_mm(self.hin, false, H, l.q, QD, H, self.q, QD, t, self.mmp)?;
            g.df_mm(self.hin, false, H, l.k, KVD, H, self.k, KVD, t, self.mmp)?;
            g.df_mm(self.hin, false, H, l.v, KVD, H, self.v, KVD, t, self.mmp)?;
            g.df_qk(self.q, self.k, l.qn, l.kn, self.pos, t)?;
            g.df_attend(self.q, self.k, self.v, self.rk, self.rv, self.bslot, self.bpos, i, RING, self.att, blocks)?;
            g.df_mm(self.att, false, QD, l.o, H, QD, self.o, H, t, self.mmp)?;
            g.df_conv(self.o, self.coef, 1, l.att_base + (2 * H * 2) as u64, self.x, t)?;
            g.df_rms(self.x, self.res, l.ln_post, self.h, t, true)?;
            g.df_mm(self.h, false, H, l.mlp_proj, 576, H, self.coef, 576, t, self.mmp)?;
            g.df_conv(self.h, self.coef, 0, l.mlp_base, self.hin, t)?;
            g.df_mm(self.hin, false, H, l.gate, INTER, H, self.g, INTER, t, self.mmp)?;
            g.df_mm(self.hin, false, H, l.up, INTER, H, self.u, INTER, t, self.mmp)?;
            g.df_swiglu(self.g, self.u, self.act, t * INTER)?;
            g.df_mm(self.act, false, INTER, l.down, H, INTER, self.o, H, t, self.mmp)?;
            g.df_conv(self.o, self.coef, 1, l.mlp_base + (2 * H * 2) as u64, self.x, t)?;
        }
        g.df_rms(self.x, self.res, self.norm, self.hout, t, true)
    }

    /// Selector scores of the blocks (candidates already in cand / vals): S [blocks, 7, 16, 16].
    pub fn select(&self, g: &dyn Ops, blocks: usize) -> crate::Result<()> {
        let t = blocks * BLOCK;
        g.df_mm(self.hout, false, H, self.hp, RANK, H, self.z, RANK, t, self.mmp)?;
        g.df_sel(self.z, self.cand, self.vals, self.anchor, self.pcb, self.scb, self.s, blocks)
    }
}
