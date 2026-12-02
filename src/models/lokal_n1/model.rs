//! lokal-n1: the forward pass, written against [`Ops`] (the model's GPU operations) and [`Device`].
//!
//! 24 layers; layers 6..18 (the core) run three times per token, each pass with
//! its own caches, passes 2 and 3 taking messages from the pass before. Block
//! attention residuals every 6 layers, sliding-window attention (1024) in 20
//! layers and full attention in 4 (5, 11, 17, 23), learned relative position
//! bias, per-token sinks, short convolutions, top-8 experts (a few per layer in
//! 3 bits, the rest in 2 bits), 4-bit attention and token tables.

use super::config::Config;
use super::ops::{AttnPrep, Ops, Part, Seg};
use crate::backend::{Device, Gpu, Ptr};
use crate::models::weights::Weights;
use std::sync::Arc;

pub struct Consts {
    pub hidden: usize,
    pub inter: usize,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub log_alpha: f32,
    pub log_floor: f32,
    pub route_scale: f32,
    pub gate_cap: f32,
    pub up_cap: f32,
    pub logit_cap: f32,
}

pub const C: Consts = Consts {
    hidden: 2304,
    inter: 1152,
    qk_clip: 22.627417,
    rel_clip: 8.0,
    log_alpha: 0.1,
    log_floor: 8192.0,
    route_scale: 8.0,
    gate_cap: 4.0,
    up_cap: 25.0,
    logit_cap: 30.0,
};

const H: usize = 2304;
const NL: usize = 24;
const LOOP0: usize = 6;
const LOOP1: usize = 18;
const PASSES: usize = 3;
const NKVD: usize = 8 * 128;
const WIN: usize = 1024;
const EOS: u32 = 200006;

#[derive(Clone, Copy)]
struct Q4 {
    codes: Ptr,
    scale: Ptr,
    n: usize,
    k: usize,
    group: usize,
}

#[derive(Clone, Copy)]
struct Gate {
    down: Ptr,
    fw: Ptr,
    gw: Ptr,
}

struct Layer {
    sliding: bool,
    boundary: bool,
    wq: Q4,
    wk: Q4,
    wv: Q4,
    wr: Q4,
    wg: Q4,
    wo: Q4,
    sink: Ptr,
    q_scale: Ptr,
    r_scale: Ptr,
    proj: Ptr,
    kconv: Ptr,
    vconv: Ptr,
    kdyn: Option<Q4>,
    vdyn: Option<Q4>,
    norm_q: Ptr,
    norm_k: Ptr,
    norm_v: Ptr,
    norm_mlp: Ptr,
    aconv: Ptr,
    mconv: Ptr,
    q_attn: Option<(Ptr, usize)>,
    q_mlp: Ptr,
    gates: Option<[Gate; 4]>,
    n_p: usize,
    n_e: usize,
    router: Ptr,
    bias: Ptr,
    p: Part,
    e: Part,
}

struct Cache {
    kc: Ptr,
    vc: Ptr,
    ring: usize,
    ck: Ptr,
    cv: Ptr,
    ca: Ptr,
    cm: Ptr,
}

struct Scratch {
    ids: Ptr,
    pos: Ptr,
    h: [Ptr; 2],
    pre_h: Ptr,
    pass_h: [Ptr; 2],
    b0: Ptr,
    b6: [Ptr; 2],
    b12: [Ptr; 2],
    b18: Ptr,
    resid: Ptr,
    mixo: Ptr,
    msgs: Ptr,
    g: [Ptr; 3],
    z: Ptr,
    hq: Ptr,
    hk: Ptr,
    hv: Ptr,
    qraw: Ptr,
    rraw: Ptr,
    kraw: Ptr,
    vraw: Ptr,
    kdyn: Ptr,
    vdyn: Ptr,
    q: Ptr,
    r: Ptr,
    kconv: Ptr,
    vconv: Ptr,
    sink: Ptr,
    att: Ptr,
    gatev: Ptr,
    o: Ptr,
    oc: Ptr,
    xn: Ptr,
    scores: Ptr,
    idx: Ptr,
    wt: Ptr,
    a: Ptr,
    y: Ptr,
    offs: Ptr,
    pairs: Ptr,
    ypair: Ptr,
    yc: Ptr,
    fin: Ptr,
    logits: Ptr,
    tok: Ptr,
}

pub struct Model {
    dev: Arc<dyn Device>,
    ops: Box<dyn Ops>,
    embed_codes: Ptr,
    embed_scale: Ptr,
    embed_norm: Ptr,
    layers: Vec<Layer>,
    msg_q: Ptr,
    q_final: Ptr,
    norm: Ptr,
    head: Q4,
    vocab: usize,
    caches: Vec<Cache>,
    s: Scratch,
    chunk: usize,
    max_ctx: usize,
    graph: Option<usize>,
}

fn f32_bytes(v: &[f32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_ne_bytes()).collect() }

impl Model {
    pub fn load(dir: &std::path::Path, gpu: &Gpu, max_ctx: usize, chunk: usize) -> crate::Result<Self> {
        let cfg = Config::load(dir)?;
        let ops = super::ops::open(gpu)?;
        let dev = gpu.device();
        let w = Weights::open(dir)?;
        let gpu = &*dev;
        let up = |name: &str| -> crate::Result<Ptr> { gpu.upload(w.bytes(name)?) };
        let q4 = |name: &str| -> crate::Result<Q4> {
            let (cs, ss) = (w.shape(&format!("{name}.codes4"))?, w.shape(&format!("{name}.scale"))?);
            let k = cs[1] * 2;
            Ok(Q4 { codes: up(&format!("{name}.codes4"))?, scale: up(&format!("{name}.scale"))?, n: cs[0], k, group: k / ss[1] })
        };
        let f32v = |name: &str| -> crate::Result<Vec<f32>> { w.f32(name) };
        let query = |lean: &str, official: &str| -> crate::Result<(Ptr, usize)> {
            let v = if w.has(lean) { f32v(lean)? } else { f32v(official)? };
            let m = v.len() / H;
            Ok((gpu.upload(&f32_bytes(&v))?, m))
        };

        let mut layers = Vec::with_capacity(NL);
        for l in 0..NL {
            let p = format!("model.llm.layers.{l}.");
            let a = format!("{p}attn.");
            let sliding = cfg.local_layer_ids.contains(&l);
            let q_attn = if l == 0 {
                None
            } else {
                Some(query(&format!("lean.norm.layers.{l}.attention_input.query"), &format!("model.llm.attn_res.attn_queries.{}", l - 1))?)
            };
            let q_mlp = query(&format!("lean.norm.layers.{l}.mlp_input.query"), &format!("model.llm.attn_res.mlp_queries.{l}"))?.0;
            let gates = if (LOOP0..LOOP1).contains(&l) {
                let g = |src: &str| -> crate::Result<Gate> {
                    let c = format!("{p}controllers.{src}.");
                    Ok(Gate { down: up(&format!("{c}down_weight"))?, fw: up(&format!("{c}forget_weight"))?, gw: up(&format!("{c}gain_weight"))? })
                };
                Some([g("attn")?, g("k")?, g("v")?, g("mlp")?])
            } else {
                None
            };
            // experts: P (3-bit) rows first, then E (2-bit)
            let lp = format!("lean.layers.{l}.");
            let mut router = f32v(&format!("{lp}p.router"))?;
            router.extend(f32v(&format!("{lp}e.router"))?);
            let gate_bias = f32v(&format!("{p}mlp.gate.bias"))?;
            let mut bias = Vec::new();
            for part in ["p", "e"] {
                for id in w.i16(&format!("{lp}{part}_ids"))? {
                    bias.push(gate_bias[id as usize]);
                }
            }
            let n_p = w.shape(&format!("{lp}p.router"))?[0];
            let n_e = w.shape(&format!("{lp}e.router"))?[0];
            let part = |x: &str| -> crate::Result<Part> {
                Ok(Part {
                    w13: up(&format!("{lp}{x}.w13.codes"))?,
                    s13: up(&format!("{lp}{x}.w13.scale"))?,
                    w2: up(&format!("{lp}{x}.w2.codes"))?,
                    s2: up(&format!("{lp}{x}.w2.scale"))?,
                })
            };
            let (kconv, vconv, kdyn, vdyn, norm_q, norm_k, norm_v) = if sliding {
                let n = up(&format!("{p}attn_norm.weight"))?;
                (up(&format!("{a}k_sconv.weight"))?, up(&format!("{a}v_sconv.weight"))?, None, None, n, n, n)
            } else {
                (
                    up(&format!("{a}k_sconv.static_w"))?,
                    up(&format!("{a}v_sconv.static_w"))?,
                    Some(q4(&format!("{a}k_sconv.weight_proj"))?),
                    Some(q4(&format!("{a}v_sconv.weight_proj"))?),
                    up(&format!("{p}q_input_norm.weight"))?,
                    up(&format!("{p}k_input_norm.weight"))?,
                    up(&format!("{p}v_input_norm.weight"))?,
                )
            };
            layers.push(Layer {
                sliding,
                boundary: l % 6 == 0,
                wq: q4(&format!("{a}wq_du.weight"))?,
                wk: q4(&format!("{a}wk_dv.weight"))?,
                wv: q4(&format!("{a}wv_dv.weight"))?,
                wr: q4(&format!("{a}wr_du.weight"))?,
                wg: q4(&format!("{a}gate_attn.weight"))?,
                wo: q4(&format!("{a}wo_ud.weight"))?,
                sink: up(&format!("{a}attn_sink_proj.weight"))?,
                q_scale: up(&format!("{a}q_l2_clip.scale"))?,
                r_scale: up(&format!("{a}rel_l2_clip.scale"))?,
                proj: up(&format!("{a}rel_logits_proj.proj"))?,
                kconv,
                vconv,
                kdyn,
                vdyn,
                norm_q,
                norm_k,
                norm_v,
                norm_mlp: up(&format!("{p}mlp_norm.weight"))?,
                aconv: up(&format!("{p}attn_sconv.weight"))?,
                mconv: up(&format!("{p}mlp_sconv.weight"))?,
                q_attn,
                q_mlp,
                gates,
                n_p,
                n_e,
                router: gpu.upload(&f32_bytes(&router))?,
                bias: gpu.upload(&f32_bytes(&bias))?,
                p: part("p")?,
                e: part("e")?,
            });
        }
        // pass messages: per core layer the queries q, k, v, mlp
        let mq = f32v("model.llm.middle_cycle_cross_pass_queries")?;
        let mkv = f32v("model.llm.middle_cycle_cross_pass_kv_queries")?;
        let mut msg = Vec::with_capacity(12 * 4 * H);
        for i in 0..12 {
            let r = |v: &[f32], j: usize| v[(i * 2 + j) * H..(i * 2 + j + 1) * H].to_vec();
            msg.extend(r(&mq, 0));
            msg.extend(r(&mkv, 0));
            msg.extend(r(&mkv, 1));
            msg.extend(r(&mq, 1));
        }
        let msg_q = gpu.upload(&f32_bytes(&msg))?;
        let q_final = query("lean.norm.final_input.query", "model.llm.attn_res.output_query")?.0;
        let vocab = cfg.unpadded_vocab_size;
        let mut head = q4("model.llm.unembed.weight")?;
        head.n = vocab;

        let chunk = chunk.max(1);
        let ring = WIN + chunk;
        let mut caches = Vec::new();
        let n_caches = NL + (PASSES - 1) * (LOOP1 - LOOP0);
        for c in 0..n_caches {
            let l = if c < NL { c } else { LOOP0 + (c - NL) % (LOOP1 - LOOP0) };
            let r = if layers[l].sliding { ring } else { max_ctx + chunk };
            caches.push(Cache {
                kc: gpu.alloc(r * NKVD * 2)?,
                vc: gpu.alloc(r * NKVD * 2)?,
                ring: r,
                ck: gpu.alloc(3 * NKVD * 4)?,
                cv: gpu.alloc(3 * NKVD * 4)?,
                ca: gpu.alloc(3 * H * 4)?,
                cm: gpu.alloc(3 * H * 4)?,
            });
        }
        let t = chunk;
        let f = |n: usize| gpu.alloc(n * 4);
        let s = Scratch {
            ids: f(t)?,
            pos: f(1)?,
            h: [f(t * H)?, f(t * H)?],
            pre_h: f(t * H)?,
            pass_h: [f(t * H)?, f(t * H)?],
            b0: f(t * H)?,
            b6: [f(t * H)?, f(t * H)?],
            b12: [f(t * H)?, f(t * H)?],
            b18: f(t * H)?,
            resid: f(t * H)?,
            mixo: f(3 * t * H)?,
            msgs: f(4 * t * H)?,
            g: [f(t * H)?, f(t * H)?, f(t * H)?],
            z: f(3 * t * 64)?,
            hq: f(t * H)?,
            hk: f(t * H)?,
            hv: f(t * H)?,
            qraw: f(t * 3072)?,
            rraw: f(t * 384)?,
            kraw: f(t * NKVD)?,
            vraw: f(t * NKVD)?,
            kdyn: f(t * 32)?,
            vdyn: f(t * 32)?,
            q: f(t * 3072)?,
            r: f(t * 384)?,
            kconv: f(t * NKVD)?,
            vconv: f(t * NKVD)?,
            sink: f(t * 24)?,
            att: f(t * 3072)?,
            gatev: f(t * 3072)?,
            o: f(t * H)?,
            oc: f(t * H)?,
            xn: f(t * H)?,
            scores: f(t * 128)?,
            idx: f(t * 8)?,
            wt: f(t * 8)?,
            a: f(t * 8 * C.inter)?,
            y: f(t * H)?,
            offs: f(130)?,
            pairs: f(t * 8)?,
            ypair: f(t * 8 * H)?,
            yc: f(t * H)?,
            fin: f(t * H)?,
            logits: f(vocab)?,
            tok: f(1)?,
        };
        Ok(Self {
            embed_codes: up("model.llm.embed.weight.codes4")?,
            embed_scale: up("model.llm.embed.weight.scale")?,
            embed_norm: up("model.llm.embed_norm.weight")?,
            layers,
            msg_q,
            q_final,
            norm: up("model.llm.norm.weight")?,
            head,
            vocab,
            caches,
            s,
            chunk,
            max_ctx,
            graph: None,
            ops,
            dev,
        })
    }

    /// Clears the conversation state (convolution states; caches are overwritten by position).
    fn reset_caches(&self) -> crate::Result<()> {
        for c in &self.caches {
            self.dev.zero(c.ck, 3 * NKVD * 4)?;
            self.dev.zero(c.cv, 3 * NKVD * 4)?;
            self.dev.zero(c.ca, 3 * H * 4)?;
            self.dev.zero(c.cm, 3 * H * 4)?;
        }
        Ok(())
    }

    fn mm(&self, x: Ptr, w: &Q4, y: Ptr, t: usize) -> crate::Result<()> {
        self.ops.q4mv(x, w.k, w.codes, w.scale, w.n, w.k, w.group, y, w.n, 0, 0.0, t)
    }

    /// One layer on t tokens. `blocks`: the block states so far; `msgs`: pass messages (q, k, v, mlp).
    fn layer(&self, l: usize, cache: usize, h: Ptr, blocks: &[Ptr], msgs: Option<Ptr>, out: Ptr, t: usize)
             -> crate::Result<()> {
        let g = &*self.ops;
        let s = &self.s;
        let ly = &self.layers[l];
        let c = &self.caches[cache];
        let n = t * H;
        let msg = |i: usize| msgs.map(|m| m + (i * n * 4) as u64);
        let mut stack: Vec<Ptr> = blocks.to_vec();
        stack.push(h);
        // attention inputs
        let (mut xq, mut xk, mut xv) = (h, h, h);
        if let Some((q, m)) = ly.q_attn {
            g.mix(&stack, q, m, s.mixo, t, 0)?;
            xq = s.mixo;
            if m == 3 {
                xk = s.mixo + (n * 4) as u64;
                xv = s.mixo + (2 * n * 4) as u64;
            } else {
                xk = xq;
                xv = xq;
            }
        }
        if let (Some(gs), Some(_)) = (&ly.gates, msgs) {
            let m = |i| msg(i).unwrap();
            let io = |i: usize, x: Ptr| [x, m(i), gs[i].down, gs[i].fw, gs[i].gw, s.g[i]];
            g.gates(&[io(0, xq), io(1, xk), io(2, xv)], s.z, t)?;
            xq = s.g[0];
            xk = s.g[1];
            xv = s.g[2];
        }
        let (hk, hv) = if xk == xq && xv == xq && ly.sliding {
            g.rms3(&[(xq, ly.norm_q, s.hq)], t)?;
            (s.hq, s.hq)
        } else {
            g.rms3(&[(xq, ly.norm_q, s.hq), (xk, ly.norm_k, s.hk), (xv, ly.norm_v, s.hv)], t)?;
            (s.hk, s.hv)
        };
        // attention: all projections in one launch
        let seg = |w: &Q4, x: Ptr, y: Ptr| Seg { codes: w.codes, scale: w.scale, x, y, n: w.n };
        let mut segs = vec![
            seg(&ly.wq, s.hq, s.qraw),
            seg(&ly.wr, s.hq, s.rraw),
            seg(&ly.wg, s.hq, s.gatev),
            seg(&ly.wk, hk, s.kraw),
            seg(&ly.wv, hv, s.vraw),
        ];
        let (kd, vd) = match (&ly.kdyn, &ly.vdyn) {
            (Some(kd), Some(vd)) => {
                segs.push(seg(kd, hk, s.kdyn));
                segs.push(seg(vd, hv, s.vdyn));
                (s.kdyn, s.vdyn)
            }
            _ => (0, 0),
        };
        g.q4seg(&segs, t)?;
        g.attn_prep(
            &AttnPrep {
                qraw: s.qraw, rraw: s.rraw, q_scale: ly.q_scale, r_scale: ly.r_scale,
                kraw: s.kraw, vraw: s.vraw, kw: ly.kconv, vw: ly.vconv, kdyn: kd, vdyn: vd,
                ck: c.ck, cv: c.cv, kc: c.kc, vc: c.vc, q: s.q, r: s.r, pos: s.pos,
                ring: c.ring, full: !ly.sliding,
            },
            t,
        )?;
        g.attend(s.q, s.r, ly.proj, s.hq, ly.sink, s.gatev, c.kc, c.vc, s.pos, c.ring, ly.sliding, s.att, t)?;
        self.mm(s.att, &ly.wo, s.o, t)?;
        // residual and experts
        let mut stack: Vec<Ptr> = blocks.to_vec();
        if ly.boundary {
            stack.push(h);
        }
        g.sconv(s.o, ly.aconv, 0, c.ca, s.resid, t, H, ly.boundary, if ly.boundary { 0 } else { h }, 0)?;
        let resid = s.resid;
        stack.push(resid);
        if let (Some(gs), Some(m3)) = (&ly.gates, msg(3)) {
            g.mix(&stack, ly.q_mlp, 1, s.mixo, t, 0)?;
            g.gates(&[[s.mixo, m3, gs[3].down, gs[3].fw, gs[3].gw, s.g[0]]], s.z, t)?;
            g.rms3(&[(s.g[0], ly.norm_mlp, s.xn)], t)?;
        } else {
            g.mix(&stack, ly.q_mlp, 1, s.xn, t, ly.norm_mlp)?;
        }
        let ne = ly.n_p + ly.n_e;
        g.router(s.xn, ly.router, ne, s.scores, t)?;
        g.topk(s.scores, ly.bias, ne, s.idx, s.wt, t)?;
        if t <= 2 {
            g.moe_up(s.xn, s.idx, ly.n_p, ly.p, ly.e, s.a, t)?;
            g.moe_down8(s.a, s.idx, ly.n_p, ly.p, ly.e, s.ypair, t)?;
            g.sconv(s.ypair, ly.mconv, 0, c.cm, out, t, H, true, resid, s.wt)?;
        } else {
            g.moe_grouped(s.xn, s.idx, s.wt, ne, ly.n_p, ly.p, ly.e, s.offs, s.pairs, s.a, s.ypair, s.y, t)?;
            g.sconv(s.y, ly.mconv, 0, c.cm, out, t, H, true, resid, 0)?;
        }
        Ok(())
    }

    /// Runs t tokens (already in s.ids, position in s.pos) and leaves the last token's softcapped logits in s.logits.
    fn forward_t(&self, t: usize) -> crate::Result<()> {
        let (g, d) = (&*self.ops, &*self.dev);
        let s = &self.s;
        let n = t * H;
        let bytes = n * 4;
        g.embed(s.ids, self.embed_codes, self.embed_scale, self.embed_norm, s.h[0], t)?;
        let mut cur = 0usize;
        let mut blocks: Vec<Ptr> = Vec::new();
        let run = |l: usize, cache: usize, blocks: &mut Vec<Ptr>, msgs: Option<Ptr>, slot: Option<Ptr>, cur: &mut usize|
         -> crate::Result<()> {
            let (hin, hout) = (s.h[*cur], s.h[1 - *cur]);
            self.layer(l, cache, hin, blocks, msgs, hout, t)?;
            if let Some(b) = slot {
                d.copy(b, hin, bytes)?;
                blocks.push(b);
            }
            *cur = 1 - *cur;
            Ok(())
        };
        for l in 0..LOOP0 {
            run(l, l, &mut blocks, None, (l == 0).then_some(s.b0), &mut cur)?;
        }
        d.copy(s.pre_h, s.h[cur], bytes)?;
        for pass in 0..PASSES {
            let par = pass % 2;
            let mut bl = vec![s.b0];
            if pass > 0 {
                d.copy(s.h[cur], s.pre_h, bytes)?;
            }
            for (i, l) in (LOOP0..LOOP1).enumerate() {
                let cache = if pass == 0 { l } else { NL + (pass - 1) * (LOOP1 - LOOP0) + i };
                let msgs = if pass > 0 {
                    let prev = 1 - par;
                    g.mix(&[s.b12[prev], s.pass_h[prev]], self.msg_q + (i * 4 * H * 4) as u64, 4, s.msgs, t, 0)?;
                    Some(s.msgs)
                } else {
                    None
                };
                let slot = match l {
                    6 => Some(s.b6[par]),
                    12 => Some(s.b12[par]),
                    _ => None,
                };
                run(l, cache, &mut bl, msgs, slot, &mut cur)?;
            }
            d.copy(s.pass_h[par], s.h[cur], bytes)?;
            blocks = bl;
        }
        for l in LOOP1..NL {
            run(l, l, &mut blocks, None, (l == 18).then_some(s.b18), &mut cur)?;
        }
        // final residual mix, norm, head on the last token
        let last = |p: Ptr| p + ((t - 1) * H * 4) as u64;
        let mut stack: Vec<Ptr> = blocks.iter().map(|&b| last(b)).collect();
        stack.push(last(s.h[cur]));
        g.mix(&stack, self.q_final, 1, s.xn, 1, self.norm)?;
        let hd = &self.head;
        g.q4mv(s.xn, H, hd.codes, hd.scale, hd.n, hd.k, hd.group, s.logits, hd.n, 2, C.logit_cap, 1)?;
        Ok(())
    }

    fn set_inputs(&self, ids: &[u32], pos: usize) -> crate::Result<()> {
        let b: Vec<u8> = ids.iter().flat_map(|&i| (i as i32).to_ne_bytes()).collect();
        self.dev.write(self.s.ids, &b)?;
        self.dev.write(self.s.pos, &(pos as i32).to_ne_bytes())?;
        Ok(())
    }
}

impl crate::models::Model for Model {
    fn device(&self) -> &dyn Device { &*self.dev }

    fn max_ctx(&self) -> usize { self.max_ctx }

    fn eos(&self) -> u32 { EOS }

    fn reset(&mut self) -> crate::Result<()> { self.reset_caches() }

    /// Reads `ids` at positions pos.. in chunks; the last token's logits stay on the device.
    fn prefill(&mut self, ids: &[u32], pos: usize) -> crate::Result<()> {
        if pos + ids.len() > self.max_ctx {
            return Err(format!("context full: {} tokens of {}", pos + ids.len(), self.max_ctx).into());
        }
        for (i, ch) in ids.chunks(self.chunk).enumerate() {
            self.set_inputs(ch, pos + i * self.chunk)?;
            self.forward_t(ch.len())?;
        }
        Ok(())
    }

    /// One token at position pos (recorded once as a graph, then replayed).
    fn step(&mut self, id: u32, pos: usize) -> crate::Result<()> {
        if pos + 1 > self.max_ctx {
            return Err(format!("context full: {} tokens", self.max_ctx).into());
        }
        self.set_inputs(&[id], pos)?;
        if std::env::var_os("LOKAL_NO_GRAPH").is_some() || std::env::var_os("LOKAL_PROFILE").is_some() {
            return self.forward_t(1);
        }
        match self.graph {
            Some(gid) => self.dev.replay(gid),
            None => {
                self.dev.begin_record()?;
                let r = self.forward_t(1);
                let gid = self.dev.end_record()?;
                r?;
                self.graph = Some(gid);
                self.dev.replay(gid)
            }
        }
    }

    fn logits(&self) -> crate::Result<Vec<f32>> {
        let mut b = vec![0u8; self.vocab * 4];
        self.dev.read(self.s.logits, &mut b)?;
        Ok(b.chunks_exact(4).map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]])).collect())
    }

    fn argmax(&self) -> crate::Result<u32> {
        self.ops.argmax(self.s.logits, self.vocab, self.s.tok)?;
        let mut b = [0u8; 4];
        self.dev.read(self.s.tok, &mut b)?;
        Ok(i32::from_ne_bytes(b) as u32)
    }
}
