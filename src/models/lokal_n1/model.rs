//! lokal-n1: the forward pass, written against [`Ops`] (the model's GPU operations) and [`Device`].
//!
//! 24 layers; layers 6..18 (the core) run three times per token, each pass with
//! its own caches, passes 2 and 3 taking messages from the pass before. Block
//! attention residuals every 6 layers, sliding-window attention (1024) in 20
//! layers and full attention in 4 (5, 11, 17, 23), learned relative position
//! bias, per-token sinks, short convolutions, top-8 experts (a few per layer in
//! 3 bits, the rest in 2 bits), 4-bit attention and token tables.

use super::config::Config;
use super::draft::{Draft, BLOCK, FEAT, MASK, TOP};
use super::ops::{AttnPrep, Lb, Ops, Part, Seg, P4};
use super::vision::Vision;
use crate::backend::{Device, Gpu, Ptr};
use crate::models::weights::Weights;
use crate::models::Embeds;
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
const NKV: usize = 8;
const HD: usize = 128;
const NKVD: usize = NKV * HD;
const WIN: usize = 1024;
/// Rows a slot's sliding cache holds beyond the window: chunks of up to this many tokens go straight into it; longer
/// prompt chunks use the cache's shared prompt ring (WIN + chunk), copied in and out around each chunk.
const SEQ_DIRECT: usize = 64;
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
    /// p4lb checkpoints: NVFP4 experts (ids < n_p) and binary low-rank experts (n_e of them), else None
    p4lb: Option<(P4, Lb)>,
    /// p3lb checkpoints: 3-bit P experts (ids < n_p, in `p`) and binary low-rank experts, else None
    p3lb: Option<Lb>,
}

/// One attention layer pass's caches for every conversation slot, slot after slot: k/v caches (`ring`
/// positions each; rows of `kv_row(kvb)` bytes: bf16, or rotated 8 / 4 bit on full-attention layers) and the convolution states (k, v: 3 * NKVD floats; attention / experts: 3 * H floats).
struct Cache {
    kc: Ptr,
    vc: Ptr,
    ring: usize,
    /// sliding layers: the prompt ring shared by the slots (pring rows, bf16; 0 when chunks fit the slot's ring)
    pk: Ptr,
    pv: Ptr,
    pring: usize,
    /// bytes from one slot's k (or v) cache to the next's: ring rows, or whole pages when they are mapped on demand
    stride: usize,
    /// full-attention cache with pages mapped as its slots fill (Model::ensure)
    paged: bool,
    /// bits of a k/v value: 16, 8 or 4
    kvb: usize,
    ck: Ptr,
    cv: Ptr,
    ca: Ptr,
    cm: Ptr,
}

/// Bytes of one cached k or v row (one position, one kv head): bf16 values, or an f32 scale and int8 / int4 codes
/// (kernels.cu `kv_put`).
fn kv_row(kvb: usize) -> usize {
    match kvb {
        4 => 4 + HD / 2,
        8 => 4 + HD,
        _ => 2 * HD,
    }
}

/// One slot's caches.
#[derive(Clone, Copy)]
struct SlotCache {
    kc: Ptr,
    vc: Ptr,
    ck: Ptr,
    cv: Ptr,
    ca: Ptr,
    cm: Ptr,
}

impl Cache {
    /// Bytes of one slot's k (or v) cache.
    fn kvs(&self) -> usize { self.stride }

    fn slot(&self, i: usize) -> SlotCache {
        let i = i as u64;
        SlotCache {
            kc: self.kc + i * self.kvs() as u64,
            vc: self.vc + i * self.kvs() as u64,
            ck: self.ck + i * (KV_STATE * 4) as u64,
            cv: self.cv + i * (KV_STATE * 4) as u64,
            ca: self.ca + i * (H_STATE * 4) as u64,
            cm: self.cm + i * (H_STATE * 4) as u64,
        }
    }
}

const KV_STATE: usize = 3 * NKVD;
/// From this many conversations written together on, dense matrices split their K (q4seg_split).
const FEW_MIN: usize = 4;
const H_STATE: usize = 3 * H;

/// Whose tokens a forward pass runs: t tokens of the conversation in one slot (prompt reading, at s.pos), or
/// one token for each of t conversations (writing; slots in s.slotb, positions in s.posb), or (Multi(n)) rows
/// of n conversations where some have several (prompts read along with the replies; segments in s.seg, the
/// last n rows one per conversation, whose logits are made).
#[derive(Clone, Copy)]
enum Rows {
    Seq(usize),
    Batch,
    Multi(usize),
    /// speculative verify: n conversations of BLOCK rows each (segments in s.seg), logits of every row, the short
    /// convolutions' histories kept for conv_commit
    Verify(usize),
}

/// Rows of one conversation's short-convolution history in a verify step: the 3 state rows, then BLOCK inputs.
const HIST_ROWS: usize = 3 + BLOCK;

struct Scratch {
    ids: Ptr,
    pos: Ptr,
    /// q4seg_split partial sums
    part: Ptr,
    /// writing several replies: the experts' inputs and activations in bf16 (moe_batch)
    xh: Ptr,
    ah: Ptr,
    /// bf16 copies of the attention inputs (3 * H per row) and output (NH * HD per row)
    hh: Ptr,
    slotb: Ptr,
    posb: Ptr,
    /// Multi rows: the conversations' segments (ops.rs attn_prep_b)
    seg: Ptr,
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
    /// p4lb checkpoints: the low-rank experts' inner products (8t * 2 * the largest rank)
    lbt: Ptr,
    /// p4lb checkpoints: the low-rank experts' inputs scaled per column (8t * 2 * H)
    lbx: Ptr,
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
    slots: usize,
    /// mapped full-attention cache pages: page bytes (0: caches allocated whole), pages free to map, bytes mapped
    /// per slot (of each paged k / v cache)
    kv_page: usize,
    kv_pages: usize,
    kv_mapped: Vec<usize>,
    /// bytes of the budget kept for the backend's prompt copies (given to the caches by `shrink`)
    kept: usize,
    /// recorded writing steps, by number of conversations; speculative verify (1, n) and draft (2, n) passes
    graphs: std::collections::HashMap<usize, usize>,
    sgraphs: std::collections::HashMap<(u8, usize), usize>,
    /// the image encoder (None: the checkpoint has none)
    vision: Option<Vision>,
    /// DFlash2 drafter (`--draft`), with the target features of the last forward's rows (bf16 [rows, FEAT]), the
    /// verify steps' convolution histories (per cache pass: k, v, attention and expert convolutions) and the
    /// conv_commit table over them
    draft: Option<Draft>,
    feat: Ptr,
    hist: Ptr,
    hist_pass: usize,
    ctab: Ptr,
    ntab: usize,
    /// speculative steps and the tokens they wrote (LOKAL_SPEC_STATS)
    spec_n: std::cell::Cell<(usize, usize)>,
    /// rows per conversation of the current batch pass when one of them is long (Ops::attend_b's far; 0: none)
    far: std::cell::Cell<usize>,
}

/// From this many tokens in a conversation, batch passes read the far keys with attend_far (own graphs).
/// G4 lb3, 1 reply: 49K tokens 52 -> 111 tok/s, 73K 40 -> 103.
const FAR_MIN: usize = 2048;

/// Verify steps of at most this many rows run on the few-token (decode) kernels, longer ones on the prompt kernels
/// (dense matrices, P experts, norms; LOKAL_VFEW_MAX). Default 160 rows: G4 lb3 --draft, ms a step few / prompt:
/// 64 rows 27.4 / 32.0, 128 37.7 / 39.0, 192 48.3 / 46.6, 256 57.4 / 51.8.
fn vfew_max() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("LOKAL_VFEW_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(160))
}

/// Verify steps of at most this many rows keep the few-token small steps (mix, gates, router; Ops::reply_rows)
/// instead of the prompt kernels (LOKAL_VSMALL_MAX; default all).
fn vsmall_max() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("LOKAL_VSMALL_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX))
}

/// Verify steps attend with Ops::attend_conv (LOKAL_VATT=0: attend_b per row, as before)
fn vatt_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LOKAL_VATT").map(|v| v != "0").unwrap_or(true))
}

/// attend_far in use (LOKAL_FAR=0: one block per key/value head and row, as before)
fn far_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LOKAL_FAR").map(|v| v != "0").unwrap_or(true))
}

fn f32_bytes(v: &[f32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_ne_bytes()).collect() }

impl Model {
    /// `slots`: conversations held at once (0 = as many as fit, up to 32).
    /// kv_bits: 16, 8 or 4 bits per cached k/v value of the full-attention layers (sliding layers stay bf16).
    pub fn load(dir: &std::path::Path, gpu: &Gpu, max_ctx: usize, chunk: usize, slots: usize, kv_bits: usize,
                draft: Option<&std::path::Path>) -> crate::Result<Self> {
        if ![16, 8, 4].contains(&kv_bits) {
            return Err(format!("kv bits must be 16, 8 or 4, not {kv_bits}").into());
        }
        let cfg = Config::load(dir)?;
        let ops = super::ops::open(gpu)?;
        let dev = gpu.device();
        let w = Weights::open(dir)?;
        let gpu = &*dev;
        let up = |name: &str| -> crate::Result<Ptr> { gpu.upload(w.bytes(name)?) };
        // bytes of the matrices a backend may copy into its own layout for prompts (Humming), later
        let copied = std::cell::Cell::new(0usize);
        let count = |names: &[String]| -> crate::Result<()> {
            for n in names {
                copied.set(copied.get() + w.bytes(n)?.len());
            }
            Ok(())
        };
        let q4 = |name: &str| -> crate::Result<Q4> {
            count(&[format!("{name}.codes4"), format!("{name}.scale")])?;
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
            // experts: P rows first (3-bit, or NVFP4 in p4lb checkpoints), then E (2-bit) or LB (binary low-rank)
            let lp = format!("lean.layers.{l}.");
            let lowrank = w.has(&format!("{lp}lb_ids"));
            // p3lb: the P experts in 3 bits as in lean files (p.*), else NVFP4 (p4.*)
            let p3 = lowrank && w.has(&format!("{lp}p.w13.codes"));
            let second = if lowrank { "lb" } else { "e" };
            let mut router = f32v(&format!("{lp}p.router"))?;
            router.extend(f32v(&format!("{lp}{second}.router"))?);
            let gate_bias = f32v(&format!("{p}mlp.gate.bias"))?;
            let mut bias = Vec::new();
            for part in ["p", second] {
                for id in w.i16(&format!("{lp}{part}_ids"))? {
                    bias.push(gate_bias[id as usize]);
                }
            }
            let n_p = w.shape(&format!("{lp}p.router"))?[0];
            let n_e = w.shape(&format!("{lp}{second}.router"))?[0];
            let part = |x: &str| -> crate::Result<Part> {
                if lowrank && !(p3 && x == "p") {
                    return Ok(Part::default());
                }
                count(&["w13.codes", "w13.scale", "w2.codes", "w2.scale"].map(|y| format!("{lp}{x}.{y}")))?;
                Ok(Part {
                    w13: up(&format!("{lp}{x}.w13.codes"))?,
                    s13: up(&format!("{lp}{x}.w13.scale"))?,
                    w2: up(&format!("{lp}{x}.w2.codes"))?,
                    s2: up(&format!("{lp}{x}.w2.scale"))?,
                })
            };
            let lbs = if lowrank {
                let q = |x: &str| up(&format!("{lp}p4.{x}"));
                let b = |x: &str| up(&format!("{lp}lb.{x}"));
                let rank = |x: &str| -> crate::Result<i64> { Ok((w.shape(&format!("{lp}lb.{x}.v"))?[1] / 2) as i64) };
                let p4 = if p3 {
                    P4::default()
                } else {
                    P4 { w13: q("w13.codes")?, s13: q("w13.scale")?, f13: q("w13.factor")?, w2: q("w2.codes")?,
                         s2: q("w2.scale")?, f2: q("w2.factor")? }
                };
                // g (bf16 rows of K) rearranged for the first products' 1-bit weights (kernels.cu Lb::g13p): per 32
                // values, lane t's words k = 0..3 hold the pair (4k + t, 4k + t + 16), negated
                let gfold = |x: &str| -> crate::Result<Ptr> {
                    let name = format!("{lp}lb.{x}");
                    let k = *w.shape(&name)?.last().ok_or("lb g shape")?;
                    let src = w.bytes(&name)?;
                    let g = |i: usize| u16::from_le_bytes([src[2 * i], src[2 * i + 1]]) as u32;
                    let mut out = Vec::with_capacity(src.len());
                    for row in 0..src.len() / 2 / k {
                        for blk in 0..k / 32 {
                            let base = row * k + blk * 32;
                            for t in 0..4 {
                                for kk in 0..4 {
                                    let wv = (g(base + 4 * kk + t) | (g(base + 4 * kk + t + 16) << 16)) ^ 0x8000_8000;
                                    out.extend_from_slice(&wv.to_le_bytes());
                                }
                            }
                        }
                    }
                    gpu.upload(&out)
                };
                let lb = Lb { u13: b("w13.u")?, v13: b("w13.v")?, h13: b("w13.h")?, g13: b("w13.g")?, l13: b("w13.l")?,
                              u2: b("w2.u")?, v2: b("w2.v")?, h2: b("w2.h")?, g2: b("w2.g")?, l2: b("w2.l")?,
                              g13p: gfold("w13.g")?, g2p: gfold("w2.g")?, r13: rank("w13")?, r2: rank("w2")? };
                if lb.r13 % 64 != 0 || lb.r2 % 64 != 0 || 2 * lb.r13.max(lb.r2) as usize > H {
                    return Err(format!("layer {l}: low-rank ranks {} / {} not supported", lb.r13, lb.r2).into());
                }
                // the kernels index these without bounds checks: every shape must be the expected one
                let (inter, n_p, n_lb) = (C.inter, w.shape(&format!("{lp}p_ids"))?[0], w.shape(&format!("{lp}lb_ids"))?[0]);
                let mut want: Vec<(String, Vec<usize>)> = if p3 {
                    vec![
                        ("p.w13.codes".into(), vec![n_p, 2 * inter, H * 3 / 8]), ("p.w13.scale".into(), vec![n_p, 2 * inter, H / 64]),
                        ("p.w2.codes".into(), vec![n_p, H, inter * 3 / 8]), ("p.w2.scale".into(), vec![n_p, H, inter / 64]),
                    ]
                } else {
                    vec![
                        ("p4.w13.codes".into(), vec![n_p, 2 * inter, H / 2]), ("p4.w13.scale".into(), vec![n_p, 2 * inter, H / 16]),
                        ("p4.w13.factor".into(), vec![n_p]), ("p4.w2.codes".into(), vec![n_p, H, inter / 2]),
                        ("p4.w2.scale".into(), vec![n_p, H, inter / 16]), ("p4.w2.factor".into(), vec![n_p]),
                    ]
                };
                for (x, n, k, r) in [("w13", 2 * inter, H, lb.r13 as usize), ("w2", H, inter, lb.r2 as usize)] {
                    want.push((format!("lb.{x}.u"), vec![n_lb, n, 2 * r / 8]));
                    want.push((format!("lb.{x}.v"), vec![n_lb, 2 * r, k / 8]));
                    want.push((format!("lb.{x}.h"), vec![n_lb, 2, n]));
                    want.push((format!("lb.{x}.g"), vec![n_lb, 2, k]));
                    want.push((format!("lb.{x}.l"), vec![n_lb, 2, r]));
                }
                want.push(("p.router".into(), vec![n_p, H]));
                want.push(("lb.router".into(), vec![n_lb, H]));
                for (name, shape) in want {
                    // bytes per value: codes, NVFP4 scales and signs u8; factors and routers f32; low-rank and 3-bit
                    // scales bf16
                    let size = if name.ends_with("factor") || name.ends_with("router") {
                        4
                    } else if (name.starts_with("lb.") && !name.ends_with(".u") && !name.ends_with(".v"))
                        || (name.starts_with("p.") && name.ends_with(".scale")) {
                        2
                    } else {
                        1
                    };
                    let full = format!("{lp}{name}");
                    if w.shape(&full)? != shape || w.bytes(&full)?.len() != shape.iter().product::<usize>() * size {
                        return Err(format!("layer {l}: {full} is not {shape:?} of {size}-byte values").into());
                    }
                }
                let mut ids: Vec<i64> = Vec::new();
                for part in ["p", "lb"] {
                    if w.shape(&format!("{lp}{part}_ids"))?.len() != 1 {
                        return Err(format!("layer {l}: {lp}{part}_ids is not a list").into());
                    }
                    ids.extend(w.i16(&format!("{lp}{part}_ids"))?.iter().map(|&x| x as i64));
                }
                ids.sort_unstable();
                if ids != (0..128).collect::<Vec<i64>>() {
                    return Err(format!("layer {l}: p_ids and lb_ids must cover the 128 experts once each").into());
                }
                Some((p4, lb))
            } else {
                None
            };
            let (p4lb, p3lb) = match lbs {
                Some((_, lb)) if p3 => (None, Some(lb)),
                other => (other, None),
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
                p4lb,
                p3lb,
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
        let vision = match cfg.vision {
            Some(_) if w.has("model.visual.proj_out.weight.codes4") => Some(Vision::load(&w, gpu, H)?),
            _ => None,
        };

        let chunk = chunk.max(1);
        let pring = if chunk > SEQ_DIRECT { WIN + chunk } else { 0 };
        let n_caches = NL + (PASSES - 1) * (LOOP1 - LOOP0);
        let rings: Vec<(usize, usize)> = (0..n_caches)
            .map(|c| {
                let l = if c < NL { c } else { LOOP0 + (c - NL) % (LOOP1 - LOOP0) };
                if layers[l].sliding { (WIN + SEQ_DIRECT, 16) } else { (max_ctx + chunk, kv_bits) }
            })
            .collect();
        let sliding: Vec<bool> = (0..n_caches).map(|c| layers[if c < NL { c } else { LOOP0 + (c - NL) % (LOOP1 - LOOP0) }].sliding).collect();
        // full-attention caches: pages mapped as a slot's conversation grows when the GPU allows it (each slot
        // reserves its whole context of addresses), else allocated whole
        let page = gpu.page();
        let stride = |c: usize| {
            let (r, b) = rings[c];
            let bytes = r * NKV * kv_row(b);
            if page > 0 && !sliding[c] { bytes.div_ceil(page) * page } else { bytes }
        };
        let hist_pass = HIST_ROWS * (2 * NKVD + 2 * H);
        let draft_slot = if draft.is_some() {
            super::draft::ring_bytes() + n_caches * hist_pass * 4 + BLOCK * (vocab * 4 + FEAT * 2 + 120_000)
        } else {
            0
        };
        let fixed: usize = (0..n_caches).map(|c| if sliding[c] { 2 * stride(c) } else { 0 } + 2 * KV_STATE * 4 + 2 * H_STATE * 4).sum::<usize>()
            + draft_slot;
        let full_slot: usize = (0..n_caches).filter(|&c| !sliding[c]).map(|c| 2 * stride(c)).sum();
        // the drafter's weights first (its per-slot rings and scratch are in `fixed`)
        let mut draft = match draft {
            Some(d) => Some(Draft::load(d, gpu)?),
            None => None,
        };
        // the scratch below is about 0.6 GB at chunk 1024; keep 10% of the memory free
        let (free, _) = gpu.free_memory();
        let spare = (free as f64 * 0.9) as usize;
        // and the sliding layers' shared prompt rings
        let prompt_rings = sliding.iter().filter(|&&s| s).count() * 2 * pring * NKV * kv_row(16);
        // and the backend's later copies of the matrices for prompts, with its staging buffer (power of two)
        let later = if ops.copies_for_prompts() {
            copied.get() + (chunk * H * 2 + 8 * chunk * (2 * C.inter + H) * 2).next_power_of_two()
        } else {
            0
        };
        let budget = spare.saturating_sub(chunk * 600_000 + vocab * 4 * 32 + prompt_rings + later);
        let slots = if slots > 0 {
            slots
        } else if page > 0 {
            // as many as fit with room for one whole context of full-attention pages
            (budget.saturating_sub(full_slot) / fixed).clamp(1, 32)
        } else {
            (budget / (fixed + full_slot)).clamp(1, 32)
        };
        let kv_pages = if page > 0 { budget.saturating_sub(slots * fixed).max(full_slot) / page } else { 0 };
        let mut caches = Vec::new();
        for (c, &(r, kvb)) in rings.iter().enumerate() {
            let l = if c < NL { c } else { LOOP0 + (c - NL) % (LOOP1 - LOOP0) };
            let pr = if layers[l].sliding { pring } else { 0 };
            let paged = page > 0 && !sliding[c];
            let alloc = |n: usize| if paged { gpu.reserve(n) } else { gpu.alloc(n) };
            caches.push(Cache {
                kc: alloc(slots * stride(c))?,
                vc: alloc(slots * stride(c))?,
                ring: r,
                stride: stride(c),
                paged,
                pk: if pr > 0 { gpu.alloc(pr * NKV * kv_row(16))? } else { 0 },
                pv: if pr > 0 { gpu.alloc(pr * NKV * kv_row(16))? } else { 0 },
                pring: pr,
                kvb,
                ck: gpu.alloc(slots * KV_STATE * 4)?,
                cv: gpu.alloc(slots * KV_STATE * 4)?,
                ca: gpu.alloc(slots * H_STATE * 4)?,
                cm: gpu.alloc(slots * H_STATE * 4)?,
            });
        }
        // rows of a step: a prompt chunk, one per conversation, or (drafting) a block per conversation
        let out_rows = if draft.is_some() { BLOCK * slots } else { slots };
        let t = chunk.max(out_rows);
        let lb_rank = layers.iter().filter_map(|l| l.p4lb.map(|(_, b)| b).or(l.p3lb)).map(|b| b.r13.max(b.r2) as usize).max().unwrap_or(0);
        let f = |n: usize| gpu.alloc(n * 4);
        let s = Scratch {
            ids: f(t)?,
            pos: f(1)?,
            part: f(super::nvidia::MAX_SPLITS * out_rows * 9216)?,
            xh: f(out_rows * H)?,
            ah: f(out_rows * 4 * C.inter)?,
            hh: f(out_rows * 3 * H)?,
            slotb: f(t)?,
            posb: f(t)?,
            seg: f(t + slots + 1)?,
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
            lbt: f(if lb_rank > 0 { t * 8 * 2 * lb_rank } else { 1 })?,
            lbx: f(if lb_rank > 0 { t * 8 * 2 * H } else { 1 })?,
            yc: f(t * H)?,
            fin: f(t * H)?,
            logits: f(out_rows * vocab)?,
            tok: f(out_rows)?,
        };
        let n_caches = caches.len();
        let (feat, hist, ctab, ntab) = match draft.as_mut() {
            Some(d) => {
                d.alloc(gpu, slots, chunk.min(4096).max(out_rows))?;
                let hist = gpu.alloc(n_caches * hist_pass * slots * 4)?;
                let per = (hist_pass * slots * 4) as u64;
                let (hk, ha) = ((slots * HIST_ROWS * NKVD * 4) as u64, (slots * HIST_ROWS * H * 4) as u64);
                let mut tab: Vec<i64> = Vec::new();
                for (c, cache) in caches.iter().enumerate() {
                    let b = hist + c as u64 * per;
                    for (h0, st, cw, sts) in [(b, cache.ck, NKVD, KV_STATE), (b + hk, cache.cv, NKVD, KV_STATE),
                                              (b + 2 * hk, cache.ca, H, H_STATE), (b + 2 * hk + ha, cache.cm, H, H_STATE)] {
                        tab.extend([h0 as i64, st as i64, cw as i64, sts as i64]);
                    }
                }
                let tb: Vec<u8> = tab.iter().flat_map(|v| v.to_ne_bytes()).collect();
                (gpu.alloc(t * FEAT * 2)?, hist, gpu.upload(&tb)?, tab.len() / 4)
            }
            None => (0, 0, 0, 0),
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
            slots,
            kv_page: page,
            kv_pages,
            kept: if ops.copies_for_prompts() { copied.get() } else { 0 },
            kv_mapped: vec![0; slots],
            graphs: Default::default(),
            sgraphs: Default::default(),
            vision,
            draft,
            feat,
            hist,
            hist_pass,
            ctab,
            ntab,
            spec_n: std::cell::Cell::new((0, 0)),
            far: std::cell::Cell::new(0),
            ops,
            dev,
        })
    }

    /// Maps the full-attention cache pages slot `slot` needs for positions < `upto` (KV_FULL: no pages left).
    fn ensure(&mut self, slot: usize, upto: usize) -> crate::Result<()> {
        if self.kv_page == 0 {
            return Ok(());
        }
        let page = self.kv_page;
        let (have, mut need) = (self.kv_mapped[slot], 0);
        for c in self.caches.iter().filter(|c| c.paged) {
            need = need.max((upto * NKV * kv_row(c.kvb)).div_ceil(page) * page).min(c.stride);
        }
        if need <= have {
            return Ok(());
        }
        let n = self.caches.iter().filter(|c| c.paged).count();
        let pages = 2 * n * (need - have) / page;
        if pages > self.kv_pages {
            return Err(crate::models::KV_FULL.into());
        }
        // all caches or none: on an error the ranges mapped so far are unmapped (each map is all or nothing)
        let mut done: Vec<Ptr> = Vec::with_capacity(2 * n);
        let mut r = Ok(());
        for c in self.caches.iter().filter(|c| c.paged) {
            let o = (slot * c.stride + have) as u64;
            for p in [c.kc + o, c.vc + o] {
                if r.is_ok() {
                    r = self.dev.map(p, need - have);
                    if r.is_ok() {
                        done.push(p);
                    }
                }
            }
        }
        if let Err(e) = r {
            for p in done {
                let _ = self.dev.unmap(p, need - have);
            }
            return Err(e);
        }
        self.kv_pages -= pages;
        self.kv_mapped[slot] = need;
        Ok(())
    }

    /// Gives back slot `slot`'s full-attention cache pages.
    fn unmap_slot(&mut self, slot: usize) -> crate::Result<()> {
        let have = std::mem::take(&mut self.kv_mapped[slot]);
        if have == 0 {
            return Ok(());
        }
        let mut n = 0;
        for c in self.caches.iter().filter(|c| c.paged) {
            let o = (slot * c.stride) as u64;
            self.dev.unmap(c.kc + o, have)?;
            self.dev.unmap(c.vc + o, have)?;
            n += 2;
        }
        self.kv_pages += n * have / self.kv_page;
        Ok(())
    }

    /// Clears one slot's conversation state (convolution states; caches are overwritten by position).
    fn reset_slot(&self, slot: usize) -> crate::Result<()> {
        for c in &self.caches {
            let sc = c.slot(slot);
            self.dev.zero(sc.ck, KV_STATE * 4)?;
            self.dev.zero(sc.cv, KV_STATE * 4)?;
            self.dev.zero(sc.ca, H_STATE * 4)?;
            self.dev.zero(sc.cm, H_STATE * 4)?;
        }
        Ok(())
    }

    fn mm(&self, x: Ptr, w: &Q4, y: Ptr, t: usize) -> crate::Result<()> {
        self.ops.q4mv(x, w.k, w.codes, w.scale, w.n, w.k, w.group, y, w.n, 0, 0.0, t)
    }

    /// One layer on t tokens. `blocks`: the block states so far; `msgs`: pass messages (q, k, v, mlp).
    #[allow(clippy::too_many_arguments)]
    fn layer(&self, l: usize, cache: usize, h: Ptr, blocks: &[Ptr], msgs: Option<Ptr>, out: Ptr, t: usize, rows: Rows)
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
        if ly.q_attn.is_none() {
            // h is a bf16 block state; the norms below read f32
            g.widen(h, s.mixo, n)?;
            (xq, xk, xv) = (s.mixo, s.mixo, s.mixo);
        }
        if let Some((q, m)) = ly.q_attn {
            g.mix(&stack, q, m, s.mixo, t, 0, false)?;
            xq = s.mixo;
            if m == 3 {
                xk = s.mixo + (n * 4) as u64;
                xv = s.mixo + (2 * n * 4) as u64;
            } else {
                xk = xq;
                xv = xq;
            }
        }
        let few = (matches!(rows, Rows::Batch) && t >= FEW_MIN) || (matches!(rows, Rows::Verify(_)) && t <= vfew_max());
        // the gates and the q/k/v norms in one pass when the backend can (prompts)
        let mut normed = false;
        if let (Some(gs), Some(_)) = (&ly.gates, msgs) {
            let m = |i| msg(i).unwrap();
            let io = |i: usize, x: Ptr| [x, m(i), gs[i].down, gs[i].fw, gs[i].gw, s.g[i]];
            let ios = [io(0, xq), io(1, xk), io(2, xv)];
            normed = !few && g.gates_rms(&ios, s.z, &[(ly.norm_q, s.hq), (ly.norm_k, s.hk), (ly.norm_v, s.hv)], t)?;
            if !normed {
                g.gates(&ios, s.z, t)?;
            }
            xq = s.g[0];
            xk = s.g[1];
            xv = s.g[2];
        }
        // few: bf16 copies in fragment order for the tensor-core matrices (hqh, hkh, hvh, atth)
        let hb = |i: usize| s.hh + (i * t * H * 2) as u64;
        let (hk, hv, hkh, hvh) = if xk == xq && xv == xq && ly.sliding {
            if few {
                g.rms3h(&[(xq, ly.norm_q, s.hq, hb(0))], t)?;
            } else {
                g.rms3(&[(xq, ly.norm_q, s.hq)], t)?;
            }
            (s.hq, s.hq, hb(0), hb(0))
        } else {
            if few {
                g.rms3h(&[(xq, ly.norm_q, s.hq, hb(0)), (xk, ly.norm_k, s.hk, hb(1)), (xv, ly.norm_v, s.hv, hb(2))], t)?;
            } else if !normed {
                g.rms3(&[(xq, ly.norm_q, s.hq), (xk, ly.norm_k, s.hk), (xv, ly.norm_v, s.hv)], t)?;
            }
            (s.hk, s.hv, hb(1), hb(2))
        };
        let (hq, hk, hv) = if few { (hb(0), hkh, hvh) } else { (s.hq, hk, hv) };
        let atth = hb(3);
        // attention: all projections in one launch
        let seg = |w: &Q4, x: Ptr, y: Ptr| Seg { codes: w.codes, scale: w.scale, x, y, n: w.n };
        let mut segs = vec![
            seg(&ly.wq, hq, s.qraw),
            seg(&ly.wr, hq, s.rraw),
            seg(&ly.wg, hq, s.gatev),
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
        if few {
            g.q4seg_split(&segs, H, s.part, t, true)?;
        } else {
            g.q4seg(&segs, t)?;
        }
        // the slot's caches (Seq), or every slot's from their bases (Batch)
        let mut sc = match rows {
            Rows::Seq(slot) => c.slot(slot),
            Rows::Batch | Rows::Multi(_) | Rows::Verify(_) => c.slot(0),
        };
        let (segs_b, nseg) = match rows {
            Rows::Multi(n) | Rows::Verify(n) => (s.seg, n),
            _ => (0, 0),
        };
        // verify: this pass's convolution histories (k, v, attention, experts; see Model::load)
        let (hk, hv, ha, hm, hstride) = if let Rows::Verify(_) = rows {
            let b = self.hist + (cache * self.hist_pass * self.slots * 4) as u64;
            let (k, a) = ((self.slots * HIST_ROWS * NKVD * 4) as u64, (self.slots * HIST_ROWS * H * 4) as u64);
            (b, b + k, b + 2 * k, b + 2 * k + a, self.slots * HIST_ROWS * NKVD)
        } else {
            (0, 0, 0, 0, 0)
        };
        let _ = hv;
        // a long prompt chunk of a sliding layer: the shared prompt ring (prefill copies the window in and out)
        let ring = if matches!(rows, Rows::Seq(_)) && t > SEQ_DIRECT && c.pring > 0 {
            (sc.kc, sc.vc) = (c.pk, c.pv);
            c.pring
        } else {
            c.ring
        };
        let ap = AttnPrep {
            qraw: s.qraw, rraw: s.rraw, q_scale: ly.q_scale, r_scale: ly.r_scale,
            kraw: s.kraw, vraw: s.vraw, kw: ly.kconv, vw: ly.vconv, kdyn: kd, vdyn: vd,
            ck: sc.ck, cv: sc.cv, kc: sc.kc, vc: sc.vc, q: s.q, r: s.r, pos: s.pos,
            ring, full: !ly.sliding, kvb: c.kvb,
        };
        match rows {
            Rows::Seq(_) => {
                g.attn_prep(&ap, t)?;
                g.attend(s.q, s.r, ly.proj, s.hq, ly.sink, s.gatev, sc.kc, sc.vc, s.pos, ring, ly.sliding, s.att, t,
                         c.kvb)?;
            }
            Rows::Batch | Rows::Multi(_) | Rows::Verify(_) => {
                g.attn_prep_b(&ap, s.slotb, s.posb, c.kvs(), KV_STATE, t, segs_b, nseg, hk, hstride)?;
                let outh = if few { atth } else { 0 };
                match rows {
                    Rows::Verify(nb) if vatt_on() =>
                        g.attend_conv(s.q, s.r, ly.proj, s.hq, ly.sink, s.gatev, sc.kc, sc.vc, s.slotb, s.posb, c.kvs(),
                                      c.ring, ly.sliding, s.att, outh, nb, BLOCK, c.kvb)?,
                    _ => {
                        let far = if matches!(rows, Rows::Multi(_)) { 0 } else { self.far.get() };
                        g.attend_b(s.q, s.r, ly.proj, s.hq, ly.sink, s.gatev, sc.kc, sc.vc, s.slotb, s.posb, c.kvs(),
                                   c.ring, ly.sliding, s.att, outh, t, c.kvb, far)?
                    }
                }
            }
        }
        // short convolution with this slot's (or each row's) state
        // fmt: bit 1 add is a bf16 block state, bit 2 out is one
        let conv = |x: Ptr, w: Ptr, state: Ptr, out: Ptr, round: bool, add: Ptr, wt: Ptr, fmt: u32| -> crate::Result<()> {
            let hist = if state == sc.ca { ha } else { hm };
            match rows {
                Rows::Seq(_) => g.sconv(x, w, 0, state, out, t, H, round, add, wt, fmt),
                Rows::Batch | Rows::Multi(_) | Rows::Verify(_) =>
                    g.sconv_b(x, w, state, s.slotb, H_STATE, out, t, H, round, add, wt, fmt, segs_b, nseg, hist),
            }
        };
        if few && ly.wo.group == 32 {
            g.q4seg_split(&[seg(&ly.wo, atth, s.o)], ly.wo.k, s.part, t, true)?;
        } else {
            self.mm(s.att, &ly.wo, s.o, t)?;
        }
        // residual and experts
        let mut stack: Vec<Ptr> = blocks.to_vec();
        if ly.boundary {
            stack.push(h);
        }
        conv(s.o, ly.aconv, sc.ca, s.resid, ly.boundary, if ly.boundary { 0 } else { h }, 0, 1)?;
        let resid = s.resid;
        stack.push(resid);
        if let (Some(gs), Some(m3)) = (&ly.gates, msg(3)) {
            g.mix(&stack, ly.q_mlp, 1, s.mixo, t, 0, true)?;
            let io = [[s.mixo, m3, gs[3].down, gs[3].fw, gs[3].gw, s.g[0]]];
            if !g.gates_rms(&io, s.z, &[(ly.norm_mlp, s.xn)], t)? {
                g.gates(&io, s.z, t)?;
                g.rms3(&[(s.g[0], ly.norm_mlp, s.xn)], t)?;
            }
        } else {
            g.mix(&stack, ly.q_mlp, 1, s.xn, t, ly.norm_mlp, true)?;
        }
        let ne = ly.n_p + ly.n_e;
        g.router(s.xn, ly.router, ne, s.scores, t)?;
        g.topk(s.scores, ly.bias, ne, s.idx, s.wt, t)?;
        if matches!(rows, Rows::Batch) && std::env::var_os("LOKAL_ROUTE_STATS").is_some() {
            self.route_stats(ly.n_p, t)?;
        }
        if let Some((p4, lb)) = ly.p4lb {
            g.moe_p4lb(s.xn, s.idx, ne, ly.n_p, p4, lb, s.offs, s.pairs, s.a, s.lbt, s.lbx, s.ypair, t)?;
            conv(s.ypair, ly.mconv, sc.cm, out, true, resid, s.wt, 2)?;
        } else if let Some(lb) = ly.p3lb {
            let batch = (matches!(rows, Rows::Batch) || (matches!(rows, Rows::Verify(_)) && t <= vfew_max())).then_some((s.xh, s.ah));
            if g.moe_p3lb(s.xn, s.idx, ne, ly.n_p, ly.p, lb, s.offs, s.pairs, s.a, s.lbt, s.lbx, s.ypair, t, batch, s.wt, s.y)? {
                conv(s.y, ly.mconv, sc.cm, out, true, resid, 0, 2)?;
            } else {
                conv(s.ypair, ly.mconv, sc.cm, out, true, resid, s.wt, 2)?;
            }
        } else if t <= 2 {
            g.moe_up(s.xn, s.idx, ly.n_p, ly.p, ly.e, s.a, t)?;
            g.moe_down8(s.a, s.idx, ly.n_p, ly.p, ly.e, s.ypair, t)?;
            conv(s.ypair, ly.mconv, sc.cm, out, true, resid, s.wt, 2)?;
        } else {
            let batch = matches!(rows, Rows::Batch);
            // writing: the experts' weighted sum happens in the convolution (as for one token)
            if batch {
                g.moe_batch(s.xn, s.xh, s.idx, ne, ly.n_p, ly.p, ly.e, s.offs, s.pairs, s.ah, s.ypair, t)?;
            } else {
                g.moe_grouped(s.xn, s.idx, s.wt, ne, ly.n_p, ly.p, ly.e, s.offs, s.pairs, s.a, s.ypair, s.y, t, false)?;
            }
            if batch {
                conv(s.ypair, ly.mconv, sc.cm, out, true, resid, s.wt, 2)?;
            } else {
                conv(s.y, ly.mconv, sc.cm, out, true, resid, 0, 2)?;
            }
        }
        Ok(())
    }

    /// Runs t tokens (already in s.ids, position in s.pos) and leaves softcapped logits in s.logits: of the last
    /// token (Seq) or of every row (Batch). `inject`: (row, input embeddings) replacing the token table's rows.
    fn forward_t(&self, t: usize, rows: Rows, inject: &[(usize, &[f32])]) -> crate::Result<()> {
        // steps of more than LOKAL_PDL_ROWS rows (1024) without PDL: on sm_120 long prompt kernels lose more to the
        // early-launched waiters than they gain (4K prompt 226 -> 219 ms), shorter ones still gain
        let long = t > std::env::var("LOKAL_PDL_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(1024usize);
        if long {
            self.dev.set_pdl(false);
        }
        let r = self.forward_t_in(t, rows, inject);
        if long {
            self.dev.set_pdl(true);
        }
        r
    }

    fn forward_t_in(&self, t: usize, rows: Rows, inject: &[(usize, &[f32])]) -> crate::Result<()> {
        let (g, d) = (&*self.ops, &*self.dev);
        let s = &self.s;
        let n = t * H;
        // block states (h, b*, pre_h, pass_h) are bf16
        let bytes = n * 2;
        g.embed(s.ids, self.embed_codes, self.embed_scale, self.embed_norm, s.h[0], t)?;
        for &(row, e) in inject {
            let b: Vec<u8> = e.iter().flat_map(|&x| to_bf16(x).to_ne_bytes()).collect();
            d.write(s.h[0] + (row * H * 2) as u64, &b)?;
        }
        let mut cur = 0usize;
        let mut blocks: Vec<Ptr> = Vec::new();
        let run = |l: usize, cache: usize, blocks: &mut Vec<Ptr>, msgs: Option<Ptr>, slot: Option<Ptr>, cur: &mut usize|
         -> crate::Result<()> {
            let (hin, hout) = (s.h[*cur], s.h[1 - *cur]);
            self.layer(l, cache, hin, blocks, msgs, hout, t, rows)?;
            if let Some(b) = slot {
                d.copy(b, hin, bytes)?;
                blocks.push(b);
            }
            *cur = 1 - *cur;
            Ok(())
        };
        // the drafter's target features: the partial block entering layer visits 5, 23 and 41 (below: the final norm)
        let feat = self.draft.is_some();
        for l in 0..LOOP0 {
            if feat && l == 5 {
                g.df_feat(s.h[cur], false, self.feat, 0, t)?;
            }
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
                    g.mix(&[s.b12[prev], s.pass_h[prev]], self.msg_q + (i * 4 * H * 4) as u64, 4, s.msgs, t, 0, false)?;
                    Some(s.msgs)
                } else {
                    None
                };
                let slot = match l {
                    6 => Some(s.b6[par]),
                    12 => Some(s.b12[par]),
                    _ => None,
                };
                if feat && ((pass == 1 && l == 11) || (pass == 2 && l == 17)) {
                    g.df_feat(s.h[cur], false, self.feat, pass, t)?;
                }
                run(l, cache, &mut bl, msgs, slot, &mut cur)?;
            }
            d.copy(s.pass_h[par], s.h[cur], bytes)?;
            blocks = bl;
        }
        for l in LOOP1..NL {
            run(l, l, &mut blocks, None, (l == 18).then_some(s.b18), &mut cur)?;
        }
        // final residual mix, norm, head on the last token
        let (skip, n_out) = match rows {
            Rows::Seq(_) => (t - 1, 1),
            Rows::Batch => (0, t),
            Rows::Multi(n) => (t - n, n),
            Rows::Verify(_) => (0, t),
        };
        if feat && n_out < t {
            // the final-norm output of every row (the logits' rows have it below)
            let mut all: Vec<Ptr> = blocks.clone();
            all.push(s.h[cur]);
            g.mix(&all, self.q_final, 1, s.fin, t, self.norm, false)?;
            g.df_feat(s.fin, true, self.feat, 3, t)?;
        }
        let first = |p: Ptr| p + (skip * H * 2) as u64;
        let mut stack: Vec<Ptr> = blocks.iter().map(|&b| first(b)).collect();
        stack.push(first(s.h[cur]));
        g.mix(&stack, self.q_final, 1, s.xn, n_out, self.norm, false)?;
        if feat && n_out == t {
            g.df_feat(s.xn, true, self.feat, 3, t)?;
        }
        self.head_rows(s.xn, n_out, 2, C.logit_cap)
    }

    /// The LM head on rows of x into s.logits (mode 2: softcapped at cap).
    fn head_rows(&self, x: Ptr, rows: usize, mode: i32, cap: f32) -> crate::Result<()> {
        let (g, s, hd) = (&*self.ops, &self.s, &self.head);
        if rows >= FEW_MIN && (hd.group == 16 || hd.group == 32) {
            let seg = Seg { codes: hd.codes, scale: hd.scale, x, y: s.logits, n: hd.n };
            g.q4_few(seg, hd.k, hd.group, mode, cap, rows, s.hh)
        } else {
            g.q4mv(x, H, hd.codes, hd.scale, hd.n, hd.k, hd.group, s.logits, hd.n, mode, cap, rows)
        }
    }

    /// LOKAL_ROUTE_STATS (writing several replies, no graphs): per layer pass, the distinct P and other experts
    /// chosen and their pairs, summed and printed every 480 passes.
    fn route_stats(&self, np: usize, t: usize) -> crate::Result<()> {
        static ACC: std::sync::Mutex<[usize; 6]> = std::sync::Mutex::new([0; 6]);
        let mut b = vec![0u8; t * 8 * 4];
        self.dev.read(self.s.idx, &mut b)?;
        let ids: Vec<usize> = b.chunks_exact(4).map(|c| i32::from_ne_bytes([c[0], c[1], c[2], c[3]]) as usize).collect();
        let mut seen = std::collections::HashSet::new();
        let (mut pp, mut pl) = (0, 0);
        for &e in &ids {
            seen.insert(e);
            if e < np { pp += 1 } else { pl += 1 }
        }
        let dp = seen.iter().filter(|&&e| e < np).count();
        let mut a = ACC.lock().unwrap();
        for (i, v) in [1, dp, seen.len() - dp, pp, pl, t].into_iter().enumerate() {
            a[i] += v;
        }
        if a[0] % 480 == 0 {
            let n = a[0] as f64;
            eprintln!("route stats over {} passes ({} tokens each): distinct P {:.1}, LB {:.1}; pairs P {:.1}, LB {:.1}",
                      a[0], a[5] / a[0], a[1] as f64 / n, a[2] as f64 / n, a[3] as f64 / n, a[4] as f64 / n);
        }
        Ok(())
    }

    /// The draft pass of nb blocks (inputs written): candidates (the target's head, no softcap, top 16 per row) and
    /// the selector's scores.
    fn draft_pass(&self, nb: usize) -> crate::Result<()> {
        let (d, g, s) = (self.draft.as_ref().unwrap(), &*self.ops, &self.s);
        let t = nb * BLOCK;
        g.embed(d.ids, self.embed_codes, self.embed_scale, self.embed_norm, d.eh, t)?;
        g.widen(d.eh, d.x, t * H)?;
        d.forward(g, nb)?;
        self.head_rows(d.hout, t, 0, 0.0)?;
        g.df_top16(s.logits, self.vocab, self.vocab, d.cand, d.vals, d.tpart, t)?;
        d.select(g, nb)
    }

    /// Runs f as a recorded graph (key: kind, count), recording it on first use: one plain run first (buffers grow
    /// outside the recording), with the short-convolution states put back after it when `states` (f advances them;
    /// the replay must start from the same states).
    fn graphed(&mut self, key: (u8, usize), states: bool, f: impl Fn(&Self) -> crate::Result<()>) -> crate::Result<()> {
        if std::env::var_os("LOKAL_NO_GRAPH").is_some() || std::env::var_os("LOKAL_PROFILE").is_some()
            || std::env::var_os("LOKAL_ROUTE_STATS").is_some() {
            return f(self);
        }
        if let Some(&gid) = self.sgraphs.get(&key) {
            return self.dev.replay(gid);
        }
        let saved = if states { Some(self.conv_states(None)?) } else { None };
        f(self)?;
        if let Some(b) = saved {
            self.conv_states(Some(b))?;
            self.dev.free(b)?;
        }
        self.dev.begin_record()?;
        let r = f(self);
        let gid = self.dev.end_record()?;
        r?;
        self.sgraphs.insert(key, gid);
        self.dev.replay(gid)
    }

    /// Copies every slot's short-convolution states to a new buffer (None; returns it) or back from one (Some).
    fn conv_states(&self, from: Option<Ptr>) -> crate::Result<Ptr> {
        let per = [KV_STATE, KV_STATE, H_STATE, H_STATE].map(|n| n * 4 * self.slots);
        let buf = match from {
            Some(b) => b,
            None => self.dev.alloc(self.caches.len() * per.iter().sum::<usize>())?,
        };
        let mut o = buf;
        for c in &self.caches {
            for (p, n) in [c.ck, c.cv, c.ca, c.cm].into_iter().zip(per) {
                if from.is_some() { self.dev.copy(p, o, n)? } else { self.dev.copy(o, p, n)? }
                o += n as u64;
            }
        }
        Ok(buf)
    }

    /// One token per conversation (Model::step), recorded as a graph per count.
    fn step_in(&mut self, rows: &[(usize, u32, usize)]) -> crate::Result<()> {
        let n = rows.len();
        assert!(n >= 1 && n <= self.slots);
        if let Some(r) = rows.iter().find(|r| r.2 + 1 > self.max_ctx) {
            return Err(format!("context full: {} tokens", r.2).into());
        }
        for r in rows {
            self.ensure(r.0, r.2 + 1)?;
        }
        self.write_ints(self.s.ids, &rows.iter().map(|r| r.1 as usize).collect::<Vec<_>>())?;
        self.write_ints(self.s.slotb, &rows.iter().map(|r| r.0).collect::<Vec<_>>())?;
        self.write_ints(self.s.posb, &rows.iter().map(|r| r.2).collect::<Vec<_>>())?;
        // a long conversation among them: far keys split over blocks (its own graphs)
        let long = far_on() && rows.iter().any(|r| r.2 >= FAR_MIN);
        self.far.set(long as usize);
        let r = if std::env::var_os("LOKAL_NO_GRAPH").is_some() || std::env::var_os("LOKAL_PROFILE").is_some()
            || std::env::var_os("LOKAL_ROUTE_STATS").is_some() {
            self.forward_t(n, Rows::Batch, &[])
        } else {
            // recorded once per count (graphed: a plain run first, then the states it advanced are put back)
            self.graphed((if long { 3 } else { 0 }, n), true, |m| m.forward_t(n, Rows::Batch, &[]))
        };
        self.far.set(0);
        r
    }

    fn write_ints(&self, dst: Ptr, v: &[usize]) -> crate::Result<()> {
        let b: Vec<u8> = v.iter().flat_map(|&i| (i as i32).to_ne_bytes()).collect();
        self.dev.write(dst, &b)
    }

    fn write_floats(&self, dst: Ptr, v: &[f32]) -> crate::Result<()> {
        let b: Vec<u8> = v.iter().flat_map(|x| x.to_ne_bytes()).collect();
        self.dev.write(dst, &b)
    }
}

impl crate::models::Model for Model {
    fn shrink(&mut self) -> crate::Result<bool> {
        if self.kv_page == 0 || self.kept == 0 || !self.ops.drop_copies()? {
            return Ok(false);
        }
        self.kv_pages += std::mem::take(&mut self.kept) / self.kv_page;
        Ok(true)
    }

    fn device(&self) -> &dyn Device { &*self.dev }

    fn max_ctx(&self) -> usize { self.max_ctx }

    fn slots(&self) -> usize { self.slots }

    fn eos(&self) -> u32 { EOS }

    fn reset(&mut self, slot: usize) -> crate::Result<()> {
        self.unmap_slot(slot)?;
        self.reset_slot(slot)
    }

    /// Reads `ids` at positions pos.. in chunks; the last token's logits stay on the device (row 0).
    fn prefill(&mut self, slot: usize, ids: &[u32], pos: usize, embeds: &[Embeds]) -> crate::Result<()> {
        if pos + ids.len() > self.max_ctx {
            return Err(format!("context full: {} tokens of {}", pos + ids.len(), self.max_ctx).into());
        }
        for e in embeds {
            if e.rows.len() % H != 0 || e.at + e.rows.len() / H > ids.len() {
                return Err("input embeddings do not fit the prompt".into());
            }
        }
        self.ensure(slot, pos + ids.len())?;
        for (i, ch) in ids.chunks(self.chunk).enumerate() {
            let (c0, c1) = (i * self.chunk, i * self.chunk + ch.len());
            // the embeddings' rows within this chunk
            let inject: Vec<(usize, &[f32])> = embeds
                .iter()
                .filter_map(|e| {
                    let (a, b) = (e.at.max(c0), (e.at + e.rows.len() / H).min(c1));
                    (a < b).then(|| (a - c0, &e.rows[(a - e.at) * H..(b - e.at) * H]))
                })
                .collect();
            self.write_ints(self.s.ids, &ch.iter().map(|&x| x as usize).collect::<Vec<_>>())?;
            self.write_ints(self.s.pos, &[pos + c0])?;
            self.ops.hint_keys(pos + c0 + ch.len());
            let long = ch.len() > SEQ_DIRECT;
            if long {
                // the window before the chunk into the shared prompt rings
                let (a, b) = ((pos + c0).saturating_sub(WIN), pos + c0);
                for c in self.caches.iter().filter(|c| c.pring > 0 && b > a) {
                    let sc = c.slot(slot);
                    self.ops.kv_copy(sc.kc, sc.vc, c.ring, c.pk, c.pv, c.pring, a, b - a, kv_row(16))?;
                }
            }
            self.forward_t(ch.len(), Rows::Seq(slot), &inject)?;
            if let Some(d) = &self.draft {
                // the drafter's keys of this chunk's rows within its look-back from the prompt's end
                let (end, p0) = (pos + ids.len(), pos + c0);
                let r0 = end.saturating_sub(super::draft::RING).saturating_sub(p0).min(ch.len());
                if r0 < ch.len() {
                    let n = ch.len() - r0;
                    self.write_ints(d.cslot, &vec![slot; n])?;
                    self.write_ints(d.cpos, &(p0 + r0..p0 + ch.len()).collect::<Vec<_>>())?;
                    d.ctx(&*self.ops, self.feat + (r0 * FEAT * 2) as u64, n, d.cslot, d.cpos)?;
                }
            }
            if long {
                // and the window after it back into the slot's rings
                let (a, b) = ((pos + c1).saturating_sub(WIN), pos + c1);
                for c in self.caches.iter().filter(|c| c.pring > 0) {
                    let sc = c.slot(slot);
                    self.ops.kv_copy(c.pk, c.pv, c.pring, sc.kc, sc.vc, c.ring, a, b - a, kv_row(16))?;
                }
            }
        }
        Ok(())
    }

    fn encode_image(&mut self, pic: &crate::media::Picture) -> crate::Result<Vec<f32>> {
        let v = self.vision.as_mut().ok_or("this checkpoint has no image encoder")?;
        v.encode(&*self.ops, &*self.dev, pic)
    }

    /// One token for each of several conversations: (slot, token, position); logits in rows 0.. in that order.
    /// Each number of conversations is recorded once as a graph, then replayed.
    fn step(&mut self, rows: &[(usize, u32, usize)]) -> crate::Result<()> {
        self.step_in(rows)?;
        if let Some(d) = &self.draft {
            d.ctx(&*self.ops, self.feat, rows.len(), self.s.slotb, self.s.posb)?;
        }
        Ok(())
    }

    fn spec_block(&self) -> usize { if self.draft.is_some() { BLOCK } else { 0 } }

    fn spec_stats(&self) -> (usize, usize) { self.spec_n.get() }

    fn spec_step(&mut self, seqs: &[crate::models::SpecIn]) -> crate::Result<Vec<Vec<u32>>> {
        let nb = seqs.len();
        let t = nb * BLOCK;
        let tmax = self.draft.as_ref().ok_or("no drafter loaded")?.tmax;
        if nb == 0 || t > tmax {
            return Err(format!("spec_step: {nb} conversations").into());
        }
        if let Some(q) = seqs.iter().find(|q| q.pos + BLOCK + 1 > self.max_ctx) {
            return Err(format!("context full: {} tokens", q.pos).into());
        }
        for q in seqs {
            self.ensure(q.slot, q.pos + BLOCK)?;
        }
        let d = self.draft.as_ref().unwrap();
        let vocab = self.vocab;
        // LOKAL_SPEC_TIME: wall time of the step's parts (each ends at a device sync), summed and printed every 100 steps
        let timing = std::env::var_os("LOKAL_SPEC_TIME").is_some();
        let mut tl: Vec<(&str, std::time::Instant)> = vec![("start", std::time::Instant::now())];
        let mut mark = |name: &'static str, dev: &dyn Device| {
            if timing {
                let _ = dev.sync();
                tl.push((name, std::time::Instant::now()));
            }
        };
        let dev = self.dev.clone();
        let ints = |p: Ptr, n: usize| -> crate::Result<Vec<i32>> {
            let mut b = vec![0u8; n * 4];
            dev.read(p, &mut b)?;
            Ok(b.chunks_exact(4).map(|c| i32::from_ne_bytes([c[0], c[1], c[2], c[3]])).collect())
        };
        let floats = |p: Ptr, n: usize| -> crate::Result<Vec<f32>> {
            let mut b = vec![0u8; n * 4];
            dev.read(p, &mut b)?;
            Ok(b.chunks_exact(4).map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]])).collect())
        };
        // 1. draft: [anchor, mask x 7] per conversation at its next positions
        let mut ids = Vec::with_capacity(t);
        let mut pos = Vec::with_capacity(t);
        for q in seqs {
            for j in 0..BLOCK {
                ids.push(if j == 0 { q.anchor as usize } else { MASK as usize });
                pos.push(q.pos + j);
            }
        }
        self.write_ints(d.ids, &ids)?;
        self.write_ints(d.pos, &pos)?;
        self.write_ints(d.bslot, &seqs.iter().map(|q| q.slot).collect::<Vec<_>>())?;
        self.write_ints(d.bpos, &seqs.iter().map(|q| q.pos).collect::<Vec<_>>())?;
        self.write_ints(d.anchor, &seqs.iter().map(|q| q.anchor as usize).collect::<Vec<_>>())?;
        mark("inputs", &*dev);
        self.graphed((2, nb), false, |m| m.draft_pass(nb))?;
        mark("draft", &*dev);
        let d = self.draft.as_ref().unwrap();
        let s = &self.s;
        let cand = ints(d.cand, t * TOP)?;
        let sc = floats(d.s, nb * 7 * TOP * TOP)?;
        mark("read", &*dev);
        // 2. one path per conversation through the candidates (inverse CDF at its temperature, or argmax)
        let mut drafts = vec![[0u32; 7]; nb];
        let mut qrows = vec![[[0f32; TOP]; 7]; nb];
        let mut picks = vec![[0usize; 7]; nb];
        for (bi, q) in seqs.iter().enumerate() {
            let mut prev = 0;
            for e in 0..7 {
                let row = &sc[((bi * 7 + e) * TOP + prev) * TOP..][..TOP];
                let mut qv = [0f32; TOP];
                let idx = if q.temp <= 0.0 {
                    let mut k = 0;
                    for c in 1..TOP {
                        if row[c] > row[k] {
                            k = c;
                        }
                    }
                    qv[k] = 1.0;
                    k
                } else {
                    let tt = q.temp.max(1e-5);
                    let m = row.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b / tt));
                    let mut sum = 0f32;
                    for c in 0..TOP {
                        qv[c] = (row[c] / tt - m).exp();
                        sum += qv[c];
                    }
                    let mut cum = 0f32;
                    let mut k = 0;
                    for c in 0..TOP {
                        qv[c] /= sum;
                        cum += qv[c];
                        if q.u[e] >= cum {
                            k += 1;
                        }
                    }
                    k.min(TOP - 1)
                };
                drafts[bi][e] = cand[(bi * BLOCK + 1 + e) * TOP + idx] as u32;
                qrows[bi][e] = qv;
                picks[bi][e] = idx;
                prev = idx;
            }
        }
        // 3. the target on [anchor, d1..d7] of every conversation: logits and features of every row
        let mut rows: Vec<(usize, u32, usize)> = Vec::with_capacity(t);
        for (bi, q) in seqs.iter().enumerate() {
            rows.push((q.slot, q.anchor, q.pos));
            for e in 0..7 {
                rows.push((q.slot, drafts[bi][e], q.pos + 1 + e));
            }
        }
        self.write_ints(s.ids, &rows.iter().map(|r| r.1 as usize).collect::<Vec<_>>())?;
        self.write_ints(s.slotb, &rows.iter().map(|r| r.0).collect::<Vec<_>>())?;
        self.write_ints(s.posb, &rows.iter().map(|r| r.2).collect::<Vec<_>>())?;
        let mut sv: Vec<usize> = (0..=nb).map(|b| b * BLOCK).collect();
        sv.extend(0..t);
        self.write_ints(s.seg, &sv)?;
        let long = far_on() && seqs.iter().any(|q| q.pos >= FAR_MIN);
        self.far.set(if long { BLOCK } else { 0 });
        let r = self.graphed((if long { 4 } else { 1 }, nb), true, |m| {
            m.ops.dense_views(false);
            m.ops.reply_rows(t <= vsmall_max());
            let r = m.forward_t(t, Rows::Verify(nb), &[]);
            m.ops.reply_rows(false);
            m.ops.dense_views(true);
            r
        });
        self.far.set(0);
        r?;
        mark("verify", &*dev);
        let d = self.draft.as_ref().unwrap();
        let (g, s) = (&*self.ops, &self.s);
        // 4. acceptance: exact match (greedy) or chain rejection sampling against the target's softmax at T
        let am = if seqs.iter().any(|q| q.temp <= 0.0) { self.argmax(t)? } else { Vec::new() };
        let sampled = seqs.iter().any(|q| q.temp > 0.0);
        if sampled {
            // one launch: max and sum exp at each row's temperature
            let temps: Vec<f32> = seqs.iter().flat_map(|q| [q.temp; BLOCK]).collect();
            self.write_floats(d.temps, &temps)?;
            g.df_lse(s.logits, vocab, vocab, d.temps, d.lse, t)?;
        }
        let mut pairs: Vec<usize> = Vec::new();
        let mut at = vec![0usize; nb];
        for (bi, q) in seqs.iter().enumerate() {
            at[bi] = pairs.len() / 2;
            if q.temp <= 0.0 {
                continue;
            }
            for i in 0..7 {
                let row = bi * BLOCK + i;
                pairs.extend([row, drafts[bi][i] as usize]);
                for c in 0..TOP {
                    pairs.extend([row, cand[(row + 1) * TOP + c] as usize]);
                }
            }
        }
        let (lse, gv) = if pairs.is_empty() {
            (Vec::new(), Vec::new())
        } else {
            self.write_ints(d.gidx, &pairs)?;
            g.df_gather(s.logits, vocab, d.gidx, d.gval, pairs.len() / 2)?;
            (floats(d.lse, 2 * t)?, floats(d.gval, pairs.len() / 2)?)
        };
        // bonus tokens that need a pass over the whole row are sampled together after the loop:
        // (conversation, [row, nex, ids x TOP], [max, T, threshold])
        let mut later: Vec<usize> = Vec::new();
        let mut sex: Vec<usize> = Vec::new();
        let mut spar: Vec<f32> = Vec::new();
        let mut out = Vec::with_capacity(nb);
        let mut keep = Vec::with_capacity(nb);
        for (bi, q) in seqs.iter().enumerate() {
            let (n, bonus) = if q.temp <= 0.0 {
                let tp = &am[bi * BLOCK..(bi + 1) * BLOCK];
                let mut n = 0;
                while n < 7 && drafts[bi][n] == tp[n] {
                    n += 1;
                }
                (n, tp[n])
            } else {
                let tt = q.temp;
                let p = |row: usize, z: f32| ((z - lse[2 * (bi * BLOCK + row)]) / tt).exp() / lse[2 * (bi * BLOCK + row) + 1];
                let gz = |row: usize, k: usize| gv[at[bi] + row * (TOP + 1) + k];
                let mut n = 0;
                while n < 7 {
                    let (pp, qq) = (p(n, gz(n, 0)), qrows[bi][n][picks[bi][n]]);
                    if qq > 0.0 && q.u[7 + n] * qq < pp {
                        n += 1;
                    } else {
                        break;
                    }
                }
                let row = bi * BLOCK + n;
                let (mx, sum) = (lse[2 * row], lse[2 * row + 1]);
                let mut whole = |nex: usize, thr: f32| {
                    later.push(bi);
                    sex.extend([row, nex]);
                    sex.extend((0..TOP).map(|c| if c < nex { cand[(row + 1) * TOP + c] as usize } else { 0 }));
                    spar.extend([mx, tt, thr]);
                    0u32
                };
                let bonus = if n == 7 {
                    whole(0, q.u[14] * sum)
                } else {
                    // the residual max(0, p - q): over the 16 candidates from the gathered logits, else p elsewhere
                    let mut r = [0f32; TOP];
                    let (mut rc, mut pc) = (0f32, 0f32);
                    for c in 0..TOP {
                        let pv = p(n, gz(n, 1 + c));
                        pc += pv;
                        r[c] = (pv - qrows[bi][n][c]).max(0.0);
                        rc += r[c];
                    }
                    let rest = (1.0 - pc).max(0.0);
                    let u = q.u[14] * (rc + rest);
                    if u < rc {
                        let mut cum = 0f32;
                        let mut k = TOP - 1;
                        for c in 0..TOP {
                            cum += r[c];
                            if u < cum {
                                k = c;
                                break;
                            }
                        }
                        cand[(row + 1) * TOP + k] as u32
                    } else {
                        whole(TOP, (u - rc) * sum)
                    }
                };
                (n, bonus)
            };
            let mut toks: Vec<u32> = drafts[bi][..n].to_vec();
            toks.push(bonus);
            out.push(toks);
            keep.push(n + 1);
        }
        if !later.is_empty() {
            self.write_ints(d.ex, &sex)?;
            self.write_floats(d.spar, &spar)?;
            g.df_sample(s.logits, vocab, vocab, d.ex, d.spar, d.tok, later.len())?;
            for (k, tok) in ints(d.tok, later.len())?.into_iter().enumerate() {
                *out[later[k]].last_mut().unwrap() = tok as u32;
            }
        }
        mark("accept", &*dev);
        // 5. keep the accepted rows: short-convolution states, and the drafter's keys of those rows
        self.write_ints(d.anchor, &keep)?; // (the anchors are read; the buffer holds the kept rows now)
        g.conv_commit(self.ctab, self.ntab, d.bslot, d.anchor, nb)?;
        let mut idx = Vec::new();
        let mut cs = Vec::new();
        let mut cp = Vec::new();
        for (bi, q) in seqs.iter().enumerate() {
            for j in 0..keep[bi] {
                idx.push(bi * BLOCK + j);
                cs.push(q.slot);
                cp.push(q.pos + j);
            }
        }
        self.write_ints(d.cidx, &idx)?;
        self.write_ints(d.cslot, &cs)?;
        self.write_ints(d.cpos, &cp)?;
        g.df_rows(self.feat, FEAT, d.cidx, d.featc, idx.len())?;
        d.ctx(g, d.featc, idx.len(), d.cslot, d.cpos)?;
        mark("commit", &*dev);
        if timing {
            static ACC: std::sync::Mutex<Vec<(String, f64)>> = std::sync::Mutex::new(Vec::new());
            let mut acc = ACC.lock().unwrap();
            for w in tl.windows(2) {
                let ms = (w[1].1 - w[0].1).as_secs_f64() * 1e3;
                match acc.iter_mut().find(|e| e.0 == w[1].0) {
                    Some(e) => e.1 += ms,
                    None => acc.push((w[1].0.to_string(), ms)),
                }
            }
            if (self.spec_n.get().0 + 1) % 100 == 0 {
                let line: Vec<String> = acc.iter().map(|(k, v)| format!("{k} {:.2}", v / 100.0)).collect();
                eprintln!("spec step ms: {}", line.join(" | "));
                acc.clear();
            }
        }
        let (a, b) = self.spec_n.get();
        self.spec_n.set((a + nb, b + idx.len()));
        Ok(out)
    }

    fn max_rows(&self) -> usize {
        // a step with prompts read along: at most this many rows (LOKAL_JOIN_ROWS, 0 = one row per conversation)
        let cap = std::env::var("LOKAL_JOIN_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(512usize);
        cap.min(self.chunk.max(self.slots))
    }

    // a sliding layer's ring keeps WIN + SEQ_DIRECT positions: rows of one conversation written in one step may
    // not overwrite keys its earlier rows still see
    fn max_rows_each(&self) -> usize { SEQ_DIRECT }

    fn step_rows(&mut self, rows: &[(usize, u32, usize)], n_out: usize) -> crate::Result<()> {
        let n = rows.len();
        if n == n_out {
            return self.step(rows);
        }
        if n_out == 0 || n > self.max_rows().max(n_out) {
            return Err(format!("step_rows: {n} rows for {n_out} conversations").into());
        }
        // segments: per conversation (the last n_out rows, in order) its rows in position order
        let outs = &rows[n - n_out..];
        let mut seg: Vec<Vec<usize>> = vec![Vec::new(); n_out];
        for (i, r) in rows.iter().enumerate() {
            let k = outs.iter().position(|o| o.0 == r.0).ok_or("step_rows: a row of no conversation")?;
            if let Some(&prev) = seg[k].last() {
                if rows[prev].2 + 1 != r.2 {
                    return Err("step_rows: a conversation's rows are not in position order".into());
                }
            }
            seg[k].push(i);
        }
        if seg.iter().any(|v| v.len() > SEQ_DIRECT) {
            return Err(format!("step_rows: more than {SEQ_DIRECT} rows of one conversation").into());
        }
        if seg.iter().zip(0..n_out).any(|(v, k)| v.last() != Some(&(n - n_out + k))) {
            return Err("step_rows: conversations repeated among the last rows".into());
        }
        if let Some(r) = rows.iter().find(|r| r.2 + 1 > self.max_ctx) {
            return Err(format!("context full: {} tokens", r.2).into());
        }
        for o in outs {
            self.ensure(o.0, o.2 + 1)?;
        }
        let mut sv: Vec<usize> = Vec::with_capacity(n + n_out + 1);
        let mut off = 0;
        for v in &seg {
            sv.push(off);
            off += v.len();
        }
        sv.push(off);
        sv.extend(seg.iter().flatten());
        self.write_ints(self.s.ids, &rows.iter().map(|r| r.1 as usize).collect::<Vec<_>>())?;
        self.write_ints(self.s.slotb, &rows.iter().map(|r| r.0).collect::<Vec<_>>())?;
        self.write_ints(self.s.posb, &rows.iter().map(|r| r.2).collect::<Vec<_>>())?;
        self.write_ints(self.s.seg, &sv)?;
        // not recorded: the mix of rows changes from step to step
        self.ops.dense_views(false);
        let r = self.forward_t(n, Rows::Multi(n_out), &[]);
        self.ops.dense_views(true);
        r?;
        if let Some(d) = &self.draft {
            d.ctx(&*self.ops, self.feat, n, self.s.slotb, self.s.posb)?;
        }
        Ok(())
    }

    fn logits(&self, row: usize) -> crate::Result<Vec<f32>> {
        let mut b = vec![0u8; self.vocab * 4];
        self.dev.read(self.s.logits + (row * self.vocab * 4) as u64, &mut b)?;
        Ok(b.chunks_exact(4).map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]])).collect())
    }

    fn argmax(&self, rows: usize) -> crate::Result<Vec<u32>> {
        self.ops.argmax(self.s.logits, self.vocab, self.s.tok, rows)?;
        let mut b = vec![0u8; rows * 4];
        self.dev.read(self.s.tok, &mut b)?;
        Ok(b.chunks_exact(4).map(|c| i32::from_ne_bytes([c[0], c[1], c[2], c[3]]) as u32).collect())
    }
}

/// f32 -> bf16 bits, round to nearest even (as the kernels' tobf).
fn to_bf16(x: f32) -> u16 {
    let b = x.to_bits();
    if x.is_nan() {
        return ((b >> 16) | 0x40) as u16;
    }
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}
