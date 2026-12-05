//! lokal-n1 on NVIDIA GPUs: the kernels of kernels.cu, compiled by NVRTC for the GPU found, and how
//! each operation launches them.

use super::model::C;
use super::ops::{AttnPrep, GateIo, Lb, Ops, Part, Seg, P4};
use crate::backend::cuda::{Args, Cuda, Kernels};
use crate::backend::Ptr;
use std::sync::Arc;

mod humming;

const SRC: &str = include_str!("kernels.cu");
const WARP: u32 = 32;
/// Floats of df_mm's split-K partial sums (ops.rs df_mm `part`).
pub const DF_PART: usize = 1 << 22;
/// attend_far: (split, row) pairs its buffer holds (12.8 MB)
const FAR_ROWS: usize = 1024;
/// From this many tokens on, matrices run on tensor cores (sm_80+).
const MMA_MIN: usize = 16;
/// Verify attention on attend_fv (LOKAL_VATT2=0: attend_fa2 as before).
fn vatt2_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LOKAL_VATT2").map(|v| v != "0").unwrap_or(true))
}

/// Rows from which the drafter's matrices run on tensor cores (df_mmt; LOKAL_DFMMA_MIN, 0 = never).
fn df_mmt_min() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| match std::env::var("LOKAL_DFMMA_MIN").ok().and_then(|v| v.parse().ok()) {
        Some(0) => usize::MAX,
        Some(v) => v,
        None => 32,
    })
}

/// Rows from which the prompt-only paths run (one warp per token mix_w, tiled message gates with the fused norms, the
/// tiled router): built for long prompts, they are slower than the tensor-core paths for replies written together
/// (at most 32 rows; on a G4, 32 replies 1,524 tok/s with them, 2,864 without).
const PROMPT_MIN: usize = 64;
/// Reply rows (Ops::reply_rows) up to which the message gates keep their few-token kernels (see prompt_gates).
const REPLY_GATES_MAX: usize = 160;

/// Block rows of Humming's MoE GEMM for a prompt chunk of t tokens: 96 up to 2048 tokens, else 128 (L4, best of
/// 15 reads alternating: 1K 299.5 -> 292.5 ms with 96; 4K 1148 / 1159 / 1186 ms and 8K 2348 / 2358 / 2423 ms for
/// 128 / 96 / 64). Humming's own heuristic for vLLM picked worse here (1K 300.3, 4K 1177, 8K 2396 ms).
/// LOKAL_HM_BM=128|96|64 forces one.
/// Block rows of the expert GEMMs: on sm_12x 64 (G4: 4K prompt 19.6k -> 20.0k tok/s against 128; 48 and 80 the same,
/// 32 slower), on the L4 96 / 128 by prompt length. LOKAL_HM_BM: any multiple of 16 up to 128.
fn hum_block_m(t: usize, _n: usize, cc: (i32, i32)) -> usize {
    if let Some(b) = std::env::var("LOKAL_HM_BM").ok().and_then(|v| v.parse::<usize>().ok()).filter(|b| *b >= 16 && *b <= 128 && b % 16 == 0) {
        return b;
    }
    if cc.0 == 12 {
        return 64;
    }
    if t <= 2048 { 96 } else { 128 }
}
/// K parts of q4seg_split.
/// Most K splits of the few-token dense matrices (the model's partial-sum scratch holds this many).
pub const MAX_SPLITS: usize = 8;
/// Values of K per pipeline stage of the dense few-token matrices (kernels.cu DENSE_KS).
const DENSE_KS: usize = 256;
/// A matrix with fewer tiles than SPLIT_BELOW is split SPLIT_FEW times over K (measured on G4: 2 is best,
/// more is slower).
const SPLIT_FEW: usize = 2;
const SPLIT_BELOW: usize = 100;

const KERNELS: &[&str] = &[
    "embed", "rms_w", "mix", "gate_z", "gate_out", "gate_out8", "rms3", "q4mv", "q4seg", "attn_prep", "attn_prep_par", "sconv_par", "conv_state", "attend_tile", "bmv", "qr_prep", "sconv", "kv_store", "attend", "gate_mul", "add",
    "router", "topk", "moe_up", "moe_down", "moe_down8", "moe_sort", "moe_up_g", "moe_down_g", "moe_sum", "q4seg_mma", "q4mm", "moe_up_mma", "moe_down_mma", "argmax",
    "attn_prep_b", "attend_b", "kv_unrot", "attend_fa", "attend_fa2", "attend_merge", "moe_up_mma2", "moe_down_mma2", "router_t", "router_t16", "router_mma", "gate_z_t", "gate_out_t", "gate_z_mma", "gate_z_mma8", "q4seg_mma2", "q4mm2", "moe_up_mx", "moe_down_mx", "q4seg_mx", "q4mm_mx", "to_p8", "to_p16", "p3to4", "hum_scales", "hum_align", "hum_act", "hum_bf16", "conv_state_h", "sconv_ws", "conv_state_ws", "gate_rms", "sink_lg", "mix_w", "widen", "moe_up_mx2", "moe_down_mx2", "moe_down_mx2h", "moe_sum_h", "moe_up_mxt", "moe_down_mxt", "moe_up_hm", "moe_down_hm", "q4seg_hm", "q4mm_hm", "q4seg_mx2", "q4mm_mx2", "sconv_b", "moe_up_d", "moe_down_d", "moe_up_mma16", "moe_down_mma16", "q4s_mma16", "seg_reduce", "moe_up_few", "moe_down_few", "q4s_few", "q4s_few16", "to_perm", "rms3p", "gate_out32", "attend_g", "few_smem_size", "moe_hist", "moe_scatter", "hum_align_b", "q4s_fewh", "q4s_fewh2", "q4s_few16h", "q4s_few16h2", "to_perm4", "router_b", "gate_outb", "lb_v2_mx", "lb_v_mx_s", "lb_v2_mx_s", "lb_u13_mx2_s", "lb_u2_mx2_s", "lb_v_mx_m", "lb_v2_mx_m", "lb_u13_mx2_m", "lb_u2_mx2_m",
    "lb_v_swf1", "lb_v2_swf1", "lb_v_sw1", "lb_v2_sw1", "lb_u13_sw1", "lb_u2_sw1", "lb_v_sw2", "lb_v2_sw2", "lb_u13_sw2", "lb_u2_sw2", "lb_v_sw4", "lb_v2_sw4", "lb_u13_sw4", "lb_u2_sw4",
    "vis_ln", "vis_bias", "vis_rope", "vis_attend", "vis_resid", "vis_merge",
    "p4_up_g", "p4_down_g", "lb_v_g", "lb_u13_g", "lb_u2_g", "p4_up8", "p4_down8", "lb_v8", "lb_u13_8", "lb_u2_8", "lb_v_mma16", "lb_u13_mma16", "lb_u2_mma16",
    "conv_commit", "attend_far", "att_h", "attend_fv", "df_mm", "df_mmt", "df_mmr", "df_rms", "df_conv", "df_qk", "df_kv_put", "df_attend", "df_swiglu", "df_top16", "df_top16m", "df_sel", "df_lse", "df_gather", "df_sample", "df_feat", "df_rows",
    "lb_scale", "moe_sum_mix", "kv_ring_copy", "p4_up_mma", "p4_down_mma", "lb_v_mma", "lb_u13_mma", "lb_u2_mma", "lb_v_mmaw", "lb_u13_mmaw", "lb_u2_mmaw", "lb_scale_h", "to_p32", "lb_v_mx", "lb_u13_mx2", "lb_u13_mx2p", "lb_u2_mx2", "lb_u2_mx2h",
];
/// Kernels with more than 48 KB of dynamic shared memory.
const BIG_SMEM: &[&str] = &["q4mv", "q4seg", "moe_down", "attend_tile", "attend_fa", "attend_fa2", "moe_up_mxt", "moe_down_mxt", "moe_up_hm", "moe_down_hm", "q4seg_hm", "q4mm_hm", "moe_up_few", "moe_down_few", "q4s_few",
                             "q4s_few16", "q4s_fewh", "q4s_fewh2", "q4s_few16h", "q4s_few16h2"];

/// Query heads and head size (kernels.cu NH, HD).
const ATT_NH: usize = 24;
const ATT_HD: usize = 128;
/// Dynamic shared memory of attend_fa (kernels.cu).
const FA_SMEM: u32 = 67328;
/// Dynamic shared memory of attend_fa2 (kernels.cu).
const FA2_SMEM: u32 = 101120;
/// attend_fv's dynamic shared memory (kernels.cu)
const FV_SMEM: u32 = 39616;
/// Dynamic shared memory of moe_up_mxt / moe_down_mxt (kernels.cu MXT_SMEM: 3 * 128 * 72 * 2).
const MXT_SMEM: u32 = 55296;
/// Dynamic shared memory of moe_up_hm / moe_down_hm (kernels.cu HM_SMEM).
const HM_SMEM: u32 = 98304;
/// Dynamic shared memory of q4seg_hm / q4mm_hm (kernels.cu HMD_SMEM).
const HMD_SMEM: u32 = 95232;

pub struct Nvidia {
    gpu: Arc<Cuda>,
    ks: Kernels,
    /// dynamic shared memory of the few-token kernels by their inputs: 16 bf16 rows, 16 f32 rows, 32 bf16 rows
    few_smem: [u32; 5],
    /// tile counters of the split few-token matrices (each resets its own after use)
    cnt: Ptr,
    /// bf16 copies (P8 order) of a prompt's inputs to the register-fed matrices: (address, bytes)
    stage: std::sync::Mutex<(Ptr, usize)>,
    /// keys the current prompt chunk sees at most (Ops::hint_keys; 0: unknown)
    keys: std::sync::atomic::AtomicUsize,
    /// attend_far's partial outputs: FAR_ROWS (split, row) pairs of NH heads x (HD + 2) floats
    far: Ptr,
    /// the 3-bit experts' weights as nibbles for prompt reading (p3to4), by the source tensor
    p4: std::sync::Mutex<std::collections::HashMap<Ptr, Ptr>>,
    /// Humming's MoE GEMM for prompts (None: unavailable) and the expert weights in its layout, by source tensor
    hum: Option<humming::Humming>,
    hum_w: std::sync::Mutex<std::collections::HashMap<Ptr, (Ptr, Ptr)>>,
    hum_off: std::sync::atomic::AtomicBool,
    /// the copies above were given up for cache memory (Ops::drop_copies): none are made again
    copies_off: std::sync::atomic::AtomicBool,
    /// dense outputs as f32 only (no Humming bf16 views): rows of several conversations (ops.rs dense_views)
    views_off: std::sync::atomic::AtomicBool,
    /// rows are replies however many (Ops::reply_rows): mix, gates and router keep their few-token kernels
    reply: std::sync::atomic::AtomicBool,
    /// a prompt's experts summed later, in the convolution that reads them (y, bf16 rows yh, wt, tokens): sconv_ws
    wsum: std::sync::Mutex<Option<(Ptr, Ptr, Ptr, usize)>>,
    /// dense matrices sharing an input, concatenated in Humming's layout (codes, scales, padded rows), by their codes
    hum_d: std::sync::Mutex<std::collections::HashMap<Vec<Ptr>, (Ptr, Ptr, usize)>>,
    /// bf16 outputs of the last prompt's dense matrices on Humming (grow-only buffer)
    hum_out: std::sync::Mutex<(Ptr, usize)>,
    /// the same for the attention output matrix
    hum_out2: std::sync::Mutex<(Ptr, usize)>,
    /// where those outputs are: (the f32 buffer a matrix would have written, bf16 slice, row length)
    hview: std::sync::Mutex<Vec<(Ptr, Ptr, usize)>>,
    /// bf16 copies written by rms3 / mix next to their f32 outputs (Humming's inputs), by f32 buffer, and which are current
    twins: std::sync::Mutex<std::collections::HashMap<Ptr, (Ptr, usize)>>,
    fresh: std::sync::Mutex<Vec<Ptr>>,
    /// per-expert counts and cursors of moe_hist / moe_scatter (2 x 128 ints)
    sortc: Ptr,
}

/// Tile counters held for the split few-token matrices.
const COUNTERS: usize = 1 << 16;

impl Nvidia {
    pub fn new(gpu: Arc<Cuda>) -> crate::Result<Self> {
        let src = format!("#define DENSE_KH {}\n#define MOE_KH {}\n#define DENSE_NTT {}\n{SRC}", dense_kh(), moe_kh(), dense_ntt());
        let ks = gpu.kernels("lokal_n1", &src, KERNELS, BIG_SMEM)?;
        use crate::backend::Device;
        let cnt = gpu.alloc(COUNTERS * 4)?;
        gpu.zero(cnt, COUNTERS * 4)?;
        gpu.launch(&ks, "few_smem_size", (1, 1, 1), 1, 0, Args::default().p(cnt))?;
        let mut b = [0u8; 20];
        gpu.read(cnt, &mut b)?;
        gpu.zero(cnt, 20)?;
        let few_smem = [0, 1, 2, 3, 4].map(|i| u32::from_ne_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]));
        let hum = humming::Humming::new(&gpu);
        let sortc = gpu.alloc(256 * 4)?;
        let far = gpu.alloc(FAR_ROWS * ATT_NH * (ATT_HD + 2) * 4)?;
        Ok(Self { gpu, ks, few_smem, cnt, stage: std::sync::Mutex::new((0, 0)), keys: std::sync::atomic::AtomicUsize::new(0), far,
                  p4: std::sync::Mutex::new(std::collections::HashMap::new()),
                  hum,
                  hum_w: std::sync::Mutex::new(std::collections::HashMap::new()),
                  hum_off: std::sync::atomic::AtomicBool::new(false),
                  copies_off: std::sync::atomic::AtomicBool::new(false),
                  views_off: std::sync::atomic::AtomicBool::new(false),
                  reply: std::sync::atomic::AtomicBool::new(false),
                  wsum: std::sync::Mutex::new(None),
                  hum_d: std::sync::Mutex::new(std::collections::HashMap::new()),
                  hum_out: std::sync::Mutex::new((0, 0)),
                  hum_out2: std::sync::Mutex::new((0, 0)),
                  hview: std::sync::Mutex::new(Vec::new()),
                  twins: std::sync::Mutex::new(std::collections::HashMap::new()),
                  fresh: std::sync::Mutex::new(Vec::new()), sortc })
    }

    /// Dynamic shared memory of a few-token kernel.
    fn smem_of(&self, k: &str) -> u32 {
        match k {
            "q4s_fewh2" | "q4s_few16h2" => self.few_smem[2],
            "q4s_few" | "q4s_few16" => self.few_smem[1],
            _ => self.few_smem[0],
        }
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

fn p4_bytes(v: P4) -> Vec<u8> {
    [v.w13, v.s13, v.f13, v.w2, v.s2, v.f2].iter().flat_map(|x| x.to_ne_bytes()).collect()
}

fn lb_bytes(v: Lb) -> Vec<u8> {
    let mut b: Vec<u8> = [v.u13, v.v13, v.h13, v.g13, v.l13, v.u2, v.v2, v.h2, v.g2, v.l2, v.g13p, v.g2p]
        .iter()
        .flat_map(|x| x.to_ne_bytes())
        .collect();
    b.extend_from_slice(&v.r13.to_ne_bytes());
    b.extend_from_slice(&v.r2.to_ne_bytes());
    b
}

fn div(a: usize, b: usize) -> u32 { a.div_ceil(b) as u32 }

/// Rows per warp for one token: as many as keep at least ~200 blocks of 8 warps (one wave on big GPUs).
fn rows_per_warp(n: usize) -> usize {
    [4, 2].into_iter().find(|&r| n / (8 * r) >= 200).unwrap_or(1)
}

/// The kernels' AttnPrep struct.
fn attn_prep_bytes(a: &AttnPrep) -> Vec<u8> {
    let mut b = Vec::new();
    for v in [a.qraw, a.rraw, a.q_scale, a.r_scale, a.kraw, a.vraw, a.kw, a.vw, a.kdyn, a.vdyn, a.ck, a.cv, a.kc,
              a.vc, a.q, a.r, a.pos] {
        b.extend_from_slice(&v.to_ne_bytes());
    }
    b.extend_from_slice(&(a.ring as i32).to_ne_bytes());
    b.extend_from_slice(&(a.full as i32).to_ne_bytes());
    b.extend_from_slice(&(a.kvb as i32).to_ne_bytes());
    for f in [C.qk_clip, C.rel_clip, C.log_alpha, C.log_floor] {
        b.extend_from_slice(&f.to_ne_bytes());
    }
    b
}

/// Warp groups (of 4) per block of the few-token dense matrices and experts (LOKAL_DENSE_KH, LOKAL_MOE_KH).
fn dense_kh() -> u32 { env_kh("LOKAL_DENSE_KH", 1) }
fn moe_kh() -> u32 { env_kh("LOKAL_MOE_KH", 1) }
/// 8-row tiles per warp of the dense few-token matrices (LOKAL_DENSE_NTT: 1 = 8 warps per block, 2 = 4).
fn dense_ntt() -> u32 { env_kh("LOKAL_DENSE_NTT", 1) }
/// Threads of a dense few-token block.
fn dense_threads() -> u32 { 128 * dense_kh() * (2 / dense_ntt()) }
fn env_kh(var: &str, default: u32) -> u32 {
    std::env::var(var).ok().and_then(|v| v.parse().ok()).filter(|v| *v == 1 || *v == 2).unwrap_or(default)
}

/// K splits of a few-token dense matrix with `blocks` tiles: enough for about two blocks per SM, dividing K
/// into whole stages (LOKAL_SPLITS: a fixed count instead).
fn splits(k: usize, blocks: usize) -> usize {
    let want = match std::env::var("LOKAL_SPLITS").ok().and_then(|v| v.parse::<usize>().ok()) {
        // only a matrix with few tiles (the attention output, 36-72 blocks) gains from splitting
        None if blocks >= SPLIT_BELOW => 1,
        None => SPLIT_FEW,
        Some(_) if std::env::var_os("LOKAL_SPLITS_ALL").is_none() && blocks >= SPLIT_BELOW => 1,
        Some(v) => v.clamp(1, MAX_SPLITS),
    };
    (1..=want.min(MAX_SPLITS)).rev().find(|s| (k / DENSE_KS) % s == 0).unwrap_or(1)
}

/// The dense few-token kernel (LOKAL_FEW_OLD=1: the earlier one).
fn few_dense() -> &'static str {
    if std::env::var_os("LOKAL_FEW_OLD").is_some() { "q4s_mma16" } else { "q4s_few" }
}

/// The kernels' Segs struct with blocks counted in `tile`-row tiles.
fn segs_bytes(segs: &[Seg], tile: usize) -> (Vec<u8>, u32) {
    let mut b = Vec::new();
    let mut total = 0u32;
    for i in 0..8 {
        let sg = segs.get(i).copied().unwrap_or(Seg { codes: 0, scale: 0, x: 0, y: 0, n: 0 });
        let blocks = div(sg.n, tile);
        total += blocks;
        for v in [sg.codes, sg.scale, sg.x, sg.y] {
            b.extend_from_slice(&v.to_ne_bytes());
        }
        b.extend_from_slice(&(sg.n as i32).to_ne_bytes());
        b.extend_from_slice(&(blocks as i32).to_ne_bytes());
    }
    b.extend_from_slice(&(segs.len() as i32).to_ne_bytes());
    b.extend_from_slice(&0i32.to_ne_bytes()); // struct padding to 8 bytes
    (b, total)
}

impl Nvidia {
    /// attend_conv's attention (attend_fv or attend_fa2, the split merge): out before att_h / kv_unrot.
    #[allow(clippy::too_many_arguments)]
    fn attend_conv_k(&self, fv: bool, q: Ptr, r: Ptr, proj: Ptr, hq: Ptr, sink_w: Ptr, gatev: Ptr, kc: Ptr, vc: Ptr, slots: Ptr,
                     posb: Ptr, kvs: usize, ring: usize, sliding: bool, out: Ptr, convs: usize, per: usize, kvb: usize)
                     -> crate::Result<()> {
        let t = convs * per;
        // attend_fv: 3 blocks an SM, and up to 64 splits (few conversations, long ones: each split's keys one after
        // another in a 3-warp block, so it needs more of them than attend_fa2)
        let (per_sm, most) = if fv { (3, 64) } else { (1, 16) };
        let ns = (2 * per_sm * self.gpu.sm_count() as usize / (8 * convs)).clamp(1, most).min((960 / t).max(1));
        let sb = t * ATT_NH * 4;
        let rows = ns * t * ATT_NH;
        assert!(sb * 2 + rows * (ATT_HD * 4 + 8) <= FAR_ROWS * ATT_NH * (ATT_HD + 2) * 4);
        let sink = self.far;
        let (po, pml, psk) = if ns > 1 {
            let po = self.far + sb as u64;
            let pml = po + (rows * ATT_HD * 4) as u64;
            (po, pml, pml + (rows * 8) as u64)
        } else {
            (0, 0, 0)
        };
        self.go("sink_lg", (div(t, 8), 1, 1), (ATT_NH * 32) as u32, 0, Args::default().p(hq).p(sink_w).p(sink).i(t as i64))?;
        let (kn, threads, smem) = if fv { ("attend_fv", 96, FV_SMEM) } else { ("attend_fa2", 384, FA2_SMEM) };
        self.go(kn, (8, convs as u32, ns as u32), threads, smem,
                Args::default().p(q).p(r).p(proj).p(hq).p(sink_w).p(gatev).p(kc).p(vc).p(posb).i(ring as i64)
                    .i(sliding as i64).p(out).i(per as i64).i(kvb as i64).i(ns as i64).p(po).p(pml).p(psk).p(0).i(0).p(sink)
                    .p(slots).l(kvs as i64))?;
        if ns > 1 {
            self.go("attend_merge", (ATT_NH as u32, t as u32, 1), ATT_HD as u32, 0,
                    Args::default().p(po).p(pml).p(psk).p(gatev).p(out).i(t as i64).i(ns as i64).i(kvb as i64).p(0).i(0))?;
        }
        Ok(())
    }

    /// df_mm on CUDA cores (few rows).
    fn df_mm_fma(&self, x: Ptr, xbf: bool, ldx: usize, w: Ptr, n: usize, k: usize, y: Ptr, ldy: usize, t: usize, part: Ptr)
                 -> crate::Result<()> {
        // K split over blocks when the outputs alone give fewer than ~2 waves of blocks
        let blocks = n.div_ceil(16) * t.div_ceil(8);
        let ks = if blocks >= 300 || part == 0 { 1 } else { 300usize.div_ceil(blocks).min(k / 256).min(16) };
        assert!(ks == 1 || ks * t * n <= DF_PART);
        self.go("df_mm", (div(n, 16), div(t, 8), ks as u32), 256, 0,
                Args::default().p(x).i(xbf as i64).i(ldx as i64).p(w).i(n as i64).i(k as i64).p(y).i(ldy as i64).i(t as i64).p(part))?;
        if ks > 1 {
            self.go("df_mmr", (div(n * t, 256), 1, 1), 256, 0,
                    Args::default().p(part).i(ks as i64).i(n as i64).i(t as i64).p(y).i(ldy as i64))?;
        }
        Ok(())
    }

    /// t rows take the prompt paths of the small steps (mix_w, tiled gates, router_mma): not for replies
    fn prompt_rows(&self, t: usize) -> bool {
        t >= PROMPT_MIN && !self.reply.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// The same for the message gates: their few-token z (gate_z, a block per row) grows with the rows while the
    /// tiled one stays flat, so replies over REPLY_GATES_MAX rows take the tiled gates (G4 verify 256 rows: gate_z
    /// 3.2 ms a step against gate_z_mma8 1.9 ms)
    fn prompt_gates(&self, t: usize) -> bool {
        t >= PROMPT_MIN && (!self.reply.load(std::sync::atomic::Ordering::Relaxed) || t > REPLY_GATES_MAX)
    }

    /// The staging buffer, at least `bytes` (grown when needed; prompts only, outside CUDA graphs).
    /// Pairs grouped by expert (offs / pairs, kernels.cu moe_sort): for a prompt over many blocks (moe_hist +
    /// moe_scatter; LOKAL_SORT_OLD: one block; G4 4K prompt: 66 us -> ~10 us a pass).
    fn moe_sort(&self, idx: Ptr, n: usize, t: usize, offs: Ptr, pairs: Ptr) -> crate::Result<()> {
        use crate::backend::Device;
        if t >= PROMPT_MIN && n <= 128 && std::env::var_os("LOKAL_SORT_OLD").is_none() {
            let g = div(8 * t, 1024);
            self.gpu.zero(self.sortc, 256 * 4)?;
            self.go("moe_hist", (g, 1, 1), 1024, 0, Args::default().p(idx).i(n as i64).i(t as i64).p(self.sortc))?;
            return self.go("moe_scatter", (g, 1, 1), 1024, 0, Args::default().p(idx).i(n as i64).i(t as i64).p(self.sortc)
                .p(self.sortc + 128 * 4).p(offs).p(pairs));
        }
        self.go("moe_sort", (1, 1, 1), 1024, 0, Args::default().p(idx).i(n as i64).i(t as i64).p(offs).p(pairs))
    }

    fn stage(&self, bytes: usize) -> crate::Result<Ptr> {
        use crate::backend::Device;
        let mut st = self.stage.lock().unwrap();
        if st.1 < bytes {
            // the smaller buffer stays allocated: recorded graphs (verify steps over 32 rows use the prompt kernels)
            // still read and write it; sizes double, so all of them together stay under twice the largest
            let n = bytes.next_power_of_two();
            *st = (self.gpu.alloc(n)?, n);
        }
        Ok(st.0)
    }

    /// A part's expert weights (n experts of nn rows x kk codes, bits each) in Humming's layout, made once.
    fn hum_prep(&self, codes: Ptr, scales: Ptr, n: usize, bits: u32, nn: usize, kk: usize) -> crate::Result<(Ptr, Ptr)> {
        use crate::backend::Device;
        let mut m = self.hum_w.lock().unwrap();
        if let Some(&v) = m.get(&codes) {
            return Ok(v);
        }
        let h = self.hum.as_ref().unwrap();
        let cb = n * nn * kk * bits as usize / 8;
        let g = kk / 64;
        let sbytes = n * nn * g * 2;
        let dc = self.gpu.alloc(cb)?;
        let ds = match self.gpu.alloc(sbytes) {
            Ok(p) => p,
            Err(e) => {
                let _ = self.gpu.free(dc);
                return Err(e);
            }
        };
        h.repack(&self.gpu, bits, codes, dc, n, nn, kk)?;
        self.go("hum_scales", (div(n * nn * g, 256), 1, 1), 256, 0,
                Args::default().p(scales).p(ds).i(n as i64).i(nn as i64).i(g as i64))?;
        m.insert(codes, (dc, ds));
        Ok((dc, ds))
    }

    /// p3lb: with the P experts' rows on Humming (ph), the experts' weighted sum into y (true); else nothing (false:
    /// ypair holds every pair).
    #[allow(clippy::too_many_arguments)]
    fn p3lb_sum(&self, ph: Option<Ptr>, ypair: Ptr, idx: Ptr, np: usize, wt: Ptr, y: Ptr, t: usize) -> crate::Result<bool> {
        let Some(yh) = ph else { return Ok(false) };
        self.go("moe_sum_mix", (div(C.hidden, 256), t as u32, 1), 256, 0,
                Args::default().p(ypair).p(yh).p(idx).i(np as i64).p(wt).p(y))?;
        Ok(true)
    }

    /// The experts of a prompt on Humming (None: not available or out of memory; lokal's kernels then run): the
    /// weighted sum into `out`, or with out == 0 (n == np: the P experts only) each pair's down rows as bf16
    /// [8t, H] in the returned staged buffer (ypair unused).
    #[allow(clippy::too_many_arguments)]
    /// `idx` (0: none): each pair's expert, for skipping the pairs of experts past np in the activation.
    fn moe_humming(&self, x: Ptr, wt: Ptr, n: usize, np: usize, p: Part, e: Part, offs: Ptr, pairs: Ptr, a: Ptr,
                   ypair: Ptr, out: Ptr, t: usize, idx: Ptr) -> crate::Result<Option<Ptr>> {
        let Some(h) = self.hum.as_ref() else { return Ok(None) };
        if self.hum_off.load(std::sync::atomic::Ordering::Relaxed) || std::env::var_os("LOKAL_HUMMING_OFF").is_some() {
            return Ok(None);
        }
        let c = &C;
        let (hh, ii) = (c.hidden, c.inter);
        let ne = n - np;
        let prep = || -> crate::Result<[(Ptr, Ptr); 4]> {
            let z = (0, 0);
            Ok([
                if np > 0 { self.hum_prep(p.w13, p.s13, np, 3, 2 * ii, hh)? } else { z },
                if ne > 0 { self.hum_prep(e.w13, e.s13, ne, 2, 2 * ii, hh)? } else { z },
                if np > 0 { self.hum_prep(p.w2, p.s2, np, 3, hh, ii)? } else { z },
                if ne > 0 { self.hum_prep(e.w2, e.s2, ne, 2, hh, ii)? } else { z },
            ])
        };
        let w = match prep() {
            Ok(w) => w,
            Err(err) => {
                eprintln!("lokal: Humming weights do not fit ({err}); using lokal's own expert kernels");
                self.hum_off.store(true, std::sync::atomic::Ordering::Relaxed);
                return Ok(None);
            }
        };
        let bm = hum_block_m(t, n, self.gpu.cc());
        let cap = (8 * t + n * (bm - 1)).div_ceil(bm) * bm;
        let xb_b = t * hh * 2;
        let gu_b = 8 * t * 2 * ii * 2;
        let so_b = 2 * cap * 4;
        let ei_b = 2 * (cap / bm) * 4;
        let yh_b = if out == 0 { 8 * t * hh * 2 } else { 0 };
        let base = self.stage(xb_b + gu_b + so_b + ei_b + 64 + 256 + yh_b)?;
        let xb = base;
        let gu = xb + xb_b as u64;
        let so = gu + gu_b as u64;
        let ei = so + so_b as u64;
        let ntp = ei + ei_b as u64;
        let ypair = if out == 0 { (ntp + 64 + 255) & !255 } else { ypair };
        let xb = self.bf16_in(x, t, hh, xb)?;
        // one block per expert (LOKAL_ALIGN_OLD: one block for all)
        let (ka, ga, ba) = if std::env::var_os("LOKAL_ALIGN_OLD").is_some() { ("hum_align", 1, 1024) } else { ("hum_align_b", n as u32, 256) };
        self.go(ka, (ga, 1, 1), ba, 0,
                Args::default().p(offs).p(pairs).i(np as i64).i(n as i64).i(t as i64).i(cap as i64).p(so).p(ei).p(ntp).i(bm as i64))?;
        let parts = [(np, 3u32, 0usize), (ne, 2u32, 1usize)];
        let mut early = false; // the first GEMM reads the tables hum_align is writing
        for &(cnt, bits, q) in &parts {
            if cnt == 0 {
                continue;
            }
            let (wc, ws) = w[q];
            h.gemm(&self.gpu, true, bits, xb, wc, gu, ws, so + (q * cap * 4) as u64, ei + (q * (cap / bm) * 4) as u64,
                   ntp + (q * 4) as u64, t, 8, bm, early)?;
            early = true;
        }
        self.go("hum_act", (div(8 * t * ii, 256), 1, 1), 256, 0,
                Args::default().p(gu).p(a).i((8 * t) as i64).i(ii as i64).f(c.gate_cap).f(c.up_cap)
                    .p(if n == np && std::env::var_os("LOKAL_HUM_ACT_ALL").is_none() { idx } else { 0 }).i(np as i64))?;
        for &(cnt, bits, q) in &parts {
            if cnt == 0 {
                continue;
            }
            let (wc, ws) = w[2 + q];
            h.gemm(&self.gpu, false, bits, a, wc, ypair, ws, so + (q * cap * 4) as u64, ei + (q * (cap / bm) * 4) as u64,
                   ntp + (q * 4) as u64, 8 * t, 1, bm, true)?;
        }
        if out != 0 {
            self.go("moe_sum_h", (t as u32, 1, 1), (hh / 8) as u32, 0, Args::default().p(ypair).p(wt).p(out))?;
        }
        Ok(Some(ypair))
    }

    /// z of the gates for a prompt (kernels.cu gate_z_mma / gate_z_mma8; LOKAL_GZ4 keeps 4 warps).
    fn gate_z_prompt(&self, b: &[u8], n: u32, t: usize) -> crate::Result<()> {
        if std::env::var_os("LOKAL_GZ4").is_some() {
            return self.go("gate_z_mma", (1, n, div(t, 16)), 128, 0, Args::default().raw(b.to_vec()).i(t as i64));
        }
        self.go("gate_z_mma8", (1, n, div(t, 16)), 256, 0, Args::default().raw(b.to_vec()).i(t as i64))
    }

    /// Humming in use for prompts.
    fn hum_live(&self) -> bool {
        self.hum.is_some() && !self.hum_off.load(std::sync::atomic::Ordering::Relaxed) && std::env::var_os("LOKAL_HUMMING_OFF").is_none()
            && std::env::var_os("LOKAL_TWIN_OFF").is_none()
    }

    /// The bf16 copy buffer of the f32 output `y` (at least `bytes`), marked current.
    fn twin(&self, y: Ptr, bytes: usize) -> crate::Result<Ptr> {
        use crate::backend::Device;
        let mut m = self.twins.lock().unwrap();
        let e = m.entry(y).or_insert((0, 0));
        if e.1 < bytes {
            if e.0 != 0 {
                self.gpu.sync()?;
                self.gpu.free(e.0)?;
            }
            let n = bytes.next_power_of_two();
            *e = (self.gpu.alloc(n)?, n);
        }
        let mut f = self.fresh.lock().unwrap();
        if !f.contains(&y) {
            f.push(y);
        }
        Ok(e.0)
    }

    /// `y` is written without its bf16 copy.
    fn stale(&self, y: Ptr) {
        self.fresh.lock().unwrap().retain(|&p| p != y);
    }

    /// x [t, k] as bf16 for Humming: its current copy, or converted into `scratch`.
    fn bf16_in(&self, x: Ptr, t: usize, k: usize, scratch: Ptr) -> crate::Result<Ptr> {
        if self.fresh.lock().unwrap().contains(&x) {
            if let Some(&(p, n)) = self.twins.lock().unwrap().get(&x) {
                if n >= t * k * 2 {
                    return Ok(p);
                }
            }
        }
        self.go("hum_bf16", (div(t * k, 1024), 1, 1), 256, 0, Args::default().p(x).p(scratch).l((t * k) as i64))?;
        Ok(scratch)
    }

    /// The bf16 slice and row length standing in for the f32 output `y` of a dense matrix (Humming), or (0, 0).
    fn view(&self, y: Ptr) -> (Ptr, usize) {
        self.hview.lock().unwrap().iter().find(|v| v.0 == y && y != 0).map(|v| (v.1, v.2)).unwrap_or((0, 0))
    }

    /// Dense matrices sharing an input (4-bit, group 32, K columns) concatenated and padded to a multiple of 256
    /// rows (scale 0) in Humming's layout, made once.
    fn hum_dense_prep(&self, segs: &[Seg], kk: usize) -> crate::Result<(Ptr, Ptr, usize)> {
        use crate::backend::Device;
        let key: Vec<Ptr> = segs.iter().map(|s| s.codes).collect();
        let mut m = self.hum_d.lock().unwrap();
        if let Some(&v) = m.get(&key) {
            return Ok(v);
        }
        let h = self.hum.as_ref().unwrap();
        let n: usize = segs.iter().map(|s| s.n).sum();
        let np = n.div_ceil(256) * 256;
        let (rb, sb) = (kk / 2, kk / 32 * 2);
        let raw = self.gpu.alloc(np * (rb + sb))?;
        let raws = raw + (np * rb) as u64;
        let done = (|| -> crate::Result<(Ptr, Ptr)> {
            self.gpu.zero(raw, np * (rb + sb))?;
            let mut r = 0usize;
            for sg in segs {
                self.gpu.copy(raw + (r * rb) as u64, sg.codes, sg.n * rb)?;
                self.gpu.copy(raws + (r * sb) as u64, sg.scale, sg.n * sb)?;
                r += sg.n;
            }
            let wc = self.gpu.alloc(np * rb)?;
            let ws = match self.gpu.alloc(np * sb) {
                Ok(p) => p,
                Err(e) => {
                    let _ = self.gpu.free(wc);
                    return Err(e);
                }
            };
            h.repack(&self.gpu, 4, raw, wc, 1, np, kk)?;
            self.go("hum_scales", (div(np * (kk / 32), 256), 1, 1), 256, 0,
                    Args::default().p(raws).p(ws).i(1).i(np as i64).i((kk / 32) as i64))?;
            self.gpu.sync()?;
            Ok((wc, ws))
        })();
        self.gpu.free(raw)?;
        let (wc, ws) = done?;
        if std::env::var_os("LOKAL_HUMMING_LOG").is_some() {
            eprintln!("lokal: Humming dense {} matrices, {n} rows -> {np}", segs.len());
        }
        m.insert(key, (wc, ws, np));
        Ok((wc, ws, np))
    }

    /// The prompt's dense matrices on Humming, grouped by input (matrices of 256 rows or more); their outputs stay
    /// bf16 in `hum_out` and `view` finds them. Returns the matrices left to lokal's kernels, or None (all of them).
    fn q4seg_humming(&self, segs: &[Seg], t: usize) -> crate::Result<Option<Vec<Seg>>> {
        use crate::backend::Device;
        let Some(h) = self.hum.as_ref() else { return Ok(None) };
        if self.hum_off.load(std::sync::atomic::Ordering::Relaxed) || std::env::var_os("LOKAL_HUMMING_OFF").is_some()
            || self.views_off.load(std::sync::atomic::Ordering::Relaxed)
            || std::env::var_os("LOKAL_HUMMING_DENSE_OFF").is_some() || std::env::var_os("LOKAL_ATTN_FA1").is_some()
            || std::env::var_os("LOKAL_ATTN_TILE").is_some() {
            return Ok(None);
        }
        let kk = C.hidden;
        let mut groups: Vec<(Ptr, Vec<Seg>)> = Vec::new();
        let mut rest = Vec::new();
        for sg in segs {
            if sg.n < 256 {
                rest.push(*sg);
            } else if let Some(g) = groups.iter_mut().find(|g| g.0 == sg.x) {
                g.1.push(*sg);
            } else {
                groups.push((sg.x, vec![*sg]));
            }
        }
        if groups.is_empty() {
            return Ok(None);
        }
        let mut preps = Vec::new();
        for (_, g) in &groups {
            match self.hum_dense_prep(g, kk) {
                Ok(p) => preps.push(p),
                Err(err) => {
                    eprintln!("lokal: Humming dense weights do not fit ({err}); using lokal's own dense kernels");
                    self.hum_off.store(true, std::sync::atomic::Ordering::Relaxed);
                    return Ok(None);
                }
            }
        }
        let cols: usize = preps.iter().map(|p| p.2).sum();
        let out = {
            let mut o = self.hum_out.lock().unwrap();
            let need = t * cols * 2;
            if o.1 < need {
                if o.0 != 0 {
                    self.gpu.sync()?;
                    self.gpu.free(o.0)?;
                }
                let n = need.next_power_of_two();
                *o = (self.gpu.alloc(n)?, n);
            }
            o.0
        };
        let xb = self.stage(groups.len() * t * kk * 2)?;
        let mut view = Vec::new();
        let mut c = out;
        for (i, ((x, g), &(wc, ws, np))) in groups.iter().zip(&preps).enumerate() {
            let a = self.bf16_in(*x, t, kk, xb + (i * t * kk * 2) as u64)?;
            h.dense_gemm(&self.gpu, np, kk, a, wc, c, ws, t)?;
            let mut off = 0usize;
            for sg in g {
                view.push((sg.y, c + (off * 2) as u64, np));
                off += sg.n;
            }
            c += (t * np * 2) as u64;
        }
        *self.hview.lock().unwrap() = view;
        Ok(Some(rest))
    }

    /// y = x . W^T on Humming for a prompt (false: not available); y's bf16 stand-in goes to `hview`.
    #[allow(clippy::too_many_arguments)]
    fn q4mv_humming(&self, x: Ptr, codes: Ptr, scale: Ptr, n: usize, k: usize, y: Ptr, t: usize) -> crate::Result<bool> {
        use crate::backend::Device;
        let Some(h) = self.hum.as_ref() else { return Ok(false) };
        if self.hum_off.load(std::sync::atomic::Ordering::Relaxed) || std::env::var_os("LOKAL_HUMMING_OFF").is_some()
            || self.views_off.load(std::sync::atomic::Ordering::Relaxed)
            || std::env::var_os("LOKAL_HUMMING_DENSE_OFF").is_some() {
            return Ok(false);
        }
        let (wc, ws, np) = match self.hum_dense_prep(&[Seg { codes, scale, x, y, n }], k) {
            Ok(p) => p,
            Err(err) => {
                eprintln!("lokal: Humming dense weights do not fit ({err}); using lokal's own dense kernels");
                self.hum_off.store(true, std::sync::atomic::Ordering::Relaxed);
                return Ok(false);
            }
        };
        let out = {
            let mut o = self.hum_out2.lock().unwrap();
            let need = t * np * 2;
            if o.1 < need {
                if o.0 != 0 {
                    self.gpu.sync()?;
                    self.gpu.free(o.0)?;
                }
                let m = need.next_power_of_two();
                *o = (self.gpu.alloc(m)?, m);
            }
            o.0
        };
        let a = self.stage(t * k * 2)?;
        let a = self.bf16_in(x, t, k, a)?;
        h.dense_gemm(&self.gpu, np, k, a, wc, out, ws, t)?;
        let mut v = self.hview.lock().unwrap();
        v.retain(|e| e.0 != y);
        v.push((y, out, np));
        Ok(true)
    }

    /// q4seg on lokal's kernels.
    fn q4seg_own(&self, segs: &[Seg], t: usize) -> crate::Result<()> {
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
            // wide tiles of 128 rows (q4seg_mma2) unless LOKAL_DENSE_OLD
            let wide = std::env::var_os("LOKAL_DENSE_OLD").is_none();
            let mx = wide && std::env::var_os("LOKAL_DENSE_MMA2").is_none();
            // wide warps (q4seg_mx2 / q4mm_mx2) unless LOKAL_DENSE_MX1
            let mx2 = mx && std::env::var_os("LOKAL_DENSE_MX1").is_none();
            // Humming-style tiles (q4seg_hm) when LOKAL_DENSE_HM (no faster on an L4)
            let hmd = std::env::var_os("LOKAL_DENSE_HM").is_some();
            // register-fed tiles read bf16 copies of the inputs (one per distinct x)
            let mut xs: Vec<(Ptr, Ptr)> = Vec::new();
            if mx {
                let mut distinct: Vec<Ptr> = Vec::new();
                for sg in segs {
                    if !distinct.contains(&sg.x) {
                        distinct.push(sg.x);
                    }
                }
                let base = self.stage(distinct.len() * t * h * 2)?;
                for (i, &x) in distinct.iter().enumerate() {
                    let y = base + (i * t * h * 2) as u64;
                    self.to_p8(x, h, y, h, t)?;
                    xs.push((x, y));
                }
            }
            let mut b2 = Vec::new();
            let mut total = 0u32;
            for i in 0..8 {
                let mut sg = segs.get(i).copied().unwrap_or(Seg { codes: 0, scale: 0, x: 0, y: 0, n: 0 });
                if let Some(&(_, y)) = xs.iter().find(|p| p.0 == sg.x && sg.n > 0) {
                    sg.x = y;
                }
                let blocks = div(sg.n, if mx2 { 256 } else if wide { 128 } else { 64 });
                total += blocks;
                for v in [sg.codes, sg.scale, sg.x, sg.y] {
                    b2.extend_from_slice(&v.to_ne_bytes());
                }
                b2.extend_from_slice(&(sg.n as i32).to_ne_bytes());
                b2.extend_from_slice(&(blocks as i32).to_ne_bytes());
            }
            b2.extend_from_slice(&(segs.len() as i32).to_ne_bytes());
            b2.extend_from_slice(&0i32.to_ne_bytes());
            if mx2 && hmd {
                return self.go("q4seg_hm", (total, div(t, 128), 1), 256, HMD_SMEM, Args::default().raw(b2).i(t as i64));
            }
            if mx2 {
                return self.go("q4seg_mx2", (total, div(t, 64), 1), 256, 0, Args::default().raw(b2).i(t as i64));
            }
            if mx {
                return self.go("q4seg_mx", (total, div(t, 64), 1), 256, 0, Args::default().raw(b2).i(t as i64));
            }
            if wide {
                return self.go("q4seg_mma2", (total, div(t, 64), 1), 256, 0, Args::default().raw(b2).i(t as i64));
            }
            return self.go("q4seg_mma", (total, div(t, 64), 1), 128, 0, Args::default().raw(b2).i(t as i64));
        }
        self.go("q4seg", (total, div(t, 8), 1), 256, (if t == 1 { h * 2 } else { 8 * h * 2 }) as u32, Args::default().raw(b).i(t as i64).i(rpw as i64))
    }

    /// The 3-bit expert weights at `src` (rows x k codes) as nibbles, made once (kernels.cu p3to4).
    fn p4of(&self, src: Ptr, rows: usize, k: usize) -> crate::Result<Ptr> {
        use crate::backend::Device;
        if self.copies_off.load(std::sync::atomic::Ordering::Relaxed) {
            return Ok(0);  // the file's 3-bit rows (as LOKAL_P3_FILE)
        }
        let mut m = self.p4.lock().unwrap();
        if let Some(&d) = m.get(&src) {
            return Ok(d);
        }
        let units = rows * k / 8;
        let d = self.gpu.alloc(units * 4)?;
        self.go("p3to4", (div(units, 256), 1, 1), 256, 0, Args::default().p(src).p(d).l(units as i64))?;
        m.insert(src, d);
        Ok(d)
    }

    /// x (t rows of k f32, row stride ldx) as bf16 rows in the P8 order at y (kernels.cu to_p8).
    fn to_p8(&self, x: Ptr, ldx: usize, y: Ptr, k: usize, t: usize) -> crate::Result<()> {
        self.go("to_p8", (div(k, 2048), t as u32, 1), 256, 0, Args::default().p(x).i(ldx as i64).p(y).i(k as i64))
    }

    /// After attention over rotated k/v caches (kvb < 16): rotate the outputs back and apply their gates.
    #[allow(clippy::too_many_arguments)]
    fn kv_unrot(&self, out: Ptr, gatev: Ptr, outh: Ptr, kvb: usize, t: usize, gh: Ptr, gld: usize) -> crate::Result<()> {
        if kvb >= 16 {
            return Ok(());
        }
        self.go("kv_unrot", (24, t as u32, 1), 128, 0, Args::default().p(out).p(gatev).p(outh).p(gh).i(gld as i64))
    }
}

impl Ops for Nvidia {
    fn reply_rows(&self, on: bool) {
        self.reply.store(on, std::sync::atomic::Ordering::Relaxed);
    }

    fn dense_views(&self, on: bool) {
        self.views_off.store(!on, std::sync::atomic::Ordering::Relaxed);
        if !on {
            self.hview.lock().unwrap().clear();
        }
    }

    fn hint_keys(&self, keys: usize) {
        self.keys.store(keys, std::sync::atomic::Ordering::Relaxed);
    }

    fn copies_for_prompts(&self) -> bool { self.hum_live() }

    fn drop_copies(&self) -> crate::Result<bool> {
        use crate::backend::Device;
        use std::sync::atomic::Ordering::Relaxed;
        if self.copies_off.swap(true, Relaxed) {
            return Ok(false);
        }
        self.hum_off.store(true, Relaxed);
        self.gpu.sync()?;
        let mut freed = 0usize;
        let mut free = |p: Ptr| {
            if p != 0 && self.gpu.free(p).is_ok() {
                freed += 1;
            }
        };
        for (_, (c, sc)) in self.hum_w.lock().unwrap().drain() { free(c); free(sc); }
        for (_, (c, sc, _)) in self.hum_d.lock().unwrap().drain() { free(c); free(sc); }
        for (_, d) in self.p4.lock().unwrap().drain() { free(d); }
        for (_, (t, _)) in self.twins.lock().unwrap().drain() { free(t); }
        for o in [&self.hum_out, &self.hum_out2] {
            let mut o = o.lock().unwrap();
            free(o.0);
            *o = (0, 0);
        }
        self.hview.lock().unwrap().clear();
        self.fresh.lock().unwrap().clear();
        eprintln!("lokal: cache memory full; freed {freed} prompt-speed weight copies (prompts now read on lokal's own kernels)");
        Ok(true)
    }

    fn embed(&self, ids: Ptr, codes: Ptr, scale: Ptr, norm: Ptr, out: Ptr, t: usize) -> crate::Result<()> {
        self.go("embed", (t as u32, 1, 1), 256, 0, Args::default().p(ids).p(codes).p(scale).p(norm).p(out))
    }

    fn rms_w(&self, x: Ptr, w: Ptr, out: Ptr, t: usize, c: usize) -> crate::Result<()> {
        self.go("rms_w", (t as u32, 1, 1), 256, 0, Args::default().p(x).p(w).p(out).i(c as i64))
    }

    fn widen(&self, x: Ptr, y: Ptr, n: usize) -> crate::Result<()> {
        self.go("widen", (div(n, 256), 1, 1), 256, 0, Args::default().p(x).p(y).l(n as i64))
    }

    fn mix(&self, states: &[Ptr], q: Ptr, m: usize, out: Ptr, t: usize, norm: Ptr, last_f32: bool) -> crate::Result<()> {
        assert!(!states.is_empty() && states.len() <= 6 && m <= 4 && (norm == 0 || m == 1));
        let mut a = Args::default();
        for i in 0..6 {
            a = a.p(*states.get(i).unwrap_or(&0));
        }
        self.stale(out);
        let outh = if norm != 0 && t >= MMA_MIN && self.hum_live() { self.twin(out, t * C.hidden * 2)? } else { 0 };
        if self.prompt_rows(t) && std::env::var_os("LOKAL_MIX_OLD").is_none() {
            // a prompt: one warp per token (kernels.cu mix_w); replies (few tokens) keep a whole block per token
            return self.go("mix_w", (div(t, 8), 1, 1), 256, 0, a.i(states.len() as i64).p(q).i(m as i64).p(out).i(t as i64).p(norm).p(outh).i(if last_f32 { states.len() as i64 - 1 } else { -1 }));
        }
        self.go("mix", (t as u32, 1, 1), 768, 0, a.i(states.len() as i64).p(q).i(m as i64).p(out).i(t as i64).p(norm).p(outh).i(if last_f32 { states.len() as i64 - 1 } else { -1 }))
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
        let h = C.hidden;
        if self.prompt_gates(t) && std::env::var_os("LOKAL_GATE_OLD").is_none() {
            // a prompt: 64 tokens per block (kernels.cu gate_z_t, gate_out_t)
            self.gate_z_prompt(&b, n, t)?;
            return self.go("gate_out_t", (div(h, 64), n, div(t, 64)), 256, 0, Args::default().raw(b).i(t as i64));
        }
        self.go("gate_z", (div(64, rows), n, t as u32), 256, 0, Args::default().raw(b.clone()).i(t as i64))?;
        if t >= 2 && std::env::var_os("LOKAL_GATE_B_OFF").is_none() {
            // several replies: each f / g row read once per 8 tokens, one output per thread (gate_z per token stays:
            // 4 tokens per block measured slower)
            return self.go("gate_outb", (div(h, 32), n, div(t, 8)), 256, 0, Args::default().raw(b).i(t as i64));
        }
        if t >= 4 && std::env::var_os("LOKAL_GATE_OLD").is_none() {
            return self.go("gate_out32", (div(h, 32), n, div(t, 8)), 256, 0, Args::default().raw(b).i(t as i64));
        }
        if t >= MMA_MIN {
            return self.go("gate_out8", (div(h, rows), n, div(t, 8)), 256, 0, Args::default().raw(b).i(t as i64));
        }
        self.go("gate_out", (div(C.hidden, rows), n, t as u32), 256, 0, Args::default().raw(b).i(t as i64))
    }

    fn gates_rms(&self, g: &[GateIo], z: Ptr, n: &[(Ptr, Ptr)], t: usize) -> crate::Result<bool> {
        if !self.prompt_gates(t) || g.len() != n.len() || std::env::var_os("LOKAL_GATE_RMS_OFF").is_some()
            || std::env::var_os("LOKAL_GATE_OLD").is_some() || C.hidden % 128 != 0 {
            return Ok(false);
        }
        let mut b = Vec::new();
        for field in 0..6 {
            for i in 0..3 {
                b.extend_from_slice(&g.get(i).map(|x| x[field]).unwrap_or(0).to_ne_bytes());
            }
        }
        b.extend_from_slice(&z.to_ne_bytes());
        let ng = g.len() as u32;
        self.gate_z_prompt(&b, ng, t)?;
        let live = self.hum_live();
        let mut nb = Vec::new();
        for i in 0..3 {
            nb.extend_from_slice(&n.get(i).map(|x| x.0).unwrap_or(0).to_ne_bytes());
        }
        for i in 0..3 {
            nb.extend_from_slice(&n.get(i).map(|x| x.1).unwrap_or(0).to_ne_bytes());
        }
        for i in 0..3 {
            let h = match n.get(i) {
                Some(x) => {
                    self.stale(x.1);
                    if live { self.twin(x.1, t * C.hidden * 2)? } else { 0 }
                }
                None => 0,
            };
            nb.extend_from_slice(&h.to_ne_bytes());
        }
        self.go("gate_rms", (div(t, 16), ng, 1), 512, 0, Args::default().raw(b).raw(nb).i(t as i64))?;
        Ok(true)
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
        // bf16 copies of a prompt's outputs for Humming
        let live = t >= MMA_MIN && self.hum_live();
        for i in 0..3 {
            let h = match n.get(i) {
                Some(x) => {
                    self.stale(x.2);
                    if live { self.twin(x.2, t * C.hidden * 2)? } else { 0 }
                }
                None => 0,
            };
            b.extend_from_slice(&h.to_ne_bytes());
        }
        self.go("rms3", (t as u32, n.len() as u32, 1), 768, 0, Args::default().raw(b))
    }

    fn q4seg(&self, segs: &[Seg], t: usize) -> crate::Result<()> {
        self.hview.lock().unwrap().clear();
        if t >= MMA_MIN {
            if let Some(rest) = self.q4seg_humming(segs, t)? {
                return if rest.is_empty() { Ok(()) } else { self.q4seg_own(&rest, t) };
            }
        }
        self.q4seg_own(segs, t)
    }

    fn attn_prep(&self, a: &AttnPrep, t: usize) -> crate::Result<()> {
        let mut b = attn_prep_bytes(a);
        if t >= MMA_MIN {
            // q, r, k, v from Humming's bf16 outputs when the last q4seg ran there
            let v = [self.view(a.qraw), self.view(a.rraw), self.view(a.kraw), self.view(a.vraw)];
            b.extend_from_slice(&0i32.to_ne_bytes());
            for x in v {
                b.extend_from_slice(&x.0.to_ne_bytes());
            }
            for x in v {
                b.extend_from_slice(&(x.1 as i32).to_ne_bytes());
            }
            self.go("attn_prep_par", (24 + 16, t as u32, 1), 128, 0, Args::default().raw(b).i(t as i64))?;
            self.go("conv_state_h", (div(1024, 128), 1, 1), 128, 0,
                    Args::default().p(a.kraw).p(v[2].0).i(v[2].1 as i64).p(a.ck).i(t as i64).i(1024))?;
            return self.go("conv_state_h", (div(1024, 128), 1, 1), 128, 0,
                           Args::default().p(a.vraw).p(v[3].0).i(v[3].1 as i64).p(a.cv).i(t as i64).i(1024));
        }
        self.go("attn_prep", (24 + 16, 1, 1), 128, 0, Args::default().raw(b).i(t as i64))
    }

    fn q4mv(&self, x: Ptr, ldx: usize, codes: Ptr, scale: Ptr, n: usize, k: usize, group: usize, y: Ptr, ldy: usize,
            mode: i32, cap: f32, t: usize) -> crate::Result<()> {
        // the attention output (2304 x 3072) of a prompt on Humming, its bf16 output read in place by sconv_par
        if t >= MMA_MIN && mode == 0 && group == 32 && n == 2304 && k == 3072 && ldx == k && ldy == n
            && self.q4mv_humming(x, codes, scale, n, k, y, t)? {
            return Ok(());
        }
        let rpw = if t == 1 { rows_per_warp(n) } else { 1 };
        let rows = rpw * 256 / WARP as usize;
        assert!(k % 32 == 0 && (group == 16 || group == 32));
        if t >= MMA_MIN && group == 32 && mode == 0 && k % 64 == 0 && std::env::var_os("LOKAL_DENSE_OLD").is_none() {
            if std::env::var_os("LOKAL_DENSE_MMA2").is_none() {
                let xb = self.stage(t * k * 2)?;
                self.to_p8(x, ldx, xb, k, t)?;
                if std::env::var_os("LOKAL_DENSE_HM").is_some() && k % 64 == 0 {
                    return self.go("q4mm_hm", (div(n, 256), div(t, 128), 1), 256, HMD_SMEM,
                        Args::default().p(xb).i(k as i64).p(codes).p(scale).i(n as i64).i(k as i64).p(y).i(ldy as i64).i(t as i64));
                }
                let (kn, w) = if std::env::var_os("LOKAL_DENSE_MX1").is_none() { ("q4mm_mx2", 256) } else { ("q4mm_mx", 128) };
                return self.go(kn, (div(n, w), div(t, 64), 1), 256, 0,
                    Args::default().p(xb).i(k as i64).p(codes).p(scale).i(n as i64).i(k as i64).p(y).i(ldy as i64).i(t as i64));
            }
            return self.go("q4mm2", (div(n, 128), div(t, 64), 1), 256, 0,
                Args::default().p(x).i(ldx as i64).p(codes).p(scale).i(n as i64).i(k as i64).p(y).i(ldy as i64).i(t as i64));
        }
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
             wt: Ptr, fmt: u32) -> crate::Result<()> {
        let pending = self.wsum.lock().unwrap().take();
        if let Some((py, yh, pwt, pt)) = pending {
            if py == x && pt == t && wt == 0 && dyn_ == 0 && c == C.hidden {
                self.go("sconv_ws", (div(c, 128), div(t, 32), 1), 128, 0,
                        Args::default().p(yh).p(pwt).p(w).p(state).p(out).i(t as i64).i(c as i64).i(round as i64).p(add).i(fmt as i64))?;
                return self.go("conv_state_ws", (div(c, 128), 1, 1), 128, 0,
                               Args::default().p(yh).p(pwt).p(state).i(t as i64).i(c as i64));
            }
            // not the convolution it was meant for: sum now
            self.go("moe_sum_h", (pt as u32, 1, 1), (C.hidden / 8) as u32, 0, Args::default().p(yh).p(pwt).p(py))?;
        }
        if t >= MMA_MIN && wt != 0 && c == C.hidden {
            // a prompt's experts (y8 [t, 8, H]): their weighted sum first (in parallel), then as below
            let y = self.stage(t * c * 4)?;
            self.go("moe_sum", (div(c, 256), t as u32, 1), 256, 0, Args::default().p(x).p(wt).p(y))?;
            return self.sconv(y, w, dyn_, state, out, t, c, round, add, 0, fmt);
        }
        if t >= MMA_MIN && wt == 0 {
            // x as Humming's bf16 output when the matrix before ran there
            let (xh, ld) = self.view(x);
            self.go("sconv_par", (div(c, 128), t as u32, 1), 128, 0,
                    Args::default().p(x).p(w).p(dyn_).p(state).p(out).i(t as i64).i(c as i64).i(round as i64).p(add).p(xh).i(ld as i64).i(fmt as i64))?;
            return self.go("conv_state_h", (div(c, 128), 1, 1), 128, 0,
                           Args::default().p(x).p(xh).i(ld as i64).p(state).i(t as i64).i(c as i64));
        }
        self.go("sconv", (div(c, 128), 1, 1), 128, 0,
                Args::default().p(x).p(w).p(dyn_).p(state).p(out).i(t as i64).i(c as i64).i(round as i64).p(add).p(wt).i(fmt as i64))
    }

    fn kv_store(&self, k: Ptr, v: Ptr, kc: Ptr, vc: Ptr, pos: Ptr, ring: usize, t: usize) -> crate::Result<()> {
        self.go("kv_store", (t as u32, 16, 1), WARP, 0,
                Args::default().p(k).p(v).p(kc).p(vc).p(pos).i(ring as i64).f(C.qk_clip))
    }

    fn attend(&self, q: Ptr, r: Ptr, proj: Ptr, hq: Ptr, sink_w: Ptr, gatev: Ptr, kc: Ptr, vc: Ptr, pos: Ptr,
              ring: usize, sliding: bool, out: Ptr, t: usize, kvb: usize) -> crate::Result<()> {
        // the output gate as Humming's bf16 output when the last q4seg ran there
        let (gh, gld) = if t >= MMA_MIN { self.view(gatev) } else { (0, 0) };
        if t >= MMA_MIN && std::env::var_os("LOKAL_ATTN_TILE").is_none() {
            // tensor cores (kernels.cu attend_fa: 64 tokens of one kv head per block, 12 warps); the keys of a long
            // full-attention cache split over more blocks and combined by attend_merge
            let ns: usize = std::env::var("LOKAL_ATTN_SPLIT").ok().and_then(|v| v.parse().ok())
                .unwrap_or({
                    // keys in view: the hint when given, else the whole cache
                    let k = match self.keys.load(std::sync::atomic::Ordering::Relaxed) { 0 => ring, k => k.min(ring) };
                    if !sliding && k >= 8192 { 4 } else { 1 }
                }).clamp(1, 16);
            let (kf, sm) = if std::env::var_os("LOKAL_ATTN_FA1").is_none() { ("attend_fa2", FA2_SMEM) } else { ("attend_fa", FA_SMEM) };
            // attend_fa2 reads the sink logits made beforehand by sink_lg (unless LOKAL_SINK_INLINE); the split
            // buffers come after them
            let pre = kf == "attend_fa2" && std::env::var_os("LOKAL_SINK_INLINE").is_none();
            let sb = if pre { t * ATT_NH * 4 } else { 0 };
            let rows = ns * t * ATT_NH;
            let need = sb + if ns > 1 { rows * ATT_HD * 4 + rows * 8 + t * ATT_NH * 4 } else { 0 };
            let base = if need > 0 { self.stage(need)? } else { 0 };
            let sink = if pre { base } else { 0 };
            if pre {
                self.go("sink_lg", (div(t, 8), 1, 1), (ATT_NH * 32) as u32, 0,
                        Args::default().p(hq).p(sink_w).p(sink).i(t as i64))?;
            }
            let (po, pml, psk) = if ns > 1 {
                let po = base + sb as u64;
                let pml = po + (rows * ATT_HD * 4) as u64;
                (po, pml, pml + (rows * 8) as u64)
            } else {
                (0, 0, 0)
            };
            self.go(kf, (8, div(t, 64), ns as u32), 384, sm,
                Args::default().p(q).p(r).p(proj).p(hq).p(sink_w).p(gatev).p(kc).p(vc).p(pos).i(ring as i64)
                    .i(sliding as i64).p(out).i(t as i64).i(kvb as i64).i(ns as i64).p(po).p(pml).p(psk).p(gh).i(gld as i64).p(sink)
                    .p(0).l(0))?;
            if ns > 1 {
                self.go("attend_merge", (ATT_NH as u32, t as u32, 1), ATT_HD as u32, 0,
                    Args::default().p(po).p(pml).p(psk).p(gatev).p(out).i(t as i64).i(ns as i64).i(kvb as i64).p(gh).i(gld as i64))?;
            }
        } else if t >= MMA_MIN {
            self.go("attend_tile", (24, div(t, 16), 1), 256, 36 * 1024,
                Args::default().p(q).p(r).p(proj).p(hq).p(sink_w).p(gatev).p(kc).p(vc).p(pos).i(ring as i64)
                    .i(sliding as i64).p(out).i(t as i64).i(kvb as i64))?;
        } else {
            self.go("attend", (24, t as u32, 1), 1024, 0,
                    Args::default().p(q).p(r).p(proj).p(hq).p(sink_w).p(gatev).p(kc).p(vc).p(pos).i(ring as i64)
                        .i(sliding as i64).p(out).i(kvb as i64))?;
        }
        self.kv_unrot(out, gatev, 0, kvb, t, gh, gld)
    }

    fn gate_mul(&self, o: Ptr, g: Ptr, n: usize) -> crate::Result<()> {
        self.go("gate_mul", (div(n, 256), 1, 1), 256, 0, Args::default().p(o).p(g).i(n as i64))
    }

    fn add(&self, a: Ptr, b: Ptr, out: Ptr, n: usize, round: bool) -> crate::Result<()> {
        self.go("add", (div(n, 256), 1, 1), 256, 0, Args::default().p(a).p(b).p(out).i(n as i64).i(round as i64))
    }

    fn router(&self, x: Ptr, rw: Ptr, n: usize, scores: Ptr, t: usize) -> crate::Result<()> {
        if self.prompt_rows(t) && std::env::var_os("LOKAL_ROUTER_OLD").is_none() {
            // tensor cores with bf16 inputs as the reference (LOKAL_ROUTER_F32: f32 tiles)
            if std::env::var_os("LOKAL_ROUTER_F32").is_none() {
                return self.go("router_mma", (div(n, 64), div(t, 64), 1), 128, 0,
                               Args::default().p(x).p(rw).i(n as i64).p(scores).i(t as i64));
            }
            if std::env::var_os("LOKAL_ROUTER_T64").is_none() {
                return self.go("router_t16", (div(n, 64), div(t, 16), 1), 256, 0,
                               Args::default().p(x).p(rw).i(n as i64).p(scores).i(t as i64));
            }
            return self.go("router_t", (div(n, 64), div(t, 64), 1), 256, 0,
                           Args::default().p(x).p(rw).i(n as i64).p(scores).i(t as i64));
        }
        if t >= 2 && std::env::var_os("LOKAL_GATE_B_OFF").is_none() {
            // several replies: each router row read once per 4 tokens
            return self.go("router_b", (div(n, 8), div(t, 4), 1), 256, 0,
                           Args::default().p(x).p(rw).i(n as i64).p(scores).i(t as i64));
        }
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
                   a: Ptr, ypair: Ptr, out: Ptr, t: usize, few: bool) -> crate::Result<()> {
        let c = &C;
        let rows = 256 / WARP as usize;
        self.moe_sort(idx, n, t, offs, pairs)?;
        if few && std::env::var_os("LOKAL_FEW_D").is_some() {
            self.go("moe_up_d", (div(c.inter, 2 * rows), n as u32, 1), 256, 0,
                    Args::default().p(x).p(offs).p(pairs).i(np as i64).part(p).part(e).i(c.inter as i64).f(c.gate_cap).f(c.up_cap).p(a))?;
            self.go("moe_down_d", (div(c.hidden, 8 * rows), n as u32, 1), 256, 0,
                    Args::default().p(a).p(offs).p(pairs).i(np as i64).part(p).part(e).i(c.inter as i64).p(ypair))?;
        } else if few {
            self.go("moe_up_mma16", (div(c.inter, 32), n as u32, 1), 128, 0,
                    Args::default().p(x).p(offs).p(pairs).i(np as i64).part(p).part(e).i(c.inter as i64).f(c.gate_cap).f(c.up_cap).p(a))?;
            self.go("moe_down_mma16", (div(c.hidden, 64), n as u32, 1), 128, 0,
                    Args::default().p(a).p(offs).p(pairs).i(np as i64).part(p).part(e).i(c.inter as i64).p(ypair))?;
        } else if t >= MMA_MIN && std::env::var_os("LOKAL_MOE_OLD").is_none() && std::env::var_os("LOKAL_MOE_MMA2").is_none() {
            // a prompt: weights straight to registers (kernels.cu moe_up_mx / moe_down_mx)
            // wide warps (moe_up_mx2 / moe_down_mx2) unless LOKAL_MOE_MX1
            let mx2 = std::env::var_os("LOKAL_MOE_MX1").is_none() && c.inter % 128 == 0 && c.hidden % 256 == 0;
            let (ku, kd, wu, wd) = if mx2 { ("moe_up_mx2", "moe_down_mx2", 128, 256) } else { ("moe_up_mx", "moe_down_mx", 64, 128) };
            // bf16 inputs (P8 order); the activations go to `a` as bf16 too (P8, for moe_down_mx)
            // room for a P8 and a P16 copy (asked at once: a later, larger stage() would move the buffer)
            let xb = self.stage(2 * t * c.hidden * 2)?;
            self.to_p8(x, c.hidden, xb, c.hidden, t)?;
            let tall = mx2 && out != 0 && std::env::var_os("LOKAL_YPAIR_F32").is_none() && std::env::var_os("LOKAL_MOE_TALL").is_some();
            // Humming-style tiles (moe_up_hm / moe_down_hm) unless LOKAL_MOE_MX2
            let hm = mx2 && out != 0 && std::env::var_os("LOKAL_YPAIR_F32").is_none() && std::env::var_os("LOKAL_MOE_MX2").is_none()
                && !tall && c.inter % 128 == 0 && c.hidden % 256 == 0 && c.hidden / 64 <= 36;
            // the experts' weighted sum made in the convolution that reads `out` next (sconv_ws, as for p3lb;
            // LOKAL_WSUM_OFF: moe_sum_h here)
            let ws = hm && !self.views_off.load(std::sync::atomic::Ordering::Relaxed) && std::env::var_os("LOKAL_WSUM_OFF").is_none();
            if ws {
                if let Some(yh) = self.moe_humming(x, wt, n, np, p, e, offs, pairs, a, ypair, 0, t, 0)? {
                    *self.wsum.lock().unwrap() = Some((out, yh, wt, t));
                    return Ok(());
                }
            } else if hm && self.moe_humming(x, wt, n, np, p, e, offs, pairs, a, ypair, out, t, 0)?.is_some() {
                return Ok(());
            }
            if hm {
                let sms = self.gpu.sm_count();
                // the 2-bit experts read the inputs in the P16 order (a second copy after the P8 one)
                let xb16 = xb + (t * c.hidden * 2) as u64;
                self.go("to_p16", (div(c.hidden, 4096), t as u32, 1), 256, 0,
                        Args::default().p(x).i(c.hidden as i64).p(xb16).i(c.hidden as i64))?;
                // the 3-bit experts as nibbles (cheaper to decode) unless LOKAL_P3_FILE
                let (p13, p2) = if np > 0 && std::env::var_os("LOKAL_P3_FILE").is_none() {
                    (self.p4of(p.w13, np * 2 * c.inter, c.hidden)?, self.p4of(p.w2, np * c.hidden, c.inter)?)
                } else {
                    (0, 0)
                };
                // persistent: one block per SM over the tile list
                self.go("moe_up_hm", (sms, 1, 1), 256, HM_SMEM,
                        Args::default().p(xb).p(xb16).p(offs).p(pairs).i(np as i64).part(p).part(e).i(c.inter as i64).f(c.gate_cap).f(c.up_cap).p(a).i(n as i64).p(p13))?;
                self.go("moe_down_hm", (sms, 1, 1), 256, HM_SMEM,
                        Args::default().p(a).p(offs).p(pairs).i(np as i64).part(p).part(e).i(c.inter as i64).p(ypair).i(n as i64).p(p2))?;
                return self.go("moe_sum_h", (t as u32, 1, 1), (c.hidden / 8) as u32, 0, Args::default().p(ypair).p(wt).p(out));
            }
            if !tall && !hm {
                self.go(ku, (div(c.inter, wu), n as u32, 1), 256, 0,
                        Args::default().p(xb).p(offs).p(pairs).i(np as i64).part(p).part(e).i(c.inter as i64).f(c.gate_cap).f(c.up_cap).p(a))?;
            }
            // with the sum here (out != 0): bf16 pairs and moe_sum_h
            let half = mx2 && out != 0 && std::env::var_os("LOKAL_YPAIR_F32").is_none();
            // tall warps (128 tokens per tile, moe_up_mxt / moe_down_mxt) when LOKAL_MOE_TALL
            if half && std::env::var_os("LOKAL_MOE_TALL").is_some() {
                self.go("moe_up_mxt", (div(c.inter, 64), n as u32, 1), 256, MXT_SMEM,
                        Args::default().p(xb).p(offs).p(pairs).i(np as i64).part(p).part(e).i(c.inter as i64).f(c.gate_cap).f(c.up_cap).p(a))?;
                self.go("moe_down_mxt", (div(c.hidden, 128), n as u32, 1), 256, MXT_SMEM,
                        Args::default().p(a).p(offs).p(pairs).i(np as i64).part(p).part(e).i(c.inter as i64).p(ypair))?;
                return self.go("moe_sum_h", (t as u32, 1, 1), (c.hidden / 8) as u32, 0, Args::default().p(ypair).p(wt).p(out));
            }
            let kd = if half { "moe_down_mx2h" } else { kd };
            self.go(kd, (div(c.hidden, wd), n as u32, 1), 256, 0,
                    Args::default().p(a).p(offs).p(pairs).i(np as i64).part(p).part(e).i(c.inter as i64).p(ypair))?;
            if half {
                return self.go("moe_sum_h", (t as u32, 1, 1), (c.hidden / 8) as u32, 0, Args::default().p(ypair).p(wt).p(out));
            }
        } else if t >= MMA_MIN && std::env::var_os("LOKAL_MOE_OLD").is_none() {
            // wide tiles (kernels.cu moe_up_mma2 / moe_down_mma2)
            self.go("moe_up_mma2", (div(c.inter, 64), n as u32, 1), 256, 0,
                    Args::default().p(x).p(offs).p(pairs).i(np as i64).part(p).part(e).i(c.inter as i64).f(c.gate_cap).f(c.up_cap).p(a))?;
            self.go("moe_down_mma2", (div(c.hidden, 128), n as u32, 1), 256, 0,
                    Args::default().p(a).p(offs).p(pairs).i(np as i64).part(p).part(e).i(c.inter as i64).p(ypair))?;
        } else if t >= MMA_MIN {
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
        if out == 0 {
            return Ok(());
        }
        self.go("moe_sum", (div(c.hidden, 256), t as u32, 1), 256, 0, Args::default().p(ypair).p(wt).p(out))
    }

    fn moe_p4lb(&self, x: Ptr, idx: Ptr, n: usize, np: usize, p: P4, lb: Lb, offs: Ptr, pairs: Ptr, a: Ptr, lbt: Ptr,
                lbx: Ptr, ypair: Ptr, t: usize) -> crate::Result<()> {
        let c = &C;
        let rows = 256 / WARP as usize;
        let ldt = 2 * lb.r13.max(lb.r2) as usize;
        if t <= 2 && std::env::var_os("LOKAL_P4LB_GROUPED").is_none() {
            // one reply: each token's 8 experts straight from idx
            let (tt, ni) = (t as u32, c.inter as i64);
            self.go("p4_up8", (div(c.inter, rows), 8, tt), 256, 0,
                    Args::default().p(x).p(idx).i(np as i64).raw(p4_bytes(p)).i(ni).f(c.gate_cap).f(c.up_cap).p(a))?;
            self.go("lb_v8", (div(2 * lb.r13 as usize, rows), 8, tt), 256, 0,
                    Args::default().p(x).p(idx).i(np as i64).raw(lb_bytes(lb)).i(0).i(ni).p(lbt).i(ldt as i64))?;
            self.go("lb_u13_8", (div(c.inter, rows), 8, tt), 256, 0,
                    Args::default().p(lbt).i(ldt as i64).p(idx).i(np as i64).raw(lb_bytes(lb)).i(ni).f(c.gate_cap)
                        .f(c.up_cap).p(a))?;
            self.go("p4_down8", (div(c.hidden, rows), 8, tt), 256, 0,
                    Args::default().p(a).p(idx).i(np as i64).raw(p4_bytes(p)).i(ni).p(ypair))?;
            self.go("lb_v8", (div(2 * lb.r2 as usize, rows), 8, tt), 256, 0,
                    Args::default().p(a).p(idx).i(np as i64).raw(lb_bytes(lb)).i(1).i(ni).p(lbt).i(ldt as i64))?;
            return self.go("lb_u2_8", (div(c.hidden, rows), 8, tt), 256, 0,
                           Args::default().p(lbt).i(ldt as i64).p(idx).i(np as i64).raw(lb_bytes(lb)).p(ypair));
        }
        self.moe_sort(idx, n, t, offs, pairs)?;
        if t >= MMA_MIN && std::env::var_os("LOKAL_P4LB_GROUPED").is_none() {
            // a prompt's tokens: tensor cores, the low-rank inputs scaled per column first
            let (ni, t8) = (c.inter as i64, (8 * t) as u32);
            self.go("p4_up_mma", (div(c.inter, 32), n as u32, 1), 128, 0,
                    Args::default().p(x).p(offs).p(pairs).i(np as i64).raw(p4_bytes(p)).i(ni).f(c.gate_cap).f(c.up_cap).p(a))?;
            self.go("lb_scale", (div(c.hidden, 256), 2, t8), 256, 0,
                    Args::default().p(x).p(idx).i(np as i64).raw(lb_bytes(lb)).i(0).i(ni).p(lbx))?;
            self.go("lb_v_mma", (2 * div(lb.r13 as usize, 64), n as u32, 1), 128, 0,
                    Args::default().p(lbx).p(offs).p(pairs).i(np as i64).raw(lb_bytes(lb)).i(0).i(ni).p(lbt).i(ldt as i64))?;
            self.go("lb_u13_mma", (div(c.inter, 32), n as u32, 1), 128, 0,
                    Args::default().p(lbt).i(ldt as i64).p(offs).p(pairs).i(np as i64).raw(lb_bytes(lb)).i(ni)
                        .f(c.gate_cap).f(c.up_cap).p(a))?;
            self.go("p4_down_mma", (div(c.hidden, 64), n as u32, 1), 128, 0,
                    Args::default().p(a).p(offs).p(pairs).i(np as i64).raw(p4_bytes(p)).i(ni).p(ypair))?;
            self.go("lb_scale", (div(c.inter, 256), 2, t8), 256, 0,
                    Args::default().p(a).p(idx).i(np as i64).raw(lb_bytes(lb)).i(1).i(ni).p(lbx))?;
            self.go("lb_v_mma", (2 * div(lb.r2 as usize, 64), n as u32, 1), 128, 0,
                    Args::default().p(lbx).p(offs).p(pairs).i(np as i64).raw(lb_bytes(lb)).i(1).i(ni).p(lbt).i(ldt as i64))?;
            return self.go("lb_u2_mma", (div(c.hidden, 64), n as u32, 1), 128, 0,
                           Args::default().p(lbt).i(ldt as i64).p(offs).p(pairs).i(np as i64).raw(lb_bytes(lb)).p(ypair));
        }
        self.go("p4_up_g", (div(c.inter, rows), n as u32, 1), 256, 0,
                Args::default().p(x).p(offs).p(pairs).i(np as i64).raw(p4_bytes(p)).i(c.inter as i64).f(c.gate_cap)
                    .f(c.up_cap).p(a))?;
        self.go("lb_v_g", (div(2 * lb.r13 as usize, rows), n as u32, 1), 256, (16 * c.hidden) as u32,
                Args::default().p(x).p(offs).p(pairs).i(np as i64).raw(lb_bytes(lb)).i(0).i(c.inter as i64).p(lbt)
                    .i(ldt as i64))?;
        self.go("lb_u13_g", (div(c.inter, rows), n as u32, 1), 256, (32 * lb.r13) as u32,
                Args::default().p(lbt).i(ldt as i64).p(offs).p(pairs).i(np as i64).raw(lb_bytes(lb)).i(c.inter as i64)
                    .f(c.gate_cap).f(c.up_cap).p(a))?;
        self.go("p4_down_g", (div(c.hidden, rows), n as u32, 1), 256, 0,
                Args::default().p(a).p(offs).p(pairs).i(np as i64).raw(p4_bytes(p)).i(c.inter as i64).p(ypair))?;
        self.go("lb_v_g", (div(2 * lb.r2 as usize, rows), n as u32, 1), 256, (16 * c.inter) as u32,
                Args::default().p(a).p(offs).p(pairs).i(np as i64).raw(lb_bytes(lb)).i(1).i(c.inter as i64).p(lbt)
                    .i(ldt as i64))?;
        self.go("lb_u2_g", (div(c.hidden, rows), n as u32, 1), 256, (32 * lb.r2) as u32,
                Args::default().p(lbt).i(ldt as i64).p(offs).p(pairs).i(np as i64).raw(lb_bytes(lb)).p(ypair))
    }

    fn moe_p3lb(&self, x: Ptr, idx: Ptr, n: usize, np: usize, p: Part, lb: Lb, offs: Ptr, pairs: Ptr, a: Ptr, lbt: Ptr,
                lbx: Ptr, ypair: Ptr, t: usize, batch: Option<(Ptr, Ptr)>, wt: Ptr, y: Ptr) -> crate::Result<bool> {
        let c = &C;
        let rows = 256 / WARP as usize;
        let ldt = 2 * lb.r13.max(lb.r2) as usize;
        let none = Part::default();
        let (ni, tt) = (c.inter as i64, t as u32);
        if t <= 2 && std::env::var_os("LOKAL_P4LB_GROUPED").is_none() {
            // one reply: each token's 8 experts straight from idx (moe_up / moe_down8 skip the low-rank picks); the
            // P experts on the side stream beside the low-rank ones (they touch other rows of a and ypair; L4 lb3
            // one reply 62.6 -> 64.5 tok/s)
            let par = std::env::var_os("LOKAL_MOE_PAR_OFF").is_none();
            if par {
                self.gpu.side_begin()?;
            }
            self.moe_up(x, idx, np, p, none, a, t)?;
            self.moe_down8(a, idx, np, p, none, ypair, t)?;
            if par {
                self.gpu.side_end()?;
            }
            self.go("lb_v8", (div(2 * lb.r13 as usize, rows), 8, tt), 256, 0,
                    Args::default().p(x).p(idx).i(np as i64).raw(lb_bytes(lb)).i(0).i(ni).p(lbt).i(ldt as i64))?;
            self.go("lb_u13_8", (div(c.inter, rows), 8, tt), 256, 0,
                    Args::default().p(lbt).i(ldt as i64).p(idx).i(np as i64).raw(lb_bytes(lb)).i(ni).f(c.gate_cap)
                        .f(c.up_cap).p(a))?;
            self.go("lb_v8", (div(2 * lb.r2 as usize, rows), 8, tt), 256, 0,
                    Args::default().p(a).p(idx).i(np as i64).raw(lb_bytes(lb)).i(1).i(ni).p(lbt).i(ldt as i64))?;
            self.go("lb_u2_8", (div(c.hidden, rows), 8, tt), 256, 0,
                    Args::default().p(lbt).i(ldt as i64).p(idx).i(np as i64).raw(lb_bytes(lb)).p(ypair))?;
            self.gpu.join_side()?;
            return Ok(false);
        }
        self.moe_sort(idx, n, t, offs, pairs)?;
        // verify steps (Ops::reply_rows): the LB experts of 33-96 rows on the swapped 16-token tiles (lb_*_sw2;
        // G4 lb3 --draft ms a step mx / sw2: 64 rows 27.4 / 25.6, 96 33.4 / 32.3, 128 37.7 / 38.4, 256 57.4 / 64.0).
        // Tests: LOKAL_VLB=sw1|sw2|sw4|s|m|mx|auto picks the LB kernels, LOKAL_VP=mma16 the P experts' grouped
        // tensor-core kernels (G4: slower at every size)
        let reply = self.reply.load(std::sync::atomic::Ordering::Relaxed);
        let vp16 = reply && std::env::var("LOKAL_VP").map(|v| v == "mma16").unwrap_or(false);
        let vlb = if !reply {
            None
        } else {
            match std::env::var("LOKAL_VLB").ok() {
                Some(v) if v != "auto" => Some(v),
                _ => (t > 32 && t <= 96).then(|| "sw2".to_string()),
            }
        };
        let batch = if vp16 { None } else { batch };
        // a prompt's P experts on Humming: their bf16 down rows, read by the weighted sum (moe_sum_mix) at the end
        let mut ph = None;
        // P experts over the P experts only (grid y = np): as moe_batch when writing several replies (up to 8: on the
        // side stream beside the low-rank experts, LOKAL_MOE_PAR_OFF: after; L4 lb3 +0.7% at 4 and 8, -2.5% at 32
        // where the experts already fill the memory bandwidth), else the grouped tensor-core kernels
        let par = batch.is_some() && np > 0 && t <= 8 && std::env::var_os("LOKAL_MOE_PAR_OFF").is_none();
        if par {
            self.gpu.side_begin()?;
        }
        if let Some((xh, ah)) = batch {
            if np > 0 {
                let x16 = xh + (t * c.hidden * 2) as u64;
                self.go("to_perm", (div(c.hidden, 256), tt, 1), 256, 0, Args::default().p(x).p(xh).p(x16))?;
                self.go("moe_up_few", (div(c.inter, 32), np as u32, 1), 128 * moe_kh(), self.few_smem[3],
                        Args::default().p(xh).p(x16).p(offs).p(pairs).i(np as i64).part(p).part(none).i(ni).f(c.gate_cap)
                            .f(c.up_cap).p(ah))?;
                self.go("moe_down_few", (div(c.hidden, 64), np as u32, 1), 128 * moe_kh(), self.few_smem[4],
                        Args::default().p(ah).p(offs).p(pairs).i(np as i64).part(p).part(none).i(ni).p(ypair))?;
            }
            if par {
                self.gpu.side_end()?;
            }
        } else if let Some(yh) = (np > 0 && t >= MMA_MIN && !vp16).then(|| {
            // a prompt: the P experts' GEMMs on the side stream beside the low-rank experts (LOKAL_LB_PAR=1 / 0;
            // default on sm_12x: G4 lb3 1K prompt 11.0k -> 12.0k tok/s)
            let ppar = std::env::var("LOKAL_LB_PAR").map(|v| v == "1").unwrap_or(self.gpu.cc().0 == 12);
            if ppar {
                self.gpu.side_begin()?;
            }
            let r = self.moe_humming(x, 0, np, np, p, none, offs, pairs, a, 0, 0, t, idx);
            if ppar {
                self.gpu.side_end()?;
            }
            r
        }).transpose()?.flatten()
        {
            ph = Some(yh);
        } else {
            self.go("moe_up_mma16", (div(c.inter, 32), np as u32, 1), 128, 0,
                    Args::default().p(x).p(offs).p(pairs).i(np as i64).part(p).part(none).i(ni).f(c.gate_cap).f(c.up_cap).p(a))?;
            self.go("moe_down_mma16", (div(c.hidden, 64), np as u32, 1), 128, 0,
                    Args::default().p(a).p(offs).p(pairs).i(np as i64).part(p).part(none).i(ni).p(ypair))?;
        }
        // LB experts grouped by expert on tensor cores (each expert's weights read once), the low-rank inputs scaled
        // per column first: 64-token tiles for a prompt, 16 when an expert has few of the step's tokens
        if std::env::var_os("LOKAL_LB_TILE").is_none() {
            // weights straight to registers (kernels.cu lb_v_mx, then lb_u13_mx2 / lb_u2_mx2 with warps of 32 columns;
            // m tiles without tokens skipped), bf16 inputs in the P32 order
            // at most 16 / 32 tokens per expert (t <= 16 / 32): one / two 16-row tiles per block (fewer registers, more
            // blocks per SM) unless LOKAL_LB_MT4
            let mt4 = std::env::var_os("LOKAL_LB_MT4").is_some();
            // up to 32 tokens: swapped tiles (weights 16 rows, tokens 8; kernels.cu sw_gemm1) unless LOKAL_LB_SW_OFF
            let sw = !mt4 && std::env::var_os("LOKAL_LB_SW_OFF").is_none();
            let (kv, kv2, ku13, ku2, wv, wu13, wu2) = if sw && t <= 8 {
                ("lb_v_sw1", "lb_v2_sw1", "lb_u13_sw1", "lb_u2_sw1", 128, 128, 256)
            } else if sw && t <= 16 {
                ("lb_v_sw2", "lb_v2_sw2", "lb_u13_sw2", "lb_u2_sw2", 128, 128, 256)
            } else if sw && t <= 32 {
                ("lb_v_sw4", "lb_v2_sw4", "lb_u13_sw4", "lb_u2_sw4", 128, 128, 256)
            } else if t <= 16 && !mt4 {
                ("lb_v_mx_s", "lb_v2_mx_s", "lb_u13_mx2_s", "lb_u2_mx2_s", 128, 128, 256)
            } else if t <= 32 && !mt4 {
                ("lb_v_mx_m", "lb_v2_mx_m", "lb_u13_mx2_m", "lb_u2_mx2_m", 128, 128, 256)
            } else {
                ("lb_v_mx", "lb_v2_mx", "lb_u13_mx2", "lb_u2_mx2", 128, 128, 256)
            };
            let (kv, kv2, ku13, ku2, wv, wu13, wu2) = match vlb.as_deref() {
                Some("sw1") => ("lb_v_sw1", "lb_v2_sw1", "lb_u13_sw1", "lb_u2_sw1", 128, 128, 256),
                Some("sw2") => ("lb_v_sw2", "lb_v2_sw2", "lb_u13_sw2", "lb_u2_sw2", 128, 128, 256),
                Some("sw4") => ("lb_v_sw4", "lb_v2_sw4", "lb_u13_sw4", "lb_u2_sw4", 128, 128, 256),
                Some("s") => ("lb_v_mx_s", "lb_v2_mx_s", "lb_u13_mx2_s", "lb_u2_mx2_s", 128, 128, 256),
                Some("m") => ("lb_v_mx_m", "lb_v2_mx_m", "lb_u13_mx2_m", "lb_u2_mx2_m", 128, 128, 256),
                Some("mx") => ("lb_v_mx", "lb_v2_mx", "lb_u13_mx2", "lb_u2_mx2", 128, 128, 256),
                _ => (kv, kv2, ku13, ku2, wv, wu13, wu2),
            };
            let t8 = (8 * t) as u32;
            // a prompt: each expert's 64-token tiles spread over z blocks (z, z + Z, ...) so experts with many tokens
            // do not run alone at the end of the grid (LOKAL_LB_Z, default 8; 1 = one block per expert and row range;
            // L4 lb3: 1K prompt 2,370 -> 2,515 tok/s, 4K 2,428 -> 2,587; 16 and 32 no better; sm_12x default 32: G4 lb3
            // 4K 14.9k -> 15.5k, 64 slower)
            let z0 = if self.gpu.cc().0 == 12 { 32u32 } else { 8 };
            let z = if kv == "lb_v_mx" {
                std::env::var("LOKAL_LB_Z").ok().and_then(|v| v.parse().ok()).unwrap_or(z0).clamp(1, 64).min(div(t, 64).max(1))
            } else { 1 };
            // the input scales g folded into the first products' weights (each token's row read by all its experts)
            // unless LOKAL_LB_FOLD_OFF: then lb_scale_h writes x * g per pair and path. Only for prompts and steps of
            // at most 8 tokens, on their own kernels (L4: prompts +3-4%, 8 replies +1.7%; with the g words lb_v_sw2 /
            // sw4 were 0.5-2% slower at 16-32 replies)
            let fold = lb.g13p != 0 && lb.g2p != 0 && std::env::var_os("LOKAL_LB_FOLD_OFF").is_none()
                && ((t <= 8 && kv == "lb_v_sw1") || kv == "lb_v_mx");
            let (kv, kv2) = if fold && kv == "lb_v_sw1" { ("lb_v_swf1", "lb_v2_swf1") } else { (kv, kv2) };
            let fw = if fold { 2 } else { 0 };
            if fold {
                self.go("to_p32", (div(c.hidden, 512), tt, 1), 256, 0, Args::default().p(x).i(c.hidden as i64).p(lbx))?;
            } else {
                self.go("lb_scale_h", (div(c.hidden, 512), t8, 1), 256, 0,
                        Args::default().p(x).p(idx).i(np as i64).raw(lb_bytes(lb)).i(0).i(ni).p(lbx))?;
            }
            self.go(kv, (2 * div(lb.r13 as usize, wv), n as u32, z), 256, 0,
                    Args::default().p(lbx).p(offs).p(pairs).i(np as i64).raw(lb_bytes(lb)).i(fw).i(ni).p(lbt).i(ldt as i64))?;
            // a prompt with g folded: the activations go straight to lbx as bf16 P32 rows (LOKAL_LB_PH_OFF: f32 a + to_p32)
            let ph13 = fold && ku13 == "lb_u13_mx2" && std::env::var_os("LOKAL_LB_PH_OFF").is_none();
            self.go(if ph13 { "lb_u13_mx2p" } else { ku13 }, (div(c.inter, wu13), n as u32, z), 256, 0,
                    Args::default().p(lbt).i(ldt as i64).p(offs).p(pairs).i(np as i64).raw(lb_bytes(lb)).i(ni)
                        .f(c.gate_cap).f(c.up_cap).p(if ph13 { lbx } else { a }))?;
            if fold && !ph13 {
                self.go("to_p32", (div(c.inter, 512), t8, 1), 256, 0, Args::default().p(a).i(c.inter as i64).p(lbx))?;
            } else if !fold {
                self.go("lb_scale_h", (div(c.inter, 512), t8, 1), 256, 0,
                        Args::default().p(a).p(idx).i(np as i64).raw(lb_bytes(lb)).i(1).i(ni).p(lbx))?;
            }
            self.go(kv2, (2 * div(lb.r2 as usize, wv), n as u32, z), 256, 0,
                    Args::default().p(lbx).p(offs).p(pairs).i(np as i64).raw(lb_bytes(lb)).i(1 | fw).i(ni).p(lbt).i(ldt as i64))?;
            // a prompt with P pairs on Humming: LB rows as bf16 into Humming's staged rows, then one bf16 sum
            // (moe_sum_h, same order of sums as moe_sum_mix; LOKAL_LB_YH_OFF: f32 ypair + moe_sum_mix)
            if let Some(yh) = ph.filter(|_| ku2 == "lb_u2_mx2" && std::env::var_os("LOKAL_LB_YH_OFF").is_none()) {
                self.go("lb_u2_mx2h", (div(c.hidden, wu2), n as u32, z), 256, 0,
                        Args::default().p(lbt).i(ldt as i64).p(offs).p(pairs).i(np as i64).raw(lb_bytes(lb)).p(yh))?;
                self.gpu.join_side()?;
                if self.views_off.load(std::sync::atomic::Ordering::Relaxed) || std::env::var_os("LOKAL_WSUM_OFF").is_some() {
                    self.go("moe_sum_h", (t as u32, 1, 1), (c.hidden / 8) as u32, 0, Args::default().p(yh).p(wt).p(y))?;
                } else {
                    // the sum happens in the convolution that reads y next (sconv -> sconv_ws)
                    *self.wsum.lock().unwrap() = Some((y, yh, wt, t));
                }
                return Ok(true);
            }
            self.go(ku2, (div(c.hidden, wu2), n as u32, z), 256, 0,
                    Args::default().p(lbt).i(ldt as i64).p(offs).p(pairs).i(np as i64).raw(lb_bytes(lb)).p(ypair))?;
            self.gpu.join_side()?;
            return self.p3lb_sum(ph, ypair, idx, np, wt, y, t);
        }
        // (LOKAL_LB_TILE=1: tile_gemm for a prompt, LOKAL_LB_NARROW=1: its 64-row kernels instead of the 128-row ones)
        let (kv, ku13, ku2, nb) = if batch.is_some() || t < MMA_MIN {
            ("lb_v_mma16", "lb_u13_mma16", "lb_u2_mma16", 64)
        } else if std::env::var_os("LOKAL_LB_NARROW").is_some() {
            ("lb_v_mma", "lb_u13_mma", "lb_u2_mma", 64)
        } else {
            ("lb_v_mmaw", "lb_u13_mmaw", "lb_u2_mmaw", 128)
        };
        let th = 2 * nb as u32;
        let t8 = (8 * t) as u32;
        self.go("lb_scale", (div(c.hidden, 256), 2, t8), 256, 0,
                Args::default().p(x).p(idx).i(np as i64).raw(lb_bytes(lb)).i(0).i(ni).p(lbx))?;
        self.go(kv, (2 * div(lb.r13 as usize, nb), n as u32, 1), th, 0,
                Args::default().p(lbx).p(offs).p(pairs).i(np as i64).raw(lb_bytes(lb)).i(0).i(ni).p(lbt).i(ldt as i64))?;
        self.go(ku13, (div(2 * c.inter, nb), n as u32, 1), th, 0,
                Args::default().p(lbt).i(ldt as i64).p(offs).p(pairs).i(np as i64).raw(lb_bytes(lb)).i(ni)
                    .f(c.gate_cap).f(c.up_cap).p(a))?;
        self.go("lb_scale", (div(c.inter, 256), 2, t8), 256, 0,
                Args::default().p(a).p(idx).i(np as i64).raw(lb_bytes(lb)).i(1).i(ni).p(lbx))?;
        self.go(kv, (2 * div(lb.r2 as usize, nb), n as u32, 1), th, 0,
                Args::default().p(lbx).p(offs).p(pairs).i(np as i64).raw(lb_bytes(lb)).i(1).i(ni).p(lbt).i(ldt as i64))?;
        self.go(ku2, (div(c.hidden, nb), n as u32, 1), th, 0,
                Args::default().p(lbt).i(ldt as i64).p(offs).p(pairs).i(np as i64).raw(lb_bytes(lb)).p(ypair))?;
        self.gpu.join_side()?;
        self.p3lb_sum(ph, ypair, idx, np, wt, y, t)
    }

    fn kv_copy(&self, sk: Ptr, sv: Ptr, sring: usize, dk: Ptr, dv: Ptr, dring: usize, p0: usize, n: usize, rb: usize)
               -> crate::Result<()> {
        if n == 0 {
            return Ok(());
        }
        self.go("kv_ring_copy", (n as u32, 2, 1), 256, 0,
                Args::default().p(sk).p(sv).i(sring as i64).p(dk).p(dv).i(dring as i64).i(p0 as i64).i(rb as i64))
    }

    fn argmax(&self, z: Ptr, n: usize, out: Ptr, rows: usize) -> crate::Result<()> {
        self.go("argmax", (rows as u32, 1, 1), 1024, 0, Args::default().p(z).i(n as i64).p(out))
    }

    fn q4seg_split(&self, segs: &[Seg], k: usize, part: Ptr, t: usize, xh: bool) -> crate::Result<()> {
        assert!(!segs.is_empty() && segs.len() <= 8);
        let (b, tiles) = segs_bytes(segs, 64);
        // bf16 inputs: 32 tokens per block when there are more than 16
        // (L4, lb3, power-capped: decoding each weight once for 32 tokens beats two 16-token blocks by ~2% at 32
        // replies; LOKAL_MT1=1 keeps 16)
        let two = t > 16 && std::env::var_os("LOKAL_MT1").is_none();
        let (kernel, per) = if !xh { (few_dense(), 16) } else if two { ("q4s_fewh2", 32) } else { ("q4s_fewh", 16) };
        let blocks = tiles as usize * div(t, per) as usize;
        let splits = splits(k, blocks);
        assert!(blocks <= COUNTERS && splits <= MAX_SPLITS);
        let ntot: usize = segs.iter().map(|s| s.n).sum();
        self.go(kernel, (tiles, div(t, per), splits as u32), dense_threads(), self.smem_of(kernel),
                Args::default().raw(b).i(t as i64).i(k as i64).p(part).i(ntot as i64).i(0).f(0.0).p(self.cnt))
    }

    fn q4_few(&self, seg: Seg, k: usize, group: usize, mode: i32, cap: f32, t: usize, xh: Ptr) -> crate::Result<()> {
        let mut seg = seg;
        let (kernel, per) = if group == 16 && xh != 0 && k == C.hidden {
            // the head: its input in bf16 fragment order, 32 tokens per block when there are more than 16
            self.go("to_perm4", (div(k, 256), t as u32, 1), 256, 0, Args::default().p(seg.x).p(xh))?;
            seg.x = xh;
            // (the head is large: a second 16-token block would read it twice; LOKAL_HEAD16=1 keeps 16)
            if t > 16 && std::env::var_os("LOKAL_HEAD16").is_none() { ("q4s_few16h2", 32) } else { ("q4s_few16h", 16) }
        } else if group == 16 {
            ("q4s_few16", 16)
        } else {
            (few_dense(), 16)
        };
        let (b, tiles) = segs_bytes(&[seg], 64);
        self.go(kernel, (tiles, div(t, per), 1), dense_threads(), self.smem_of(kernel),
                Args::default().raw(b).i(t as i64).i(k as i64).p(0).i(seg.n as i64).i(mode as i64).f(cap).p(self.cnt))
    }

    fn rms3h(&self, n: &[(Ptr, Ptr, Ptr, Ptr)], t: usize) -> crate::Result<()> {
        assert!(!n.is_empty() && n.len() <= 3);
        let mut b = Vec::new();
        for f in 0..4 {
            for i in 0..3 {
                let v = n.get(i).map(|x| [x.0, x.1, x.2, x.3][f]).unwrap_or(0);
                b.extend_from_slice(&v.to_ne_bytes());
            }
        }
        for x in n {
            self.stale(x.2);
        }
        self.go("rms3p", (t as u32, n.len() as u32, 1), 768, 0, Args::default().raw(b))
    }

    fn moe_batch(&self, x: Ptr, xh: Ptr, idx: Ptr, n: usize, np: usize, p: Part, e: Part, offs: Ptr, pairs: Ptr,
                 ah: Ptr, ypair: Ptr, t: usize) -> crate::Result<()> {
        let c = &C;
        let x16 = xh + (t * c.hidden * 2) as u64;
        self.moe_sort(idx, n, t, offs, pairs)?;
        self.go("to_perm", (div(c.hidden, 256), t as u32, 1), 256, 0, Args::default().p(x).p(xh).p(x16))?;
        self.go("moe_up_few", (div(c.inter, 32), n as u32, 1), 128 * moe_kh(), self.few_smem[3],
                Args::default().p(xh).p(x16).p(offs).p(pairs).i(np as i64).part(p).part(e).i(c.inter as i64).f(c.gate_cap).f(c.up_cap).p(ah))?;
        self.go("moe_down_few", (div(c.hidden, 64), n as u32, 1), 128 * moe_kh(), self.few_smem[4],
                Args::default().p(ah).p(offs).p(pairs).i(np as i64).part(p).part(e).i(c.inter as i64).p(ypair))
    }

    fn attn_prep_b(&self, a: &AttnPrep, slots: Ptr, posb: Ptr, kvs: usize, sts: usize, rows: usize, seg: Ptr, nseg: usize,
                   hist: Ptr, hstride: usize) -> crate::Result<()> {
        let y = if seg != 0 { rows.max(nseg) } else { rows };
        self.go("attn_prep_b", (24 + 16, y as u32, 1), 128, 0,
                Args::default().raw(attn_prep_bytes(a)).p(slots).p(posb).l(kvs as i64).i(sts as i64).p(seg).i(nseg as i64)
                    .i(rows as i64).p(hist).l(hstride as i64))
    }

    fn attend_b(&self, q: Ptr, r: Ptr, proj: Ptr, hq: Ptr, sink_w: Ptr, gatev: Ptr, kc: Ptr, vc: Ptr, slots: Ptr,
                posb: Ptr, kvs: usize, ring: usize, sliding: bool, out: Ptr, outh: Ptr, rows: usize, kvb: usize,
                far: usize) -> crate::Result<()> {
        // long conversations, full-attention layers: the far keys split over blocks so that ~2 waves fill the GPU
        // (one block per key/value head and row alone leaves most of it idle), attend_g adds the splits in
        let ns = if far > 0 && !sliding && rows % far == 0 {
            let groups = rows / far;
            (2 * self.gpu.sm_count() as usize / (8 * groups)).min(32).min(FAR_ROWS / rows)
        } else {
            0
        };
        if ns >= 2 {
            self.go("attend_far", (8, (rows / far) as u32, ns as u32), 256, 0,
                    Args::default().p(q).p(kc).p(vc).p(slots).p(posb).l(kvs as i64).i(ring as i64).i(far as i64)
                        .p(self.far).i(kvb as i64))?;
        }
        // several conversations: one block per key/value head and row (LOKAL_ATTN_OLD=1: per query head)
        // from 4 rows (L4, power-capped: reading each key/value head once beats the per-head blocks by 2-3% at 4 and
        // 8 replies; LOKAL_ATTN_G_MIN sets the threshold)
        let g_min = std::env::var("LOKAL_ATTN_G_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(4usize);
        if ns >= 2 || (rows >= g_min && std::env::var_os("LOKAL_ATTN_OLD").is_none()) {
            let (fp, fr, fnn) = if ns >= 2 { (self.far, far, ns) } else { (0, 1, 0) };
            self.go("attend_g", (8, rows as u32, 1), 256, 0,
                    Args::default().p(q).p(r).p(proj).p(hq).p(sink_w).p(gatev).p(kc).p(vc).p(slots).p(posb)
                        .l(kvs as i64).i(ring as i64).i(sliding as i64).p(out).p(outh).i(kvb as i64)
                        .p(fp).i(fr as i64).i(fnn as i64))?;
        } else {
            let threads = if rows <= 4 { 1024 } else { 256 };
            self.go("attend_b", (24, rows as u32, 1), threads, 0,
                    Args::default().p(q).p(r).p(proj).p(hq).p(sink_w).p(gatev).p(kc).p(vc).p(slots).p(posb).l(kvs as i64)
                        .i(ring as i64).i(sliding as i64).p(out).p(outh).i(kvb as i64))?;
        }
        self.kv_unrot(out, gatev, outh, kvb, rows, 0, 0)
    }

    fn attend_conv(&self, q: Ptr, r: Ptr, proj: Ptr, hq: Ptr, sink_w: Ptr, gatev: Ptr, kc: Ptr, vc: Ptr, slots: Ptr,
                   posb: Ptr, kvs: usize, ring: usize, sliding: bool, out: Ptr, outh: Ptr, convs: usize, per: usize,
                   kvb: usize) -> crate::Result<()> {
        // speculative verify: attend_fa2 with one block per (key/value head, conversation, split): the tile of keys
        // read once for the conversation's rows and the 3 query heads, on tensor cores; the keys split so that ~2
        // waves fill the GPU (long conversations: each split a range of them). Buffers in self.far (fixed: graphs).
        let t = convs * per;
        assert!(per <= 64);
        // attend_fv (16 rows a block, ~40 KB: 3 blocks an SM) for 8+ conversations of up to 16 rows (LOKAL_VATT2=0:
        // never). Fewer conversations keep attend_fa2: G4 4 conversations even, 1 at 73K tokens 176 vs 172 tok/s.
        let fv = per <= 16 && convs >= 8 && vatt2_on();
        let run = |fv: bool| self.attend_conv_k(fv, q, r, proj, hq, sink_w, gatev, kc, vc, slots, posb, kvs, ring, sliding, out,
                                                convs, per, kvb);
        if fv && std::env::var_os("LOKAL_VATT2_CHECK").is_some() {
            // test (with LOKAL_NO_GRAPH): attend_fv's outputs against attend_fa2's
            use crate::backend::Device;
            let get = || -> crate::Result<Vec<f32>> {
                let mut b = vec![0u8; t * ATT_NH * ATT_HD * 4];
                self.gpu.read(out, &mut b)?;
                Ok(b.chunks(4).map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]])).collect())
            };
            run(true)?;
            let a = get()?;
            run(false)?;
            let r = get()?;
            let (mut dmax, mut rmax) = (0f32, 0f32);
            for (x, y) in a.iter().zip(&r) {
                dmax = dmax.max((x - y).abs());
                rmax = rmax.max(y.abs());
            }
            eprintln!("attend_fv check convs {convs} per {per} sliding {sliding} kvb {kvb}: max |diff| {dmax:.3e} max |ref| {rmax:.3e}");
        } else {
            run(fv)?;
        }
        if kvb < 16 {
            self.kv_unrot(out, gatev, outh, kvb, t, 0, 0)
        } else if outh != 0 {
            self.go("att_h", (ATT_NH as u32, t as u32, 1), ATT_HD as u32, 0, Args::default().p(out).p(outh))
        } else {
            Ok(())
        }
    }


    fn sconv_b(&self, x: Ptr, w: Ptr, state: Ptr, slots: Ptr, sts: usize, out: Ptr, rows: usize, c: usize, round: bool,
               add: Ptr, wt: Ptr, fmt: u32, seg: Ptr, nseg: usize, hist: Ptr) -> crate::Result<()> {
        let y = if seg != 0 { nseg } else { rows };
        self.go("sconv_b", (div(c, 128), y as u32, 1), 128, 0,
                Args::default().p(x).p(w).p(state).p(slots).i(sts as i64).p(out).i(c as i64).i(round as i64).p(add).p(wt).i(fmt as i64)
                    .p(seg).i(nseg as i64).p(hist))
    }

    fn conv_commit(&self, tab: Ptr, ntab: usize, slots: Ptr, keep: Ptr, nseg: usize) -> crate::Result<()> {
        self.go("conv_commit", (div(2304, 128), nseg as u32, ntab as u32), 128, 0, Args::default().p(tab).p(slots).p(keep))
    }

    fn df_mm(&self, x: Ptr, xbf: bool, ldx: usize, w: Ptr, n: usize, k: usize, y: Ptr, ldy: usize, t: usize, part: Ptr)
             -> crate::Result<()> {
        assert!(k % 256 == 0);
        if t >= df_mmt_min() {
            // tensor cores (df_mmt): 64 x 128 tiles, K split while the tiles give fewer than ~300 blocks
            let blocks = n.div_ceil(128) * t.div_ceil(64);
            let mut ks = if blocks >= 300 || part == 0 { 1 } else { 300usize.div_ceil(blocks).min(k / 128).min(8) };
            while ks > 1 && ks * t * n > DF_PART {
                ks -= 1;
            }
            self.go("df_mmt", (div(n, 128), div(t, 64), ks as u32), 256, 0,
                    Args::default().p(x).i(xbf as i64).i(ldx as i64).p(w).i(n as i64).i(k as i64).p(y).i(ldy as i64).i(t as i64).p(part))?;
            if ks > 1 {
                self.go("df_mmr", (div(n * t, 256), 1, 1), 256, 0,
                        Args::default().p(part).i(ks as i64).i(n as i64).i(t as i64).p(y).i(ldy as i64))?;
            }
            if std::env::var_os("LOKAL_DFMMA_CHECK").is_some() {
                // test (with LOKAL_NO_GRAPH): df_mmt's outputs against df_mm's
                use crate::backend::Device;
                let get = |v: &mut Vec<f32>| -> crate::Result<()> {
                    let mut b = vec![0u8; t * ldy * 4];
                    self.gpu.read(y, &mut b)?;
                    *v = b.chunks(4).map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]])).collect();
                    Ok(())
                };
                let (mut a, mut r) = (Vec::new(), Vec::new());
                get(&mut a)?;
                self.df_mm_fma(x, xbf, ldx, w, n, k, y, ldy, t, part)?;
                get(&mut r)?;
                let (mut dmax, mut rmax, mut off) = (0f32, 0f32, 0usize);
                for i in 0..t {
                    for j in 0..n {
                        let (p, q) = (a[i * ldy + j], r[i * ldy + j]);
                        let d = (p - q).abs();
                        dmax = dmax.max(d);
                        rmax = rmax.max(q.abs());
                        if d > q.abs() * 0.0079 + 1e-6 {
                            off += 1;
                        }
                    }
                }
                eprintln!("df_mmt check t {t} n {n} k {k} ks {ks}: max |diff| {dmax:.3e} max |ref| {rmax:.3e}, over 1 bf16 ulp {off} of {}", t * n);
            }
            return Ok(());
        }
        self.df_mm_fma(x, xbf, ldx, w, n, k, y, ldy, t, part)
    }

    fn df_rms(&self, x: Ptr, res: Ptr, w: Ptr, out: Ptr, t: usize, add: bool) -> crate::Result<()> {
        self.go("df_rms", (t as u32, 1, 1), 256, 0, Args::default().p(x).p(res).p(w).p(out).i(add as i64))
    }

    fn df_conv(&self, x: Ptr, coef: Ptr, side: usize, base: Ptr, out: Ptr, t: usize) -> crate::Result<()> {
        self.go("df_conv", (2304 / 256, t as u32, 1), 256, 0, Args::default().p(x).p(coef).i(side as i64).p(base).p(out))
    }

    fn df_qk(&self, q: Ptr, k: Ptr, qn: Ptr, kn: Ptr, pos: Ptr, t: usize) -> crate::Result<()> {
        self.go("df_qk", (t as u32, 40, 1), 128, 0, Args::default().p(q).p(k).p(qn).p(kn).p(pos))
    }

    fn df_kv_put(&self, k: Ptr, v: Ptr, rk: Ptr, rv: Ptr, slots: Ptr, pos: Ptr, layer: usize, ring: usize, t: usize)
                 -> crate::Result<()> {
        self.go("df_kv_put", (t as u32, 1, 1), 256, 0,
                Args::default().p(k).p(v).p(rk).p(rv).p(slots).p(pos).i(layer as i64).i(ring as i64))
    }

    fn df_attend(&self, q: Ptr, kb: Ptr, vb: Ptr, rk: Ptr, rv: Ptr, bslot: Ptr, bpos: Ptr, layer: usize, ring: usize,
                 out: Ptr, blocks: usize) -> crate::Result<()> {
        self.go("df_attend", (blocks as u32, 32, 1), 8 * 4 * WARP, 0,
                Args::default().p(q).p(kb).p(vb).p(rk).p(rv).p(bslot).p(bpos).i(layer as i64).i(ring as i64).p(out))
    }

    fn df_swiglu(&self, g: Ptr, u: Ptr, out: Ptr, n: usize) -> crate::Result<()> {
        self.go("df_swiglu", (div(n, 256), 1, 1), 256, 0, Args::default().p(g).p(u).p(out).l(n as i64))
    }

    fn df_top16(&self, z: Ptr, ld: usize, v: usize, ids: Ptr, vals: Ptr, part: Ptr, rows: usize) -> crate::Result<()> {
        // chunks of each row: ~2048 blocks in all (32 at most: the part buffer; each block's 16 merge rounds cost more
        // than its reads, so many rows take fewer, longer chunks; LOKAL_TOP_NCH forces a count)
        let nch = std::env::var("LOKAL_TOP_NCH").ok().and_then(|x| x.parse().ok()).unwrap_or((2048 / rows.max(1)).clamp(4, 32))
            .clamp(1, 32);
        let (pi, pv) = (part, part + (rows * nch * 16 * 4) as u64);
        self.go("df_top16", (rows as u32, nch as u32, 1), 256, 0, Args::default().p(z).i(ld as i64).i(v as i64).p(pi).p(pv))?;
        self.go("df_top16m", (rows as u32, 1, 1), 256, 0, Args::default().p(pi).p(pv).i((nch * 16) as i64).p(ids).p(vals))
    }

    fn df_sel(&self, z: Ptr, cand: Ptr, vals: Ptr, anchor: Ptr, pcb: Ptr, scb: Ptr, s: Ptr, blocks: usize) -> crate::Result<()> {
        self.go("df_sel", ((blocks * 7) as u32, 1, 1), 256, 0, Args::default().p(z).p(cand).p(vals).p(anchor).p(pcb).p(scb).p(s))
    }

    fn df_lse(&self, z: Ptr, ld: usize, v: usize, temps: Ptr, out: Ptr, rows: usize) -> crate::Result<()> {
        self.go("df_lse", (rows as u32, 1, 1), 1024, 0, Args::default().p(z).i(ld as i64).i(v as i64).p(temps).p(out))
    }

    fn df_gather(&self, z: Ptr, ld: usize, idx: Ptr, out: Ptr, n: usize) -> crate::Result<()> {
        self.go("df_gather", (div(n, 256), 1, 1), 256, 0, Args::default().p(z).i(ld as i64).p(idx).p(out).i(n as i64))
    }

    fn df_sample(&self, z: Ptr, ld: usize, v: usize, ex: Ptr, par: Ptr, out: Ptr, n: usize) -> crate::Result<()> {
        self.go("df_sample", (n as u32, 1, 1), 1024, 0, Args::default().p(z).i(ld as i64).i(v as i64).p(ex).p(par).p(out))
    }

    fn df_feat(&self, src: Ptr, f32src: bool, dst: Ptr, which: usize, t: usize) -> crate::Result<()> {
        self.go("df_feat", (2304 / 256, t as u32, 1), 256, 0, Args::default().p(src).i(f32src as i64).p(dst).i(which as i64))
    }

    fn df_rows(&self, src: Ptr, w: usize, idx: Ptr, dst: Ptr, n: usize) -> crate::Result<()> {
        self.go("df_rows", (div(w, 256), n as u32, 1), 256, 0, Args::default().p(src).i(w as i64).p(idx).p(dst))
    }

    fn layer_norm(&self, x: Ptr, w: Ptr, b: Ptr, out: Ptr, t: usize, c: usize, eps: f32) -> crate::Result<()> {
        self.go("vis_ln", (t as u32, 1, 1), 256, 0, Args::default().p(x).p(w).p(b).p(out).i(c as i64).f(eps))
    }

    fn bias_gelu(&self, y: Ptr, b: Ptr, n: usize, t: usize, gelu: bool) -> crate::Result<()> {
        self.go("vis_bias", (div(n * t, 256), 1, 1), 256, 0,
                Args::default().p(y).p(b).i(n as i64).i((n * t) as i64).i(gelu as i64))
    }

    fn rope2d(&self, qkv: Ptr, cs: Ptr, t: usize) -> crate::Result<()> {
        self.go("vis_rope", (t as u32, 1, 1), 512, 0, Args::default().p(qkv).p(cs))
    }

    fn vis_attend(&self, qkv: Ptr, out: Ptr, t: usize) -> crate::Result<()> {
        // a query per warp, 16 per block, for each of the 16 heads
        self.go("vis_attend", (div(t, 16), 16, 1), 512, 0, Args::default().p(qkv).p(out).i(t as i64))
    }

    fn scaled_resid(&self, h: Ptr, u: Ptr, gamma: Ptr, w: Ptr, b: Ptr, normed: Ptr, t: usize, c: usize, eps: f32)
                    -> crate::Result<()> {
        self.go("vis_resid", (t as u32, 1, 1), 256, 0,
                Args::default().p(h).p(u).p(gamma).p(w).p(b).p(normed).i(c as i64).f(eps))
    }

    fn merge2x2(&self, x: Ptr, out: Ptr, rows: usize, cols: usize, c: usize) -> crate::Result<()> {
        self.go("vis_merge", ((rows * cols) as u32, 4, 1), 256, 0, Args::default().p(x).p(out).i(cols as i64).i(c as i64))
    }
}
