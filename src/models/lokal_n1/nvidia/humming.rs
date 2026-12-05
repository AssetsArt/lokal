//! Experts of a prompt on Humming's indexed MoE GEMM (vLLM's kernel; third_party/humming, Apache-2.0, v0.1.20,
//! commit 0832818, sources as Humming's JIT generated them for an L4). Needs sm_89 or sm_12x and a CUDA toolkit include folder
//! (cuda_bf16.h, cccl); anything missing leaves lokal's own kernels in charge.

use crate::backend::cuda::{Args, Cuda, Kernels};
use crate::backend::Ptr;

include!(concat!(env!("OUT_DIR"), "/humming_headers.rs"));

fn gen(name: &str) -> &'static str {
    GEN.iter().find(|g| g.0 == name).map(|g| g.1).unwrap_or("")
}

/// A CUDA include folder with cuda_bf16.h: LOKAL_CUDA_INCLUDE, $CUDA_HOME/include, $CUDA_PATH/include, /usr/local/cuda/include.
fn cuda_include() -> Option<String> {
    let mut c: Vec<String> = Vec::new();
    if let Ok(v) = std::env::var("LOKAL_CUDA_INCLUDE") {
        c.push(v);
    }
    for k in ["CUDA_HOME", "CUDA_PATH"] {
        if let Ok(v) = std::env::var(k) {
            c.push(format!("{v}/include"));
        }
    }
    c.push("/usr/local/cuda/include".into());
    c.into_iter().find(|d| std::path::Path::new(d).join("cuda_bf16.h").exists())
}

pub struct Humming {
    pub up2: Kernels,
    pub up3: Kernels,
    pub dn2: Kernels,
    pub dn3: Kernels,
    pub rp2: Kernels,
    pub rp3: Kernels,
    pub rp4: Kernels,
    /// the expert GEMMs with 96 or 64 block rows by (up, bits, rows), compiled on first use, with their shared memory
    moe_bm: std::sync::Mutex<std::collections::HashMap<(bool, u32, usize), (Kernels, u32)>>,
    /// dense 4-bit GEMMs (group 32) by (N, K), compiled on first use, with their dynamic shared memory
    dense: std::sync::Mutex<std::collections::HashMap<(usize, usize), (Kernels, u32)>>,
    inc: String,
    /// dynamic shared memory of the GEMMs (their SMEM_SIZE)
    pub smem: u32,
    pub sms: u32,
    /// the GEMMs' lock buffer (unused without Stream-K)
    pub locks: Ptr,
    /// the GEMMs built with PDL (hum_pdl_on)
    pdl: bool,
}

impl Humming {
    pub fn new(gpu: &Cuda) -> Option<Self> {
        if std::env::var("LOKAL_HUMMING").ok().as_deref() == Some("0") || !matches!(gpu.cc(), (8, 9) | (12, _)) {
            if std::env::var_os("LOKAL_HUMMING_LOG").is_some() { eprintln!("lokal: Humming off (cc {:?})", gpu.cc()); }
            return None;
        }
        let Some(inc) = cuda_include() else {
            eprintln!("lokal: Humming kernels unavailable, using lokal's own (no CUDA include folder with cuda_bf16.h; set LOKAL_CUDA_INCLUDE)");
            return None;
        };
        match Self::build(gpu, &inc) {
            Ok(h) => {
                if std::env::var_os("LOKAL_HUMMING_LOG").is_some() { eprintln!("lokal: Humming on (smem {}, {} SMs)", h.smem, h.sms); }
                Some(h)
            }
            Err(e) => {
                if std::env::var_os("LOKAL_HUMMING_LOG").is_some() { eprintln!("lokal: Humming build failed:\n{e}"); }
                eprintln!("lokal: Humming kernels unavailable, using lokal's own ({})", e.to_string().lines().next().unwrap_or(""));
                None
            }
        }
    }

    fn build(gpu: &Cuda, inc: &str) -> crate::Result<Self> {
        use crate::backend::Device;
        let one = |name: &str, key: &'static str| compile(gpu, inc, name, key, None);
        let (up2, s1) = one("moe_k2304_u2", "up")?;
        let (up3, s2) = one("moe_k2304_u3", "up")?;
        let (dn2, s3) = one("moe_k1152_u2", "dn")?;
        let (dn3, s4) = one("moe_k1152_u3", "dn")?;
        let (rp2, _) = one("repack_u2", "rp")?;
        let (rp3, _) = one("repack_u3", "rp")?;
        let (rp4, _) = one("repack_u4", "rp")?;
        let smem = [s1, s2, s3, s4].iter().map(|s| s.unwrap_or(0)).max().unwrap_or(0);
        if smem == 0 {
            return Err("no SMEM_SIZE in the Humming modules".into());
        }
        for (ks, k) in [(&up2, "up"), (&up3, "up"), (&dn2, "dn"), (&dn3, "dn")] {
            gpu.set_smem(ks, k, smem)?;
        }
        let locks = gpu.alloc(2048 * 4)?;
        gpu.zero(locks, 2048 * 4)?;
        Ok(Self { up2, up3, dn2, dn3, rp2, rp3, rp4, moe_bm: Default::default(), dense: Default::default(), inc: inc.to_string(), smem, sms: gpu.sm_count(), locks, pdl: hum_pdl_on(gpu) })
    }

    /// The indexed GEMM: C rows (pair ids) = A rows (id / top_k) . W(expert)^T for the part's sorted ids, padded to
    /// `bm`-row blocks (128, or 96 / 64: the same kernel with fewer block rows, made from the 128-row source).
    /// `early`: the GEMM may start while the kernel before it ends (its expert tables, read before the GEMM waits, were
    /// written earlier than that kernel).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm(&self, gpu: &Cuda, up: bool, bits: u32, a: Ptr, w: Ptr, c: Ptr, scales: Ptr, sorted: Ptr, eids: Ptr,
                ntp: Ptr, shape_m: usize, top_k: usize, bm: usize, early: bool) -> crate::Result<()> {
        let k = if up { "up" } else { "dn" };
        let args = Args::default().p(a).p(w).p(c).p(0).p(0).p(scales).p(0).p(0).p(0).p(sorted).p(eids).p(ntp).p(0).p(0)
            .p(self.locks).i(shape_m as i64).i(top_k as i64).i(0);
        if bm == 128 {
            let ks = match (up, bits) { (true, 2) => &self.up2, (true, _) => &self.up3, (false, 2) => &self.dn2, (false, _) => &self.dn3 };
            return self.go(gpu, ks, k, self.smem, args, early);
        }
        let mut map = self.moe_bm.lock().unwrap();
        let key = (up, if bits == 2 { 2 } else { 3 }, bm);
        if !map.contains_key(&key) {
            let name = format!("moe_k{}_u{}", if up { 2304 } else { 1152 }, key.1);
            let (ks, sm) = compile_rows(gpu, &self.inc, &name, k, bm)?;
            let sm = sm.ok_or("no SMEM_SIZE in a Humming MoE module")?;
            gpu.set_smem(&ks, k, sm)?;
            map.insert(key, (ks, sm));
        }
        let (ks, sm) = &map[&key];
        self.go(gpu, ks, k, *sm, args, early)
    }

    /// The dense GEMM C [M, N] (bf16) = A [M, K] (bf16) . W^T for 4-bit W (group 32) in Humming's layout:
    /// N a multiple of 256 with K 2304 (any such N) or N 2304 with K 3072.
    #[allow(clippy::too_many_arguments)]
    pub fn dense_gemm(&self, gpu: &Cuda, nn: usize, kk: usize, a: Ptr, w: Ptr, c: Ptr, scales: Ptr, m: usize) -> crate::Result<()> {
        let mut map = self.dense.lock().unwrap();
        if !map.contains_key(&(nn, kk)) {
            let name = match kk { 2304 => "dense_k2304", 3072 if nn == 2304 => "dense_k3072", _ => return Err(format!("no Humming dense GEMM for K {kk}").into()) };
            let (ks, sm) = compile(gpu, &self.inc, name, "d", Some(nn))?;
            let sm = sm.ok_or("no SMEM_SIZE in a Humming dense module")?;
            gpu.set_smem(&ks, "d", sm)?;
            map.insert((nn, kk), (ks, sm));
        }
        let (ks, sm) = &map[&(nn, kk)];
        let args = Args::default().p(a).p(w).p(c).p(0).p(0).p(scales).p(0).p(0).p(0).p(0).p(0).p(0).p(0).p(0)
            .p(self.locks).i(m as i64).i(1).i(0);
        self.go(gpu, ks, "d", *sm, args, true)
    }

    /// One persistent GEMM launch (a block per SM), PDL-chained when the sources have PDL.
    fn go(&self, gpu: &Cuda, ks: &Kernels, k: &'static str, smem: u32, args: Args, early: bool) -> crate::Result<()> {
        if self.pdl {
            let early = early && std::env::var_os("LOKAL_HUM_EARLY_OFF").is_none();
            gpu.launch_pdl_chain(ks, k, (self.sms, 1, 1), 256, smem, args, early)
        } else {
            gpu.launch_with(ks, k, (self.sms, 1, 1), 256, smem, args, false)
        }
    }

    /// Humming's repack of packed codes [n, N, K bits / 8] into its layout (same size).
    pub fn repack(&self, gpu: &Cuda, bits: u32, src: Ptr, dst: Ptr, n: usize, nn: usize, kk: usize) -> crate::Result<()> {
        let ks = match bits { 2 => &self.rp2, 3 => &self.rp3, _ => &self.rp4 };
        let args = Args::default().p(src).p(dst).p(0).i(nn as i64).i(kk as i64).i(nn as i64).i(kk as i64).i(3);
        gpu.launch_with(ks, "rp", ((nn / 64) as u32, (kk / 64) as u32, n as u32), 32, 0, args, false)
    }
}

/// A generated 128-row MoE source with `bm` block rows (warps of bm / 2 rows): the only lines Humming's generator
/// changes between these tunings (compared with the vLLM fork's JIT cache on an L4).
fn compile_rows(gpu: &Cuda, inc: &str, name: &str, key: &'static str, bm: usize) -> crate::Result<(Kernels, Option<u32>)> {
    let one = |s: &str, from: &str, to: &str| -> crate::Result<String> {
        if s.matches(from).count() != 1 {
            return Err(format!("{name}: '{from}' is not in the source once").into());
        }
        Ok(s.replacen(from, to, 1))
    };
    let wm = bm / 2;
    let mut src = gen(&format!("{name}.cu")).to_string();
    src = one(&src, "#define HUMMING_BLOCK_SHAPE_M 128", &format!("#define HUMMING_BLOCK_SHAPE_M {bm}"))?;
    src = one(&src, "Shape<128, 256, 64>,\n    Shape<64, 64, 64>,", &format!("Shape<{bm}, 256, 64>,\n    Shape<{wm}, 64, 64>,"))?;
    src = one(&src, "BLOCK_SHAPE_M = 128;", &format!("BLOCK_SHAPE_M = {bm};"))?;
    src = one(&src, "WARP_SHAPE_M = 64;", &format!("WARP_SHAPE_M = {wm};"))?;
    let expr = one(gen(&format!("{name}.expr")).trim(), "Shape<128, 256, 64>, Shape<64, 64, 64>", &format!("Shape<{bm}, 256, 64>, Shape<{wm}, 64, 64>"))?;
    let (src, expr) = tune(src, expr, false, hum_pdl_on(gpu), gpu.cc());
    let opts = flags(gpu, inc, name);
    gpu.kernels_named(&format!("humming-{name}-m{bm}"), &src, &opts, HEADERS, &[(key, &expr)], 0)
}

/// A generated source with Humming's PDL on.
fn hum_pdl(src: String) -> String {
    src.lines().map(|l| match l {
        "#define HUMMING_USE_PDL 0" => "#define HUMMING_USE_PDL 1",
        "  static constexpr auto kUsePdl = false;" => "  static constexpr auto kUsePdl = true;",
        "extern \"C\" __constant__ uint32_t USE_PDL = 0;" => "extern \"C\" __constant__ uint32_t USE_PDL = 1;",
        l => l,
    }).collect::<Vec<_>>().join("\n") + "\n"
}

/// PDL in the GEMMs: they release the kernel after them early, so its blocks fill the SMs the GEMM's last tiles leave
/// idle (as vLLM runs Humming on sm_90+). The GEMMs themselves start only after the kernel before them (their scheduler
/// reads the expert tables before griddepcontrol.wait). LOKAL_HUM_PDL=0: off.
fn hum_pdl_on(gpu: &Cuda) -> bool {
    gpu.pdl_ok() && std::env::var("LOKAL_HUM_PDL").map(|v| v != "0").unwrap_or(true)
}

/// The tuning of a generated source (made for the L4) on this GPU: LOKAL_HUM_STAGES / LOKAL_HUM_DSTAGES (MoE / dense
/// pipeline stages) and LOKAL_HUM_WN / LOKAL_HUM_DWN (warp N, the warp then covering the block's M, as Humming tunes
/// sm_120; 0 keeps the source's warps). Defaults: the L4 sources as they are; sm_12x MoE 4 stages, warp N 32, dense
/// warp N 32 (G4 4K prompt ~19.0k -> 19.6k tok/s; dense with 4 stages does not fit its shared memory).
fn tune(src: String, expr: String, dense: bool, pdl: bool, cc: (i32, i32)) -> (String, String) {
    let var = |m: &str, d: &str| std::env::var(if dense { d } else { m }).ok().and_then(|v| v.parse::<u32>().ok());
    let g12 = cc.0 == 12;
    let stages = var("LOKAL_HUM_STAGES", "LOKAL_HUM_DSTAGES").or(if g12 && !dense { Some(4) } else { None });
    let wn = var("LOKAL_HUM_WN", "LOKAL_HUM_DWN").or(if g12 { Some(32) } else { None }).filter(|&n| n > 0);
    let src = if pdl { hum_pdl(src) } else { src };
    if stages.is_none() && wn.is_none() {
        return (src, expr);
    }
    let num = |l: &str| l.trim_end_matches(|c: char| c == ';' || c == 'u').rsplit(' ').next().and_then(|v| v.trim_end_matches('u').parse::<u32>().ok());
    let get = |key: &str| src.lines().find(|l| l.contains(key)).and_then(num);
    let (bm, wm0, wn0) = (get("uint32_t BLOCK_SHAPE_M = "), get("uint32_t WARP_SHAPE_M = "), get("uint32_t WARP_SHAPE_N = "));
    let wk = get("uint32_t WARP_SHAPE_K = ").unwrap_or(64);
    let mut out: Vec<String> = Vec::new();
    for l in src.lines() {
        let mut l = l.to_string();
        if let Some(st) = stages {
            for k in ["#define HUMMING_NUM_STAGES ", "#define HUMMING_PRODUCER_STAGE_UNROLL ", "#define HUMMING_CONSUMER_STAGE_UNROLL "] {
                if l.starts_with(k) { l = format!("{k}{st}"); }
            }
            for k in ["  static constexpr auto kNumStages = ", "  static constexpr auto kProducerStageUnroll = ", "  static constexpr auto kConsumerStageUnroll = "] {
                if l.starts_with(k) { l = format!("{k}{st}u;"); }
            }
            for k in ["extern \"C\" __constant__ uint32_t NUM_STAGES = ", "extern \"C\" __constant__ uint32_t PRODUCER_STAGE_UNROLL = ", "extern \"C\" __constant__ uint32_t CONSUMER_STAGE_UNROLL = "] {
                if l.starts_with(k) { l = format!("{k}{st};"); }
            }
        }
        if let (Some(n), Some(bm), Some(wm0), Some(wn0)) = (wn, bm, wm0, wn0) {
            if l.trim() == format!("Shape<{wm0}, {wn0}, {wk}>,") { l = format!("    Shape<{bm}, {n}, {wk}>,"); }
            if l.starts_with("extern \"C\" __constant__ uint32_t WARP_SHAPE_M = ") { l = format!("extern \"C\" __constant__ uint32_t WARP_SHAPE_M = {bm};"); }
            if l.starts_with("extern \"C\" __constant__ uint32_t WARP_SHAPE_N = ") { l = format!("extern \"C\" __constant__ uint32_t WARP_SHAPE_N = {n};"); }
        }
        out.push(l);
    }
    let mut expr = expr;
    if let (Some(n), Some(bm), Some(wm0), Some(wn0)) = (wn, bm, wm0, wn0) {
        expr = expr.replacen(&format!("Shape<{wm0}, {wn0}, {wk}>, Shape<0"), &format!("Shape<{bm}, {n}, {wk}>, Shape<0"), 1);
    }
    (out.join("\n") + "\n", expr)
}

/// The generated module's NVRTC options for this GPU: the L4's flags with this GPU's architecture (sm_120 runs the
/// same mma.sync code; the source's SM version only steers Stream-K and atomics, neither used here) and the include folders.
fn flags(gpu: &Cuda, inc: &str, name: &str) -> Vec<String> {
    let (ma, mi) = gpu.cc();
    let mut opts: Vec<String> = gen(&format!("{name}.flags")).lines()
        .filter(|l| !l.starts_with("-I") && *l != "-no-cache" && !l.trim().is_empty())
        .map(|l| if l.starts_with("--gpu-architecture=") { format!("--gpu-architecture=sm_{ma}{mi}") } else { l.to_string() })
        .collect();
    opts.push(format!("-I{inc}"));
    let cccl = format!("{inc}/cccl");
    if std::path::Path::new(&cccl).exists() {
        opts.push(format!("-I{cccl}"));
    }
    opts
}

/// One generated Humming source (third_party/humming/gen/NAME.{cu,expr,flags}) built by NVRTC, its kernel under `key`;
/// `n` fills the @N@ of a dense template.
fn compile(gpu: &Cuda, inc: &str, name: &str, key: &'static str, n: Option<usize>) -> crate::Result<(Kernels, Option<u32>)> {
    let fill = |s: &str| match n { Some(n) => s.replace("@N@", &n.to_string()), None => s.to_string() };
    let src = fill(gen(&format!("{name}.cu")));
    let expr = fill(gen(&format!("{name}.expr")).trim());
    let (src, expr) = if name.starts_with("repack") { (src, expr) } else { tune(src, expr, name.starts_with("dense"), hum_pdl_on(gpu), gpu.cc()) };
    let opts = flags(gpu, inc, name);
    let tag = match n { Some(n) => format!("humming-{name}-{n}"), None => format!("humming-{name}") };
    gpu.kernels_named(&tag, &src, &opts, HEADERS, &[(key, &expr)], 0)
}
