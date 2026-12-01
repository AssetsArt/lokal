//! NVIDIA backend: the CUDA driver API (loaded at run time) and kernels/n1.cu,
//! compiled by NVRTC to a cubin for the GPU found (cached in ~/.cache/lokal/kernels),
//! so no PTX is left for the driver to JIT and any CUDA 12/13 driver works.

use super::{Backend, Part, Ptr};
use cudarc::driver::{result, sys, CudaContext, CudaGraph, CudaStream};
use std::ffi::{c_void, CString};
use std::sync::{Arc, Mutex};

const SRC: &str = include_str!("../../kernels/n1.cu");
const WARP: u32 = 32;

pub struct Cuda {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    funcs: std::collections::HashMap<&'static str, sys::CUfunction>,
    allocs: Mutex<Vec<Ptr>>,
    graphs: Mutex<Vec<CudaGraph>>,
    name: String,
    cc: (i32, i32),
}

unsafe impl Send for Cuda {}
unsafe impl Sync for Cuda {}

const KERNELS: &[&str] = &[
    "embed", "rms_w", "mix", "gate", "q4mv", "bmv", "qr_prep", "sconv", "kv_store", "attend", "gate_mul", "add",
    "router", "topk", "moe_up", "moe_down", "argmax",
];

fn cubin(cc: (i32, i32)) -> crate::Result<Vec<u8>> {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    SRC.hash(&mut h);
    // cached per user under ~/.cache/lokal/kernels (mode 0700); without a home folder, compile every time
    let dir = std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(".cache/lokal/kernels"));
    let path = dir.as_ref().map(|d| d.join(format!("n1-sm{}{}-{:016x}.cubin", cc.0, cc.1, h.finish())));
    if let (Some(d), Some(p)) = (&dir, &path) {
        if private_dir(d) {
            if let Ok(b) = std::fs::read(p) {
                return Ok(b);
            }
        }
    }
    let arch = format!("sm_{}{}", cc.0, cc.1);
    let bin = super::nvrtc::compile_cubin(SRC, &arch, &["--std=c++17", "-default-device", "--use_fast_math"])?;
    if let (Some(d), Some(p)) = (&dir, &path) {
        if private_dir(d) {
            let _ = std::fs::write(p, &bin);
        }
    }
    Ok(bin)
}

/// Creates the folder (0700) if needed; true when it is a folder owned by this user and closed to others.
fn private_dir(d: &std::path::Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt};
        let _ = std::fs::DirBuilder::new().recursive(true).mode(0o700).create(d);
        match std::fs::metadata(d) {
            Ok(m) => m.is_dir() && m.uid() == unsafe { libc_getuid() } && m.permissions().mode() & 0o022 == 0,
            Err(_) => false,
        }
    }
    #[cfg(not(unix))]
    {
        std::fs::create_dir_all(d).is_ok()
    }
}

#[cfg(unix)]
unsafe fn libc_getuid() -> u32 {
    extern "C" {
        fn getuid() -> u32;
    }
    getuid()
}

/// Kernel arguments, each kept in its own allocation while the launch reads them.
#[derive(Default)]
struct Args(Vec<Box<[u8]>>);
impl Args {
    fn p(mut self, v: Ptr) -> Self { self.0.push(Box::new(v.to_ne_bytes())); self }
    fn i(mut self, v: i64) -> Self { self.0.push(Box::new((v as i32).to_ne_bytes())); self }
    fn f(mut self, v: f32) -> Self { self.0.push(Box::new(v.to_ne_bytes())); self }
    fn part(mut self, v: Part) -> Self {
        let mut b = Vec::with_capacity(32);
        for x in [v.w13, v.s13, v.w2, v.s2] {
            b.extend_from_slice(&x.to_ne_bytes());
        }
        self.0.push(b.into_boxed_slice());
        self
    }
}

fn div(a: usize, b: usize) -> u32 { a.div_ceil(b) as u32 }

impl Cuda {
    pub fn open(ordinal: usize) -> crate::Result<Self> {
        let ctx = CudaContext::new(ordinal).map_err(|e| format!("CUDA driver: {e:?}"))?;
        let stream = ctx.new_stream()?;
        let cc = ctx.compute_capability()?;
        let name = ctx.name()?;
        let bin = cubin(cc)?;
        ctx.bind_to_thread()?;
        let module = unsafe { result::module::load_data(bin.as_ptr() as *const c_void) }?;
        let mut funcs = std::collections::HashMap::new();
        for &k in KERNELS {
            let f = unsafe { result::module::get_function(module, CString::new(k).unwrap()) }?;
            funcs.insert(k, f);
        }
        // kernels with more than 48 KB of dynamic shared memory
        for k in ["q4mv", "moe_down"] {
            unsafe {
                result::function::set_function_attribute(
                    funcs[k],
                    sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    64 * 1024,
                )?;
            }
        }
        Ok(Self { ctx, stream, funcs, allocs: Mutex::new(Vec::new()), graphs: Mutex::new(Vec::new()), name, cc })
    }

    fn go(&self, k: &str, grid: (u32, u32, u32), block: u32, smem: u32, args: Args) -> crate::Result<()> {
        let mut ptrs: Vec<*mut c_void> = args.0.iter().map(|b| b.as_ptr() as *mut c_void).collect();
        unsafe {
            result::launch_kernel(self.funcs[k], grid, (block, 1, 1), smem, self.stream.cu_stream(), &mut ptrs)?;
        }
        Ok(())
    }
}

impl Drop for Cuda {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
        self.graphs.lock().unwrap().clear();
        for p in self.allocs.lock().unwrap().drain(..) {
            unsafe {
                let _ = result::free_sync(p);
            }
        }
    }
}

impl Backend for Cuda {
    fn describe(&self) -> String { format!("{} (sm_{}{}, CUDA)", self.name, self.cc.0, self.cc.1) }

    fn free_memory(&self) -> (usize, usize) { self.ctx.mem_get_info().unwrap_or((0, 0)) }

    fn alloc(&self, bytes: usize) -> crate::Result<Ptr> {
        self.ctx.bind_to_thread()?;
        let p = unsafe { result::malloc_sync(bytes.max(16)) }?;
        unsafe { result::memset_d8_sync(p, 0, bytes.max(16)) }?;
        self.allocs.lock().unwrap().push(p);
        Ok(p)
    }

    fn upload(&self, data: &[u8]) -> crate::Result<Ptr> {
        let p = self.alloc(data.len())?;
        unsafe { result::memcpy_htod_sync(p, data) }?;
        Ok(p)
    }

    fn write(&self, dst: Ptr, data: &[u8]) -> crate::Result<()> {
        unsafe { result::memcpy_htod_async(dst, data, self.stream.cu_stream()) }?;
        Ok(())
    }

    fn read(&self, src: Ptr, out: &mut [u8]) -> crate::Result<()> {
        unsafe { result::memcpy_dtoh_async(out, src, self.stream.cu_stream()) }?;
        self.stream.synchronize()?;
        Ok(())
    }

    fn zero(&self, dst: Ptr, bytes: usize) -> crate::Result<()> {
        unsafe { result::memset_d8_async(dst, 0, bytes, self.stream.cu_stream()) }?;
        Ok(())
    }

    fn copy(&self, dst: Ptr, src: Ptr, bytes: usize) -> crate::Result<()> {
        unsafe { result::memcpy_dtod_async(dst, src, bytes, self.stream.cu_stream()) }?;
        Ok(())
    }

    fn sync(&self) -> crate::Result<()> {
        self.stream.synchronize()?;
        Ok(())
    }

    fn begin_record(&self) -> crate::Result<()> {
        self.stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        Ok(())
    }

    fn end_record(&self) -> crate::Result<usize> {
        let g = self.stream.end_capture(sys::CUgraphInstantiate_flags(0))?.ok_or("empty graph")?;
        g.upload()?;
        let mut gs = self.graphs.lock().unwrap();
        gs.push(g);
        Ok(gs.len() - 1)
    }

    fn replay(&self, id: usize) -> crate::Result<()> {
        self.graphs.lock().unwrap()[id].launch()?;
        Ok(())
    }

    fn embed(&self, ids: Ptr, codes: Ptr, scale: Ptr, norm: Ptr, out: Ptr, t: usize) -> crate::Result<()> {
        self.go("embed", (t as u32, 1, 1), 256, 0, Args::default().p(ids).p(codes).p(scale).p(norm).p(out))
    }

    fn rms_w(&self, x: Ptr, w: Ptr, out: Ptr, t: usize, c: usize) -> crate::Result<()> {
        self.go("rms_w", (t as u32, 1, 1), 256, 0, Args::default().p(x).p(w).p(out).i(c as i64))
    }

    fn mix(&self, states: &[Ptr], q: Ptr, m: usize, out: Ptr, t: usize) -> crate::Result<()> {
        assert!(!states.is_empty() && states.len() <= 6 && m <= 4);
        let mut a = Args::default();
        for i in 0..6 {
            a = a.p(*states.get(i).unwrap_or(&0));
        }
        self.go("mix", (t as u32, 1, 1), 256, 0, a.i(states.len() as i64).p(q).i(m as i64).p(out).i(t as i64))
    }

    fn gate(&self, h: Ptr, msg: Ptr, down: Ptr, fw: Ptr, gw: Ptr, out: Ptr, t: usize) -> crate::Result<()> {
        self.go("gate", (t as u32, 1, 1), 256, 0, Args::default().p(h).p(msg).p(down).p(fw).p(gw).p(out))
    }

    fn q4mv(&self, x: Ptr, ldx: usize, codes: Ptr, scale: Ptr, n: usize, k: usize, group: usize, y: Ptr, ldy: usize,
            mode: i32, cap: f32, t: usize) -> crate::Result<()> {
        let rows = 256 / WARP as usize;
        self.go(
            "q4mv",
            (div(n, rows), t as u32, 1),
            256,
            (k * 4) as u32,
            Args::default().p(x).i(ldx as i64).p(codes).p(scale).i(n as i64).i(k as i64).i(group as i64).p(y)
                .i(ldy as i64).i(mode as i64).f(cap),
        )
    }

    fn bmv(&self, x: Ptr, ldx: usize, w: Ptr, n: usize, k: usize, y: Ptr, ldy: usize, t: usize) -> crate::Result<()> {
        let rows = 256 / WARP as usize;
        self.go("bmv", (div(n, rows), t as u32, 1), 256, 0,
                Args::default().p(x).i(ldx as i64).p(w).i(n as i64).i(k as i64).p(y).i(ldy as i64))
    }

    fn qr_prep(&self, qraw: Ptr, rraw: Ptr, qs: Ptr, rs: Ptr, full: bool, pos: Ptr, q: Ptr, r: Ptr, t: usize)
               -> crate::Result<()> {
        let c = &crate::n1::C;
        self.go(
            "qr_prep",
            (t as u32, 1, 1),
            24 * WARP,
            0,
            Args::default().p(qraw).p(rraw).p(qs).p(rs).i(full as i64).p(pos).f(c.qk_clip).f(c.rel_clip)
                .f(c.log_alpha).f(c.log_floor).p(q).p(r),
        )
    }

    fn sconv(&self, x: Ptr, w: Ptr, dyn_: Ptr, state: Ptr, out: Ptr, t: usize, c: usize, round: bool) -> crate::Result<()> {
        self.go("sconv", (div(c, 128), 1, 1), 128, 0,
                Args::default().p(x).p(w).p(dyn_).p(state).p(out).i(t as i64).i(c as i64).i(round as i64))
    }

    fn kv_store(&self, k: Ptr, v: Ptr, kc: Ptr, vc: Ptr, pos: Ptr, ring: usize, t: usize) -> crate::Result<()> {
        self.go("kv_store", (t as u32, 16, 1), WARP, 0,
                Args::default().p(k).p(v).p(kc).p(vc).p(pos).i(ring as i64).f(crate::n1::C.qk_clip))
    }

    fn attend(&self, q: Ptr, r: Ptr, proj: Ptr, sink: Ptr, kc: Ptr, vc: Ptr, pos: Ptr, ring: usize, sliding: bool,
              out: Ptr, t: usize) -> crate::Result<()> {
        self.go("attend", (24, t as u32, 1), 4 * WARP, 0,
                Args::default().p(q).p(r).p(proj).p(sink).p(kc).p(vc).p(pos).i(ring as i64)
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
                Args::default().p(scores).p(bias).i(n as i64).f(crate::n1::C.route_scale).p(idx).p(wt))
    }

    fn moe_up(&self, x: Ptr, idx: Ptr, np: usize, p: Part, e: Part, a: Ptr, t: usize) -> crate::Result<()> {
        let c = &crate::n1::C;
        let rows = 256 / WARP as usize;
        self.go("moe_up", (div(c.inter, rows), 8, t as u32), 256, 0,
                Args::default().p(x).p(idx).i(np as i64).part(p).part(e).i(c.inter as i64).f(c.gate_cap).f(c.up_cap).p(a))
    }

    fn moe_down(&self, a: Ptr, idx: Ptr, wt: Ptr, np: usize, p: Part, e: Part, out: Ptr, t: usize) -> crate::Result<()> {
        let c = &crate::n1::C;
        let rows = 256 / WARP as usize;
        self.go("moe_down", (div(c.hidden, rows), t as u32, 1), 256, (8 * c.inter * 4) as u32,
                Args::default().p(a).p(idx).p(wt).i(np as i64).part(p).part(e).i(c.inter as i64).p(out))
    }

    fn argmax(&self, z: Ptr, n: usize, out: Ptr) -> crate::Result<()> {
        self.go("argmax", (1, 1, 1), 1024, 0, Args::default().p(z).i(n as i64).p(out))
    }
}
