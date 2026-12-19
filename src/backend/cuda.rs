//! NVIDIA: the CUDA driver API (loaded at run time). A model's kernel source is compiled by NVRTC
//! to a cubin for the GPU found (cached in ~/.cache/lokal/kernels), so no PTX is left for the
//! driver to JIT and any CUDA 12/13 driver works.

use super::{Device, Ptr};
use cudarc::driver::{result, sys, CudaContext, CudaGraph, CudaStream};
use std::collections::HashMap;
use std::ffi::{c_void, CString};
use std::sync::{Arc, Mutex};

pub struct Cuda {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    allocs: Mutex<Vec<Ptr>>,
    graphs: Mutex<Vec<CudaGraph>>,
    name: String,
    cc: (i32, i32),
    /// LOKAL_PROFILE=1: time every launch (synchronizing), print a table on exit
    prof: Option<Mutex<Prof>>,
    /// programmatic dependent launch (compute capability 9.0+; LOKAL_PDL=0 turns it off): a kernel may start
    /// while the one before it finishes, and waits for it (griddepcontrol) before reading anything
    pdl: bool,
    /// PDL for the launches now (off while a long prompt step runs: there it costs time on sm_120)
    pdl_now: std::sync::atomic::AtomicBool,
    /// the next launch with PDL whatever `pdl_now` says (after a kernel that releases its dependents early)
    pdl_next: std::sync::atomic::AtomicBool,
    ordinal: i32,
    /// virtual memory: pages mapped into reserved ranges on demand (`page` 0: not supported)
    vmm: Mutex<Vmm>,
    /// a second stream for work beside `stream` (fork and join events); `side_pending`: launches on it not yet
    /// joined back
    side: (sys::CUstream, sys::CUevent, sys::CUevent),
    side_pending: std::sync::atomic::AtomicBool,
    /// between `side_begin` and `side_end`: launches go to the side stream
    on_side: std::sync::atomic::AtomicBool,
}

#[derive(Default)]
struct Vmm {
    page: usize,
    /// physical pages not mapped (kept for reuse)
    free: Vec<sys::CUmemGenericAllocationHandle>,
    /// mapped pages by address
    mapped: HashMap<Ptr, sys::CUmemGenericAllocationHandle>,
    reserved: Vec<(Ptr, usize)>,
}

unsafe impl Send for Cuda {}
unsafe impl Sync for Cuda {}

/// `src` compiled for compute capability `cc`; `tag` names the cache file (one per model).
fn cubin(tag: &str, src: &str, cc: (i32, i32)) -> crate::Result<Vec<u8>> {
    use std::hash::{Hash, Hasher};
    // LOKAL_KDEFS="A=1 B=2": defines put before the source (tuning experiments)
    let with_defs;
    let src = match std::env::var("LOKAL_KDEFS") {
        Ok(d) if !d.trim().is_empty() => {
            let defs: String = d.split_whitespace().map(|kv| format!("#define {}\n", kv.replacen('=', " ", 1))).collect();
            with_defs = defs + src;
            with_defs.as_str()
        }
        _ => src,
    };
    let mut h = std::collections::hash_map::DefaultHasher::new();
    src.hash(&mut h);
    // cached per user under ~/.cache/lokal/kernels (mode 0700); without a home folder, compile every time
    let dir = std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(".cache/lokal/kernels"));
    let path = dir.as_ref().map(|d| d.join(format!("{tag}-sm{}{}-{:016x}.cubin", cc.0, cc.1, h.finish())));
    if let (Some(d), Some(p)) = (&dir, &path) {
        if private_dir(d) {
            if let Ok(b) = std::fs::read(p) {
                return Ok(b);
            }
        }
    }
    let arch = format!("sm_{}{}", cc.0, cc.1);
    let bin = super::nvrtc::compile_cubin(src, &format!("{tag}.cu"), &arch, &["--std=c++17", "-default-device", "--use_fast_math"])?;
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

/// LOKAL_PROFILE: an event pair around every launch, read back in batches.
#[derive(Default)]
struct Prof {
    pending: Vec<(&'static str, sys::CUevent, sys::CUevent)>,
    totals: std::collections::HashMap<&'static str, (u64, f64)>,
}

/// Kernel arguments, each kept in its own allocation while the launch reads them.
#[derive(Default)]
pub struct Args(Vec<Box<[u8]>>);
impl Args {
    pub fn p(mut self, v: Ptr) -> Self { self.0.push(Box::new(v.to_ne_bytes())); self }
    pub fn i(mut self, v: i64) -> Self { self.0.push(Box::new((v as i32).to_ne_bytes())); self }
    /// A 64-bit integer (a `long` parameter).
    pub fn l(mut self, v: i64) -> Self { self.0.push(Box::new(v.to_ne_bytes())); self }
    pub fn f(mut self, v: f32) -> Self { self.0.push(Box::new(v.to_ne_bytes())); self }
    /// A struct passed by value, as its bytes.
    pub fn raw(mut self, b: Vec<u8>) -> Self { self.0.push(b.into_boxed_slice()); self }
}

/// The kernels of one compiled source, by name.
pub struct Kernels(HashMap<&'static str, sys::CUfunction>);
unsafe impl Send for Kernels {}
unsafe impl Sync for Kernels {}

impl Cuda {
    pub fn open(ordinal: usize) -> crate::Result<Self> {
        let ctx = CudaContext::new(ordinal).map_err(|e| format!("CUDA driver: {e:?}"))?;
        let stream = ctx.new_stream()?;
        let cc = ctx.compute_capability()?;
        let name = ctx.name()?;
        let prof = std::env::var_os("LOKAL_PROFILE").map(|_| Mutex::new(Default::default()));
        let pdl = cc.0 >= 9 && std::env::var("LOKAL_PDL").map(|v| v != "0").unwrap_or(true);
        let ordinal = ordinal as i32;
        // the page of mappable memory (LOKAL_VMM=0: none, every range allocated whole)
        let mut page = 0usize;
        if std::env::var("LOKAL_VMM").map(|v| v != "0").unwrap_or(true) {
            let prop = Self::page_prop(ordinal);
            let ok = unsafe {
                sys::cuMemGetAllocationGranularity(&mut page, &prop,
                    sys::CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_MINIMUM)
            };
            if ok != sys::CUresult::CUDA_SUCCESS {
                page = 0;
            }
        }
        let vmm = Mutex::new(Vmm { page, ..Default::default() });
        let side = unsafe {
            let st = result::stream::create(result::stream::StreamKind::NonBlocking)?;
            let ev = || result::event::create(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING);
            (st, ev()?, ev()?)
        };
        Ok(Self { ctx, stream, allocs: Mutex::new(Vec::new()), graphs: Mutex::new(Vec::new()), name, cc, prof, pdl, pdl_now: std::sync::atomic::AtomicBool::new(pdl), pdl_next: std::sync::atomic::AtomicBool::new(false), ordinal, vmm,
                  side, side_pending: std::sync::atomic::AtomicBool::new(false),
                  on_side: std::sync::atomic::AtomicBool::new(false) })
    }

    // Dynamic Granite slots give pages back to the driver on eviction.
    // Inkling keeps using the recycling pool in Device::unmap.
    pub fn release_unused_pages(&self) -> crate::Result<()> {
        let mut v = self.vmm.lock().unwrap();
        self.ctx.bind_to_thread()?;
        while let Some(&handle) = v.free.last() {
            unsafe { sys::cuMemRelease(handle) }.result()?;
            v.free.pop();
        }
        Ok(())
    }

    fn page_prop(ordinal: i32) -> sys::CUmemAllocationProp {
        let mut prop: sys::CUmemAllocationProp = unsafe { std::mem::zeroed() };
        prop.type_ = sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type_ = sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = ordinal;
        prop
    }

    /// Uploads and allocation fills use the default stream. Order the next
    /// compute kernel after them even when another process is using the GPU.
    pub fn wait_for_initialization(&self) -> crate::Result<()> {
        self.stream.join(&self.ctx.default_stream())?;
        Ok(())
    }

    /// Compiles (or takes from the cache) a model's kernel source and looks up `names`; the kernels
    /// in `big_smem` may use as much dynamic shared memory as the GPU allows one block.
    pub fn kernels(&self, tag: &str, src: &str, names: &[&'static str], big_smem: &[&'static str]) -> crate::Result<Kernels> {
        let bin = cubin(tag, src, self.cc)?;
        self.ctx.bind_to_thread()?;
        let module = unsafe { result::module::load_data(bin.as_ptr() as *const c_void) }?;
        let mut funcs = HashMap::new();
        for &k in names {
            let f = unsafe { result::module::get_function(module, CString::new(k).unwrap()) }
                .map_err(|e| format!("kernel {k}: {e:?}"))?;
            funcs.insert(k, f);
        }
        // as much as the GPU allows one block (99 KB on an L4, 227 KB on Hopper / Blackwell), at least 96 KB
        let max = self.ctx.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)
            .unwrap_or(96 * 1024)
            .max(96 * 1024);
        for k in big_smem {
            unsafe {
                // less the kernel's static shared memory
                let st = result::function::get_function_attribute(
                    funcs[k], sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES).unwrap_or(0);
                result::function::set_function_attribute(
                    funcs[k],
                    sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    max - st,
                )
                .map_err(|e| format!("kernel {k}: {} bytes of shared memory: {e:?}", max - st))?;
            }
        }
        Ok(Kernels(funcs))
    }

    /// Compute capability (major, minor).
    pub fn cc(&self) -> (i32, i32) { self.cc }

    /// Streaming multiprocessors of the GPU.
    pub fn sm_count(&self) -> u32 {
        self.ctx.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT).unwrap_or(1).max(1) as u32
    }

    /// Compiles (or takes from the cache) a source with named headers and name expressions; the kernels come
    /// back under the given keys (one per expression), each allowed `smem` dynamic shared memory when > 48 KB.
    /// Also returns the u32 global `SMEM_SIZE` when the module has one.
    pub fn kernels_named(&self, tag: &str, src: &str, opts: &[String], headers: &[(&str, &str)],
                         exprs: &[(&'static str, &str)], smem: u32) -> crate::Result<(Kernels, Option<u32>)> {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        src.hash(&mut h);
        opts.hash(&mut h);
        for (n, t) in headers {
            n.hash(&mut h);
            t.hash(&mut h);
        }
        for e in exprs {
            e.1.hash(&mut h);
        }
        let dir = std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(".cache/lokal/kernels"));
        let path = dir.as_ref().map(|d| d.join(format!("{tag}-sm{}{}-{:016x}.cubin", self.cc.0, self.cc.1, h.finish())));
        let mut cached = None;
        if let (Some(d), Some(p)) = (&dir, &path) {
            if private_dir(d) {
                if let (Ok(b), Ok(n)) = (std::fs::read(p), std::fs::read_to_string(p.with_extension("names"))) {
                    cached = Some((b, n.lines().map(String::from).collect::<Vec<_>>()));
                }
            }
        }
        let (bin, names) = match cached {
            Some(c) if c.1.len() == exprs.len() => c,
            _ => {
                let ex: Vec<&str> = exprs.iter().map(|e| e.1).collect();
                let c = super::nvrtc::compile_named(src, &format!("{tag}.cu"), opts, headers, &ex)?;
                if let (Some(d), Some(p)) = (&dir, &path) {
                    if private_dir(d) {
                        let _ = std::fs::write(p, &c.0);
                        let _ = std::fs::write(p.with_extension("names"), c.1.join("\n"));
                    }
                }
                c
            }
        };
        self.ctx.bind_to_thread()?;
        let module = unsafe { result::module::load_data(bin.as_ptr() as *const c_void) }?;
        let mut funcs = HashMap::new();
        for (i, (key, _)) in exprs.iter().enumerate() {
            let f = unsafe { result::module::get_function(module, CString::new(names[i].as_str()).unwrap()) }
                .map_err(|e| format!("kernel {key}: {e:?}"))?;
            if smem > 48 * 1024 {
                unsafe {
                    result::function::set_function_attribute(
                        f, sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem as i32)?;
                }
            }
            funcs.insert(*key, f);
        }
        let mut size = None;
        unsafe {
            let mut dptr: sys::CUdeviceptr = 0;
            let mut bytes: usize = 0;
            let name = CString::new("SMEM_SIZE").unwrap();
            if sys::cuModuleGetGlobal_v2(&mut dptr, &mut bytes, module, name.as_ptr()) == sys::CUresult::CUDA_SUCCESS && bytes == 4 {
                let mut v = 0u32;
                sys::cuMemcpyDtoH_v2(&mut v as *mut u32 as *mut c_void, dptr, 4).result()?;
                size = Some(v);
            }
        }
        Ok((Kernels(funcs), size))
    }

    /// Sets a kernel's dynamic shared memory limit.
    pub fn set_smem(&self, ks: &Kernels, k: &'static str, smem: u32) -> crate::Result<()> {
        unsafe {
            result::function::set_function_attribute(
                ks.0[k], sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem as i32)?;
        }
        Ok(())
    }

    /// Launches kernel `k` of `ks` on the stream (block = 1-D threads).
    pub fn launch(&self, ks: &Kernels, k: &'static str, grid: (u32, u32, u32), block: u32, smem: u32, args: Args)
                  -> crate::Result<()> {
        let pdl = self.pdl_now.load(std::sync::atomic::Ordering::Relaxed) || self.pdl_next.swap(false, std::sync::atomic::Ordering::Relaxed);
        self.launch_with(ks, k, grid, block, smem, args, pdl)
    }

    /// Whether this GPU and LOKAL_PDL allow programmatic dependent launch at all.
    pub fn pdl_ok(&self) -> bool {
        self.pdl
    }

    /// A launch that lets the next `launch` overlap its tail (the kernel releases its dependents early); itself with
    /// PDL only when `early` (a kernel that reads some inputs before it waits must not start early after their writer).
    pub fn launch_pdl_chain(&self, ks: &Kernels, k: &'static str, grid: (u32, u32, u32), block: u32, smem: u32, args: Args,
                            early: bool) -> crate::Result<()> {
        self.launch_with(ks, k, grid, block, smem, args, early && self.pdl)?;
        self.pdl_next.store(self.pdl, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    /// `launch`, with programmatic dependent launch only when `pdl` (kernels that never wait must not use it).
    pub fn launch_with(&self, ks: &Kernels, k: &'static str, grid: (u32, u32, u32), block: u32, smem: u32, args: Args,
                       pdl: bool) -> crate::Result<()> {
        let mut ptrs: Vec<*mut c_void> = args.0.iter().map(|b| b.as_ptr() as *mut c_void).collect();
        let st = if self.on_side.load(std::sync::atomic::Ordering::Relaxed) { self.side.0 } else { self.stream.cu_stream() };
        let ev = self.prof.as_ref().map(|_| unsafe {
            let a = result::event::create(sys::CUevent_flags::CU_EVENT_DEFAULT).unwrap();
            let b = result::event::create(sys::CUevent_flags::CU_EVENT_DEFAULT).unwrap();
            result::event::record(a, st).unwrap();
            (a, b)
        });
        unsafe {
            if pdl {
                let mut attr: sys::CUlaunchAttribute = std::mem::zeroed();
                attr.id = sys::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
                attr.value.programmaticStreamSerializationAllowed = 1;
                let cfg = sys::CUlaunchConfig {
                    gridDimX: grid.0, gridDimY: grid.1, gridDimZ: grid.2, blockDimX: block, blockDimY: 1, blockDimZ: 1,
                    sharedMemBytes: smem, hStream: st, attrs: &mut attr, numAttrs: 1,
                };
                sys::cuLaunchKernelEx(&cfg, ks.0[k], ptrs.as_mut_ptr(), std::ptr::null_mut()).result()?;
            } else {
                result::launch_kernel(ks.0[k], grid, (block, 1, 1), smem, st, &mut ptrs)?;
            }
        }
        if let (Some(p), Some((a, b))) = (&self.prof, ev) {
            unsafe { result::event::record(b, st)? };
            let mut m = p.lock().unwrap();
            m.pending.push((k, a, b));
            if m.pending.len() >= 4096 {
                Self::drain(&mut m);
            }
        }
        Ok(())
    }

    /// Launches from here to `side_end` go to the side stream, after everything launched so far on the stream.
    pub fn side_begin(&self) -> crate::Result<()> {
        let (st, fork, _) = self.side;
        unsafe {
            result::event::record(fork, self.stream.cu_stream())?;
            sys::cuStreamWaitEvent(st, fork, 0).result()?;
        }
        self.on_side.store(true, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    /// Launches go to the stream again; `join_side` makes it wait for the side stream's.
    pub fn side_end(&self) -> crate::Result<()> {
        self.on_side.store(false, std::sync::atomic::Ordering::Relaxed);
        unsafe { result::event::record(self.side.2, self.side.0)? };
        self.side_pending.store(true, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    /// The stream waits for the side stream's launches.
    pub fn join_side(&self) -> crate::Result<()> {
        if self.side_pending.swap(false, std::sync::atomic::Ordering::Relaxed) {
            unsafe { sys::cuStreamWaitEvent(self.stream.cu_stream(), self.side.2, 0).result()? };
        }
        Ok(())
    }

    fn drain(m: &mut Prof) {
        for (k, a, b) in std::mem::take(&mut m.pending) {
            unsafe {
                let _ = result::event::synchronize(b);
                let ms = result::event::elapsed(a, b).unwrap_or(0.0);
                let e = m.totals.entry(k).or_insert((0, 0.0));
                e.0 += 1;
                e.1 += ms as f64 / 1e3;
                let _ = result::event::destroy(a);
                let _ = result::event::destroy(b);
            }
        }
    }

    pub fn profile_report(&self) {
        if let Some(p) = &self.prof {
            let mut m = p.lock().unwrap();
            Self::drain(&mut m);
            let mut v: Vec<_> = m.totals.iter().collect();
            v.sort_by(|a, b| b.1 .1.total_cmp(&a.1 .1));
            let total: f64 = v.iter().map(|x| x.1 .1).sum();
            eprintln!("kernel        calls     total ms   us/call   share");
            for (k, (n, s)) in v {
                eprintln!("{k:12} {n:7} {:11.1} {:9.1} {:6.1}%", s * 1e3, s * 1e6 / *n as f64, s / total * 100.0);
            }
        }
    }
}

impl Drop for Cuda {
    fn drop(&mut self) {
        self.profile_report();
        let _ = self.stream.synchronize();
        self.graphs.lock().unwrap().clear();
        let mut v = self.vmm.lock().unwrap();
        let page = v.page;
        for (p, h) in v.mapped.drain().collect::<Vec<_>>() {
            unsafe {
                let _ = sys::cuMemUnmap(p, page);
                let _ = sys::cuMemRelease(h);
            }
        }
        for h in v.free.drain(..) {
            unsafe {
                let _ = sys::cuMemRelease(h);
            }
        }
        for (p, n) in v.reserved.drain(..) {
            unsafe {
                let _ = sys::cuMemAddressFree(p, n);
            }
        }
        drop(v);
        for p in self.allocs.lock().unwrap().drain(..) {
            unsafe {
                let _ = result::free_sync(p);
            }
        }
    }
}

impl Device for Cuda {
    fn describe(&self) -> String { format!("{} (sm_{}{}, CUDA)", self.name, self.cc.0, self.cc.1) }

    fn page(&self) -> usize { self.vmm.lock().unwrap().page }

    fn reserve(&self, bytes: usize) -> crate::Result<Ptr> {
        let mut v = self.vmm.lock().unwrap();
        if v.page == 0 {
            drop(v);
            return self.alloc(bytes);
        }
        assert!(bytes % v.page == 0);
        self.ctx.bind_to_thread()?;
        let mut p: Ptr = 0;
        unsafe { sys::cuMemAddressReserve(&mut p, bytes, v.page, 0, 0) }.result()?;
        v.reserved.push((p, bytes));
        Ok(p)
    }

    fn map(&self, p: Ptr, bytes: usize) -> crate::Result<()> {
        let mut v = self.vmm.lock().unwrap();
        if v.page == 0 || bytes == 0 {
            return Ok(());
        }
        let page = v.page;
        assert!(p % page as u64 == 0 && bytes % page == 0);
        self.ctx.bind_to_thread()?;
        let prop = Self::page_prop(self.ordinal);
        let desc = sys::CUmemAccessDesc {
            location: prop.location,
            flags: sys::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
        };
        // all pages or none: on an error the pages mapped so far are unmapped and their handles kept for reuse
        let mut done = 0;
        let r = (|| -> crate::Result<()> {
            while done < bytes {
                let h = match v.free.pop() {
                    Some(h) => h,
                    None => {
                        let mut h = 0;
                        unsafe { sys::cuMemCreate(&mut h, page, &prop, 0) }.result().map_err(|e| {
                            let (free, total) = self.ctx.mem_get_info().unwrap_or((0, 0));
                            format!("GPU memory: could not map a {} MB page ({e:?}); {:.1} of {:.1} GB free", page >> 20,
                                    free as f64 / 1e9, total as f64 / 1e9)
                        })?;
                        h
                    }
                };
                if let Err(e) = unsafe { sys::cuMemMap(p + done as u64, page, 0, h, 0) }.result() {
                    v.free.push(h);
                    return Err(e.into());
                }
                v.mapped.insert(p + done as u64, h);
                done += page;
            }
            unsafe { sys::cuMemSetAccess(p, bytes, &desc, 1) }.result()?;
            Ok(())
        })();
        if r.is_err() && done > 0 {
            let _ = unsafe { sys::cuMemUnmap(p, done) }.result();
            for off in (0..done).step_by(page) {
                if let Some(h) = v.mapped.remove(&(p + off as u64)) {
                    v.free.push(h);
                }
            }
        }
        r
    }

    fn unmap(&self, p: Ptr, bytes: usize) -> crate::Result<()> {
        let mut v = self.vmm.lock().unwrap();
        if v.page == 0 || bytes == 0 {
            return Ok(());
        }
        let page = v.page;
        self.stream.synchronize()?;
        unsafe { sys::cuMemUnmap(p, bytes) }.result()?;
        for off in (0..bytes).step_by(page) {
            if let Some(h) = v.mapped.remove(&(p + off as u64)) {
                v.free.push(h);
            }
        }
        Ok(())
    }

    fn free_memory(&self) -> (usize, usize) { self.ctx.mem_get_info().unwrap_or((0, 0)) }

    fn alloc(&self, bytes: usize) -> crate::Result<Ptr> {
        self.ctx.bind_to_thread()?;
        let p = unsafe { result::malloc_sync(bytes.max(16)) }.map_err(|e| {
            let (free, total) = self.ctx.mem_get_info().unwrap_or((0, 0));
            format!(
                "GPU memory: could not allocate {:.2} GB ({e:?}); {:.1} of {:.1} GB free. Stop other programs using the GPU or lower --ctx",
                bytes as f64 / 1e9, free as f64 / 1e9, total as f64 / 1e9
            )
        })?;
        unsafe { result::memset_d8_sync(p, 0, bytes.max(16)) }?;
        self.allocs.lock().unwrap().push(p);
        Ok(p)
    }

    fn free(&self, p: Ptr) -> crate::Result<()> {
        self.stream.synchronize()?;
        let mut a = self.allocs.lock().unwrap();
        if let Some(i) = a.iter().position(|&x| x == p) {
            a.swap_remove(i);
            unsafe { result::free_sync(p) }?;
        }
        Ok(())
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

    fn set_pdl(&self, on: bool) {
        self.pdl_now.store(on && self.pdl, std::sync::atomic::Ordering::Relaxed);
    }

    fn profile_reset(&self) {
        if let Some(p) = &self.prof {
            let mut m = p.lock().unwrap();
            Self::drain(&mut m);
            m.totals.clear();
        }
    }

    fn replay(&self, id: usize) -> crate::Result<()> {
        self.graphs.lock().unwrap()[id].launch()?;
        Ok(())
    }
}
