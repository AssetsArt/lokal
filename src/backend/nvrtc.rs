//! NVRTC, loaded by hand so any installed version is found (CUDA 12 or 13 toolkits, the
//! `nvidia-cuda-nvrtc` pip packages, or a path in LOKAL_NVRTC). It compiles a model's kernel source
//! straight to a cubin for the GPU found.

use libloading::{Library, Symbol};
use std::ffi::{c_char, c_int, c_void, CString};
use std::path::PathBuf;

type Prog = *mut c_void;

fn candidates() -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = Vec::new();
    if let Some(p) = std::env::var_os("LOKAL_NVRTC") {
        v.push(p.into());
    }
    let names = ["libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so", "nvrtc64_130_0.dll", "nvrtc64_120_0.dll"];
    for n in names {
        v.push(n.into());
    }
    let mut dirs: Vec<PathBuf> = vec!["/usr/local/cuda/lib64".into(), "/usr/lib/x86_64-linux-gnu".into(), "/usr/lib/aarch64-linux-gnu".into()];
    if let Ok(rd) = std::fs::read_dir("/usr/local") {
        for e in rd.flatten() {
            if e.file_name().to_string_lossy().starts_with("cuda-") {
                dirs.push(e.path().join("lib64"));
            }
        }
    }
    // pip wheels: site-packages/nvidia/cuda_nvrtc/lib or nvidia/cu13/lib
    for base in ["/usr/local/lib", "/usr/lib", &format!("{}/.local/lib", std::env::var("HOME").unwrap_or_default())] {
        if let Ok(rd) = std::fs::read_dir(base) {
            for e in rd.flatten() {
                let n = e.file_name().to_string_lossy().to_string();
                if n.starts_with("python3") {
                    for sp in ["site-packages", "dist-packages"] {
                        dirs.push(e.path().join(sp).join("nvidia/cuda_nvrtc/lib"));
                        dirs.push(e.path().join(sp).join("nvidia/cu13/lib"));
                    }
                }
            }
        }
    }
    for d in dirs {
        if let Ok(rd) = std::fs::read_dir(&d) {
            let mut found: Vec<PathBuf> = rd.flatten().map(|e| e.path())
                .filter(|p| p.file_name().map(|n| n.to_string_lossy().starts_with("libnvrtc.so")).unwrap_or(false))
                .collect();
            found.sort();
            found.reverse();
            v.extend(found);
        }
    }
    v
}

fn load() -> crate::Result<Library> {
    for c in candidates() {
        if let Ok(l) = unsafe { Library::new(&c) } {
            return Ok(l);
        }
    }
    Err("NVRTC not found: install the CUDA toolkit or `pip install nvidia-cuda-nvrtc-cu12`, or set LOKAL_NVRTC=/path/to/libnvrtc.so".into())
}

pub fn compile_cubin(src: &str, file: &str, arch: &str, opts: &[&str]) -> crate::Result<Vec<u8>> {
    let lib = load()?;
    unsafe {
        let create: Symbol<unsafe extern "C" fn(*mut Prog, *const c_char, *const c_char, c_int, *const *const c_char, *const *const c_char) -> c_int> =
            lib.get(b"nvrtcCreateProgram")?;
        let compile: Symbol<unsafe extern "C" fn(Prog, c_int, *const *const c_char) -> c_int> = lib.get(b"nvrtcCompileProgram")?;
        let log_size: Symbol<unsafe extern "C" fn(Prog, *mut usize) -> c_int> = lib.get(b"nvrtcGetProgramLogSize")?;
        let get_log: Symbol<unsafe extern "C" fn(Prog, *mut c_char) -> c_int> = lib.get(b"nvrtcGetProgramLog")?;
        let cubin_size: Symbol<unsafe extern "C" fn(Prog, *mut usize) -> c_int> = lib.get(b"nvrtcGetCUBINSize")?;
        let get_cubin: Symbol<unsafe extern "C" fn(Prog, *mut c_char) -> c_int> = lib.get(b"nvrtcGetCUBIN")?;
        let destroy: Symbol<unsafe extern "C" fn(*mut Prog) -> c_int> = lib.get(b"nvrtcDestroyProgram")?;
        let csrc = CString::new(src)?;
        let name = CString::new(file)?;
        let mut prog: Prog = std::ptr::null_mut();
        if create(&mut prog, csrc.as_ptr(), name.as_ptr(), 0, std::ptr::null(), std::ptr::null()) != 0 {
            return Err("nvrtcCreateProgram failed".into());
        }
        let mut all: Vec<CString> = vec![CString::new(format!("--gpu-architecture={arch}"))?];
        for o in opts {
            all.push(CString::new(*o)?);
        }
        let ptrs: Vec<*const c_char> = all.iter().map(|c| c.as_ptr()).collect();
        let rc = compile(prog, ptrs.len() as c_int, ptrs.as_ptr());
        if rc != 0 {
            let mut n = 0usize;
            log_size(prog, &mut n);
            let mut buf = vec![0u8; n.max(1)];
            get_log(prog, buf.as_mut_ptr() as *mut c_char);
            destroy(&mut prog);
            return Err(format!("NVRTC could not compile the kernels for {arch}:\n{}", String::from_utf8_lossy(&buf)).into());
        }
        let mut n = 0usize;
        if cubin_size(prog, &mut n) != 0 || n == 0 {
            destroy(&mut prog);
            return Err(format!("NVRTC gave no cubin for {arch} (this NVRTC may not know the GPU)").into());
        }
        let mut bin = vec![0u8; n];
        get_cubin(prog, bin.as_mut_ptr() as *mut c_char);
        destroy(&mut prog);
        Ok(bin)
    }
}

/// `compile_cubin` with named headers (include name, text) and name expressions: returns the cubin and each
/// expression's lowered (mangled) name. `opts` are passed as given (no architecture added).
pub fn compile_named(src: &str, file: &str, opts: &[String], headers: &[(&str, &str)], exprs: &[&str])
                     -> crate::Result<(Vec<u8>, Vec<String>)> {
    let lib = load()?;
    unsafe {
        let create: Symbol<unsafe extern "C" fn(*mut Prog, *const c_char, *const c_char, c_int, *const *const c_char, *const *const c_char) -> c_int> =
            lib.get(b"nvrtcCreateProgram")?;
        let add_expr: Symbol<unsafe extern "C" fn(Prog, *const c_char) -> c_int> = lib.get(b"nvrtcAddNameExpression")?;
        let lowered: Symbol<unsafe extern "C" fn(Prog, *const c_char, *mut *const c_char) -> c_int> = lib.get(b"nvrtcGetLoweredName")?;
        let compile: Symbol<unsafe extern "C" fn(Prog, c_int, *const *const c_char) -> c_int> = lib.get(b"nvrtcCompileProgram")?;
        let log_size: Symbol<unsafe extern "C" fn(Prog, *mut usize) -> c_int> = lib.get(b"nvrtcGetProgramLogSize")?;
        let get_log: Symbol<unsafe extern "C" fn(Prog, *mut c_char) -> c_int> = lib.get(b"nvrtcGetProgramLog")?;
        let cubin_size: Symbol<unsafe extern "C" fn(Prog, *mut usize) -> c_int> = lib.get(b"nvrtcGetCUBINSize")?;
        let get_cubin: Symbol<unsafe extern "C" fn(Prog, *mut c_char) -> c_int> = lib.get(b"nvrtcGetCUBIN")?;
        let destroy: Symbol<unsafe extern "C" fn(*mut Prog) -> c_int> = lib.get(b"nvrtcDestroyProgram")?;
        let csrc = CString::new(src)?;
        let name = CString::new(file)?;
        let hsrc: Vec<CString> = headers.iter().map(|h| CString::new(h.1).unwrap()).collect();
        let hname: Vec<CString> = headers.iter().map(|h| CString::new(h.0).unwrap()).collect();
        let hs: Vec<*const c_char> = hsrc.iter().map(|c| c.as_ptr()).collect();
        let hn: Vec<*const c_char> = hname.iter().map(|c| c.as_ptr()).collect();
        let mut prog: Prog = std::ptr::null_mut();
        if create(&mut prog, csrc.as_ptr(), name.as_ptr(), hs.len() as c_int, hs.as_ptr(), hn.as_ptr()) != 0 {
            return Err("nvrtcCreateProgram failed".into());
        }
        let cexprs: Vec<CString> = exprs.iter().map(|e| CString::new(*e).unwrap()).collect();
        for e in &cexprs {
            add_expr(prog, e.as_ptr());
        }
        let all: Vec<CString> = opts.iter().map(|o| CString::new(o.as_str()).unwrap()).collect();
        let ptrs: Vec<*const c_char> = all.iter().map(|c| c.as_ptr()).collect();
        let rc = compile(prog, ptrs.len() as c_int, ptrs.as_ptr());
        if rc != 0 {
            let mut n = 0usize;
            log_size(prog, &mut n);
            let mut buf = vec![0u8; n.max(1)];
            get_log(prog, buf.as_mut_ptr() as *mut c_char);
            destroy(&mut prog);
            let log = String::from_utf8_lossy(&buf);
            return Err(format!("NVRTC could not compile {file}:\n{}", &log[..log.len().min(3000)]).into());
        }
        let mut names = Vec::new();
        for e in &cexprs {
            let mut p: *const c_char = std::ptr::null();
            if lowered(prog, e.as_ptr(), &mut p) != 0 || p.is_null() {
                destroy(&mut prog);
                return Err(format!("{file}: no lowered name for {:?}", e).into());
            }
            names.push(std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned());
        }
        let mut n = 0usize;
        if cubin_size(prog, &mut n) != 0 || n == 0 {
            destroy(&mut prog);
            return Err(format!("NVRTC gave no cubin for {file}").into());
        }
        let mut bin = vec![0u8; n];
        get_cubin(prog, bin.as_mut_ptr() as *mut c_char);
        destroy(&mut prog);
        Ok((bin, names))
    }
}
