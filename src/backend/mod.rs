//! GPU devices, independent of any model: memory, recorded sequences (graphs) and running kernels
//! that a model brings with it (see `models/<name>/<platform>/`).
//!
//! - `cuda` (NVIDIA): the CUDA driver API; a model's kernel source is compiled by NVRTC for the GPU found.
//! - planned: `hip` (AMD, the same kernel sources through hipRTC, WARP = 64) and `metal` (Apple silicon).
//!
//! Memory is addressed by [`Ptr`], a device address (CUDA/HIP device pointers; on Metal a buffer's GPU address).

pub mod cuda;
mod nvrtc;

use std::sync::Arc;

pub type Ptr = u64;

/// What every model uses of a GPU, whatever its kind.
pub trait Device: Send + Sync {
    fn describe(&self) -> String;
    /// (free, total) bytes
    fn free_memory(&self) -> (usize, usize);

    fn alloc(&self, bytes: usize) -> crate::Result<Ptr>;
    /// Gives back memory from `alloc` / `upload` (after the work queued so far is done).
    fn free(&self, p: Ptr) -> crate::Result<()>;
    fn upload(&self, data: &[u8]) -> crate::Result<Ptr>;
    fn write(&self, dst: Ptr, data: &[u8]) -> crate::Result<()>;
    fn read(&self, src: Ptr, out: &mut [u8]) -> crate::Result<()>;
    fn zero(&self, dst: Ptr, bytes: usize) -> crate::Result<()>;
    fn copy(&self, dst: Ptr, src: Ptr, bytes: usize) -> crate::Result<()>;
    fn sync(&self) -> crate::Result<()>;

    /// Recording a sequence of operations once and replaying it (CUDA graphs).
    fn begin_record(&self) -> crate::Result<()>;
    fn end_record(&self) -> crate::Result<usize>;
    fn replay(&self, id: usize) -> crate::Result<()>;

    /// LOKAL_PROFILE: forget the kernel times so far (the report covers what follows).
    fn profile_reset(&self) {}

    /// Programmatic dependent launch for what follows (where the device has it and LOKAL_PDL allows it).
    fn set_pdl(&self, _on: bool) {}

    /// Bytes of one page of mappable memory (0: no virtual memory here; `reserve` then allocates everything).
    fn page(&self) -> usize { 0 }
    /// An address range of `bytes` (a multiple of `page`) with no memory behind it until `map`.
    fn reserve(&self, bytes: usize) -> crate::Result<Ptr> { self.alloc(bytes) }
    /// Puts memory behind [p, p + bytes) of a reserved range (page-aligned; pages given back by `unmap` are reused).
    fn map(&self, _p: Ptr, _bytes: usize) -> crate::Result<()> { Ok(()) }
    /// Takes the memory behind [p, p + bytes) away again (after the work queued so far is done).
    fn unmap(&self, _p: Ptr, _bytes: usize) -> crate::Result<()> { Ok(()) }
}

/// The GPU found, by platform: a model picks its kernels for it (`models::<name>::ops`).
#[derive(Clone)]
pub enum Gpu {
    Cuda(Arc<cuda::Cuda>),
}

impl Gpu {
    pub fn device(&self) -> Arc<dyn Device> {
        match self {
            Gpu::Cuda(c) => c.clone(),
        }
    }
}

/// The best GPU on this machine.
pub fn open() -> crate::Result<Gpu> {
    match cuda::Cuda::open(0) {
        Ok(c) => Ok(Gpu::Cuda(Arc::new(c))),
        Err(e) => Err(format!("no supported GPU found (NVIDIA: {e}). lokal runs on NVIDIA GPUs for now; AMD and Apple silicon are planned").into()),
    }
}
