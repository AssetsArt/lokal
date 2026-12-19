//! model.safetensors, memory-mapped; tensors are copied to the GPU as they are.

use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};

pub struct Weights {
    _map: Box<Mmap>,
    st: SafeTensors<'static>,
}

impl Weights {
    pub fn open(dir: &std::path::Path) -> crate::Result<Self> {
        Self::from_file(&dir.join("model.safetensors"))
    }

    pub fn from_file(path: &std::path::Path) -> crate::Result<Self> {
        let f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let map = Box::new(unsafe { Mmap::map(&f)? });
        // The map lives in a Box owned by the struct, so its bytes outlive `st`.
        let bytes: &'static [u8] = unsafe { std::slice::from_raw_parts(map.as_ptr(), map.len()) };
        let st = SafeTensors::deserialize(bytes)?;
        Ok(Self { _map: map, st })
    }

    pub fn f32_bytes(&self, name: &str, shape: &[usize]) -> crate::Result<&[u8]> {
        let t = self.st.tensor(name)?;
        if t.dtype() != Dtype::F32 || t.shape() != shape {
            return Err(format!("{name}: expected F32 {shape:?}, got {:?} {:?}", t.dtype(), t.shape()).into());
        }
        Ok(t.data())
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.st.names().into_iter()
    }

    pub fn has(&self, name: &str) -> bool { self.st.tensor(name).is_ok() }

    pub fn bytes(&self, name: &str) -> crate::Result<&[u8]> {
        Ok(self.st.tensor(name).map_err(|_| format!("missing tensor {name}"))?.data())
    }

    pub fn shape(&self, name: &str) -> crate::Result<Vec<usize>> {
        Ok(self.st.tensor(name).map_err(|_| format!("missing tensor {name}"))?.shape().to_vec())
    }

    pub fn f32(&self, name: &str) -> crate::Result<Vec<f32>> {
        let t = self.st.tensor(name).map_err(|_| format!("missing tensor {name}"))?;
        let d = t.data();
        Ok(match t.dtype() {
            Dtype::F32 => d.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            Dtype::BF16 => d.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect(),
            other => return Err(format!("{name}: expected f32/bf16, found {other:?}").into()),
        })
    }

    pub fn i16(&self, name: &str) -> crate::Result<Vec<i16>> {
        let d = self.bytes(name)?;
        Ok(d.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect())
    }
}
