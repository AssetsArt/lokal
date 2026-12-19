//! The lokal-n1 Granite expert package.
//! Authenticate before decoding. Only read named entries in memory, never extract paths.
use crate::backend::{
    cuda::{Args, Cuda, Kernels},
    Device, Ptr,
};
use crate::Result;
use half::f16;
use safetensors::{Dtype, SafeTensors};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    io::{Cursor, Read},
    path::Path,
};

pub const SHA: &str = "14ef65b05bf2e7351021ae90ffb143c4c21d03e45740a13e238a645ae03d35ef";
pub struct Archive {
    pub experts: Vec<u8>,
    pub channel: Vec<f32>,
    pub gains: Vec<f32>,
    pub gates: Vec<f32>,
    pub qa: Head,
    pub story: Head,
    pub null: Vec<u32>,
    pub sep: u32,
    pub gain: f32,
}

pub struct Head {
    pub scalar: Vec<f32>,
    pub hidden: Vec<f32>,
}

fn floats(tensors: &SafeTensors, name: &str, n: usize) -> Result<Vec<f32>> {
    let t = tensors.tensor(name)?;
    if t.shape().iter().product::<usize>() != n {
        return Err(format!("wrong size for {name}").into());
    }
    Ok(match t.dtype() {
        Dtype::F16 => t
            .data()
            .chunks_exact(2)
            .map(|x| f16::from_le_bytes([x[0], x[1]]).to_f32())
            .collect(),
        Dtype::F32 => t
            .data()
            .chunks_exact(4)
            .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
            .collect(),
        _ => return Err(format!("wrong type for {name}").into()),
    })
}

impl Archive {
    pub fn open(path: &Path) -> Result<Self> {
        if path.metadata()?.len() != 299_991_546 {
            return Err("experts.zip has the wrong length".into());
        }
        let buf = std::fs::read(path)?;
        if format!("{:x}", Sha256::digest(&buf)) != SHA {
            return Err("experts.zip checksum mismatch".into());
        }
        let mut z = zip::ZipArchive::new(Cursor::new(buf))?;
        let mut entry = |name: &str| -> Result<Vec<u8>> {
            let mut file = z.by_name(name)?;
            let mut bytes = Vec::with_capacity(file.size() as usize);
            file.read_to_end(&mut bytes)?;
            Ok(bytes)
        };
        let cal = entry("calibration.safetensors")?;
        let cal = SafeTensors::deserialize(&cal)?;
        let heads = entry("heads.safetensors")?;
        let heads = SafeTensors::deserialize(&heads)?;
        let head = |task: &str, count| -> Result<Head> {
            let scalar = floats(&heads, &format!("{task}.linear"), count)?;
            let scales = floats(&heads, &format!("{task}.scale"), 15)?;
            let quant = heads.tensor(&format!("{task}.quant"))?;
            let hidden = quant
                .data()
                .iter()
                .enumerate()
                .map(|(i, &q)| q as i8 as f32 * scales[i / 1024])
                .collect();
            Ok(Head { scalar, hidden })
        };
        let spec: serde_json::Value = serde_json::from_slice(&entry("config.json")?)?;
        Ok(Self {
            experts: entry("experts.safetensors")?,
            channel: floats(&cal, "channels", 24 * 2 * 1024)?,
            gains: floats(&cal, "expert", 24 * 32)?,
            gates: floats(&cal, "gates", 2048)?
                .into_iter()
                .map(f32::tanh)
                .collect(),
            gain: serde_json::from_value(spec["gain"].clone())?,
            qa: head("qa", 96)?,
            story: head("story", 32)?,
            null: serde_json::from_value(spec["prompts"]["null"].clone())?,
            sep: serde_json::from_value(spec["prompts"]["sep"][0].clone())?,
        })
    }
}

/// Stage one projection at a time so the full archive never overlaps the
/// packed model in device memory. All transfers and packing use one stream.
pub struct Packed<'a> {
    tensors: SafeTensors<'a>,
    capacity: usize,
    device: Ptr,
    gain: f32,
}

impl<'a> Packed<'a> {
    pub fn upload(d: &Cuda, archive: &'a Archive) -> Result<Self> {
        let tensors = SafeTensors::deserialize(&archive.experts)?;
        let mut sizes = HashMap::<&str, usize>::new();
        for name in tensors.names() {
            let (layer, rest) = name.split_once('.').ok_or("missing layer")?;
            let (label, _) = rest.split_once('.').ok_or("missing projection")?;
            let key = &name[..layer.len() + label.len() + 1];
            *sizes.entry(key).or_default() +=
                tensors.tensor(name)?.data().len().next_multiple_of(16);
        }
        let capacity = sizes.into_values().max().ok_or("empty expert archive")?;
        let device = d.alloc(capacity)?;
        d.wait_for_initialization()?;
        Ok(Self {
            tensors,
            capacity,
            device,
            gain: archive.gain,
        })
    }

    pub fn free(self, d: &Cuda) -> Result<()> {
        d.free(self.device)
    }

    pub fn projection(
        &self,
        d: &Cuda,
        ks: &Kernels,
        layer: usize,
        label: &str,
        signs: Ptr,
    ) -> Result<Ptr> {
        let cols = if label == "gu" { 1024 } else { 512 };
        let key = format!("{layer}.{label}");
        let get = |k: &str| self.tensors.tensor(&format!("{key}.{k}"));
        let prefix = format!("{key}.");
        let mut offsets = HashMap::new();
        let mut used = 0;
        for name in self.tensors.names() {
            if let Some(suffix) = name.strip_prefix(&prefix) {
                let tensor = self.tensors.tensor(name)?;
                let data = tensor.data();
                let dst = self.device + used as u64;
                used += data.len().next_multiple_of(16);
                if used > self.capacity {
                    return Err("expert staging buffer too small".into());
                }
                if !data.is_empty() {
                    d.write(dst, data)?;
                }
                offsets.insert(suffix, dst);
            }
        }
        let addr = |k: &str| -> Result<Ptr> {
            offsets
                .get(k)
                .copied()
                .ok_or_else(|| format!("missing {key}.{k}").into())
        };
        // Each warp consumes four groups of 32 inputs per 128-coefficient block.
        // Preserve every integer. Only the layout changes (trits -> pairs of bits,
        // three-bit symbols -> nibbles). Never allocate a dense expert matrix.
        let plan = get("plan")?;
        let count = 1024 * cols;
        let wide = plan.data().iter().filter(|&&x| x == 255).count();
        let ranks: usize = plan.data().iter().map(|&x| (x as i8).max(0) as usize).sum();
        let mut codes = d.alloc((32 + wide) * count / 4)?;
        let scales = d.alloc(32 * count / 128 * 4)?;
        let left = d.alloc(ranks * 1024 * 4)?;
        let right = d.alloc(ranks * cols * 4)?;
        // The pack kernels run on the nonblocking compute stream. In
        // particular, do not let allocation zero-fills race their writes.
        d.wait_for_initialization()?;
        let mut descriptors = Vec::<u64>::with_capacity(32 * 6);
        let mut counts = [0usize; 4];
        let mut offset = 0;
        for (e, &plan) in plan.data().iter().enumerate() {
            let (bits, rank) = match plan as i8 {
                -2 => (1, 0),
                -1 => (3, 0),
                r @ (0 | 1 | 3 | 6 | 12) => (2, r as usize),
                _ => return Err("unknown lokal-n1 Granite expert plan".into()),
            };
            let n = counts[bits];
            let bytes = match bits {
                1 => (1024 * cols).div_ceil(5),
                _ => 1024 * cols * bits / 8,
            };
            let scale = scales + (e * count / 128 * 4) as u64;
            let a = left + (offset * 1024 * 4) as u64;
            let b = right + (offset * cols * 4) as u64;
            // Must match Expert in kernels.cu.
            descriptors.extend([codes, scale, a, b, signs, (rank as u64) << 32 | bits as u64]);
            let mut args = Args::default()
                .p(codes)
                .p(scale)
                .p(a)
                .p(b)
                .p(addr(&format!("{bits}.codes"))? + (n * bytes) as u64)
                .p(addr(&format!("{bits}.bounds"))? + (n * cols / 4) as u64)
                .p(addr(&format!("{bits}.scale_codes"))? + (n * cols * 4) as u64);
            for name in ["lc", "ls", "rc", "rs"] {
                args = args.p(if rank > 0 { addr(name)? } else { 0 });
            }
            args = args
                .i(cols as i64)
                .i(bits as i64)
                .i(offset as i64)
                .i(rank as i64)
                .f(self.gain);
            d.launch(ks, "pack_expert", (1024, 1, 1), 256, 0, args)?;
            codes += (count / if bits == 3 { 2 } else { 4 }) as u64;
            counts[bits] += 1;
            offset += rank;
        }
        d.upload(bytemuck::cast_slice(&descriptors))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn frozen_archive() {
        let Some(path) = std::env::var_os("LOKAL_GRANITE_ARCHIVE") else {
            return;
        };
        let a = Archive::open(Path::new(&path)).unwrap();
        assert_eq!(a.gain, 1.07);
        assert_eq!(a.sep, 203);
        assert_eq!(a.qa.hidden.len(), 15360);
        assert_eq!(a.story.scalar.len(), 32);
        assert_eq!(SafeTensors::deserialize(&a.experts).unwrap().len(), 586);
    }
}
