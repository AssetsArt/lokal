//! Granite KV layout. The address is stable across CUDA graph replays.
//! Paged layout: [slot][64-token block][logical layer][token][K then V].
//! A single mapping covers every layer, including all three passes.
use super::{Cuda, Device, Ptr, Result, TILE, WIDTH};

#[derive(Clone, Copy)]
pub(super) struct Layout {
    bits: usize,
    depth: usize,
    row: usize,
    block: usize,
    page: usize,
    stride: usize,
}

impl Layout {
    pub fn new(ctx: usize, depth: usize, bits: usize, page: usize) -> Self {
        // INT8 has a separate FP32 scale for each of 8 K and 8 V heads per token.
        let row = WIDTH * bits / 8 + if bits == 8 { 16 * 4 } else { 0 };
        let block = if page == 0 { ctx } else { TILE };
        let mut layout = Self {
            bits,
            depth,
            row,
            block,
            page,
            stride: 0,
        };
        layout.stride = layout.bytes(ctx);
        layout
    }

    fn bytes(self, tokens: usize) -> usize {
        let raw = tokens.div_ceil(self.block) * self.block * self.depth * self.row;
        let unit = self.page.max(1);
        raw.div_ceil(unit) * unit
    }

    pub fn defines(self) -> String {
        let bits = self.bits;
        let paged = usize::from(self.page != 0);
        format!("#define KV_BITS {bits}\n#define KV_PAGED {paged}\n#define KV_DEPTH {}\n#define KV_BLOCK {}\n#define KV_BYTES {}\n",
                self.depth, self.block, self.row)
    }
}

pub(super) struct Cache {
    layout: Layout,
    start: Ptr,
    mapped: Vec<usize>,
}

impl Cache {
    pub fn new(d: &Cuda, layout: Layout, slots: usize) -> Result<Self> {
        let size = slots * layout.stride;
        let start = if layout.page == 0 {
            d.alloc(size)?
        } else {
            d.reserve(size)?
        };
        Ok(Self {
            layout,
            start,
            mapped: vec![0; slots],
        })
    }

    pub fn plane(&self, slot: usize, step: usize) -> Ptr {
        self.start + (slot * self.layout.stride + step * self.layout.block * self.layout.row) as u64
    }

    // Map outside graph capture, before either direct launches or replay.
    pub fn ensure(&mut self, d: &Cuda, slot: usize, end: usize) -> Result<()> {
        if self.layout.page == 0 {
            return Ok(());
        }
        let need = self.layout.bytes(end);
        let have = self.mapped[slot];
        if need > have {
            if let Err(err) = d.map(self.plane(slot, 0) + have as u64, need - have) {
                d.release_unused_pages()?;
                // Let Engine::with_room evict an idle conversation and retry.
                if d.free_memory().0 < need - have {
                    return Err(crate::models::KV_FULL.into());
                }
                return Err(err);
            }
            self.mapped[slot] = need;
        }
        Ok(())
    }

    pub fn reset(&mut self, d: &Cuda, slot: usize) -> Result<()> {
        let bytes = self.mapped[slot];
        if bytes > 0 {
            d.unmap(self.plane(slot, 0), bytes)?;
            self.mapped[slot] = 0;
            d.release_unused_pages()?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_slot_bytes_and_paging() {
        let page = 2 << 20;
        for (bits, mib) in [(32, 768), (16, 384), (8, 204)] {
            let dense = Layout::new(4096, 48, bits, 0);
            let paged = Layout::new(4096, 48, bits, page);
            assert_eq!(dense.stride, mib << 20);
            assert_eq!(paged.stride, dense.stride);
            assert_eq!(paged.bytes(0), 0);
            assert_eq!(paged.bytes(1), paged.bytes(64));
            assert!(paged.bytes(65) > paged.bytes(64));
            assert_eq!(paged.bytes(4095), paged.stride);
        }
    }

    #[test]
    fn all_planes_fit_and_do_not_alias() {
        for depth in [24, 48] {
            for bits in [8, 16, 32] {
                for page in [0, 2 << 20] {
                    let l = Layout::new(129, depth, bits, page);
                    let mut seen = std::collections::HashSet::new();
                    for pos in 0..129 {
                        for step in 0..depth {
                            let i = (pos / l.block * depth + step) * l.block + pos % l.block;
                            assert!(seen.insert(i));
                            assert!((i + 1) * l.row <= l.bytes(pos + 1));
                        }
                    }
                    assert_eq!(l.stride % page.max(1), 0);
                }
            }
        }
    }
}
