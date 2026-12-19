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

#[derive(Clone, Copy)]
pub(super) struct Layouts {
    pub text: Layout,
    pub decision: Layout,
}

impl Layouts {
    pub fn new(ctx: usize, depth: usize, bits: Option<usize>, page: usize) -> Self {
        Self {
            text: Layout::new(ctx, depth, bits.unwrap_or(16), page),
            decision: Layout::new(ctx, depth, bits.unwrap_or(32), page),
        }
    }

    // A slot holds one request at a time. Both formats use the same base
    // address so a change of role cannot overwrite a neighboring slot.
    fn stride(self) -> usize {
        self.text.stride.max(self.decision.stride)
    }
}

#[derive(Clone, Default)]
struct Slot {
    mapped: usize,
    decision: bool,
}

pub(super) struct Cache {
    layouts: Layouts,
    start: Ptr,
    slots: Vec<Slot>,
}

impl Cache {
    pub fn new(d: &Cuda, layouts: Layouts, slots: usize) -> Result<Self> {
        let size = slots * layouts.stride();
        let start = if layouts.text.page == 0 {
            d.alloc(size)?
        } else {
            d.reserve(size)?
        };
        Ok(Self {
            layouts,
            start,
            slots: vec![Slot::default(); slots],
        })
    }

    pub fn begin_decision(&mut self, d: &Cuda, slot: usize) -> Result<()> {
        self.reset(d, slot)?;
        self.slots[slot].decision = true;
        Ok(())
    }

    pub fn is_decision(&self, slot: usize) -> bool {
        self.slots[slot].decision
    }

    fn layout(&self, slot: usize) -> Layout {
        if self.is_decision(slot) {
            self.layouts.decision
        } else {
            self.layouts.text
        }
    }

    pub fn plane(&self, slot: usize, step: usize) -> Ptr {
        let layout = self.layout(slot);
        self.start + (slot * self.layouts.stride() + step * layout.block * layout.row) as u64
    }

    // Copy the frozen QA prompt into the unused tail of a packed decision.
    // Split at block boundaries, even when only one token crosses the page.
    pub fn install_prompt(
        &self,
        d: &Cuda,
        slot: usize,
        src: Ptr,
        start: usize,
        n: usize,
    ) -> Result<()> {
        let l = self.layout(slot);
        debug_assert!(self.is_decision(slot) && l.bits == 32);
        for step in 0..l.depth {
            let mut copied = 0;
            while copied < n {
                let p = start + copied;
                let count = (l.block - p % l.block).min(n - copied);
                let offset = (p / l.block * l.block * l.depth + p % l.block) * l.row;
                d.copy(
                    self.plane(slot, step) + offset as u64,
                    src + ((step * n + copied) * l.row) as u64,
                    count * l.row,
                )?;
                copied += count;
            }
        }
        Ok(())
    }

    // Map outside graph capture, before either direct launches or replay.
    pub fn ensure(&mut self, d: &Cuda, slot: usize, end: usize) -> Result<()> {
        let layout = self.layout(slot);
        if layout.page == 0 {
            return Ok(());
        }
        let need = layout.bytes(end);
        let have = self.slots[slot].mapped;
        if need > have {
            if let Err(err) = d.map(self.plane(slot, 0) + have as u64, need - have) {
                d.release_unused_pages()?;
                // Let Engine::with_room evict an idle conversation and retry.
                if d.free_memory().0 < need - have {
                    return Err(crate::models::KV_FULL.into());
                }
                return Err(err);
            }
            self.slots[slot].mapped = need;
        }
        Ok(())
    }

    pub fn reset(&mut self, d: &Cuda, slot: usize) -> Result<()> {
        let bytes = self.slots[slot].mapped;
        self.slots[slot].decision = false;
        if bytes > 0 {
            d.unmap(self.plane(slot, 0), bytes)?;
            self.slots[slot].mapped = 0;
            d.release_unused_pages()?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_precision_is_per_slot_and_overrides_are_shared() {
        for page in [0, 2 << 20] {
            let layouts = Layouts::new(4096, 48, None, page);
            let mut cache = Cache {
                layouts,
                start: 0,
                slots: vec![Slot::default(); 2],
            };
            cache.slots[0].decision = true;
            assert_eq!(cache.layout(0).bits, 32);
            assert_eq!(cache.layout(1).bits, 16);
            let base = cache.plane(1, 0);
            assert_eq!(base, 768 << 20);
            assert_eq!(cache.layout(0).bytes(4096) as u64, base);
            assert_eq!(cache.layout(1).bytes(4096), 384 << 20);
            cache.slots[0].decision = false;
            assert_eq!(cache.plane(1, 0), base);
            assert_eq!(cache.layout(0).bits, 16);
            for bits in [8, 16, 32] {
                let pinned = Layouts::new(4096, 48, Some(bits), page);
                assert_eq!(pinned.text.bits, bits);
                assert_eq!(pinned.text.stride, pinned.decision.stride);
                assert_eq!(pinned.decision.bits, bits);
            }
        }
    }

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
