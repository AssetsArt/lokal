//! Models, one folder each (like vLLM's `vllm/models/<name>/`): its config, its forward pass, its GPU
//! operations per platform (`<name>/nvidia/` with the kernel source) and an [`Arch`] entry in
//! [`REGISTRY`], chosen by `model_type` in config.json.

pub mod lokal_n1;
pub mod weights;

use crate::backend::{Device, Gpu};
use crate::chat::Format;
use std::path::Path;

/// What the engine needs of a loaded model. A model holds several conversations at once, each in a
/// numbered slot with its own caches.
pub trait Model: Send {
    fn device(&self) -> &dyn Device;
    /// Context length in tokens (per conversation).
    fn max_ctx(&self) -> usize;
    /// Conversations held at once.
    fn slots(&self) -> usize;
    /// The token that ends a reply.
    fn eos(&self) -> u32;
    /// Clears a slot's conversation state.
    fn reset(&mut self, slot: usize) -> crate::Result<()>;
    /// Reads `ids` into a slot at positions pos..; the last token's logits stay on the device as row 0.
    fn prefill(&mut self, slot: usize, ids: &[u32], pos: usize) -> crate::Result<()>;
    /// One token for each of several conversations, `(slot, token, position)`; their logits become rows 0...
    fn step(&mut self, rows: &[(usize, u32, usize)]) -> crate::Result<()>;
    /// One row of logits.
    fn logits(&self, row: usize) -> crate::Result<Vec<f32>>;
    /// The largest logit's index of rows 0..rows.
    fn argmax(&self, rows: usize) -> crate::Result<Vec<u32>>;
}

pub struct Options {
    /// context length in tokens
    pub ctx: usize,
    /// prompt tokens read per forward pass
    pub chunk: usize,
    /// conversations held at once (0 = as many as fit)
    pub slots: usize,
}

/// A supported architecture.
pub struct Arch {
    /// `model_type` in config.json
    pub model_type: &'static str,
    /// how its replies are written
    pub format: Format,
    pub load: fn(&Path, &Gpu, &Options) -> crate::Result<Box<dyn Model>>,
}

pub const REGISTRY: &[Arch] = &[lokal_n1::ARCH];

/// The architecture of the checkpoint in `dir`.
pub fn arch(dir: &Path) -> crate::Result<&'static Arch> {
    let cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)
        .map_err(|e| format!("config.json: {e}"))?;
    let mt = cfg.get("model_type").and_then(|v| v.as_str()).unwrap_or("");
    REGISTRY.iter().find(|a| a.model_type == mt).ok_or_else(|| {
        let known: Vec<&str> = REGISTRY.iter().map(|a| a.model_type).collect();
        format!("model_type {mt:?} is not supported (supported: {})", known.join(", ")).into()
    })
}
