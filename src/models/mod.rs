//! Models, one folder each (like vLLM's `vllm/models/<name>/`): its config, its forward pass, its GPU
//! operations per platform (`<name>/nvidia/` with the kernel source) and an [`Arch`] entry in
//! [`REGISTRY`], chosen by `model_type` in config.json.

pub mod lokal_n1;
pub mod weights;

use crate::backend::{Device, Gpu};
use crate::chat::Format;
use std::path::Path;

/// What the engine needs of a loaded model.
pub trait Model: Send {
    fn device(&self) -> &dyn Device;
    /// Context length in tokens.
    fn max_ctx(&self) -> usize;
    /// The token that ends a reply.
    fn eos(&self) -> u32;
    /// Clears the conversation state.
    fn reset(&mut self) -> crate::Result<()>;
    /// Reads `ids` at positions pos..; the last token's logits stay on the device.
    fn prefill(&mut self, ids: &[u32], pos: usize) -> crate::Result<()>;
    /// One token at position pos.
    fn step(&mut self, id: u32, pos: usize) -> crate::Result<()>;
    fn logits(&self) -> crate::Result<Vec<f32>>;
    fn argmax(&self) -> crate::Result<u32>;
}

pub struct Options {
    /// context length in tokens
    pub ctx: usize,
    /// prompt tokens read per forward pass
    pub chunk: usize,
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
