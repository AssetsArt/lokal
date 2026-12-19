//! Models, one folder each (like vLLM's `vllm/models/<name>/`): its config, its forward pass, its GPU
//! operations per platform (`<name>/nvidia/` with the kernel source) and an [`Arch`] entry in
//! [`REGISTRY`], chosen by `model_type` in config.json.

pub mod granite;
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
    /// Score independent questions against one state in an idle slot.
    fn decide(&mut self, _slot: usize, _state: &[u32], _questions: &[crate::decision::Input]) -> crate::Result<Vec<Vec<f32>>> {
        Err("this model does not support System One decisions".into())
    }
    /// The token that ends a reply.
    fn eos(&self) -> u32;
    /// Clears a slot's conversation state.
    fn reset(&mut self, slot: usize) -> crate::Result<()>;
    /// Reads `ids` into a slot at positions pos..; the last token's logits stay on the device as row 0.
    /// `embeds` replace the token table's rows of some of the ids (an image's tokens).
    fn prefill(&mut self, slot: usize, ids: &[u32], pos: usize, embeds: &[Embeds]) -> crate::Result<()>;
    /// The input embeddings of an image's tokens (host floats, tokens x hidden size), for `prefill`.
    fn encode_image(&mut self, _pic: &crate::media::Picture) -> crate::Result<Vec<f32>> {
        Err("this model does not read images".into())
    }
    /// One token for each of several conversations, `(slot, token, position)`; their logits become rows 0...
    fn step(&mut self, rows: &[(usize, u32, usize)]) -> crate::Result<()>;
    /// Most rows `step_rows` takes (0: one row per conversation only), and most rows of one conversation.
    fn max_rows(&self) -> usize { 0 }
    fn max_rows_each(&self) -> usize { 1 }
    /// As `step`, where a conversation may have several rows (a prompt read along with the replies): the last
    /// `n_out` rows are one per conversation (each its last position), the rows before them earlier positions of
    /// the same conversations, each conversation's rows in position order. Logits of the last n_out rows become
    /// rows 0..n_out.
    fn step_rows(&mut self, rows: &[(usize, u32, usize)], n_out: usize) -> crate::Result<()> {
        if rows.len() != n_out {
            return Err("this model writes one row per conversation".into());
        }
        self.step(rows)
    }
    /// One row of logits.
    fn logits(&self, row: usize) -> crate::Result<Vec<f32>>;
    /// The largest logit's index of rows 0..rows.
    fn argmax(&self, rows: usize) -> crate::Result<Vec<u32>>;
    /// Rows of a speculative block (0: no drafter loaded).
    fn spec_block(&self) -> usize { 0 }
    /// One speculative step per conversation: drafts a block after its anchor (the last sampled token, not yet read)
    /// at `pos`, reads [anchor, drafts] and keeps what the target's sampler accepts. Per conversation the tokens
    /// written: the accepted drafts, then the next anchor (sampled, not read). The anchor and the accepted drafts
    /// are in the caches afterwards.
    fn spec_step(&mut self, _seqs: &[SpecIn]) -> crate::Result<Vec<Vec<u32>>> { Err("no drafter loaded".into()) }
    /// (speculative steps per conversation, tokens they kept) so far.
    fn spec_stats(&self) -> (usize, usize) { (0, 0) }
    /// Gives memory the model keeps for speed (e.g. prompt-speed weight copies) back to the caches; true when
    /// anything was given (KV_FULL may then pass on a retry).
    fn shrink(&mut self) -> crate::Result<bool> { Ok(false) }
}

/// One conversation of a speculative step: temp <= 0 is greedy; u: 7 uniforms for the draft path, 7 for the
/// acceptance tests and 1 for the last sampled token.
pub struct SpecIn {
    pub slot: usize,
    pub anchor: u32,
    pub pos: usize,
    pub temp: f32,
    pub u: [f32; 15],
}

/// Input embeddings in place of the token table's rows: ids[at..] take `rows` (whole rows of the hidden size).
pub struct Embeds<'a> {
    pub at: usize,
    pub rows: &'a [f32],
}

/// How images enter a model's prompt: the chat template writes `marker pad` per image, and the pad becomes
/// `tokens(width, height)` pads, whose input embeddings are the image's (`Model::encode_image`).
#[derive(Clone, Copy)]
pub struct ImageTokens {
    pub marker: u32,
    pub pad: u32,
    pub tokens: fn(usize, usize) -> usize,
}

pub struct Options {
    /// context length in tokens
    pub ctx: usize,
    /// prompt tokens read per forward pass
    pub chunk: usize,
    /// conversations held at once (0 = as many as fit)
    pub slots: usize,
    /// bits per cached key/value. Supported widths depend on the model.
    pub kv_bits: usize,
    /// Map Granite cache pages on demand instead of allocating the full context.
    pub kv_dynamic: bool,
    /// a DFlash2 drafter's folder (speculative decoding)
    pub draft: Option<std::path::PathBuf>,
}

/// A supported architecture.
pub struct Arch {
    /// `model_type` in config.json
    pub model_type: &'static str,
    /// how its replies are written
    pub format: Format,
    /// how images enter its prompts (None: text only)
    pub image: Option<ImageTokens>,
    pub load: fn(&Path, &Gpu, &Options) -> crate::Result<Box<dyn Model>>,
}

/// The error a model gives when its cache memory is used up (the engine then frees idle conversations and retries).
pub const KV_FULL: &str = "cache memory full";

pub const REGISTRY: &[Arch] = &[lokal_n1::ARCH, granite::ARCH, granite::BASE];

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
