//! lokal-n1 (`model_type: lokal_n1`): config.rs (what config.json must say), model.rs (the forward
//! pass), vision.rs (the image encoder), ops.rs (the GPU operations they use) with one implementation per
//! platform (nvidia/).

mod config;
mod draft;
mod model;
mod nvidia;
mod ops;
mod vision;

use super::{Arch, ImageTokens, Model, Options};
use crate::backend::Gpu;
use crate::chat::Format;
use std::path::Path;

pub const ARCH: Arch = Arch {
    model_type: "lokal_n1",
    format: Format::Inkling,
    // `<|content_image|>` then one `<|unused_200054|>` per 40x40-pixel cell of the image
    image: Some(ImageTokens { marker: 200005, pad: 200054, tokens: vision::tokens }),
    load,
};

fn load(dir: &Path, gpu: &Gpu, o: &Options) -> crate::Result<Box<dyn Model>> {
    Ok(Box::new(model::Model::load(dir, gpu, o.ctx, o.chunk, o.slots, o.kv_bits.unwrap_or(16), o.draft.as_deref())?))
}
