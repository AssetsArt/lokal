//! lokal-n1 (`model_type: lokal_n1`): config.rs (what config.json must say), model.rs (the forward
//! pass), ops.rs (the GPU operations it uses) with one implementation per platform (nvidia/).

mod config;
mod model;
mod nvidia;
mod ops;

use super::{Arch, Model, Options};
use crate::backend::Gpu;
use crate::chat::Format;
use std::path::Path;

pub const ARCH: Arch = Arch { model_type: "lokal_n1", format: Format::Inkling, load };

fn load(dir: &Path, gpu: &Gpu, o: &Options) -> crate::Result<Box<dyn Model>> {
    Ok(Box::new(model::Model::load(dir, gpu, o.ctx, o.chunk, o.slots)?))
}
