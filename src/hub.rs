//! Model files through the standard Hugging Face cache (`~/.cache/huggingface/hub`,
//! `HF_HOME`), shared with every other HF tool. Private repos work with `HF_TOKEN`
//! or `hf auth login`.

use hf_hub::HFClientSync;
use std::path::{Path, PathBuf};

const FILES: &[&str] = &[
    "config.json",
    "model.safetensors",
    "model.safetensors.index.json",
    "model-00001-of-00002.safetensors",
    "model-00002-of-00002.safetensors",
    "experts.zip",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "generation_config.json",
];

/// A local folder, or a Hub repo id (downloaded once, then used offline).
pub fn resolve(spec: &str) -> crate::Result<PathBuf> {
    let p = Path::new(spec);
    if p.is_dir() {
        return Ok(p.to_path_buf());
    }
    let (owner, name) = spec
        .split_once('/')
        .ok_or_else(|| format!("\"{spec}\" is neither a folder nor an owner/name Hub repo"))?;
    let client = HFClientSync::new()?;
    let repo = client.model(owner, name);
    let pats: Vec<String> = FILES.iter().map(|s| s.to_string()).collect();
    let dir = repo
        .snapshot_download()
        .allow_patterns(pats.clone())
        .send()
        .or_else(|_| repo.snapshot_download().allow_patterns(pats).local_files_only(true).send())?;
    Ok(dir)
}
