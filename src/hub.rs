//! Model files through the standard Hugging Face cache (`~/.cache/huggingface/hub`,
//! `HF_HOME`), shared with every other HF tool. Private repos work with `HF_TOKEN`
//! or `hf auth login`.

use hf_hub::HFClientSync;
use std::path::{Path, PathBuf};

/// Names from the public lokal-n1 collection. Keep direct Hub IDs usable
/// for custom checkpoints and let local directories take precedence.
pub const MODELS: &[(&str, &str)] = &[
    (
        "lokal-n1-granite",
        "assetsart/lokal-n1-granite-3.0-1b-a400m",
    ),
    (
        "lokal-n1-inkling-2-mini",
        "assetsart/lokal-n1-inkling-2-mini",
    ),
];

fn model_id(spec: &str) -> &str {
    MODELS
        .iter()
        .find_map(|&(alias, id)| {
            (spec == alias || id.strip_prefix("assetsart/") == Some(spec)).then_some(id)
        })
        .unwrap_or(spec)
}

const FILES: &[&str] = &[
    "config.json",
    "model.safetensors",
    "model.safetensors.index.json",
    "model-00001-of-00002.safetensors",
    "model-00002-of-00002.safetensors",
    "experts.zip",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "generation_config.json",
];

/// A local folder, or a Hub repo id (downloaded once, then used offline).
pub fn resolve(spec: &str) -> crate::Result<PathBuf> {
    let p = Path::new(spec);
    if p.is_dir() {
        return Ok(p.to_path_buf());
    }
    let (owner, name) = model_id(spec).split_once('/').ok_or_else(|| {
        format!(
            "\"{spec}\" is not a known model, folder or owner/name Hub repo. Try `lokal models`"
        )
    })?;
    let client = HFClientSync::new()?;
    let repo = client.model(owner, name);
    let pats: Vec<String> = FILES.iter().map(|s| s.to_string()).collect();
    let dir = repo
        .snapshot_download()
        .allow_patterns(pats.clone())
        .send()
        .or_else(|_| {
            repo.snapshot_download()
                .allow_patterns(pats)
                .local_files_only(true)
                .send()
        })?;
    Ok(dir)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collection_names_and_explicit_repositories() {
        let granite = "assetsart/lokal-n1-granite-3.0-1b-a400m";
        assert_eq!(model_id("lokal-n1-granite"), granite);
        assert_eq!(model_id("lokal-n1-granite-3.0-1b-a400m"), granite);
        assert_eq!(
            model_id("lokal-n1-inkling-2-mini"),
            "assetsart/lokal-n1-inkling-2-mini"
        );
        assert_eq!(model_id("user/lokal-n1-granite"), "user/lokal-n1-granite");
        assert_eq!(model_id("lokal-n1-other"), "lokal-n1-other");
        assert_eq!(resolve(".").unwrap(), Path::new("."));
        assert!(FILES.contains(&"experts.zip"));
    }
}
