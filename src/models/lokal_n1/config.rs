//! The parts of config.json lokal-n1 checks (the rest of the architecture is fixed in model.rs).

use serde::Deserialize;

#[derive(Deserialize)]
struct File {
    model_type: String,
    text_config: Config,
    vision_config: Option<VisionConfig>,
}

/// The image encoder's shape (vision.rs is written for this one).
#[derive(Deserialize, Clone, PartialEq, Debug)]
pub struct VisionConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub native_patch_size: usize,
    pub adapter_merge_size: usize,
    pub posemb_grid_size: usize,
    pub projection_hidden_dim: usize,
    pub projector_bias: bool,
    pub mlp_ratio: f64,
    pub layer_norm_eps: f64,
}

#[derive(Deserialize, Clone)]
pub struct Config {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub unpadded_vocab_size: usize,
    pub local_layer_ids: Vec<usize>,
    pub intermediate_size: usize,
    pub experts: Vec<[usize; 2]>,
    /// set by `load` from the file's vision_config (None: no image encoder)
    #[serde(skip)]
    pub vision: Option<VisionConfig>,
}

impl Config {
    pub fn load(dir: &std::path::Path) -> crate::Result<Self> {
        let f: File = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)
            .map_err(|e| format!("config.json: {e}"))?;
        if f.model_type != "lokal_n1" {
            return Err(format!("model_type is {:?}; this lokal runs lokal-n1 checkpoints only", f.model_type).into());
        }
        let mut c = f.text_config;
        if c.hidden_size != 2304 || c.num_hidden_layers != 24 || c.intermediate_size != 1152 || c.experts.len() != 24 {
            return Err("config.json does not describe lokal-n1-18B-A3B".into());
        }
        if let Some(v) = &f.vision_config {
            let want = VisionConfig {
                hidden_size: 1024,
                num_hidden_layers: 23,
                num_attention_heads: 16,
                native_patch_size: 20,
                adapter_merge_size: 2,
                posemb_grid_size: 32,
                projection_hidden_dim: 4096,
                projector_bias: false,
                mlp_ratio: 4.0,
                layer_norm_eps: 1e-5,
            };
            if *v != want {
                return Err(format!("config.json: vision_config {v:?} is not lokal-n1's image encoder").into());
            }
        }
        c.vision = f.vision_config;
        Ok(c)
    }
}
