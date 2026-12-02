//! The parts of config.json lokal-n1 checks (the rest of the architecture is fixed in model.rs).

use serde::Deserialize;

#[derive(Deserialize)]
struct File {
    model_type: String,
    text_config: Config,
}

#[derive(Deserialize, Clone)]
pub struct Config {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub unpadded_vocab_size: usize,
    pub local_layer_ids: Vec<usize>,
    pub intermediate_size: usize,
    pub experts: Vec<[usize; 2]>,
}

impl Config {
    pub fn load(dir: &std::path::Path) -> crate::Result<Self> {
        let f: File = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)
            .map_err(|e| format!("config.json: {e}"))?;
        if f.model_type != "lokal_n1" {
            return Err(format!("model_type is {:?}; this lokal runs lokal-n1 checkpoints only", f.model_type).into());
        }
        let c = f.text_config;
        if c.hidden_size != 2304 || c.num_hidden_layers != 24 || c.intermediate_size != 1152 || c.experts.len() != 24 {
            return Err("config.json does not describe lokal-n1-18B-A3B".into());
        }
        Ok(c)
    }
}
