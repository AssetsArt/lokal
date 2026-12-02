//! A loaded model with its conversation cache, and the generation loop.

use crate::chat::Format;
use crate::models::{Model, Options};
use rand::{Rng, SeedableRng};
use std::time::Instant;
use tokenizers::Tokenizer;

#[derive(Clone, Debug)]
pub struct Params {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub max_tokens: usize,
    pub seed: Option<u64>,
    pub stop: Vec<String>,
}

impl Default for Params {
    fn default() -> Self {
        Self { temperature: 1.0, top_p: 1.0, top_k: 0, max_tokens: 8192, seed: None, stop: Vec::new() }
    }
}

#[derive(Debug, Default, Clone)]
pub struct Stats {
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub completion_tokens: usize,
    pub prefill_s: f64,
    pub decode_s: f64,
    pub finish: &'static str,
}

pub struct Engine {
    pub model: Box<dyn Model>,
    /// how the model writes its replies
    pub format: Format,
    pub tok: Tokenizer,
    /// tokens whose effects are in the caches, in order
    ids: Vec<u32>,
    rng: rand::rngs::StdRng,
}

impl Engine {
    pub fn load(dir: &std::path::Path, max_ctx: usize, chunk: usize) -> crate::Result<Self> {
        let arch = crate::models::arch(dir)?;
        let gpu = crate::backend::open()?;
        let model = (arch.load)(dir, &gpu, &Options { ctx: max_ctx, chunk })?;
        let tok = Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| format!("tokenizer.json: {e}"))?;
        Ok(Self { model, format: arch.format, tok, ids: Vec::new(), rng: rand::rngs::StdRng::from_os_rng() })
    }

    pub fn encode(&self, text: &str) -> crate::Result<Vec<u32>> {
        Ok(self.tok.encode(text, false).map_err(|e| format!("tokenize: {e}"))?.get_ids().to_vec())
    }

    pub fn decode(&self, ids: &[u32]) -> String { self.tok.decode(ids, false).unwrap_or_default() }

    pub fn reset(&mut self) -> crate::Result<()> {
        self.ids.clear();
        self.model.reset()
    }

    /// Reads the prompt (reusing the cache when the prompt extends what it holds); returns the cached count.
    pub fn read(&mut self, prompt: &[u32]) -> crate::Result<usize> {
        let reuse = !self.ids.is_empty() && prompt.len() > self.ids.len() && prompt[..self.ids.len()] == self.ids[..];
        if !reuse {
            self.reset()?;
        }
        let start = self.ids.len();
        self.model.prefill(&prompt[start..], start)?;
        self.ids = prompt.to_vec();
        Ok(start)
    }

    fn sample(&mut self, p: &Params) -> crate::Result<u32> {
        if p.temperature <= 0.0 {
            return self.model.argmax();
        }
        let z = self.model.logits()?;
        let mut idx: Vec<u32> = (0..z.len() as u32).collect();
        let k = if p.top_k > 0 { p.top_k.min(z.len()) } else { 1000.min(z.len()) };
        idx.select_nth_unstable_by(k - 1, |&a, &b| z[b as usize].total_cmp(&z[a as usize]));
        idx.truncate(k);
        idx.sort_by(|&a, &b| z[b as usize].total_cmp(&z[a as usize]));
        let m = z[idx[0] as usize];
        let mut probs: Vec<f32> = idx.iter().map(|&i| ((z[i as usize] - m) / p.temperature).exp()).collect();
        let total: f32 = probs.iter().sum();
        let mut keep = probs.len();
        if p.top_p < 1.0 {
            let mut c = 0.0;
            for (j, q) in probs.iter().enumerate() {
                c += q / total;
                if c >= p.top_p {
                    keep = j + 1;
                    break;
                }
            }
        }
        probs.truncate(keep);
        let total: f32 = probs.iter().sum();
        let mut r = self.rng.random::<f32>() * total;
        for (j, q) in probs.iter().enumerate() {
            r -= q;
            if r <= 0.0 {
                return Ok(idx[j]);
            }
        }
        Ok(idx[keep - 1])
    }

    /// Generates after `prompt`. `on_text(delta_tokens_text_so_far)` is called with the full decoded
    /// reply after each token; returning false stops. Returns the reply tokens and stats.
    pub fn generate(&mut self, prompt: &[u32], p: &Params, mut on_text: impl FnMut(&str) -> bool)
                    -> crate::Result<(Vec<u32>, Stats)> {
        if let Some(seed) = p.seed {
            self.rng = rand::rngs::StdRng::seed_from_u64(seed);
        }
        let t0 = Instant::now();
        let cached = self.read(prompt)?;
        let t1 = Instant::now();
        let mut out = Vec::new();
        let mut finish = "length";
        for _ in 0..p.max_tokens {
            let t = self.sample(p)?;
            if t == self.model.eos() {
                finish = "stop";
                break;
            }
            out.push(t);
            let text = self.decode(&out);
            // an unfinished UTF-8 character decodes as U+FFFD; wait for the next token
            if !text.ends_with('\u{FFFD}') && !on_text(&text) {
                finish = "stop";
                break;
            }
            if p.stop.iter().any(|s| !s.is_empty() && text.ends_with(s.as_str())) {
                finish = "stop";
                break;
            }
            let pos = self.ids.len();
            if pos + 1 >= self.model.max_ctx() {
                finish = "length";
                break;
            }
            self.model.step(t, pos)?;
            self.ids.push(t);
        }
        let stats = Stats {
            prompt_tokens: prompt.len(),
            cached_tokens: cached,
            completion_tokens: out.len(),
            prefill_s: (t1 - t0).as_secs_f64(),
            decode_s: t1.elapsed().as_secs_f64(),
            finish,
        };
        Ok((out, stats))
    }
}
