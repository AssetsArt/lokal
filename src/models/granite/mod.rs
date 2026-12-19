//! IBM Granite 3.0 1B A400M and the lokal-n1 compressed variant.
mod archive;
mod scoring;

use super::{weights::Weights, Arch, Embeds, Model, Options};
use crate::backend::{
    cuda::{Args, Cuda, Kernels},
    Device, Gpu, Ptr,
};
use crate::chat::Format;
use crate::Result;
use archive::{Archive, Packed};
use std::{path::Path, sync::Arc};

pub const ARCH: Arch = Arch {
    model_type: "lokal_n1_granite",
    format: Format::Granite,
    image: None,
    load,
};
pub const BASE: Arch = Arch {
    model_type: "granitemoe",
    ..ARCH
};
const VOCAB: usize = 49152;
const WIDTH: usize = 1024;

fn validate(c: &serde_json::Value, opt: &Options) -> Result<bool> {
    let research = c["model_type"] == ARCH.model_type;
    if !research && c["model_type"] != BASE.model_type {
        return Err("expected a Granite MoE".into());
    }
    for (key, value) in [
        ("vocab_size", VOCAB),
        ("hidden_size", WIDTH),
        ("intermediate_size", 512),
        ("num_attention_heads", 16),
        ("num_key_value_heads", 8),
        ("num_experts_per_tok", 8),
        ("num_local_experts", 32),
        ("num_hidden_layers", 24),
        ("eos_token_id", 0),
        ("max_position_embeddings", 4096),
    ] {
        if c[key] != value {
            return Err(format!("expected Granite 3.0 1B A400M with {key}={value}").into());
        }
    }
    for (key, value) in [
        ("attention_multiplier", 0.015625),
        ("embedding_multiplier", 12.),
        ("residual_multiplier", 0.22),
        ("logits_scaling", 6.),
        ("rms_norm_eps", 1e-6),
        ("rope_theta", 10000.),
    ] {
        if c[key].as_f64() != Some(value) {
            return Err(format!("unsupported Granite {key}").into());
        }
    }
    if c["attention_bias"] != false
        || c["hidden_act"] != "silu"
        || c["tie_word_embeddings"] != true
        || !c["rope_scaling"].is_null()
    {
        return Err("unsupported Granite attention or MLP configuration".into());
    }
    if research && (c["expert_sha256"] != archive::SHA || c["loop_passes"] != 3) {
        return Err("expected the three-pass lokal-n1 Granite configuration".into());
    }
    if opt.draft.is_some() || opt.kv_bits != 32 {
        return Err("Granite uses FP32 KV and has no drafter".into());
    }
    if !(2..=4096).contains(&opt.ctx) || opt.slots > 32 {
        return Err("Granite needs --ctx 2..4096 and at most 32 slots".into());
    }
    Ok(research)
}

struct Layer {
    pre: Ptr,
    post: Ptr,
    q: Ptr,
    k: Ptr,
    v: Ptr,
    o: Ptr,
    router: Ptr,
    gu: Ptr,
    down: Ptr,
    channel: Ptr,
    expert: Ptr,
}

struct Granite {
    d: Arc<Cuda>,
    ks: Kernels,
    layers: Vec<Layer>,
    table: Ptr,
    norm: Ptr,
    archive: Option<Archive>,
    gates: Ptr,
    ctx: usize,
    slots: usize,
    kv: Ptr,
    // Only the cache and output logits persist across calls. One workspace is shared by all slots.
    x: Ptr,
    y: Ptr,
    qkv: Ptr,
    attention: Ptr,
    ids: Ptr,
    weights: Ptr,
    inter: Ptr,
    prefix: Ptr,
    mid: Ptr,
    taps: Ptr,
    logits: Ptr,
}

fn load(dir: &Path, gpu: &Gpu, o: &Options) -> Result<Box<dyn Model>> {
    let cfg = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
    let research = validate(&cfg, o)?;
    let Gpu::Cuda(d) = gpu;
    d.set_pdl(false);
    let ks = d.kernels(
        "granite",
        include_str!("nvidia/kernels.cu"),
        &[
            "unpack_expert",
            "embed",
            "granite_norm",
            "project",
            "rope",
            "attend",
            "route",
            "gate_up",
            "down",
            "revisit",
        ],
        &[],
    )?;
    let files = if research || dir.join("model.safetensors").is_file() {
        vec![Weights::open(dir)?]
    } else {
        vec![
            Weights::from_file(&dir.join("model-00001-of-00002.safetensors"))?,
            Weights::from_file(&dir.join("model-00002-of-00002.safetensors"))?,
        ]
    };
    let weight = |key: &str, shape: &[usize]| -> Result<Ptr> {
        let f = files
            .iter()
            .find(|w| w.has(key))
            .ok_or_else(|| format!("missing tensor {key}"))?;
        d.upload(f.f32_bytes(key, shape)?)
    };
    let mut archive = research
        .then(|| Archive::open(&dir.join("experts.zip")))
        .transpose()?;
    let packed = archive.as_ref().map(|a| Packed::upload(d, a)).transpose()?;
    let table = weight("model.embed_tokens.weight", &[VOCAB, WIDTH])?;
    let norm = weight("model.norm.weight", &[WIDTH])?;
    let mut layers = Vec::new();
    for i in 0..24 {
        let w =
            |name: &str, shape: &[usize]| weight(&format!("model.layers.{i}.{name}.weight"), shape);
        let projection = |label: &str, name: &str, cols| -> Result<Ptr> {
            if let Some(p) = &packed {
                let signs = weight(&format!("rotations.{i}.{label}"), &[cols])?;
                let matrix = p.projection(d, &ks, i, label, signs)?;
                d.free(signs)?;
                Ok(matrix)
            } else {
                w(name, &[32, WIDTH, cols])
            }
        };
        let (channel, expert) = if let Some(a) = &archive {
            (
                d.upload(bytemuck::cast_slice(&a.channel[i * 2048..(i + 1) * 2048]))?,
                d.upload(bytemuck::cast_slice(&a.gains[i * 32..(i + 1) * 32]))?,
            )
        } else {
            (0, 0)
        };
        layers.push(Layer {
            pre: w("input_layernorm", &[WIDTH])?,
            post: w("post_attention_layernorm", &[WIDTH])?,
            q: w("self_attn.q_proj", &[WIDTH, WIDTH])?,
            k: w("self_attn.k_proj", &[512, WIDTH])?,
            v: w("self_attn.v_proj", &[512, WIDTH])?,
            o: w("self_attn.o_proj", &[WIDTH, WIDTH])?,
            router: w("block_sparse_moe.router.layer", &[32, WIDTH])?,
            gu: projection("gu", "block_sparse_moe.input_linear", WIDTH)?,
            down: projection("down", "block_sparse_moe.output_linear", 512)?,
            channel,
            expert,
        });
    }
    if let Some(p) = packed {
        p.free(d)?;
    }
    let gates = if let Some(a) = &mut archive {
        a.experts = Vec::new();
        d.upload(bytemuck::cast_slice(&a.gates))?
    } else {
        0
    };
    let slots = o.slots.max(1);
    let alloc = |n| d.alloc(n * 4);
    Ok(Box::new(Granite {
        d: d.clone(),
        ks,
        layers,
        table,
        norm,
        archive,
        gates,
        ctx: o.ctx,
        slots,
        kv: alloc(slots * if research { 48 } else { 24 } * o.ctx * WIDTH)?,
        x: alloc(WIDTH)?,
        y: alloc(WIDTH)?,
        qkv: alloc(2048)?,
        attention: alloc(WIDTH)?,
        ids: alloc(8)?,
        weights: alloc(8)?,
        inter: alloc(4096)?,
        prefix: alloc(WIDTH)?,
        mid: alloc(WIDTH)?,
        taps: alloc(5 * WIDTH)?,
        logits: alloc(slots * VOCAB)?,
    }))
}

impl Granite {
    fn launch(&self, kernel: &'static str, blocks: u32, threads: u32, args: Args) -> Result<()> {
        self.d
            .launch(&self.ks, kernel, (blocks, 1, 1), threads, 0, args)
    }

    fn project(&self, x: Ptr, w: Ptr, y: Ptr, n: usize, scale: f32, add: bool) -> Result<()> {
        self.launch(
            "project",
            (n / 8) as u32,
            256,
            Args::default().p(x).p(w).p(y).f(scale).i(add as i64),
        )
    }

    fn layer(&self, l: &Layer, kv: Ptr, pos: usize) -> Result<()> {
        let a = Args::default;
        self.launch("granite_norm", 1, 1024, a().p(self.x).p(l.pre).p(self.y))?;
        self.project(self.y, l.q, self.qkv, 1024, 1., false)?;
        self.project(self.y, l.k, self.qkv + 4096, 512, 1., false)?;
        self.project(self.y, l.v, self.qkv + 6144, 512, 1., false)?;
        self.launch("rope", 1, 1024, a().p(self.qkv).p(kv).i(pos as i64))?;
        self.launch(
            "attend",
            16,
            256,
            a().p(self.qkv).p(kv).i(pos as i64).p(self.attention),
        )?;
        self.project(self.attention, l.o, self.x, 1024, 0.22, true)?;
        self.launch("granite_norm", 1, 1024, a().p(self.x).p(l.post).p(self.y))?;
        self.launch(
            "route",
            1,
            1024,
            a().p(self.y)
                .p(l.router)
                .p(l.channel)
                .p(l.expert)
                .p(self.ids)
                .p(self.weights),
        )?;
        self.d.launch(
            &self.ks,
            "gate_up",
            (64, 8, 1),
            256,
            0,
            a().p(self.y).p(l.gu).p(self.ids).p(self.inter),
        )?;
        self.launch(
            "down",
            128,
            256,
            a().p(self.inter)
                .p(l.down)
                .p(self.ids)
                .p(self.weights)
                .p(l.channel)
                .p(self.x),
        )
    }

    fn token(
        &self,
        slot: usize,
        token: u32,
        pos: usize,
        row: Option<usize>,
        capture: bool,
    ) -> Result<()> {
        if token as usize >= VOCAB
            || slot >= self.slots
            || pos >= self.ctx
            || row.is_some_and(|r| r >= self.slots)
        {
            return Err("Granite token, position or slot out of range".into());
        }
        self.launch(
            "embed",
            1,
            1024,
            Args::default()
                .p(self.x)
                .p(self.table + token as u64 * 4096),
        )?;
        let repeated = self.archive.is_some();
        let depth = if repeated { 48 } else { 24 };
        for step in 0..depth {
            let (i, site) = visit(step, repeated);
            if repeated {
                match step {
                    6 => self.d.copy(self.prefix, self.x, 4096)?,
                    18 | 30 => self.launch(
                        "revisit",
                        1,
                        1024,
                        Args::default()
                            .p(self.x)
                            .p(self.prefix)
                            .p(self.mid)
                            .p(self.gates),
                    )?,
                    _ => {}
                }
            }
            let kv = self.kv + ((slot * depth + step) * self.ctx * WIDTH * 4) as u64;
            self.layer(&self.layers[i], kv, pos)?;
            if repeated && (step == 11 || step == 23) {
                self.d.copy(self.mid, self.x, 4096)?;
            }
            if capture {
                if let Some(j) = site {
                    self.d.copy(self.taps + (j * 4096) as u64, self.x, 4096)?;
                }
            }
        }
        if let Some(r) = row {
            self.launch(
                "granite_norm",
                1,
                1024,
                Args::default().p(self.x).p(self.norm).p(self.y),
            )?;
            self.project(
                self.y,
                self.table,
                self.logits + (r * VOCAB * 4) as u64,
                VOCAB,
                1. / 6.,
                false,
            )?;
        }
        Ok(())
    }
}

// Logical step selects the KV plane. The physical layer selects shared parameters.
fn visit(step: usize, repeated: bool) -> (usize, Option<usize>) {
    if !repeated {
        return (step, None);
    }
    let layer = match step {
        0..=5 => step,
        6..=41 => 6 + (step - 6) % 12,
        _ => step - 24,
    };
    (layer, [17, 29, 41, 45, 47].iter().position(|&x| x == step))
}

impl Model for Granite {
    fn device(&self) -> &dyn Device {
        self.d.as_ref()
    }
    fn max_ctx(&self) -> usize {
        self.ctx
    }
    fn slots(&self) -> usize {
        self.slots
    }
    fn eos(&self) -> u32 {
        0
    }
    // Attention only reads positions through the current one. New prompts overwrite every live row.
    fn reset(&mut self, _: usize) -> Result<()> {
        Ok(())
    }
    fn prefill(&mut self, slot: usize, ids: &[u32], pos: usize, embeds: &[Embeds]) -> Result<()> {
        if !embeds.is_empty() || ids.is_empty() || ids.len() > self.ctx.saturating_sub(pos) {
            return Err("Granite expects a nonempty text prompt within the context".into());
        }
        for (i, &id) in ids.iter().enumerate() {
            self.token(slot, id, pos + i, (i + 1 == ids.len()).then_some(0), false)?;
        }
        Ok(())
    }
    fn step(&mut self, rows: &[(usize, u32, usize)]) -> Result<()> {
        for (row, &(slot, id, pos)) in rows.iter().enumerate() {
            self.token(slot, id, pos, Some(row), false)?;
        }
        Ok(())
    }
    fn logits(&self, row: usize) -> Result<Vec<f32>> {
        if row >= self.slots {
            return Err("invalid Granite logit row".into());
        }
        let mut out = vec![0f32; VOCAB];
        self.d.read(
            self.logits + (row * VOCAB * 4) as u64,
            bytemuck::cast_slice_mut(&mut out),
        )?;
        Ok(out)
    }
    fn argmax(&self, rows: usize) -> Result<Vec<u32>> {
        (0..rows)
            .map(|r| {
                Ok(self
                    .logits(r)?
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0 as u32)
            })
            .collect()
    }
    fn rank(&mut self, slot: usize, input: &crate::rank::Input) -> Result<Vec<f32>> {
        self.score(slot, input)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn middle_visits_have_separate_cache_rows_and_taps() {
        let plan: Vec<_> = (0..48).map(|s| visit(s, true)).collect();
        let order = (0..6).chain((6..18).cycle().take(36)).chain(18..24);
        assert!(order.eq(plan.iter().map(|p| p.0)));
        let sites: Vec<_> = plan
            .iter()
            .filter_map(|&(l, s)| s.map(|i| (i, l)))
            .collect();
        assert_eq!(sites, [(0, 17), (1, 17), (2, 17), (3, 21), (4, 23)]);
        assert!((0..24).all(|i| visit(i, false) == (i, None)));
    }
}
