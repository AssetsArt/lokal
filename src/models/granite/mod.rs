//! IBM Granite 3.0 1B A400M and the lokal-n1 compressed variant.
mod archive;
mod kv;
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
// Cap the temporary workspace independently of the configured context length.
const TILE: usize = 64;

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
    if opt.draft.is_some() || !matches!(opt.kv_bits, None | Some(32 | 16 | 8)) {
        return Err("Granite requires --kv-bits 32, 16 or 8 and has no drafter".into());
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
    decision_ks: Option<Kernels>,
    branch_scoring: bool,
    long_scratch: Ptr,
    null_kv: Ptr,
    null_stats: Vec<[f32; 4]>,
    layers: Vec<Layer>,
    table: Ptr,
    table_row_bytes: u64,
    norm: Ptr,
    archive: Option<Archive>,
    gates: Ptr,
    ctx: usize,
    slots: usize,
    kv: kv::Cache,
    kv_stage: Option<Ptr>,
    // Only the cache and output logits persist across calls. One workspace is shared by all slots.
    decode: Option<usize>,
    input_ids: Ptr,
    x: Ptr,
    y: Ptr,
    query: Ptr,
    attention: Ptr,
    ids: Ptr,
    weights: Ptr,
    inter: Ptr,
    transformed: Ptr,
    rank_tmp: Ptr,
    active: Ptr,
    groups: Ptr,
    prefix: Ptr,
    mid: Ptr,
    taps: Ptr,
    logits: Ptr,
}

fn exact_bf16(data: &[u8]) -> bool {
    data.len() % 4 == 0 && data.chunks_exact(4).all(|w| w[0] == 0 && w[1] == 0)
}

fn load(dir: &Path, gpu: &Gpu, o: &Options) -> Result<Box<dyn Model>> {
    let cfg = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
    let research = validate(&cfg, o)?;
    let Gpu::Cuda(d) = gpu;
    d.set_pdl(false);
    let files = if research || dir.join("model.safetensors").is_file() {
        vec![Weights::open(dir)?]
    } else {
        vec![
            Weights::from_file(&dir.join("model-00001-of-00002.safetensors"))?,
            Weights::from_file(&dir.join("model-00002-of-00002.safetensors"))?,
        ]
    };
    // Both pinned releases store BF16-exact projections in FP32 containers.
    // For any other checkpoint preserve every bit by falling back to FP32.
    let compact_key = |k: &str| {
        k == "model.embed_tokens.weight"
            || k.contains(".self_attn.")
            || k.ends_with(".input_linear.weight")
            || k.ends_with(".output_linear.weight")
    };
    let compact = std::env::var_os("LOKAL_GRANITE_F32").is_none()
        && files.iter().all(|f| {
            f.names()
                .filter(|k| compact_key(k))
                .all(|k| f.bytes(k).is_ok_and(exact_bf16))
        });
    let page = match (o.kv_dynamic, d.page()) {
        (Some(false), _) => 0,
        (Some(true), 0) => {
            return Err("--kv-dynamic needs CUDA virtual memory (check LOKAL_VMM)".into())
        }
        (None, 0) => {
            eprintln!("CUDA virtual memory unavailable, using static Granite KV");
            0
        }
        (_, size) => size,
    };
    let layouts = kv::Layouts::new(o.ctx, if research { 48 } else { 24 }, o.kv_bits, page);
    let source = |layout: kv::Layout| {
        let mut source = layout.defines();
        if compact {
            source.push_str("#define GRANITE_BF16 1\n");
        }
        source.push_str(include_str!("nvidia/kernels.cu"));
        source.push_str(include_str!("nvidia/context.cu"));
        source
    };
    // Only the KV writer and reader depend on precision. Both paths share
    // the same weights, scratch buffers, and per-slot address reservation.
    let decision_ks = if o.kv_bits.is_none() {
        Some(d.kernels(
            "granite",
            &source(layouts.decision),
            &[
                "qkv_project",
                "attend",
                "branch_qkv",
                "branch_attend",
                "context_qkv",
                "context_project",
                "context_stage",
                "context_scores",
                "context_softmax",
                "context_values",
            ],
            &[],
        )?)
    } else {
        None
    };
    let ks = d.kernels(
        "granite",
        &source(layouts.text),
        &[
            "branch_project",
            "context_qkv",
            "context_project",
            "context_stage",
            "context_scores",
            "context_softmax",
            "context_values",
            "branch_stats",
            "branch_norm",
            "branch_qkv",
            "branch_attend",
            "set_token",
            "greedy",
            "pack_expert",
            "rotate_down",
            "group_tokens",
            "grouped_gu",
            "grouped_down",
            "packed_gu",
            "packed_down",
            "embed",
            "granite_norm",
            "project",
            "qkv_project",
            "quantize_kv",
            "combine",
            "attend",
            "route",
            "gate_up",
            "down",
            "revisit",
        ],
        &[],
    )?;
    let weight = |key: &str, shape: &[usize]| -> Result<Ptr> {
        let f = files
            .iter()
            .find(|w| w.has(key))
            .ok_or_else(|| format!("missing tensor {key}"))?;
        let raw = f.f32_bytes(key, shape)?;
        if compact && compact_key(key) {
            let data: Vec<u16> = raw
                .chunks_exact(4)
                .map(|word| u16::from_le_bytes([word[2], word[3]]))
                .collect();
            return d.upload(bytemuck::cast_slice(&data));
        }
        d.upload(raw)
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
                p.projection(d, &ks, i, label, signs)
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
    let branch_scoring = research
        && o.kv_bits.unwrap_or(32) == 32
        && std::env::var_os("LOKAL_SERIAL_CHOICES").is_none();
    let mut model = Granite {
        d: d.clone(),
        ks,
        decision_ks,
        branch_scoring,
        long_scratch: if branch_scoring
            && o.ctx >= 128
            && std::env::var_os("LOKAL_NO_LONG_ATTENTION").is_none()
        {
            alloc(2 * o.ctx * WIDTH)?
        } else {
            0
        },
        null_kv: if branch_scoring {
            alloc(48 * archive.as_ref().unwrap().null.len() * WIDTH)?
        } else {
            0
        },
        null_stats: Vec::new(),
        layers,
        table,
        table_row_bytes: if compact { 2048 } else { 4096 },
        norm,
        archive,
        gates,
        ctx: o.ctx,
        slots,
        kv: kv::Cache::new(d, layouts, slots)?,
        kv_stage: if o.kv_bits == Some(8) {
            Some(alloc(TILE * WIDTH)?)
        } else {
            None
        },
        decode: None,
        input_ids: alloc(TILE * 6)?, // IDs, four path words and a logit index per row
        x: alloc(TILE * WIDTH)?,
        y: alloc(TILE * WIDTH)?,
        query: alloc(TILE * WIDTH)?,
        attention: alloc(TILE * WIDTH)?,
        ids: alloc(TILE * 8)?,
        weights: alloc(TILE * 8)?,
        inter: alloc(TILE * 8192)?,
        transformed: alloc(TILE * 4096)?,
        rank_tmp: alloc(TILE * 8 * 12)?,
        groups: alloc(1 + TILE * 8 + 32 * 3)?,
        active: alloc(TILE * 16 * 12)?, // 16 Expert descriptors per token
        prefix: alloc(TILE * WIDTH)?,
        mid: alloc(TILE * WIDTH)?,
        taps: alloc(TILE * 5 * WIDTH)?,
        logits: alloc(slots.max(TILE) * VOCAB)?,
    };
    d.wait_for_initialization()?;
    // Capture only the single-slot incremental path. The token and position
    // are runtime inputs, and no host copy or allocation is part of the graph.
    if slots == 1
        && std::env::var_os("LOKAL_NO_GRAPH").is_none()
        && std::env::var_os("LOKAL_PROFILE").is_none()
    {
        d.begin_record()?;
        let captured = model.forward(
            1,
            0,
            -1,
            Some(0),
            false,
            false,
            model.table,
            model.input_ids,
            None,
        );
        let id = d.end_record()?;
        captured?;
        model.decode = Some(id);
    }
    Ok(Box::new(model))
}

impl Granite {
    fn launch(
        &self,
        batch: usize,
        kernel: &'static str,
        blocks: u32,
        threads: u32,
        args: Args,
    ) -> Result<()> {
        self.d.launch(
            &self.ks,
            kernel,
            (blocks, 1, batch as u32),
            threads,
            0,
            args,
        )
    }

    fn project(
        &self,
        batch: usize,
        x: Ptr,
        w: Ptr,
        y: Ptr,
        n: usize,
        scale: f32,
        add: bool,
    ) -> Result<()> {
        self.launch(
            batch,
            "project",
            (n / 8) as u32,
            256,
            Args::default()
                .p(x)
                .p(w)
                .p(y)
                .f(scale)
                .i(add as i64)
                .i(n as i64),
        )
    }

    fn branch_project(
        &self,
        count: usize,
        x: Ptr,
        matrix: Ptr,
        out: Ptr,
        stride: usize,
        scale: f32,
        add: bool,
    ) -> Result<()> {
        self.launch(
            count.div_ceil(4),
            "branch_project",
            (stride / 8) as u32,
            256,
            Args::default()
                .p(x)
                .p(matrix)
                .p(out)
                .f(scale)
                .i(add as i64)
                .i(stride as i64)
                .i(count as i64),
        )
    }

    // A complete causal tile has 64 query tokens. Each pair of query
    // heads shares a key/value head. Keep the exact FP32 reduction order.
    fn long_attention(&self, ks: &Kernels, kv: Ptr, offset: i32) -> Result<()> {
        let n = offset as u32 + TILE as u32;
        let storage = self.long_scratch;
        let scores = storage + n as u64 * WIDTH as u64 * 4;
        let a = Args::default;
        self.d.launch(
            ks,
            "context_stage",
            (n / 16, 8, 1),
            256,
            0,
            a().p(kv).p(storage).i(n as i64),
        )?;
        self.d.launch(
            ks,
            "context_scores",
            (n.div_ceil(128), 8, 32),
            128,
            0,
            a().p(self.query).p(storage).i(offset as i64).p(scores),
        )?;
        self.d.launch(
            ks,
            "context_softmax",
            (1024, 1, 1),
            256,
            0,
            a().p(scores).i(offset as i64),
        )?;
        self.d.launch(
            ks,
            "context_values",
            (64, 8, 1),
            256,
            0,
            a().p(scores).p(storage).i(offset as i64).p(self.attention),
        )
    }

    fn layer(
        &self,
        batch: usize,
        l: &Layer,
        kv_ks: &Kernels,
        kv: Ptr,
        pos: i32,
        ready: bool,
        next: Ptr,
        tree: bool,
        long: bool,
    ) -> Result<()> {
        let a = Args::default;
        if !ready {
            self.launch(
                batch,
                "granite_norm",
                1,
                1024,
                a().p(self.x).p(l.pre).p(self.y),
            )?;
        }
        let params = if tree {
            self.input_ids + (TILE * 4) as u64
        } else {
            self.input_ids
        };
        let args = a()
            .p(self.y)
            .p(l.q)
            .p(l.k)
            .p(l.v)
            .p(self.query)
            .p(self.kv_stage.unwrap_or(kv))
            .i(pos as i64);
        let tiled = long || (tree && batch >= 16);
        let (kernel, grid, args) = if tiled {
            (
                "context_qkv",
                (128, 1, batch.div_ceil(4) as u32),
                args.p(if tree { params } else { 0 }).i(batch as i64),
            )
        } else if tree {
            (
                "branch_qkv",
                (512, 1, batch.div_ceil(4) as u32),
                args.p(params).i(batch as i64),
            )
        } else {
            ("qkv_project", (512, 1, batch as u32), args.p(params))
        };
        self.d.launch(kv_ks, kernel, grid, 128, 0, args)?;
        if let Some(stage) = self.kv_stage {
            self.launch(
                batch,
                "quantize_kv",
                2,
                256,
                a().p(stage).p(kv).i(pos as i64).p(self.input_ids),
            )?;
        }
        if long {
            self.long_attention(kv_ks, kv, pos)?;
        } else {
            self.d.launch(
                kv_ks,
                if tree { "branch_attend" } else { "attend" },
                (16, 1, batch as u32),
                256,
                0,
                a().p(self.query)
                    .p(kv)
                    .i(pos as i64)
                    .p(params)
                    .p(self.attention),
            )?;
        }
        if tiled {
            self.launch(
                batch.div_ceil(4),
                "context_project",
                64,
                128,
                a().p(self.attention).p(l.o).p(self.x).i(batch as i64),
            )?;
        } else if tree {
            self.branch_project(batch, self.attention, l.o, self.x, 1024, 0.22, true)?;
        } else {
            self.project(batch, self.attention, l.o, self.x, 1024, 0.22, true)?;
        }
        let packed = self.archive.is_some();
        self.launch(
            batch,
            "route",
            1,
            1024,
            a().p(self.x)
                .p(l.post)
                .p(l.router)
                .p(l.channel)
                .p(l.expert)
                .p(self.ids)
                .p(self.weights)
                .p(if packed { l.gu } else { 0 })
                .p(if packed { self.transformed } else { self.y })
                .p(self.rank_tmp)
                .p(l.down)
                .p(self.active),
        )?;
        if packed {
            let grouped = batch >= 16;
            if grouped {
                self.launch(
                    1,
                    "group_tokens",
                    1,
                    512,
                    a().p(self.ids).p(self.groups).i((batch * 8) as i64),
                )?;
            }
            let grid = |blocks| {
                if grouped {
                    // Rounding each expert up to four costs at most 32 * 3 extra slots.
                    (blocks, (batch * 2 + 24) as u32, 1)
                } else {
                    (8, blocks, batch as u32)
                }
            };
            let args = a()
                .p(self.transformed)
                .p(self.active)
                .p(self.rank_tmp)
                .p(self.inter);
            self.d.launch(
                &self.ks,
                if grouped { "grouped_gu" } else { "packed_gu" },
                grid(128),
                128,
                0,
                if grouped { args.p(self.groups) } else { args },
            )?;
            self.launch(
                batch,
                "rotate_down",
                8,
                512,
                a().p(self.inter)
                    .p(self.active)
                    .p(self.transformed)
                    .p(self.rank_tmp),
            )?;
            let args = a()
                .p(self.transformed)
                .p(self.active)
                .p(self.rank_tmp)
                .p(self.weights)
                .p(self.inter);
            self.d.launch(
                &self.ks,
                if grouped {
                    "grouped_down"
                } else {
                    "packed_down"
                },
                grid(256),
                128,
                0,
                if grouped { args.p(self.groups) } else { args },
            )?;
            return self.launch(
                batch,
                "combine",
                1,
                1024,
                a().p(self.inter).p(l.channel).p(self.x).p(next).p(self.y),
            );
        }
        self.d.launch(
            &self.ks,
            "gate_up",
            (64, 8, batch as u32),
            256,
            0,
            a().p(self.y).p(l.gu).p(self.ids).p(self.inter),
        )?;
        self.launch(
            batch,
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

    // All positions in this tile share one sequence. Each layer stores every
    // K/V before launching attention, whose per-row bound enforces causality.
    fn tile(
        &mut self,
        slot: usize,
        tokens: &[u32],
        pos: usize,
        row: Option<usize>,
        capture: bool,
        all_logits: bool,
    ) -> Result<()> {
        let batch = tokens.len();
        if batch == 0
            || batch > TILE
            || tokens.iter().any(|&t| t as usize >= VOCAB)
            || slot >= self.slots
            || batch > self.ctx.saturating_sub(pos)
            || row.is_some_and(|r| r >= self.slots || (all_logits && r != 0))
        {
            return Err("Granite token, position or slot out of range".into());
        }
        self.kv.ensure(&self.d, slot, pos + batch)?;
        // The recorded graph is specialized for the text layout. A one-token
        // decision prefix must use the decision kernels as well.
        if batch == 1 && !capture && !all_logits && row == Some(0) && !self.kv.is_decision(slot) {
            if let Some(id) = self.decode {
                self.launch(
                    1,
                    "set_token",
                    1,
                    1,
                    Args::default()
                        .p(self.input_ids)
                        .i(tokens[0] as i64)
                        .i(pos as i64),
                )?;
                return self.d.replay(id);
            }
        }
        let (table, ids) = if batch == 1 {
            (self.table + tokens[0] as u64 * self.table_row_bytes, 0)
        } else {
            self.d.write(self.input_ids, bytemuck::cast_slice(tokens))?;
            (self.table, self.input_ids)
        };
        self.forward(
            batch, slot, pos as i32, row, capture, all_logits, table, ids, None,
        )
    }

    fn forward(
        &self,
        batch: usize,
        slot: usize,
        pos: i32,
        row: Option<usize>,
        capture: bool,
        all_logits: bool,
        table: Ptr,
        ids: Ptr,
        branch: Option<(usize, bool)>,
    ) -> Result<()> {
        let branch_rows = branch.map(|v| v.0);
        let long = self.long_scratch != 0
            && self.kv.is_decision(slot)
            && batch == TILE
            && pos >= 64
            && pos % 64 == 0
            && branch.is_none_or(|v| v.1);
        self.launch(
            batch,
            "embed",
            1,
            1024,
            Args::default().p(self.x).p(table).p(ids),
        )?;
        let kv_ks = if self.kv.is_decision(slot) {
            self.decision_ks.as_ref().unwrap_or(&self.ks)
        } else {
            &self.ks
        };
        let repeated = self.archive.is_some();
        let depth = if repeated { 48 } else { 24 };
        let mut ready = false;
        for step in 0..depth {
            let (i, site) = visit(step, repeated);
            if repeated {
                match step {
                    6 => self.d.copy(self.prefix, self.x, batch * 4096)?,
                    18 | 30 => self.launch(
                        batch,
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
            let kv = self.kv.plane(slot, step);
            // Revisit gates modify the residual before their first layer.
            // Other packed steps can consume the preceding fused RMSNorm.
            let next = if repeated && !matches!(step + 1, 18 | 30 | 48) {
                self.layers[visit(step + 1, true).0].pre
            } else {
                0
            };
            self.layer(
                batch,
                &self.layers[i],
                kv_ks,
                kv,
                pos,
                ready,
                next,
                branch_rows.is_some(),
                long,
            )?;
            ready = next != 0;
            if repeated && (step == 11 || step == 23) {
                self.d.copy(self.mid, self.x, batch * 4096)?;
            }
            if capture {
                if let Some(j) = site {
                    self.d
                        .copy(self.taps + (j * batch * 4096) as u64, self.x, batch * 4096)?;
                }
            }
        }
        if let Some(n) = branch_rows {
            if n > 0 {
                self.launch(
                    n,
                    "branch_norm",
                    1,
                    1024,
                    Args::default()
                        .p(self.x)
                        .p(self.norm)
                        .p(self.y)
                        .p(self.input_ids + (5 * TILE * 4) as u64),
                )?;
                self.branch_project(n, self.y, self.table, self.logits, VOCAB, 1. / 6., false)?;
            }
        } else if let Some(r) = row {
            let n = if all_logits { batch } else { 1 };
            self.launch(
                n,
                "granite_norm",
                1,
                1024,
                Args::default()
                    .p(self.x + ((batch - n) * 4096) as u64)
                    .p(self.norm)
                    .p(self.y),
            )?;
            self.project(
                n,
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
    // Retain cache across conversation extensions. A new conversation drops its predecessor.
    fn reset(&mut self, slot: usize) -> Result<()> {
        self.kv.reset(&self.d, slot)
    }
    fn prefill(&mut self, slot: usize, ids: &[u32], pos: usize, embeds: &[Embeds]) -> Result<()> {
        if !embeds.is_empty() || ids.is_empty() || ids.len() > self.ctx.saturating_sub(pos) {
            return Err("Granite expects a nonempty text prompt within the context".into());
        }
        for (i, tile) in ids.chunks(TILE).enumerate() {
            let start = i * TILE;
            self.tile(
                slot,
                tile,
                pos + start,
                (start + tile.len() == ids.len()).then_some(0),
                false,
                false,
            )?;
        }
        Ok(())
    }
    fn step(&mut self, rows: &[(usize, u32, usize)]) -> Result<()> {
        for (row, &(slot, id, pos)) in rows.iter().enumerate() {
            self.tile(slot, &[id], pos, Some(row), false, false)?;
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
        if rows > self.slots {
            return Err("Granite logit row out of range".into());
        }
        if rows == 0 {
            return Ok(vec![]);
        }
        // Reuse the input ID scratch once the queued projections have consumed it.
        self.launch(
            1,
            "greedy",
            rows as u32,
            512,
            Args::default().p(self.logits).p(self.input_ids),
        )?;
        let mut ids = vec![0u32; rows];
        self.d
            .read(self.input_ids, bytemuck::cast_slice_mut(&mut ids))?;
        Ok(ids)
    }
    fn decide(
        &mut self,
        slot: usize,
        state: &[u32],
        questions: &[crate::decision::Input],
    ) -> Result<Vec<Vec<f32>>> {
        let ids = state.iter().chain(questions.iter().flat_map(|q| {
            q.prefix
                .iter()
                .chain(q.choices.iter().flat_map(|(tokens, _)| tokens.iter()))
        }));
        if ids.into_iter().any(|&id| id as usize >= VOCAB) {
            return Err("Granite token outside vocabulary".into());
        }
        // Decisions cannot reuse their branch cache after returning.
        if slot >= self.slots {
            return Err("Granite decision slot out of range".into());
        }
        self.kv.begin_decision(&self.d, slot)?;
        let result = self.score_questions(slot, state, questions);
        self.kv.reset(&self.d, slot)?;
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn compact_storage_only_when_projection_is_exact() {
        let bytes = [0.5f32, -2., -0., 1.125];
        assert!(exact_bf16(bytemuck::cast_slice(&bytes)));
        assert!(!exact_bf16(&1.00001f32.to_le_bytes()));
        assert!(!exact_bf16(&[0, 0, 0]));
    }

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
