//! A loaded model with its conversation slots, and generation: one reply at a time (`generate`), or
//! several written together (`start`, then `take` / `step` for all of them, then `finish`).
//!
//! A short prompt that arrives while other replies are being written can be read one token per step, in
//! the same steps as their tokens (`start` with `join`), instead of stopping them for its own pass.

use crate::chat::Format;
use crate::media::Picture;
use crate::models::{Embeds, ImageTokens, Model, Options, SpecIn};
use rand::{Rng, SeedableRng};
use std::time::Instant;
use tokenizers::Tokenizer;

/// Greedy steps with a drafter only while at most this many replies share a step (LOKAL_SPEC=N sets one, 0 = off;
/// none by default)
const SPEC_MAX_DEFAULT: usize = usize::MAX;
/// ... and while every conversation holds fewer tokens than this (LOKAL_SPEC_CTX=N sets one; none by default)
const SPEC_CTX_DEFAULT: usize = usize::MAX;

#[derive(Clone, Debug)]
pub struct Params {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub max_tokens: usize,
    pub seed: Option<u64>,
    pub stop: Vec<String>,
    /// keep writing past the end-of-text token (speed measurements; vLLM's ignore_eos)
    pub ignore_eos: bool,
}

impl Default for Params {
    fn default() -> Self {
        Self { temperature: 1.0, top_p: 1.0, top_k: 0, max_tokens: 8192, seed: None, stop: Vec::new(), ignore_eos: false }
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

/// An image of a prompt: its tokens are prompt[at..at + tokens] (the model's pad token), their input
/// embeddings the model's encoding of `pic`.
pub struct Image {
    pub at: usize,
    pub tokens: usize,
    pub pic: Picture,
    /// `pic.key()`: tells images apart in cached conversations
    pub key: u64,
}

/// Places images in a prompt: each `marker pad` the chat template wrote (one per image, in order) becomes
/// `marker` and the image's `tokens(w, h)` pads.
pub fn place_images(ids: Vec<u32>, spec: Option<ImageTokens>, pics: Vec<Picture>) -> crate::Result<(Vec<u32>, Vec<Image>)> {
    let Some(spec) = spec else {
        return if pics.is_empty() { Ok((ids, Vec::new())) } else { Err("this model does not read images".into()) };
    };
    let mut out = Vec::with_capacity(ids.len());
    let mut images = Vec::new();
    let mut pics = pics.into_iter();
    let mut i = 0;
    while i < ids.len() {
        out.push(ids[i]);
        if ids[i] == spec.marker && ids.get(i + 1) == Some(&spec.pad) {
            let pic = pics.next().ok_or("the prompt has more image places than images")?;
            let tokens = (spec.tokens)(pic.w, pic.h);
            images.push(Image { at: out.len(), tokens, key: pic.key(), pic });
            out.extend(std::iter::repeat_n(spec.pad, tokens));
            i += 2;
        } else {
            i += 1;
        }
    }
    if pics.next().is_some() {
        return Err("the chat template wrote fewer image places than there are images".into());
    }
    Ok((out, images))
}

/// (at, tokens, key) of the images whose tokens are in the first `len` tokens.
fn image_marks(images: impl Iterator<Item = (usize, usize, u64)>, len: usize) -> Vec<(usize, usize, u64)> {
    images.filter(|m| m.0 < len).collect()
}

/// A conversation slot of the model.
#[derive(Default)]
struct Slot {
    /// tokens whose effects are in the slot's caches, in order
    ids: Vec<u32>,
    /// the images among them: (at, tokens, key)
    imgs: Vec<(usize, usize, u64)>,
    busy: bool,
    used: u64,
    /// the model may hold cache memory for the slot (cleared when the slot is reset)
    held: bool,
}

/// A reply being written.
pub struct Seq {
    slot: usize,
    params: Params,
    rng: rand::rngs::StdRng,
    /// the token sampled last, not yet taken
    next: u32,
    /// tokens a speculative step wrote before `next` (already read by the model), not yet taken
    queue: std::collections::VecDeque<u32>,
    pub out: Vec<u32>,
    /// the reply decoded so far (whole characters)
    pub text: String,
    /// incremental decoding: out[p0..p1] was decoded last, as the context of the next piece
    p0: usize,
    p1: usize,
    /// prompt tokens still to read, one per step (joined to running replies)
    pending: Vec<u32>,
    fed: usize,
    stats: Stats,
    t0: Instant,
    started: Instant,
}

impl Seq {
    /// Whether the prompt is read and the reply is being written (`take` applies).
    pub fn ready(&self) -> bool { self.fed >= self.pending.len() }
}

pub struct Engine {
    pub model: Box<dyn Model>,
    /// how the model writes its replies
    pub format: Format,
    pub tok: Tokenizer,
    /// how images enter the model's prompts (None: text only)
    pub image: Option<ImageTokens>,
    slots: Vec<Slot>,
    clock: u64,
    rng: rand::rngs::StdRng,
}

/// A token from logits z with temperature / top-k / top-p.
fn sample(z: &[f32], p: &Params, rng: &mut impl Rng) -> u32 {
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
    let mut r = rng.random::<f32>() * total;
    for (j, q) in probs.iter().enumerate() {
        r -= q;
        if r <= 0.0 {
            return idx[j];
        }
    }
    idx[keep - 1]
}

impl Engine {
    /// `slots`: conversations held at once (0 = as many as fit in GPU memory).
    /// `draft`: a DFlash2 drafter's folder (speculative decoding).
    pub fn load(dir: &std::path::Path, max_ctx: Option<usize>, chunk: usize, slots: usize, kv_bits: Option<usize>, kv_dynamic: bool,
                draft: Option<std::path::PathBuf>) -> crate::Result<Self> {
        let arch = crate::models::arch(dir)?;
        let granite = matches!(arch.format, Format::Granite);
        if kv_dynamic && !granite { return Err("--kv-dynamic is for Granite only".into()); }
        let max_ctx = max_ctx.unwrap_or(if granite { 4096 } else { 32768 });
        let kv_bits = kv_bits.unwrap_or(if granite { 32 } else { 16 });
        let gpu = crate::backend::open()?;
        let model = (arch.load)(dir, &gpu, &Options { ctx: max_ctx, chunk, slots, kv_bits, kv_dynamic, draft })?;
        let tok = Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| format!("tokenizer.json: {e}"))?;
        let slots = (0..model.slots()).map(|_| Slot::default()).collect();
        Ok(Self { model, format: arch.format, tok, image: arch.image, slots, clock: 0, rng: rand::rngs::StdRng::from_os_rng() })
    }

    pub fn encode(&self, text: &str) -> crate::Result<Vec<u32>> {
        Ok(self.tok.encode(text, false).map_err(|e| format!("tokenize: {e}"))?.get_ids().to_vec())
    }

    pub fn decode(&self, ids: &[u32]) -> String { self.tok.decode(ids, false).unwrap_or_default() }

    /// Forgets every slot's conversation (the next prompts are read from the start).
    pub fn reset(&mut self) {
        for s in &mut self.slots {
            s.ids.clear();
            s.imgs.clear();
        }
    }

    pub fn free_slots(&self) -> usize { self.slots.iter().filter(|s| !s.busy).count() }

    /// A free slot for `prompt`: the one whose conversation `prompt` extends the most (its cache is reused; its
    /// images must be the same), else the one used longest ago (cleared). Returns (slot, cached tokens).
    fn acquire(&mut self, prompt: &[u32], images: &[Image]) -> crate::Result<(usize, usize)> {
        let marks = |len| image_marks(images.iter().map(|m| (m.at, m.tokens, m.key)), len);
        let reuse = self
            .slots
            .iter()
            .enumerate()
            .filter(|(_, s)| !s.busy && !s.ids.is_empty() && prompt.len() > s.ids.len() && prompt[..s.ids.len()] == s.ids[..])
            .filter(|(_, s)| s.imgs == marks(s.ids.len()))
            .max_by_key(|(_, s)| s.ids.len())
            .map(|(i, _)| i);
        let (i, cached) = match reuse {
            Some(i) => (i, self.slots[i].ids.len()),
            None => {
                let i = self
                    .slots
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| !s.busy)
                    .min_by_key(|(_, s)| s.used)
                    .map(|(i, _)| i)
                    .ok_or("all conversation slots are busy")?;
                self.slots[i].ids.clear();
                self.slots[i].imgs.clear();
                self.model.reset(i)?;
                (i, 0)
            }
        };
        self.clock += 1;
        let s = &mut self.slots[i];
        s.held = true;
        s.busy = true;
        s.used = self.clock;
        Ok((i, cached))
    }

    /// Reads `prompt` into a slot (reusing what it holds); its last logits are row 0. Returns (slot, cached).
    fn read_into(&mut self, prompt: &[u32], images: &[Image]) -> crate::Result<(usize, usize)> {
        let (slot, cached) = self.acquire(prompt, images)?;
        self.fill(slot, prompt, cached, images)?;
        Ok((slot, cached))
    }

    /// Reads prompt[cached..] into an acquired slot, encoding the images not cached yet (the slot is released
    /// on an error).
    fn fill(&mut self, slot: usize, prompt: &[u32], cached: usize, images: &[Image]) -> crate::Result<()> {
        if let Err(e) = self.prefill_with_images(slot, prompt, cached, images) {
            self.release(slot, false);
            return Err(e);
        }
        let s = &mut self.slots[slot];
        s.ids = prompt.to_vec();
        s.imgs = image_marks(images.iter().map(|m| (m.at, m.tokens, m.key)), prompt.len());
        Ok(())
    }

    /// Frees the cache memory of the conversation kept longest without use (not busy, not `except`); false: none.
    fn evict(&mut self, except: &[usize]) -> crate::Result<bool> {
        let Some(i) = self
            .slots
            .iter()
            .enumerate()
            .filter(|(i, s)| !s.busy && s.held && !except.contains(i))
            .min_by_key(|(_, s)| s.used)
            .map(|(i, _)| i)
        else {
            return Ok(false);
        };
        self.slots[i].ids.clear();
        self.slots[i].imgs.clear();
        self.slots[i].held = false;
        self.model.reset(i)?;
        Ok(true)
    }

    /// Runs `f` again after freeing idle conversations while the model's cache memory is full.
    fn with_room<T>(&mut self, busy: &[usize], mut f: impl FnMut(&mut Self) -> crate::Result<T>) -> crate::Result<T> {
        loop {
            match f(self) {
                // idle conversations first, then memory kept for prompt speed
                Err(e) if e.to_string() == crate::models::KV_FULL && (self.evict(busy)? || self.model.shrink()?) => continue,
                r => return r,
            }
        }
    }

    fn prefill_with_images(&mut self, slot: usize, prompt: &[u32], cached: usize, images: &[Image]) -> crate::Result<()> {
        // (first prompt index, rows) of each image with tokens not cached; an image partly cached from `cached` on
        let mut enc: Vec<(usize, Vec<f32>, usize)> = Vec::new();
        for im in images.iter().filter(|im| im.at + im.tokens > cached) {
            if im.at + im.tokens > prompt.len() {
                return Err("an image's tokens run past the prompt".into());
            }
            let rows = self.model.encode_image(&im.pic)?;
            if rows.is_empty() || rows.len() % im.tokens != 0 {
                return Err(format!("image encoder gave {} values for {} tokens", rows.len(), im.tokens).into());
            }
            let skip = cached.saturating_sub(im.at);
            let hid = rows.len() / im.tokens;
            enc.push((im.at + skip - cached, rows, skip * hid));
        }
        let embeds: Vec<Embeds> = enc.iter().map(|(at, rows, from)| Embeds { at: *at, rows: &rows[*from..] }).collect();
        self.with_room(&[slot], |e| e.model.prefill(slot, &prompt[cached..], cached, &embeds))
    }

    fn release(&mut self, slot: usize, keep: bool) {
        let s = &mut self.slots[slot];
        s.busy = false;
        if !keep {
            s.ids.clear();
            s.imgs.clear();
        }
    }

    pub fn decide(&mut self, batch: &crate::systemone::Batch) -> crate::Result<Vec<Vec<f32>>> {
        let (slot, _) = self.acquire(&[], &[])?;
        let result = self.with_room(&[slot], |e| e.model.decide(slot, &batch.state, &batch.questions));
        self.release(slot, false);
        result
    }

    /// Reads a prompt only (speed measurement); returns the cached count.
    pub fn read(&mut self, prompt: &[u32]) -> crate::Result<usize> {
        let (slot, cached) = self.read_into(prompt, &[])?;
        self.release(slot, true);
        Ok(cached)
    }

    /// Starts a reply: reads the prompt and samples the first token. `join` > 0: when the prompt has at most
    /// that many tokens not cached (and no image among them), it is read one token per step with the other
    /// replies instead. `images`: the prompt's images, in order.
    pub fn start(&mut self, prompt: &[u32], images: &[Image], params: Params, join: usize) -> crate::Result<Seq> {
        let t0 = Instant::now();
        let rng = match params.seed {
            Some(seed) => rand::rngs::StdRng::seed_from_u64(seed),
            None => rand::rngs::StdRng::from_rng(&mut self.rng),
        };
        if join > 0 {
            let (slot, cached) = self.acquire(prompt, images)?;
            if prompt.len() - cached <= join && images.iter().all(|im| im.at + im.tokens <= cached) {
                self.slots[slot].ids = prompt[..cached].to_vec();
                let stats = Stats { prompt_tokens: prompt.len(), cached_tokens: cached, ..Default::default() };
                return Ok(Seq { slot, params, rng, next: 0, queue: Default::default(), out: Vec::new(), text: String::new(), p0: 0, p1: 0,
                                pending: prompt[cached..].to_vec(), fed: 0, stats, t0, started: t0 });
            }
            // a longer prompt: read it now
            self.fill(slot, prompt, cached, images)?;
            return self.begin(slot, cached, prompt.len(), params, rng, t0);
        }
        let (slot, cached) = self.read_into(prompt, images)?;
        self.begin(slot, cached, prompt.len(), params, rng, t0)
    }

    /// The reply after its prompt is read (logits in row 0): samples the first token.
    fn begin(&mut self, slot: usize, cached: usize, prompt_tokens: usize, params: Params, mut rng: rand::rngs::StdRng,
             t0: Instant) -> crate::Result<Seq> {
        let next = if params.temperature <= 0.0 {
            self.model.argmax(1).map(|v| v[0])
        } else {
            self.model.logits(0).map(|z| sample(&z, &params, &mut rng))
        };
        let next = match next {
            Ok(n) => n,
            Err(e) => {
                self.release(slot, false);
                return Err(e);
            }
        };
        let stats = Stats { prompt_tokens, cached_tokens: cached, prefill_s: t0.elapsed().as_secs_f64(), ..Default::default() };
        Ok(Seq { slot, params, rng, next, queue: Default::default(), out: Vec::new(), text: String::new(), p0: 0, p1: 0, pending: Vec::new(), fed: 0,
                 stats, t0, started: Instant::now() })
    }

    /// Takes the sampled token into the reply. Returns whether the text grew, and the finish reason when the
    /// reply is complete (then call `finish`, not `step`).
    pub fn take(&mut self, q: &mut Seq) -> (bool, Option<&'static str>) {
        if !q.ready() {
            return (false, None);
        }
        let mut grew = false;
        while let Some(tok) = q.queue.pop_front() {
            let (g, f) = self.take_one(q, tok);
            grew |= g;
            if f.is_some() {
                q.queue.clear();
                return (grew, f);
            }
        }
        let (g, f) = self.take_one(q, q.next);
        (grew || g, f)
    }

    fn take_one(&mut self, q: &mut Seq, tok: u32) -> (bool, Option<&'static str>) {
        if tok == self.model.eos() && !q.params.ignore_eos {
            return (false, Some("stop"));
        }
        q.out.push(tok);
        // decode only the new tokens, after the last piece as context; an unfinished character waits
        let prev = self.decode(&q.out[q.p0..q.p1]);
        let cur = self.decode(&q.out[q.p0..]);
        let grew = match cur.strip_prefix(prev.as_str()) {
            Some(new) if !new.is_empty() && !new.ends_with('\u{FFFD}') => {
                q.text.push_str(new);
                q.p0 = q.p1;
                q.p1 = q.out.len();
                true
            }
            Some(_) => false,
            None => {
                // the context changed how earlier tokens decode: decode the reply again
                let all = self.decode(&q.out);
                let grew = all.len() > q.text.len() && !all.ends_with('\u{FFFD}');
                if grew {
                    q.text = all;
                    q.p0 = q.out.len().saturating_sub(1);
                    q.p1 = q.out.len();
                }
                grew
            }
        };
        let stop = q.params.stop.iter().any(|s| !s.is_empty() && q.text.ends_with(s.as_str()));
        let pos = self.slots[q.slot].ids.len();
        let finish = if stop {
            Some("stop")
        } else if q.out.len() >= q.params.max_tokens || pos + 1 >= self.model.max_ctx() {
            Some("length")
        } else {
            None
        };
        (grew, finish)
    }

    /// Writes one token for each reply (their taken tokens) and samples the next ones. A reply still reading its
    /// prompt gives its next prompt tokens: as many as the model takes in one step (`max_rows`, shared by the
    /// prompts in order), else one.
    pub fn step(&mut self, qs: &mut [&mut Seq]) -> crate::Result<()> {
        // speculative steps when a drafter is loaded and every reply is writing with plain sampling; when all of
        // them are greedy, optionally only while at most LOKAL_SPEC replies share the step (0: never draft). No
        // limit by default: with verify steps of many rows on their own kernels, greedy chat gains at every width
        // measured (G4 lb3, plain -> --draft tok/s: 16 users 1,104 -> 1,376, 24 1,524 -> 1,810, 32 1,925 -> 2,158,
        // 48 2,074 -> 2,254, 64 2,180 -> 2,887). Sampled replies gain at every width as well.
        // Optionally only while every conversation is shorter than LOKAL_SPEC_CTX tokens (verify steps attend with
        // attend_conv, which reads each key once for a conversation's 8 rows: G4 lb3, 1 reply, 73K tokens 103 -> 178
        // tok/s, so there is no limit by default).
        static SPEC_MAX: std::sync::OnceLock<(usize, usize)> = std::sync::OnceLock::new();
        let (spec_max, spec_ctx) = *SPEC_MAX.get_or_init(|| {
            let env = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
            (env("LOKAL_SPEC", SPEC_MAX_DEFAULT), env("LOKAL_SPEC_CTX", SPEC_CTX_DEFAULT))
        });
        let blk = self.model.spec_block();
        let greedy = qs.iter().all(|q| q.params.temperature <= 0.0);
        if blk > 0
            && spec_max > 0
            && (qs.len() <= spec_max || !greedy)
            && qs.iter().all(|q| q.ready() && q.params.top_p >= 1.0 && q.params.top_k == 0
                                 && self.slots[q.slot].ids.len() + blk + 1 < self.model.max_ctx()
                                 && self.slots[q.slot].ids.len() < spec_ctx)
        {
            return self.spec_step(qs);
        }
        let mut spare = self.model.max_rows().saturating_sub(qs.len());
        let each = self.model.max_rows_each().max(1);
        // rows: the prompts' earlier tokens first, then one row per reply (its logits row)
        let mut extra: Vec<(usize, u32, usize)> = Vec::new();
        let mut main: Vec<(usize, u32, usize)> = Vec::with_capacity(qs.len());
        let mut feed: Vec<usize> = Vec::with_capacity(qs.len());
        for q in qs.iter() {
            let pos = self.slots[q.slot].ids.len();
            if q.ready() {
                main.push((q.slot, q.next, pos));
                feed.push(0);
                continue;
            }
            let k = (q.pending.len() - q.fed).min(1 + spare).min(each);
            spare -= k - 1;
            for j in 0..k - 1 {
                extra.push((q.slot, q.pending[q.fed + j], pos + j));
            }
            main.push((q.slot, q.pending[q.fed + k - 1], pos + k - 1));
            feed.push(k);
        }
        let n_out = main.len();
        let rows: Vec<(usize, u32, usize)> = extra.into_iter().chain(main).collect();
        let busy: Vec<usize> = rows.iter().map(|r| r.0).collect();
        self.with_room(&busy, |e| e.model.step_rows(&rows, n_out))?;
        for (q, &k) in qs.iter_mut().zip(&feed) {
            if k == 0 {
                self.slots[q.slot].ids.push(q.next);
                continue;
            }
            let ids = &q.pending[q.fed..q.fed + k];
            self.slots[q.slot].ids.extend_from_slice(ids);
            q.fed += k;
            if q.ready() {
                q.stats.prefill_s = q.t0.elapsed().as_secs_f64();
                q.started = Instant::now();
            }
        }
        let greedy = if qs.iter().any(|q| q.ready() && q.params.temperature <= 0.0) { self.model.argmax(qs.len())? } else { Vec::new() };
        for (row, q) in qs.iter_mut().enumerate() {
            if !q.ready() {
                continue;
            }
            q.next = if q.params.temperature <= 0.0 {
                greedy[row]
            } else {
                let z = self.model.logits(row)?;
                sample(&z, &q.params, &mut q.rng)
            };
        }
        Ok(())
    }

    fn spec_step(&mut self, qs: &mut [&mut Seq]) -> crate::Result<()> {
        let ins: Vec<SpecIn> = qs
            .iter_mut()
            .map(|q| {
                let mut u = [0f32; 15];
                for x in u.iter_mut() {
                    *x = q.rng.random::<f32>();
                }
                SpecIn { slot: q.slot, anchor: q.next, pos: self.slots[q.slot].ids.len(), temp: q.params.temperature, u }
            })
            .collect();
        let busy: Vec<usize> = ins.iter().map(|i| i.slot).collect();
        let outs = self.with_room(&busy, |e| e.model.spec_step(&ins))?;
        for (q, toks) in qs.iter_mut().zip(outs) {
            let n = toks.len() - 1;
            let ids = &mut self.slots[q.slot].ids;
            ids.push(q.next);
            ids.extend_from_slice(&toks[..n]);
            q.queue.extend(&toks[..n]);
            q.next = toks[n];
        }
        Ok(())
    }

    /// Ends a reply; its slot keeps the conversation for a request that continues it.
    pub fn finish(&mut self, q: Seq, finish: &'static str) -> Stats {
        self.release(q.slot, true);
        Stats { completion_tokens: q.out.len(), decode_s: q.started.elapsed().as_secs_f64(), finish, ..q.stats }
    }

    /// Ends a reply after an error; its slot is cleared.
    pub fn abort(&mut self, q: Seq) { self.release(q.slot, false); }

    /// One reply on its own (`images`: the prompt's, as for `start`). `on_text(text so far)` is called as the
    /// reply grows; returning false stops.
    pub fn generate(&mut self, prompt: &[u32], images: &[Image], p: &Params, mut on_text: impl FnMut(&str) -> bool)
                    -> crate::Result<(Vec<u32>, Stats)> {
        let mut q = self.start(prompt, images, p.clone(), 0)?;
        loop {
            let (grew, mut finish) = self.take(&mut q);
            if grew && !on_text(&q.text) {
                finish = Some("stop");
            }
            if let Some(f) = finish {
                let out = q.out.clone();
                return Ok((out, self.finish(q, f)));
            }
            if let Err(e) = self.step(&mut [&mut q]) {
                self.abort(q);
                return Err(e);
            }
        }
    }
}
