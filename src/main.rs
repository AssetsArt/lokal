//! lokal: run a model on your own GPU.
//!
//! Module map: hub (download) -> models (one folder per architecture, picked by config.json's
//! `model_type`: config, forward pass, GPU operations and kernels per platform) on backend (the GPU
//! device: memory, graphs, running a model's kernels; cuda now, hip and metal planned) -> engine (cache
//! reuse, sampling, generation) -> chat (prompt template, reply formats) -> server (OpenAI API) / the
//! terminal chat below.

mod backend;
mod chat;
mod engine;
mod hub;
mod media;
mod models;
mod rank;
mod server;

use engine::{Engine, Params};
use serde_json::{json, Value as Json};
use std::io::{BufRead, Write};
use std::time::Instant;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

const USAGE: &str = "lokal: run a model on your own GPU (lokal-n1, IBM Granite 3.0 1B A400M)

Usage:
  lokal chat  -m MODEL [options]          chat in the terminal
  lokal models                            list built-in lokal-n1 names
  lokal serve -m MODEL [options]          OpenAI-compatible server (/v1/chat/completions, /v1/completions, /v1/models)
  lokal run   -m MODEL [options] -p TEXT  one reply to TEXT (-p -: TEXT from stdin)
  lokal rank  -m MODEL -p TEXT --choice A --choice B [--task qa|story]
  lokal rank-ids -m MODEL                rank pre-tokenized alternatives from JSON lines on stdin
  lokal bench -m MODEL [options]          prompt-reading and writing speed

  e.g. lokal serve -m assetsart/lokal-n1-inkling-2-mini

Options:
  -m, --model REPO|DIR   lokal-n1 name, Hugging Face repo or local folder
      --ctx N            context length in tokens [32768, Granite 4096]
      --draft REPO|DIR   a DFlash2 drafter for speculative decoding (e.g. incoai/Inkling-2-Mini-DFlash2)
      --kv-bits N        bits per cached key/value of the full-attention layers: 16, 8 or 4 [16], Granite 32 only
                         (4: about 1/4 of the memory per token, e.g. --ctx 1048576 in ~8 GB)
      --effort X         thinking effort: 0-0.99 or none|minimal|low|medium|high|xhigh|max [medium] (serve: for requests without reasoning_effort)
  -t, --temp X           temperature [1.0]  (0 = greedy)
      --top-p X          [1.0]
  -n, --max-tokens N     [8192]
      --host H           server address [127.0.0.1]
      --port N           server port [8000]
      --name NAME        model name the server reports [the -m value]
      --parallel N       server: replies written at once, each with its own cache [as many as fit, up to 32]
      --api-key KEY      server: require the header Authorization: Bearer KEY (default: LOKAL_API_KEY, else none)
      --cors ORIGIN      server: allow browser pages from ORIGIN (e.g. http://localhost:3000, or *)
      --allow-image-urls server: fetch http(s) image URLs (off: images come as base64 data: URLs)
      --bash             chat: give the model a bash tool (every command asks y/N first)
      --raw              run: TEXT is the whole prompt (no chat template)
      --image FILE       run: an image (PNG, JPEG, GIF, WebP, BMP) before TEXT; may be repeated
  -V, --version
  -h, --help
";

struct Args {
    cmd: String,
    model: String,
    draft: Option<String>,
    ctx: Option<usize>,
    choices: Vec<String>,
    task: rank::Task,
    kv_bits: Option<usize>,
    chunk: usize,
    parallel: usize,
    effort: String,
    params: Params,
    host: String,
    port: u16,
    name: String,
    api_key: Option<String>,
    cors: Option<String>,
    bash: bool,
    allow_image_urls: bool,
    raw: bool,
    prompt: Option<String>,
    check: Option<String>,
    images: Vec<String>,
}

fn args() -> Result<Args> {
    let mut a = Args {
        cmd: String::new(),
        model: String::new(),
        draft: None,
        ctx: None,
        choices: Vec::new(),
        task: rank::Task::Qa,
        kv_bits: None,
        chunk: 4096, // prompt tokens per step: 4096 reads 4K-8K prompts 4-6% faster than 1024 on an L4 (fuller expert tiles); about 2.4 GB of scratch
        parallel: 0,
        effort: "medium".into(),
        params: Params::default(),
        host: "127.0.0.1".into(),
        port: 8000,
        name: String::new(),
        api_key: std::env::var("LOKAL_API_KEY").ok().filter(|k| !k.is_empty()),
        cors: None,
        bash: false,
        allow_image_urls: false,
        raw: false,
        prompt: None,
        check: None,
        images: Vec::new(),
    };
    if std::env::args().len() == 1 {
        print!("{USAGE}");
        std::process::exit(0);
    }
    let mut it = std::env::args().skip(1);
    while let Some(x) = it.next() {
        let mut v = || it.next().ok_or_else(|| format!("{x} needs a value"));
        match x.as_str() {
            "-V" | "--version" => {
                println!("lokal {}", env!("CARGO_PKG_VERSION"));
                std::process::exit(0);
            }
            "-h" | "--help" => {
                print!("{USAGE}");
                std::process::exit(0);
            }
            "-m" | "--model" => a.model = v()?,
            "--draft" => a.draft = Some(v()?),
            "--ctx" => a.ctx = Some(v()?.parse()?),
            "--choice" => a.choices.push(v()?),
            "--task" => a.task = match v()?.as_str() {
                "story" => rank::Task::Story, "qa" => rank::Task::Qa,
                _ => return Err("--task must be qa or story".into()),
            },
            "--kv-bits" => a.kv_bits = Some(v()?.parse()?),
            "--chunk" => a.chunk = v()?.parse()?,
            "--parallel" => a.parallel = v()?.parse()?,
            "--effort" => a.effort = v()?,
            "-t" | "--temp" => a.params.temperature = v()?.parse()?,
            "--top-p" => a.params.top_p = v()?.parse()?,
            "-n" | "--max-tokens" => a.params.max_tokens = v()?.parse()?,
            "--seed" => a.params.seed = Some(v()?.parse()?),
            "--host" => a.host = v()?,
            "--port" => a.port = v()?.parse()?,
            "--name" => a.name = v()?,
            "--api-key" => a.api_key = Some(v()?),
            "--cors" => a.cors = Some(v()?),
            "--bash" => a.bash = true,
            "--allow-image-urls" => a.allow_image_urls = true,
            "--raw" => a.raw = true,
            "-p" | "--prompt" => a.prompt = Some(v()?),
            "--check" => a.check = Some(v()?),
            "--image" => a.images.push(v()?),
            c if a.cmd.is_empty() && !c.starts_with('-') => a.cmd = c.into(),
            other => return Err(format!("unknown option {other}\n\n{USAGE}").into()),
        }
    }
    if a.cmd.is_empty() {
        a.cmd = "chat".into();
    }
    if a.cmd == "models" {
        for (alias, repo) in hub::MODELS {
            println!("{alias:<26} {repo}");
        }
        std::process::exit(0);
    }
    if a.model.is_empty() {
        return Err(format!("no model given: use -m REPO|DIR, e.g. lokal {} -m assetsart/lokal-n1-inkling-2-mini", a.cmd).into());
    }
    if a.cmd != "rank" && (!a.choices.is_empty() || a.task != rank::Task::Qa) {
        return Err("--choice and --task are for lokal rank".into());
    }
    if a.name.is_empty() {
        a.name = a.model.clone();
    }
    Ok(a)
}

fn load(a: &Args) -> Result<(Engine, chat::Template)> {
    let t = Instant::now();
    let dir = hub::resolve(&a.model)?;
    // the server writes several replies at once; the other commands one
    let slots = match a.cmd.as_str() {
        "serve" => a.parallel,
        "check" => a.parallel.max(4),
        _ => a.parallel.max(1),
    };
    let draft = a.draft.as_deref().map(hub::resolve).transpose()?;
    let e = Engine::load(&dir, a.ctx, a.chunk, slots, a.kv_bits, draft)?;
    let tpl = chat::Template::load(&dir, e.format)?;
    let (free, total) = e.model.device().free_memory();
    eprintln!(
        "\x1b[2m{} on {} | loaded in {:.1}s | GPU memory used {:.1} of {:.1} GB | context {} | {} at once\x1b[0m",
        a.model,
        e.model.device().describe(),
        t.elapsed().as_secs_f64(),
        (total - free) as f64 / 1e9,
        total as f64 / 1e9,
        e.model.max_ctx(),
        e.model.slots()
    );
    Ok((e, tpl))
}

const DIM: &str = "\x1b[2m";
const YEL: &str = "\x1b[33m";
const CYA: &str = "\x1b[36m";
const RST: &str = "\x1b[0m";

/// Terminal view of the reply: thinking dimmed, tool calls yellow. The view of a longer reply starts with the view
/// of a shorter one (it is printed from where the last print ended), so a segment still being written has no
/// closing escape yet: the caller ends the reply with RST.
fn pretty(fmt: chat::Format, raw: &str) -> String {
    let mut s = String::new();
    for seg in fmt.segments(raw) {
        let end = if seg.closed { "\n" } else { "" };
        match seg.kind {
            chat::Kind::Thinking => s += &format!("{DIM}{}{}", visible(&seg.body), if seg.closed { RST } else { "" }),
            chat::Kind::Text => s += &visible(&seg.body),
            chat::Kind::Tool => s += &format!("{YEL}call {}{}", visible(&seg.body), if seg.closed { RST } else { "" }),
            chat::Kind::Other => continue,
        }
        s += end;
    }
    s
}

/// Text from the model or a command, with control characters made visible (no terminal escapes).
fn visible(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_control() && c != '\n' && c != '\t' { c.escape_unicode().to_string() } else { c.to_string() })
        .collect()
}

fn run_bash(cmd: &str) -> String {
    println!("{YEL}$ {}{RST}", visible(cmd));
    print!("{CYA}run this command? [y/N] {RST}");
    let _ = std::io::stdout().flush();
    let mut ans = String::new();
    if std::io::stdin().lock().read_line(&mut ans).unwrap_or(0) == 0 {
        std::process::exit(0);
    }
    if !matches!(ans.trim().to_lowercase().as_str(), "y" | "yes") {
        return "The user declined to run this command.".into();
    }
    let out = std::process::Command::new("bash").arg("-c").arg(cmd).output();
    let mut text = match out {
        Ok(o) => {
            let t = format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
            if t.is_empty() { format!("(no output, exit code {})", o.status.code().unwrap_or(-1)) } else { t }
        }
        Err(e) => format!("could not run: {e}"),
    };
    if text.len() > 10000 {
        let head: String = text.chars().take(5000).collect();
        let tail: String = text.chars().rev().take(5000).collect::<Vec<_>>().into_iter().rev().collect();
        text = format!("{head}\n...[cut]...\n{tail}");
    }
    println!("{DIM}{}{RST}", visible(text.trim_end()));
    text
}

fn chat_loop(a: Args) -> Result<()> {
    let (mut e, tpl) = load(&a)?;
    let tools = a.bash.then(|| json!([{"type": "function", "function": {
        "name": "bash", "description": "Execute a bash command on the user's machine and return its output",
        "parameters": {"type": "object", "properties": {"command": {"type": "string", "description": "The bash command to execute"}}, "required": ["command"]}}}]));
    let mut effort = a.effort.clone();
    let base: Vec<Json> = if a.bash {
        let cwd = std::env::current_dir().map(|p| p.display().to_string()).unwrap_or_default();
        vec![json!({"role": "system", "content": format!("You are a helpful assistant on the user's computer. The working directory is {cwd}. Use the bash tool when it helps; the user approves every command.")})]
    } else {
        Vec::new()
    };
    let mut msgs = base.clone();
    eprintln!("{DIM}/reset new conversation | /effort X | /quit{RST}");
    let stdin = std::io::stdin();
    loop {
        print!("\n{CYA}you>{RST} ");
        std::io::stdout().flush()?;
        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 {
            println!();
            return Ok(());
        }
        let line = line.trim();
        match line {
            "" => continue,
            "/quit" | "/exit" => return Ok(()),
            "/reset" => {
                msgs = base.clone();
                e.reset();
                println!("{DIM}new conversation{RST}");
                continue;
            }
            l if l.starts_with("/effort") => {
                if let Some(x) = l.split_whitespace().nth(1) {
                    effort = x.to_string();
                }
                println!("{DIM}effort {effort}{RST}");
                continue;
            }
            _ => {}
        }
        msgs.push(json!({"role": "user", "content": line}));
        for _ in 0..30 {
            let text = tpl.render(&msgs, tools.as_ref(), Some(&chat::effort_value(&effort)))?;
            let ids = e.encode(&text)?;
            print!("{CYA}lokal>{RST} ");
            std::io::stdout().flush()?;
            let mut shown = 0usize;
            let mut raw = String::new();
            let (_, st) = e.generate(&ids, &[], &a.params, |t| {
                raw = t.to_string();
                let p = pretty(tpl.format, t);
                if p.len() > shown && p.is_char_boundary(shown) {
                    print!("{}", &p[shown..]);
                    let _ = std::io::stdout().flush();
                    shown = p.len();
                }
                true
            })?;
            println!(
                "{RST}{DIM}[read {} tokens in {:.2}s | wrote {} tokens, {:.1} tok/s | context {}]{RST}",
                st.prompt_tokens - st.cached_tokens,
                st.prefill_s,
                st.completion_tokens,
                st.completion_tokens as f64 / st.decode_s.max(1e-9),
                st.prompt_tokens + st.completion_tokens
            );
            let (msg, calls) = tpl.format.assistant_message(&raw);
            msgs.push(msg);
            if calls.is_empty() {
                break;
            }
            for c in calls {
                let out = if c.name == "bash" && a.bash {
                    run_bash(c.arguments.get("command").and_then(|v| v.as_str()).unwrap_or(""))
                } else {
                    format!("Unknown tool {}.", c.name)
                };
                msgs.push(json!({"role": "tool", "name": c.name, "tool_call_id": c.id, "content": out}));
            }
        }
    }
}

fn run_once(a: Args) -> Result<()> {
    let mut prompt = a.prompt.clone().ok_or("run needs -p TEXT")?;
    if prompt == "-" {
        // long prompts (over the shell's argument limit) come on stdin
        prompt.clear();
        std::io::Read::read_to_string(&mut std::io::stdin(), &mut prompt)?;
    }
    let (mut e, tpl) = load(&a)?;
    let pics = a.images.iter().map(|p| media::open(p)).collect::<Result<Vec<_>>>()?;
    let text = if a.raw {
        prompt
    } else {
        // the images first, then the text
        let mut parts: Vec<Json> = pics.iter().map(|_| json!({"type": "image_url", "image_url": {"url": ""}})).collect();
        parts.push(json!({"type": "text", "text": prompt}));
        let content = if pics.is_empty() { json!(prompt) } else { Json::Array(parts) };
        tpl.render(&[json!({"role": "user", "content": content})], None, Some(&chat::effort_value(&a.effort)))?
    };
    let (ids, images) = engine::place_images(e.encode(&text)?, e.image, pics)?;
    let mut shown = 0usize;
    let raw_mode = a.raw;
    let (_, st) = e.generate(&ids, &images, &a.params, |t| {
        let p = if raw_mode { t.to_string() } else { pretty(tpl.format, t) };
        if p.len() > shown && p.is_char_boundary(shown) {
            print!("{}", &p[shown..]);
            let _ = std::io::stdout().flush();
            shown = p.len();
        }
        true
    })?;
    if !raw_mode {
        print!("{RST}");
        let _ = std::io::stdout().flush();
    }
    eprintln!(
        "\n{DIM}[prompt {} tokens in {:.2}s ({:.0} tok/s) | {} tokens in {:.2}s ({:.1} tok/s)]{RST}",
        st.prompt_tokens,
        st.prefill_s,
        st.prompt_tokens as f64 / st.prefill_s.max(1e-9),
        st.completion_tokens,
        st.decode_s,
        st.completion_tokens as f64 / st.decode_s.max(1e-9)
    );
    let (steps, kept) = e.model.spec_stats();
    if steps > 0 {
        eprintln!("{DIM}[draft: {steps} steps, {:.2} tokens each]{RST}", kept as f64 / steps as f64);
    }
    Ok(())
}

fn bench(a: Args) -> Result<()> {
    let (mut e, _) = load(&a)?;
    let mut p = a.params.clone();
    p.temperature = 0.0;
    p.max_tokens = if a.params.max_tokens == 8192 { 256 } else { a.params.max_tokens };
    // LOKAL_BENCH_BATCH=1 with --parallel N: only the replies written together (for profiles);
    // LOKAL_BENCH_SIZES=1024,65536: other prompt lengths (each at most --ctx)
    let sizes: Vec<usize> = match std::env::var("LOKAL_BENCH_SIZES") {
        _ if std::env::var_os("LOKAL_BENCH_BATCH").is_some() => vec![],
        Ok(v) => v.split(',').map(|x| x.trim().parse()).collect::<std::result::Result<_, _>>()?,
        Err(_) => vec![128, 1024, 4096],
    };
    // about 10 tokens per sentence
    let filler = "The quick brown fox jumps over the lazy dog. ".repeat(400 * sizes.iter().max().unwrap_or(&4096).div_ceil(4000));
    // warm (one untimed read first, as the vLLM numbers are), then the best of LOKAL_BENCH_REPS reads (default 2)
    let reps: usize = std::env::var("LOKAL_BENCH_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(2).max(1);
    if let Some(&n0) = sizes.first() {
        let ids: Vec<u32> = e.encode(&filler)?.into_iter().take(n0.min(4096)).collect();
        e.reset();
        e.read(&ids)?;
        e.model.device().sync()?;
    }
    for &n in &sizes {
        let ids: Vec<u32> = e.encode(&filler)?.into_iter().take(n).collect();
        let mut pf = f64::MAX;
        for _ in 0..reps {
            e.reset();
            let t = Instant::now();
            e.read(&ids)?;
            e.model.device().sync()?;
            pf = pf.min(t.elapsed().as_secs_f64());
        }
        if std::env::var_os("LOKAL_BENCH_NOGEN").is_some() {
            // prompt reading only (profiles of it)
            println!("prompt {n:5} tokens: read {:7.0} tok/s ({:.1} ms)", n as f64 / pf, pf * 1e3);
            continue;
        }
        e.reset();
        let (out, st) = e.generate(&ids[..n.min(128)], &[], &p, |_| true)?;
        println!(
            "prompt {n:5} tokens: read {:7.0} tok/s | write {} tokens at {:6.1} tok/s",
            n as f64 / pf,
            out.len(),
            st.completion_tokens as f64 / st.decode_s.max(1e-9)
        );
    }
    // several replies written together (--parallel N)
    let n = e.model.slots();
    if n > 1 {
        let ids: Vec<u32> = e.encode(&filler)?.into_iter().take(128).collect();
        e.reset();
        let mut qs = Vec::new();
        // LOKAL_BENCH_PROMPT: each reply's prompt from this text with {} as its number (else the filler and a
        // token of its own)
        let own = std::env::var("LOKAL_BENCH_PROMPT").ok();
        for i in 0..n {
            let pi = match &own {
                Some(t) => e.encode(&t.replace("{}", &i.to_string()))?,
                None => [ids.clone(), vec![i as u32 + 1000]].concat(),
            };
            qs.push(e.start(&pi, &[], p.clone(), 0)?);
        }
        e.model.device().sync()?;
        e.model.device().profile_reset();
        let t = Instant::now();
        let mut steps = 0;
        for _ in 0..p.max_tokens {
            for q in qs.iter_mut() {
                e.take(q);
            }
            let mut live: Vec<&mut engine::Seq> = qs.iter_mut().collect();
            e.step(&mut live)?;
            steps += 1;
        }
        e.model.device().sync()?;
        let s = t.elapsed().as_secs_f64();
        println!("{n} replies together: {steps} steps in {s:.2}s | {:.1} tok/s in all ({:.1} ms per step)", (n * steps) as f64 / s, s * 1e3 / steps as f64);
    }
    Ok(())
}

/// Compares with reference outputs (`{"cases": [...]}` with prompt_logprobs or greedy_text).
fn check(a: Args) -> Result<()> {
    let path = a.check.clone().unwrap();
    let r: Json = serde_json::from_slice(&std::fs::read(&path)?)?;
    let (mut e, _) = load(&a)?;
    for c in r["cases"].as_array().ok_or("no cases")? {
        let ids: Vec<u32> = c["prompt_ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
        let name = c["name"].as_str().unwrap_or("?");
        // a case with "image": FILE has the image's pad tokens in prompt_ids already; they read its embeddings
        let (mut img_rows, mut img_at, mut hid) = (Vec::new(), 0usize, 0usize);
        let mut images = Vec::new();
        if let Some(path) = c.get("image").and_then(|v| v.as_str()) {
            let spec = e.image.ok_or("this model does not read images")?;
            let pic = media::open(path)?;
            let n = (spec.tokens)(pic.w, pic.h);
            img_at = ids.iter().position(|&x| x == spec.pad).ok_or("image case without pad tokens")?;
            if ids[img_at..].iter().take_while(|&&x| x == spec.pad).count() != n {
                return Err(format!("{name}: the prompt's pads are not the image's {n} tokens").into());
            }
            let t = Instant::now();
            img_rows = e.model.encode_image(&pic)?;
            hid = img_rows.len() / n;
            images.push(engine::Image { at: img_at, tokens: n, key: pic.key(), pic: pic.clone() });
            let (free, total) = e.model.device().free_memory();
            println!("{name}: image {}x{} -> {n} tokens, encoded in {:.3}s | GPU memory in use {:.2} GB", pic.w, pic.h,
                     t.elapsed().as_secs_f64(), (total - free) as f64 / 1e9);
        }
        if let Some(lp) = c.get("prompt_logprobs").and_then(|v| v.as_array()) {
            e.reset();
            e.model.reset(0)?;
            let (mut diffs, mut top1, mut nll_me, mut nll_ref) = (Vec::new(), 0, 0.0, 0.0);
            // image cases: the same over the targets that are not the image's pad tokens (the text)
            let (mut tdiffs, mut ttop1) = (Vec::new(), 0);
            let pad = e.image.map(|s| s.pad);
            for i in 1..ids.len() {
                let j = i - 1;
                let emb = if hid > 0 && j >= img_at && (j - img_at) * hid < img_rows.len() {
                    vec![models::Embeds { at: 0, rows: &img_rows[(j - img_at) * hid..(j - img_at + 1) * hid] }]
                } else {
                    Vec::new()
                };
                e.model.prefill(0, &ids[j..i], j, &emb)?;
                let z = e.model.logits(0)?;
                let m = z.iter().cloned().fold(f32::MIN, f32::max);
                let lse = m + z.iter().map(|x| (x - m).exp()).sum::<f32>().ln();
                let mine = z[ids[i] as usize] - lse;
                let refe = &lp[i];
                let ref_lp = refe[ids[i].to_string()]["logprob"].as_f64().unwrap() as f32;
                let ref_top: u32 = refe.as_object().unwrap().iter()
                    .min_by_key(|(_, v)| v["rank"].as_i64().unwrap()).unwrap().0.parse().unwrap();
                let my_top = z.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
                diffs.push((mine - ref_lp).abs());
                top1 += (my_top == ref_top) as usize;
                if hid > 0 && Some(ids[i]) != pad {
                    tdiffs.push((mine - ref_lp).abs());
                    ttop1 += (my_top == ref_top) as usize;
                }
                nll_me -= mine as f64;
                nll_ref -= ref_lp as f64;
            }
            let n = diffs.len() as f64;
            println!(
                "{name}: tokens {} | mean |dlogprob| {:.4} max {:.3} | top-1 agree {top1}/{} | nll mine {:.4} ref {:.4}",
                ids.len(), diffs.iter().map(|&d| d as f64).sum::<f64>() / n,
                diffs.iter().cloned().fold(0.0, f32::max), diffs.len(), nll_me / n, nll_ref / n
            );
            // the same targets after reading the prompt in chunks (the prompt-reading kernels): every 8th position
            // from 16 on, the prefix read in one chunk, or two halves from 32 tokens on
            if hid == 0 && ids.len() > 16 {
                let (mut cd, mut ct) = (Vec::new(), 0);
                // LOKAL_CHECK_STEP=1: every position (a larger sample of the few-token kernels)
                let step = std::env::var("LOKAL_CHECK_STEP").ok().and_then(|v| v.parse().ok()).unwrap_or(8usize).max(1);
                for i in (16..ids.len()).step_by(step) {
                    e.reset();
                    e.model.reset(0)?;
                    if i >= 32 {
                        e.model.prefill(0, &ids[..i / 2], 0, &[])?;
                        e.model.prefill(0, &ids[i / 2..i], i / 2, &[])?;
                    } else {
                        e.model.prefill(0, &ids[..i], 0, &[])?;
                    }
                    let z = e.model.logits(0)?;
                    let m = z.iter().cloned().fold(f32::MIN, f32::max);
                    let lse = m + z.iter().map(|x| (x - m).exp()).sum::<f32>().ln();
                    let refe = &lp[i];
                    let ref_lp = refe[ids[i].to_string()]["logprob"].as_f64().unwrap() as f32;
                    let ref_top: u32 = refe.as_object().unwrap().iter()
                        .min_by_key(|(_, v)| v["rank"].as_i64().unwrap()).unwrap().0.parse().unwrap();
                    let my_top = z.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
                    cd.push((z[ids[i] as usize] - lse - ref_lp).abs());
                    ct += (my_top == ref_top) as usize;
                }
                println!(
                    "{name}: read in chunks, {} positions | mean |dlogprob| {:.4} max {:.3} | top-1 agree {ct}/{}",
                    cd.len(), cd.iter().map(|&d| d as f64).sum::<f64>() / cd.len() as f64,
                    cd.iter().cloned().fold(0.0, f32::max), cd.len()
                );
            }
            if !tdiffs.is_empty() {
                println!(
                    "{name}: text targets (not image pads) {} | mean |dlogprob| {:.4} max {:.3} | top-1 agree {ttop1}/{}",
                    tdiffs.len(), tdiffs.iter().map(|&d| d as f64).sum::<f64>() / tdiffs.len() as f64,
                    tdiffs.iter().cloned().fold(0.0, f32::max), tdiffs.len()
                );
            }
        } else if let Some(want) = c.get("greedy_text").and_then(|v| v.as_str()) {
            e.reset();
            let mut p = a.params.clone();
            p.temperature = 0.0;
            p.max_tokens = c["greedy_tokens"].as_array().map(|v| v.len()).unwrap_or(64);
            let t = Instant::now();
            let (out, _) = e.generate(&ids, &images, &p, |_| true)?;
            let got = e.decode(&out);
            let same = got.chars().zip(want.chars()).take_while(|(x, y)| x == y).count();
            println!("{name}: {} tokens in {:.2}s | same prefix chars {same} of {}", out.len(), t.elapsed().as_secs_f64(), want.chars().count());
            println!("   lokal: {:?}", got.chars().take(200).collect::<String>());
            println!("   ref  : {:?}", want.chars().take(200).collect::<String>());
        }
    }
    // the greedy cases again, written together (each twice), as the server does with several requests
    e.reset();
    let cases: Vec<(String, Vec<u32>, String, usize)> = r["cases"].as_array().unwrap().iter()
        .filter(|c| c.get("image").is_none())
        .filter_map(|c| {
            let want = c.get("greedy_text")?.as_str()?.to_string();
            let ids = c["prompt_ids"].as_array()?.iter().map(|v| v.as_u64().unwrap() as u32).collect();
            let n = c["greedy_tokens"].as_array().map(|v| v.len()).unwrap_or(64);
            Some((c["name"].as_str().unwrap_or("?").to_string(), ids, want, n))
        })
        .collect::<Vec<_>>()
        .into_iter()
        .cycle()
        .take(e.model.slots())
        .collect();
    let mut qs = Vec::new();
    for (i, (_, ids, _, n)) in cases.iter().enumerate() {
        let mut p = a.params.clone();
        p.temperature = 0.0;
        p.max_tokens = *n;
        // every other pair of cases reads its prompt one token per step, along with the others
        let join = if (i / 2) % 2 == 1 { usize::MAX } else { 0 };
        qs.push(Some(e.start(ids, &[], p, join)?));
    }
    let mut outs = vec![String::new(); cases.len()];
    while qs.iter().any(|q| q.is_some()) {
        for (i, slot) in qs.iter_mut().enumerate() {
            if let Some(q) = slot {
                if let (_, Some(f)) = e.take(q) {
                    outs[i] = q.text.clone();
                    e.finish(slot.take().unwrap(), f);
                }
            }
        }
        let mut live: Vec<&mut engine::Seq> = qs.iter_mut().filter_map(|q| q.as_mut()).collect();
        if !live.is_empty() {
            e.step(&mut live)?;
        }
    }
    // per case: the shortest matching prefix among its copies
    let mut seen: Vec<(String, usize, usize)> = Vec::new();
    for ((name, _, want, _), got) in cases.iter().zip(&outs) {
        let same = got.chars().zip(want.chars()).take_while(|(x, y)| x == y).count();
        match seen.iter_mut().find(|s| &s.0 == name) {
            Some(s) => s.1 = s.1.min(same),
            None => seen.push((name.clone(), same, want.chars().count())),
        }
    }
    for (name, same, len) in seen {
        println!("{name} (written {} at once): same prefix chars {same} of {len}", cases.len());
    }
    Ok(())
}

fn main() {
    let r = args().and_then(|a| match a.cmd.as_str() {
        "chat" => chat_loop(a),
        "run" => run_once(a),
        "rank" => (|| -> Result<()> {
            let mut prompt = a.prompt.clone().ok_or("rank needs -p TEXT")?;
            if prompt == "-" {
                prompt.clear();
                std::io::Read::read_to_string(&mut std::io::stdin(), &mut prompt)?;
            }
            let (mut engine, _) = load(&a)?;
            let req = rank::Request { prompt, choices: a.choices, task: a.task };
            println!("{}", serde_json::to_string(&engine.rank(&req)?)?);
            Ok(())
        })(),
        "rank-ids" => (|| -> Result<()> {
            let (mut engine, _) = load(&a)?;
            for line in std::io::stdin().lock().lines() {
                let req: rank::TokenRequest = serde_json::from_str(&line?)?;
                let input = req.validate(engine.model.max_ctx(), engine.tok.get_vocab_size(true))?;
                let scores = engine.model.rank(0, &input)?;
                if scores.is_empty() || scores.iter().any(|x| !x.is_finite()) {
                    return Err("invalid score".into());
                }
                println!("{}", serde_json::to_string(&scores)?);
            }
            Ok(())
        })(),
        "bench" => bench(a),
        "check" => check(a),
        // development: the prompt token ids of {"messages", "tools", "effort"} on stdin (no GPU)
        "tokens" => (|| -> Result<()> {
            let dir = hub::resolve(&a.model)?;
            let tpl = chat::Template::load(&dir, models::arch(&dir)?.format)?;
            let tok = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| e.to_string())?;
            let j: Json = serde_json::from_reader(std::io::stdin())?;
            let text = tpl.render(j["messages"].as_array().unwrap(), j.get("tools"), j.get("effort"))?;
            let ids = tok.encode(text, false).map_err(|e| e.to_string())?.get_ids().to_vec();
            println!("{}", serde_json::to_string(&ids)?);
            Ok(())
        })(),
        "serve" => {
            let (e, tpl) = load(&a)?;
            crate::media::allow_remote(a.allow_image_urls);
            server::serve(e, tpl, a.name.clone(), &a.host, a.port, a.api_key.clone(), a.cors.clone(), chat::effort_value(&a.effort))
        }
        other => Err(format!("unknown command {other}\n\n{USAGE}").into()),
    });
    if let Err(e) = r {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
