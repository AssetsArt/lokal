//! OpenAI-compatible HTTP server: /v1/chat/completions (tools, reasoning, images, streaming),
//! /v1/completions, /v1/models, /v1/systemone, /health. One GPU worker thread writes all active replies together.

use crate::chat::{Format, Kind, Template};
use crate::engine::{Engine, Image, Params, Seq, Stats};
use crate::models::ImageTokens;
use bytes::Bytes;
use futures_util::stream::StreamExt;
use http_body_util::{combinators::BoxBody, BodyExt, Full, StreamBody};
use hyper::body::{Frame, Incoming};
use hyper::{Method, Request, Response, StatusCode};
use serde_json::{json, Value as Json};
use std::convert::Infallible;
use std::sync::mpsc;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc as amp;

type Body = BoxBody<Bytes, Infallible>;

enum Ev {
    /// the reply's decoded text so far
    Text(String),
    Done(Stats),
    Err(String),
}

struct Job {
    prompt: Vec<u32>,
    images: Vec<Image>,
    params: Params,
    tx: amp::UnboundedSender<Ev>,
}

enum Work {
    Generate(Job),
    Decide(crate::systemone::Batch, tokio::sync::oneshot::Sender<crate::Result<Vec<Vec<f32>>>>),
}

struct Shared {
    jobs: mpsc::Sender<Work>,
    api_key: Option<String>,
    template: Template,
    tok: tokenizers::Tokenizer,
    name: String,
    max_ctx: usize,
    /// how images enter the model's prompts (None: text only)
    image: Option<ImageTokens>,
    /// thinking effort for requests that name none (--effort)
    effort: serde_json::Value,
}

fn now() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0) }

static CORS: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();

/// Adds the CORS header only when the server was started with --cors ORIGIN.
fn with_cors(b: hyper::http::response::Builder) -> hyper::http::response::Builder {
    match CORS.get().and_then(|c| c.as_deref()) {
        Some(o) => b.header("access-control-allow-origin", o),
        None => b,
    }
}

fn full(status: StatusCode, j: Json) -> Response<Body> {
    with_cors(Response::builder().status(status).header("content-type", "application/json"))
        .body(Full::new(Bytes::from(j.to_string())).boxed())
        .unwrap()
}

fn error(status: StatusCode, msg: &str) -> Response<Body> {
    full(status, json!({"error": {"message": msg, "type": "invalid_request_error"}}))
}

fn params(req: &Json, default_max: usize) -> Params {
    let f = |k: &str| req.get(k).and_then(|v| v.as_f64());
    let stop = match req.get("stop") {
        Some(Json::String(s)) => vec![s.clone()],
        Some(Json::Array(a)) => a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect(),
        _ => Vec::new(),
    };
    Params {
        temperature: f("temperature").unwrap_or(1.0) as f32,
        top_p: f("top_p").unwrap_or(1.0) as f32,
        top_k: req.get("top_k").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
        max_tokens: req
            .get("max_completion_tokens")
            .or_else(|| req.get("max_tokens"))
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(default_max),
        seed: req.get("seed").and_then(|v| v.as_u64()),
        stop,
        ignore_eos: req.get("ignore_eos").and_then(|v| v.as_bool()).unwrap_or(false),
    }
}

fn usage(s: &Stats) -> Json {
    json!({
        "prompt_tokens": s.prompt_tokens,
        "completion_tokens": s.completion_tokens,
        "total_tokens": s.prompt_tokens + s.completion_tokens,
        "prompt_tokens_details": {"cached_tokens": s.cached_tokens},
    })
}

/// The URL of an image content part (`image_url`: {"url"} or a string; also `image` / `url`), None for other parts.
fn image_url(part: &Json) -> Option<Result<String, String>> {
    let ty = part.get("type")?.as_str()?;
    if !matches!(ty, "image" | "input_image" | "image_url") {
        return None;
    }
    let v = part.get("image_url").or_else(|| part.get("image")).or_else(|| part.get("url"));
    Some(match v {
        Some(Json::String(u)) => Ok(u.clone()),
        Some(Json::Object(o)) => o.get("url").and_then(|u| u.as_str()).map(str::to_string).ok_or_else(|| "image_url without url".to_string()),
        _ => Err(format!("{ty} part without an image URL")),
    })
}

/// Most images in one request.
const MAX_IMAGES: usize = 16;

/// The messages' images, fetched and decoded, in the order the chat template writes them.
async fn images(messages: &[Json]) -> Result<Vec<crate::media::Picture>, String> {
    let mut out = Vec::new();
    for m in messages {
        let Some(parts) = m.get("content").and_then(|c| c.as_array()) else { continue };
        for url in parts.iter().filter_map(image_url) {
            if out.len() >= MAX_IMAGES {
                return Err(format!("at most {MAX_IMAGES} images per request"));
            }
            let bytes = crate::media::fetch(&url?).await.map_err(|e| e.to_string())?;
            let pic = tokio::task::spawn_blocking(move || crate::media::decode(&bytes).map_err(|e| e.to_string()))
                .await
                .map_err(|e| e.to_string())??;
            out.push(pic);
        }
    }
    Ok(out)
}

fn sse(j: &Json) -> Bytes { Bytes::from(format!("data: {j}\n\n")) }

/// Turns the reply's growing text into OpenAI chat deltas.
struct Deltas {
    format: Format,
    sent: Vec<usize>,
    tools: usize,
}

impl Deltas {
    fn next(&mut self, raw: &str, done: bool) -> Vec<Json> {
        let segs = self.format.segments(raw);
        let mut out = Vec::new();
        for (i, s) in segs.iter().enumerate() {
            if self.sent.len() <= i {
                self.sent.push(0);
            }
            match s.kind {
                Kind::Thinking | Kind::Text => {
                    let body = if s.kind == Kind::Thinking && self.sent[i] == 0 { s.body.trim_start() } else { &s.body[..] };
                    let skip = if s.kind == Kind::Thinking { s.body.len() - body.len() } else { 0 };
                    let have = s.body.len();
                    let from = self.sent[i].max(skip);
                    if have > from && s.body.is_char_boundary(from) {
                        let piece = &s.body[from..];
                        let key = if s.kind == Kind::Thinking { "reasoning_content" } else { "content" };
                        out.push(json!({ key: piece }));
                        self.sent[i] = have;
                    }
                }
                Kind::Tool => {
                    if (s.closed || done) && self.sent[i] == 0 {
                        if let Some(c) = self.format.tool_call(s, self.tools) {
                            out.push(json!({"tool_calls": [{
                                "index": self.tools, "id": c.id, "type": "function",
                                "function": {"name": c.name, "arguments": c.arguments.to_string()}
                            }]}));
                            self.tools += 1;
                        }
                        self.sent[i] = 1;
                    }
                }
                Kind::Other => {}
            }
        }
        out
    }
}

async fn chat_completions(sh: &'static Shared, req: Json) -> Response<Body> {
    let Some(messages) = req.get("messages").and_then(|m| m.as_array()) else {
        return error(StatusCode::BAD_REQUEST, "messages is required");
    };
    let effort = req
        .get("reasoning_effort")
        .or_else(|| req.get("chat_template_kwargs").and_then(|k| k.get("reasoning_effort")))
        .cloned()
        // a request without one thinks at the server's --effort (the template alone would use 0.9)
        .or_else(|| Some(sh.effort.clone()));
    let tools = req.get("tools").filter(|_| req.get("tool_choice").and_then(|c| c.as_str()) != Some("none"));
    let text = match sh.template.render(messages, tools, effort.as_ref()) {
        Ok(t) => t,
        Err(e) => return error(StatusCode::BAD_REQUEST, &format!("chat template: {e}")),
    };
    let prompt = match sh.tok.encode(text, false) {
        Ok(e) => e.get_ids().to_vec(),
        Err(e) => return error(StatusCode::BAD_REQUEST, &e.to_string()),
    };
    let pics = match images(messages).await {
        Ok(p) => p,
        Err(e) => return error(StatusCode::BAD_REQUEST, &format!("image: {e}")),
    };
    let (prompt, images) = match crate::engine::place_images(prompt, sh.image, pics) {
        Ok(x) => x,
        Err(e) => return error(StatusCode::BAD_REQUEST, &e.to_string()),
    };
    if prompt.len() >= sh.max_ctx {
        return error(StatusCode::BAD_REQUEST, &format!("prompt is {} tokens; the context holds {}", prompt.len(), sh.max_ctx));
    }
    let p = params(&req, sh.max_ctx - prompt.len());
    let (tx, mut rx) = amp::unbounded_channel();
    if sh.jobs.send(Work::Generate(Job { prompt, images, params: p, tx })).is_err() {
        return error(StatusCode::SERVICE_UNAVAILABLE, "engine stopped");
    }
    let id = format!("chatcmpl-{:x}", now() ^ (std::process::id() as u64) << 20 ^ rand::random::<u32>() as u64);
    let model = req.get("model").and_then(|m| m.as_str()).unwrap_or(&sh.name).to_string();
    let stream = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let include_usage = req.pointer("/stream_options/include_usage").and_then(|v| v.as_bool()).unwrap_or(false);

    if !stream {
        let mut raw = String::new();
        while let Some(ev) = rx.recv().await {
            match ev {
                Ev::Text(t) => raw = t,
                Ev::Err(e) => return error(StatusCode::INTERNAL_SERVER_ERROR, &e),
                Ev::Done(st) => {
                    let (msg, calls) = sh.template.format.assistant_message(&raw);
                    let finish = if !calls.is_empty() { "tool_calls" } else { st.finish };
                    return full(StatusCode::OK, json!({
                        "id": id, "object": "chat.completion", "created": now(), "model": model,
                        "choices": [{"index": 0, "message": msg, "finish_reason": finish, "logprobs": null}],
                        "usage": usage(&st),
                    }));
                }
            }
        }
        return error(StatusCode::INTERNAL_SERVER_ERROR, "engine stopped");
    }

    let (btx, brx) = amp::unbounded_channel::<Bytes>();
    tokio::spawn(async move {
        let chunk = |delta: Json, finish: Json| {
            json!({"id": id, "object": "chat.completion.chunk", "created": now(), "model": model,
                   "choices": [{"index": 0, "delta": delta, "finish_reason": finish, "logprobs": null}]})
        };
        let _ = btx.send(sse(&chunk(json!({"role": "assistant", "content": ""}), Json::Null)));
        let mut d = Deltas { format: sh.template.format, sent: Vec::new(), tools: 0 };
        let mut raw = String::new();
        while let Some(ev) = rx.recv().await {
            match ev {
                Ev::Text(t) => {
                    raw = t;
                    for delta in d.next(&raw, false) {
                        if btx.send(sse(&chunk(delta, Json::Null))).is_err() {
                            return;
                        }
                    }
                }
                Ev::Err(e) => {
                    let _ = btx.send(sse(&json!({"error": {"message": e}})));
                    break;
                }
                Ev::Done(st) => {
                    for delta in d.next(&raw, true) {
                        let _ = btx.send(sse(&chunk(delta, Json::Null)));
                    }
                    let finish = if d.tools > 0 { "tool_calls" } else { st.finish };
                    let _ = btx.send(sse(&chunk(json!({}), json!(finish))));
                    if include_usage {
                        let mut u = chunk(json!({}), Json::Null);
                        u["choices"] = json!([]);
                        u["usage"] = usage(&st);
                        let _ = btx.send(sse(&u));
                    }
                    break;
                }
            }
        }
        let _ = btx.send(Bytes::from_static(b"data: [DONE]\n\n"));
    });
    sse_response(brx)
}

fn sse_response(brx: amp::UnboundedReceiver<Bytes>) -> Response<Body> {
    let s = tokio_stream_from(brx).map(|b| Ok::<_, Infallible>(Frame::data(b)));
    with_cors(Response::builder().header("content-type", "text/event-stream").header("cache-control", "no-cache"))
        .body(BodyExt::boxed(StreamBody::new(s)))
        .unwrap()
}

fn tokio_stream_from(mut rx: amp::UnboundedReceiver<Bytes>) -> impl futures_util::Stream<Item = Bytes> {
    futures_util::stream::poll_fn(move |cx| rx.poll_recv(cx))
}

async fn completions(sh: &'static Shared, req: Json) -> Response<Body> {
    let text = match req.get("prompt") {
        Some(Json::String(s)) => s.clone(),
        Some(Json::Array(a)) if a.len() == 1 && a[0].is_string() => a[0].as_str().unwrap().to_string(),
        _ => return error(StatusCode::BAD_REQUEST, "prompt must be a string"),
    };
    let prompt = match sh.tok.encode(text, false) {
        Ok(e) => e.get_ids().to_vec(),
        Err(e) => return error(StatusCode::BAD_REQUEST, &e.to_string()),
    };
    if prompt.is_empty() || prompt.len() >= sh.max_ctx {
        return error(StatusCode::BAD_REQUEST, "prompt is empty or longer than the context");
    }
    let mut p = params(&req, 16);
    if req.get("max_tokens").is_none() {
        p.max_tokens = 16;
    }
    let (tx, mut rx) = amp::unbounded_channel();
    if sh.jobs.send(Work::Generate(Job { prompt, images: Vec::new(), params: p, tx })).is_err() {
        return error(StatusCode::SERVICE_UNAVAILABLE, "engine stopped");
    }
    let id = format!("cmpl-{:x}", now() ^ rand::random::<u32>() as u64);
    let model = req.get("model").and_then(|m| m.as_str()).unwrap_or(&sh.name).to_string();
    if !req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false) {
        let mut raw = String::new();
        while let Some(ev) = rx.recv().await {
            match ev {
                Ev::Text(t) => raw = t,
                Ev::Err(e) => return error(StatusCode::INTERNAL_SERVER_ERROR, &e),
                Ev::Done(st) => {
                    return full(StatusCode::OK, json!({
                        "id": id, "object": "text_completion", "created": now(), "model": model,
                        "choices": [{"index": 0, "text": raw, "finish_reason": st.finish, "logprobs": null}],
                        "usage": usage(&st),
                    }))
                }
            }
        }
        return error(StatusCode::INTERNAL_SERVER_ERROR, "engine stopped");
    }
    let (btx, brx) = amp::unbounded_channel::<Bytes>();
    tokio::spawn(async move {
        let mut sent = 0usize;
        while let Some(ev) = rx.recv().await {
            match ev {
                Ev::Text(t) => {
                    if t.len() > sent && t.is_char_boundary(sent) {
                        let piece = &t[sent..];
                        let j = json!({"id": id, "object": "text_completion", "created": now(), "model": model,
                                       "choices": [{"index": 0, "text": piece, "finish_reason": null}]});
                        if btx.send(sse(&j)).is_err() {
                            return;
                        }
                        sent = t.len();
                    }
                }
                Ev::Err(e) => {
                    let _ = btx.send(sse(&json!({"error": {"message": e}})));
                    break;
                }
                Ev::Done(st) => {
                    let j = json!({"id": id, "object": "text_completion", "created": now(), "model": model,
                                   "choices": [{"index": 0, "text": "", "finish_reason": st.finish}], "usage": usage(&st)});
                    let _ = btx.send(sse(&j));
                    break;
                }
            }
        }
        let _ = btx.send(Bytes::from_static(b"data: [DONE]\n\n"));
    });
    sse_response(brx)
}

async fn systemone(sh: &Shared, req: Json) -> Response<Body> {
    if !matches!(sh.template.format, Format::Granite) {
        return error(StatusCode::BAD_REQUEST, "System One requires a Granite model");
    }
    let (batch, schema) = match crate::systemone::prepare(req, &sh.name, &sh.tok, sh.max_ctx) {
        Ok(r) => r,
        Err(e) => return error(StatusCode::BAD_REQUEST, &e.to_string()),
    };
    let (tx, rx) = tokio::sync::oneshot::channel();
    if sh.jobs.send(Work::Decide(batch, tx)).is_err() {
        return error(StatusCode::SERVICE_UNAVAILABLE, "engine stopped");
    }
    match rx.await {
        Ok(result) => match result.and_then(|scores| schema.response(&sh.name, scores)) {
            Ok(response) => full(StatusCode::OK, response),
            Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
        },
        Err(_) => error(StatusCode::SERVICE_UNAVAILABLE, "engine stopped"),
    }
}

async fn handle(sh: &'static Shared, req: Request<Incoming>) -> Result<Response<Body>, Infallible> {
    let path = req.uri().path().trim_end_matches('/').to_string();
    let method = req.method().clone();
    if method == Method::OPTIONS {
        return Ok(with_cors(Response::builder())
            .header("access-control-allow-headers", "authorization, content-type")
            .header("access-control-allow-methods", "GET, POST, OPTIONS")
            .body(Full::new(Bytes::new()).boxed())
            .unwrap());
    }
    if let Some(key) = &sh.api_key {
        let ok = req
            .headers()
            .get("authorization")
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.strip_prefix("Bearer "))
            .is_some_and(|k| k == key);
        if !ok && path != "/health" {
            return Ok(error(StatusCode::UNAUTHORIZED, "missing or wrong API key"));
        }
    }
    let r = match (method, path.as_str()) {
        (Method::GET, "/health") => full(StatusCode::OK, json!({"status": "ok"})),
        (Method::GET, "/v1/models") => full(StatusCode::OK, json!({"object": "list", "data": [
            {"id": sh.name, "object": "model", "created": now(), "owned_by": "lokal", "max_model_len": sh.max_ctx}
        ]})),
        (Method::POST, "/v1/chat/completions" | "/v1/completions" | "/v1/systemone") => {
            let body = if path == "/v1/systemone" {
                let header = |name: &str| req.headers().get(name).and_then(|v| v.to_str().ok()).unwrap_or("");
                if header("content-type").starts_with("multipart/") {
                    return Ok(error(StatusCode::BAD_REQUEST, crate::systemone::TEXT_ONLY));
                }
                if !matches!(header("content-encoding"), "" | "identity") {
                    return Ok(error(StatusCode::UNSUPPORTED_MEDIA_TYPE, "send uncompressed JSON (compression=False in the TypeSafe SDK)"));
                }
                // Bound memory before parsing a text-only request or expanding a tokenizer input.
                match http_body_util::Limited::new(req.into_body(), 1024 * 1024).collect().await {
                    Ok(b) => b.to_bytes(),
                    Err(e) if e.is::<http_body_util::LengthLimitError>() =>
                        return Ok(error(StatusCode::PAYLOAD_TOO_LARGE, "System One requests are limited to 1 MiB")),
                    Err(_) => return Ok(error(StatusCode::BAD_REQUEST, "could not read the body")),
                }
            } else {
                match req.into_body().collect().await {
                    Ok(b) => b.to_bytes(),
                    Err(_) => return Ok(error(StatusCode::BAD_REQUEST, "could not read the body")),
                }
            };
            let j: Json = match serde_json::from_slice(&body) {
                Ok(j) => j,
                Err(e) => return Ok(error(StatusCode::BAD_REQUEST, &format!("invalid JSON: {e}"))),
            };
            match path.as_str() {
                "/v1/systemone" => systemone(sh, j).await,
                "/v1/chat/completions" => chat_completions(sh, j).await,
                _ => completions(sh, j).await,
            }
        }
        _ => error(StatusCode::NOT_FOUND, "unknown route"),
    };
    Ok(r)
}

/// The GPU thread: admits requests while slots are free (reading each prompt), then writes one token for
/// every active reply per step (continuous batching).
/// Prompts of at most this many new tokens join running replies (read one token per step).
const JOIN_MAX: usize = 32;

/// JOIN_MAX, or LOKAL_JOIN_MAX (0: every prompt is read on its own).
fn join_max() -> usize {
    std::env::var("LOKAL_JOIN_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(JOIN_MAX)
}

fn worker(mut engine: Engine, jobs: mpsc::Receiver<Work>) {
    let mut active: Vec<(Seq, Job)> = Vec::new();
    loop {
        while engine.free_slots() > 0 {
            let job = if active.is_empty() {
                match jobs.recv() {
                    Ok(j) => j,
                    Err(_) => return,
                }
            } else {
                match jobs.try_recv() {
                    Ok(j) => j,
                    Err(_) => break,
                }
            };
            let job = match job {
                Work::Generate(job) => job,
                Work::Decide(batch, tx) => {
                    if !tx.is_closed() { let _ = tx.send(engine.decide(&batch)); }
                    // Let any active decodes make progress between decision batches.
                    break;
                }
            };
            // while other replies are written, a short prompt is read along with them
            let join = if active.is_empty() { 0 } else { join_max() };
            match engine.start(&job.prompt, &job.images, job.params.clone(), join) {
                Ok(q) => active.push((q, job)),
                Err(e) => {
                    let _ = job.tx.send(Ev::Err(e.to_string()));
                }
            }
        }
        let mut i = 0;
        while i < active.len() {
            let (q, job) = &mut active[i];
            let (grew, mut finish) = engine.take(q);
            if grew && job.tx.send(Ev::Text(q.text.clone())).is_err() {
                finish = Some("stop");
            }
            match finish {
                Some(f) => {
                    let (q, job) = active.swap_remove(i);
                    let st = engine.finish(q, f);
                    eprintln!(
                        "request: prompt {} (cached {}) in {:.2}s | {} tokens in {:.2}s ({:.1} tok/s) | {}",
                        st.prompt_tokens, st.cached_tokens, st.prefill_s, st.completion_tokens, st.decode_s,
                        st.completion_tokens as f64 / st.decode_s.max(1e-9), st.finish
                    );
                    let _ = job.tx.send(Ev::Done(st));
                }
                None => i += 1,
            }
        }
        if active.is_empty() {
            continue;
        }
        let mut qs: Vec<&mut Seq> = active.iter_mut().map(|(q, _)| q).collect();
        if let Err(e) = engine.step(&mut qs) {
            for (q, job) in active.drain(..) {
                engine.abort(q);
                let _ = job.tx.send(Ev::Err(e.to_string()));
            }
        }
    }
}

pub fn serve(engine: Engine, template: Template, name: String, host: &str, port: u16, api_key: Option<String>,
             cors: Option<String>, effort: serde_json::Value) -> crate::Result<()> {
    let _ = CORS.set(cors);
    let (jtx, jrx) = mpsc::channel::<Work>();
    let tok = engine.tok.clone();
    let max_ctx = engine.model.max_ctx();
    let image = engine.image;
    std::thread::spawn(move || worker(engine, jrx));
    let sh: &'static Shared = Box::leak(Box::new(Shared { jobs: jtx, api_key, template, tok, name, max_ctx, image, effort }));
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    let addr: std::net::SocketAddr = format!("{host}:{port}").parse()?;
    rt.block_on(async move {
        let listener = tokio::net::TcpListener::bind(addr).await?;
        eprintln!("serving {} on http://{addr}/v1 (OpenAI-compatible)", sh.name);
        loop {
            let (stream, _) = listener.accept().await?;
            let io = hyper_util::rt::TokioIo::new(stream);
            tokio::spawn(async move {
                let svc = hyper::service::service_fn(move |req| handle(sh, req));
                let _ = hyper::server::conn::http1::Builder::new().serve_connection(io, svc).await;
            });
        }
        #[allow(unreachable_code)]
        Ok::<(), Box<dyn std::error::Error + Send + Sync>>(())
    })
}
