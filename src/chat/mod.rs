//! A model's chat format: the prompt is the model's own chat_template.jinja (rendered with minijinja);
//! a reply is read by the reply format the model's registry entry names ([`Format`], one module each:
//! `inkling` for lokal-n1).

mod inkling;

use minijinja::{Environment, Error, ErrorKind, Value};
use serde_json::{json, Value as Json};

pub struct Template {
    env: Environment<'static>,
    pub format: Format,
}

/// JSON as Python's json.dumps writes it (ensure_ascii=False): separators (", ", ": ") unless
/// given, keys in their order unless sort_keys.
fn dumps(v: &Json, sort: bool, item: &str, kv: &str, out: &mut String) {
    match v {
        Json::Object(m) => {
            out.push('{');
            let mut keys: Vec<&String> = m.keys().collect();
            if sort {
                keys.sort();
            }
            for (i, k) in keys.iter().enumerate() {
                if i > 0 {
                    out.push_str(item);
                }
                out.push_str(&serde_json::to_string(k).unwrap());
                out.push_str(kv);
                dumps(&m[*k], sort, item, kv, out);
            }
            out.push('}');
        }
        Json::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(item);
                }
                dumps(x, sort, item, kv, out);
            }
            out.push(']');
        }
        Json::Number(n) => {
            // Python writes floats with a decimal point (1.0), integers without.
            if let Some(f) = n.as_f64().filter(|_| n.is_f64()) {
                if f.fract() == 0.0 && f.abs() < 1e16 {
                    out.push_str(&format!("{f:.1}"));
                } else {
                    out.push_str(&n.to_string());
                }
            } else {
                out.push_str(&n.to_string());
            }
        }
        other => out.push_str(&serde_json::to_string(other).unwrap()),
    }
}

fn tojson(v: Value, kwargs: minijinja::value::Kwargs) -> Result<Value, Error> {
    let sort: Option<bool> = kwargs.get("sort_keys")?;
    let seps: Option<Vec<String>> = kwargs.get("separators")?;
    let _: Option<Value> = kwargs.get("indent")?;
    let _: Option<Value> = kwargs.get("ensure_ascii")?;
    kwargs.assert_all_used()?;
    let (item, kv) = match seps {
        Some(s) if s.len() == 2 => (s[0].clone(), s[1].clone()),
        _ => (", ".to_string(), ": ".to_string()),
    };
    let j = serde_json::to_value(&v).map_err(|e| Error::new(ErrorKind::InvalidOperation, e.to_string()))?;
    let mut out = String::new();
    dumps(&j, sort.unwrap_or(false), &item, &kv, &mut out);
    Ok(Value::from_safe_string(out))
}

impl Template {
    pub fn load(dir: &std::path::Path, format: Format) -> crate::Result<Self> {
        let src = match format {
            Format::Granite => String::new(), // The base model has no chat template.
            Format::Inkling => std::fs::read_to_string(dir.join("chat_template.jinja"))?,
        };
        // `generation` blocks mark the assistant's tokens for training; they render their body.
        let src = src.replace("{%- generation -%}", "").replace("{%- endgeneration -%}", "");
        let mut env = Environment::new();
        env.set_trim_blocks(true);
        env.set_lstrip_blocks(true);
        env.add_filter("tojson", tojson);
        env.add_function("raise_exception", |msg: String| -> Result<Value, Error> {
            Err(Error::new(ErrorKind::InvalidOperation, msg))
        });
        env.add_template_owned("chat", src)?;
        Ok(Self { env, format })
    }

    /// messages / tools in OpenAI form; tool-call arguments may be JSON strings (they are parsed).
    pub fn render(&self, messages: &[Json], tools: Option<&Json>, effort: Option<&Json>) -> crate::Result<String> {
        let msgs: Vec<Json> = messages.iter().map(normalize).collect();
        let tools = tools.filter(|t| t.as_array().is_some_and(|a| !a.is_empty()));
        if matches!(self.format, Format::Granite) {
            if tools.is_some() { return Err("Granite Base does not support tool calls".into()); }
            return granite_prompt(&msgs);
        }
        let ctx = json!({
            "messages": msgs,
            "tools": tools,
            "reasoning_effort": effort,
            "add_generation_prompt": true,
        });
        Ok(self.env.get_template("chat")?.render(Value::from_serialize(&ctx))?)
    }
}

/// OpenAI message -> the template's form (tool-call arguments as objects).
fn normalize(m: &Json) -> Json {
    let mut m = m.clone();
    if let Some(calls) = m.get_mut("tool_calls").and_then(|c| c.as_array_mut()) {
        for c in calls {
            if let Some(f) = c.get_mut("function") {
                if let Some(s) = f.get("arguments").and_then(|a| a.as_str()).map(str::to_string) {
                    let parsed: Json = serde_json::from_str(&s).unwrap_or_else(|_| json!({}));
                    f["arguments"] = parsed;
                }
            }
        }
    }
    m
}

/// Reasoning effort: a number in [0, 0.99] or one of none / minimal / low / medium / high / xhigh / max.
pub fn effort_value(s: &str) -> Json {
    match s.parse::<f64>() {
        Ok(x) => json!(x),
        Err(_) => json!(s),
    }
}

// ---------------------------------------------------------------------------
// Replies

/// How a model writes its reply (thinking, text, tool calls).
#[derive(Clone, Copy, Debug)]
pub enum Format {
    /// `<|message_model|>NAME<|content_KIND|>BODY<|end_message|>` segments (Inkling 2, lokal-n1).
    Inkling,
    /// Plain text, using the same short QA prefix as the research checkpoint.
    Granite,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Kind {
    Thinking,
    Text,
    Tool,
    Other,
}

#[derive(Debug, Clone)]
pub struct Segment {
    pub name: String,
    pub kind: Kind,
    pub body: String,
    pub closed: bool,
}

#[derive(Debug, Clone)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: Json,
}

impl Format {
    /// Splits raw reply text into segments; the last one may still be open.
    pub fn segments(self, raw: &str) -> Vec<Segment> {
        match self {
            Format::Inkling => inkling::segments(raw),
            Format::Granite => vec![Segment { name: String::new(), kind: Kind::Text, body: raw.into(), closed: false }],
        }
    }

    /// The tool call in a tool segment; `n` numbers the calls of a reply.
    pub fn tool_call(self, seg: &Segment, n: usize) -> Option<ToolCall> {
        match self {
            Format::Inkling => inkling::tool_call(seg, n),
            Format::Granite => None,
        }
    }

    /// The assistant message of a finished reply (OpenAI form, arguments as JSON strings).
    pub fn assistant_message(self, raw: &str) -> (Json, Vec<ToolCall>) {
        let mut think = Vec::new();
        let mut text = String::new();
        let mut calls = Vec::new();
        for s in self.segments(raw) {
            match s.kind {
                Kind::Thinking => think.push(s.body.trim().to_string()),
                Kind::Text => text.push_str(&s.body),
                Kind::Tool => {
                    if let Some(c) = self.tool_call(&s, calls.len()) {
                        calls.push(c);
                    }
                }
                Kind::Other => {}
            }
        }
        let mut m = json!({"role": "assistant", "content": text});
        if !think.is_empty() {
            m["reasoning_content"] = json!(think.join("\n\n"));
        }
        if !calls.is_empty() {
            m["tool_calls"] = Json::Array(
                calls
                    .iter()
                    .map(|c| json!({"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments.to_string()}}))
                    .collect(),
            );
        }
        (m, calls)
    }
}

// Granite 3.0 Base is a completion model. Keep the QA convention explicit and separate from Inkling.
fn granite_prompt(messages: &[Json]) -> crate::Result<String> {
    let mut lines = Vec::new();
    for m in messages {
        let text = match &m["content"] {
            Json::String(s) => s.clone(),
            Json::Array(parts) => parts.iter().map(|p| {
                if p["type"] != "text" { return Err("Granite accepts text only"); }
                p["text"].as_str().ok_or("missing text")
            }).collect::<Result<Vec<_>,_>>()?.join(""),
            _ => return Err("Granite accepts text only".into()),
        };
        if text.trim().is_empty() { return Err("empty message".into()); }
        let label = match m["role"].as_str() {
            Some("system") => "", Some("user") => "Question: ", Some("assistant") => "Answer: ",
            _ => return Err("unsupported role for Granite".into()),
        };
        lines.push(format!("{label}{}", text.trim()));
    }
    if lines.is_empty() { return Err("expected at least one message".into()); }
    lines.push("Answer:".into());
    Ok(lines.join("\n"))
}

#[cfg(test)]
mod granite_tests {
    use super::*;

    #[test]
    fn base_qa_and_plain_text() {
        let template = Template::load(std::path::Path::new("."), Format::Granite).unwrap();
        let messages = [json!({"role":"user","content":" A? "}),json!({"role":"assistant","content":"B."}),
            json!({"role":"user","content":[{"type":"text","text":"C?"}]})];
        assert_eq!(template.render(&messages, None, None).unwrap(), "Question: A?\nAnswer: B.\nQuestion: C?\nAnswer:");
        assert!(template.render(&messages, Some(&json!([{}])), None).is_err());
        let (reply, calls) = template.format.assistant_message("hello");
        assert!(calls.is_empty());
        assert_eq!(reply["content"],"hello");
    }
}
