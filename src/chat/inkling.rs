//! The Inkling reply format (lokal-n1): segments `<|message_model|>NAME<|content_KIND|>BODY<|end_message|>`
//! where KIND is `thinking`, `text` or `invoke_tool_json` (a tool call `{"name":..,"args":{..}}`).

use super::{Kind, Segment, ToolCall};
use serde_json::{json, Value as Json};

const MSG: &str = "<|message_model|>";
const END: &str = "<|end_message|>";

pub fn segments(raw: &str) -> Vec<Segment> {
    let mut out = Vec::new();
    let mut rest = raw;
    while let Some(i) = rest.find(MSG) {
        rest = &rest[i + MSG.len()..];
        let Some(c) = rest.find("<|content_") else {
            break;
        };
        let name = rest[..c].to_string();
        let after = &rest[c + "<|content_".len()..];
        let Some(e) = after.find("|>") else {
            break;
        };
        let kind = match &after[..e] {
            "thinking" => Kind::Thinking,
            "text" => Kind::Text,
            "invoke_tool_json" => Kind::Tool,
            _ => Kind::Other,
        };
        let body_all = &after[e + 2..];
        match body_all.find(END) {
            Some(b) => {
                out.push(Segment { name, kind, body: body_all[..b].to_string(), closed: true });
                rest = &body_all[b + END.len()..];
            }
            None => {
                // an unfinished segment: drop a trailing partial special token
                let mut body = body_all.to_string();
                if let Some(p) = body.rfind("<|") {
                    if !body[p..].contains("|>") {
                        body.truncate(p);
                    }
                }
                out.push(Segment { name, kind, body, closed: false });
                break;
            }
        }
    }
    out
}

pub fn tool_call(seg: &Segment, n: usize) -> Option<ToolCall> {
    let j: Json = serde_json::from_str(seg.body.trim()).ok()?;
    let name = j.get("name").and_then(|v| v.as_str()).map(str::to_string).unwrap_or_else(|| seg.name.clone());
    let arguments = j.get("args").cloned().or_else(|| j.get("arguments").cloned()).unwrap_or_else(|| json!({}));
    let id = format!("call_{}_{}", n, std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_micros());
    Some(ToolCall { id, name, arguments })
}
