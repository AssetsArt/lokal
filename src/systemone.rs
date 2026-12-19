//! Text and JSON subset of the Jev / Clef System One protocol.
//! Wire format: https://docs.typesafe.ai/api and Cloudflare/clef's systemone_answer.
use crate::decision::{Input, Task};
use crate::Result;
use serde::Deserialize;
use serde_json::{json, Map, Value};
use tokenizers::Tokenizer;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    model: String,
    state: Value,
    questions: Map<String, Value>,
    assets: Option<Value>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Question {
    #[serde(rename = "type")]
    kind: String,
    instructions: Option<Value>,
    criteria: Option<Value>,
}

/// Only the encoded inputs cross the boundary to the GPU thread.
pub struct Batch {
    pub state: Vec<u32>,
    pub questions: Vec<Input>,
}

enum Answer {
    Choice(Vec<String>),
    Score(Vec<Value>),
    Noul,
}

pub struct Schema {
    questions: Vec<(String, Answer)>,
    tokens: usize,
}

pub const TEXT_ONLY: &str =
    "Granite System One accepts text and JSON only. Images, video and audio are unsupported.";

// Reject recognizable media parts instead of tokenizing URLs or encoded bytes.
// Ordinary JSON records (including fields named "audio" or "images") remain valid.
fn has_media(value: &Value) -> bool {
    match value {
        Value::Array(items) => items.iter().any(has_media),
        Value::Object(obj) => {
            let media = matches!(
                obj.get("type").and_then(Value::as_str),
                Some(
                    "image"
                        | "image_url"
                        | "input_image"
                        | "audio"
                        | "input_audio"
                        | "audio_url"
                        | "video"
                        | "input_video"
                        | "video_url"
                )
            );
            (media
                && [
                    "url",
                    "image_url",
                    "video_url",
                    "audio_url",
                    "input_audio",
                    "data",
                    "data_base64",
                    "source",
                    "part",
                ]
                .iter()
                .any(|key| obj.contains_key(*key)))
                || obj.values().any(has_media)
        }
        _ => false,
    }
}

fn render(v: &Value) -> Result<String> {
    match v {
        Value::String(s) => Ok(s.trim().to_owned()),
        Value::Array(_) | Value::Object(_) => Ok(v.to_string()),
        _ => Err("expected a string, object or array".into()),
    }
}

fn optional_text(v: Option<&Value>) -> Result<Option<String>> {
    Ok(v.filter(|x| !x.is_null())
        .map(render)
        .transpose()?
        .filter(|s| !s.is_empty()))
}

impl Question {
    fn alternatives(self) -> Result<(Answer, Vec<String>)> {
        match (self.kind.as_str(), self.criteria) {
            ("choice", Some(Value::Object(map))) if !map.is_empty() => {
                let mut ids = Vec::new();
                let mut choices = Vec::new();
                for (id, v) in map {
                    if id.trim().is_empty() {
                        return Err("empty choice ID".into());
                    }
                    let text = optional_text(Some(&v))?.unwrap_or_else(|| id.clone());
                    // Names may carry meaning. Avoid duplicating a label when
                    // callers supply the same word as the ID and description.
                    choices.push(if id == text {
                        text
                    } else {
                        format!("{id}: {text}")
                    });
                    ids.push(id);
                }
                Ok((Answer::Choice(ids), choices))
            }
            ("choice", _) => Err("choice needs an object with at least one criterion".into()),
            ("score", Some(Value::Array(levels))) if !levels.is_empty() => {
                let mut choices = Vec::new();
                for level in &levels {
                    choices.push(optional_text(Some(level))?.ok_or("empty score criterion")?);
                }
                Ok((Answer::Score(levels), choices))
            }
            ("score", _) => Err("score needs an ordered list of at least one criterion".into()),
            ("noul", criteria) => {
                let map = match criteria {
                    Some(Value::Object(map)) if map.keys().all(|k| k == "true" || k == "false") => {
                        map
                    }
                    None => Map::new(),
                    _ => return Err("noul criteria may only describe true and false".into()),
                };
                let option = |key, label: &str| -> Result<String> {
                    match optional_text(map.get(key))? {
                        Some(value) => Ok(format!("{label}. {value}")),
                        None => Ok(label.into()),
                    }
                };
                Ok((
                    Answer::Noul,
                    vec![option("true", "Yes")?, option("false", "No")?],
                ))
            }
            _ => Err("supported question types are choice, score and noul".into()),
        }
    }
}

fn encode(tok: &Tokenizer, s: String) -> Result<Vec<u32>> {
    Ok(tok.encode(s, false)?.get_ids().to_vec())
}

pub fn prepare(body: Value, model: &str, tok: &Tokenizer, ctx: usize) -> Result<(Batch, Schema)> {
    if ["images", "videos", "audio"]
        .iter()
        .any(|k| body.get(*k).is_some())
        || has_media(&body)
    {
        return Err(TEXT_ONLY.into());
    }
    let req: Request = serde_json::from_value(body)?;
    if req.assets.is_some() {
        return Err(TEXT_ONLY.into());
    }
    if req.model != model || req.model.trim().is_empty() {
        return Err("model must match the ID served by /v1/models".into());
    }
    if req.questions.is_empty() {
        return Err("at least one question is required".into());
    }
    let state = encode(tok, render(&req.state)?)?;
    if state.len() >= ctx {
        return Err(
            format!("state leaves no room for questions in the {ctx}-token context").into(),
        );
    }
    let mut tokens = state.len();
    let mut questions = Vec::new();
    let mut specs = Vec::new();
    for (id, raw) in req.questions {
        if id.trim().is_empty() {
            return Err("empty question ID".into());
        }
        let q: Question = serde_json::from_value(raw).map_err(|e| format!("{id}: {e}"))?;
        let instructions = optional_text(q.instructions.as_ref())?.unwrap_or_else(|| id.clone());
        let lead = if state.is_empty() { "" } else { "\n" };
        let prefix = encode(tok, format!("{lead}Question: {instructions}\nAnswer:"))?;
        let (spec, options) = q.alternatives().map_err(|e| format!("{id}: {e}"))?;
        tokens += prefix.len();
        let mut choices = Vec::new();
        for text in options {
            let ids = encode(tok, format!(" {text}"))?;
            if ids.is_empty() || prefix.is_empty() {
                return Err(format!("{id}: empty token sequence").into());
            }
            // One schema budget for the batch, plus a separate check for the
            // eight-token null prompt used internally by the Granite QA head.
            tokens += ids.len();
            if tokens > ctx || (state.len() + prefix.len()).max(8) + ids.len() + 1 > ctx {
                return Err(
                    format!("{id}: state and questions exceed the {ctx}-token context").into(),
                );
            }
            choices.push((ids, text.chars().count()));
        }
        questions.push(Input {
            task: Task::Qa,
            prefix,
            choices,
        });
        specs.push((id, spec));
    }
    Ok((
        Batch { state, questions },
        Schema {
            questions: specs,
            tokens,
        },
    ))
}

fn rounded(x: f64) -> f64 {
    (x * 10_000.).round_ties_even() / 10_000.
}

impl Answer {
    fn decode(self, scores: &[f32]) -> Result<Value> {
        let n = match &self {
            Self::Choice(ids) => ids.len(),
            Self::Score(levels) => levels.len(),
            Self::Noul => 2,
        };
        if scores.len() != n || n == 0 || !scores.iter().all(|x| x.is_finite()) {
            return Err("invalid decision logits".into());
        }
        let best = (1..n).fold(0, |a, b| if scores[b] > scores[a] { b } else { a });
        let mut p: Vec<f64> = scores
            .iter()
            .map(|&x| (x as f64 - scores[best] as f64).exp())
            .collect();
        let sum: f64 = p.iter().sum();
        p.iter_mut().for_each(|x| *x /= sum);
        let confidence = rounded(p[best]);
        let probabilities = |ids: Vec<String>| -> Map<String, Value> {
            ids.into_iter()
                .zip(p.iter().map(|&v| json!(rounded(v))))
                .collect()
        };
        Ok(match self {
            Self::Noul => json!({"type":"noul","noul":rounded(p[0])}),
            Self::Choice(ids) => {
                let choice = ids[best].clone();
                json!({"type":"choice","choice":choice,"confidence":confidence,"probabilities":probabilities(ids)})
            }
            Self::Score(levels) => {
                // Compute E[level] before rounding probabilities for the wire.
                let score: f64 = p.iter().enumerate().map(|(i, v)| i as f64 * v).sum();
                let ids: Vec<_> = (0..n).map(|i| i.to_string()).collect();
                let legend: Map<String, Value> = ids.iter().cloned().zip(levels).collect();
                json!({"type":"score","score":rounded(score),"confidence":confidence,
                       "legend":legend,"probabilities":probabilities(ids)})
            }
        })
    }
}

impl Schema {
    pub fn response(self, model: &str, scores: Vec<Vec<f32>>) -> Result<Value> {
        if self.questions.len() != scores.len() {
            return Err("missing decision logits".into());
        }
        let mut answers = Map::new();
        for ((id, spec), values) in self.questions.into_iter().zip(scores) {
            answers.insert(id, spec.decode(&values)?);
        }
        Ok(
            json!({"model":model,"answers":answers,"usage":{"input_tokens":self.tokens,"output_tokens":0}}),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokenizers::models::wordlevel::WordLevel;
    use tokenizers::pre_tokenizers::whitespace::WhitespaceSplit;

    fn tokenizer() -> Tokenizer {
        let model = WordLevel::builder()
            .vocab([("unk".to_owned(), 0)].into_iter().collect())
            .unk_token("unk".into())
            .build()
            .unwrap();
        let mut tok = Tokenizer::new(model);
        tok.with_pre_tokenizer(Some(WhitespaceSplit));
        tok
    }

    fn body() -> Value {
        json!({"model":"m","state":"shared context","questions":{
            "kind":{"type":"choice","criteria":{"ok":null,"bad":""}},
            "how much":{"type":"score","criteria":["low",{"level":"medium"},"high"]},
            "valid":{"type":"noul","instructions":["is it valid?"],"criteria":{"false":null}}
        }})
    }

    #[test]
    fn mixed_questions_preserve_names_and_count_state_once() {
        let tok = tokenizer();
        let (batch, schema) = prepare(body(), "m", &tok, 4096).unwrap();
        assert_eq!(batch.state.len(), 2);
        assert_eq!(batch.questions.len(), 3);
        assert_eq!(batch.questions[0].choices[0].1, 2);
        let used = batch.questions.iter().fold(batch.state.len(), |n, q| {
            n + q.prefix.len() + q.choices.iter().map(|(v, _)| v.len()).sum::<usize>()
        });
        assert_eq!(schema.tokens, used);
        assert!(prepare(body(), "m", &tok, used).is_ok());
        assert!(prepare(body(), "m", &tok, used - 1).is_err());
        let reply = schema
            .response("m", vec![vec![4., 4.], vec![2., 2., 2.], vec![1., 0.]])
            .unwrap();
        assert_eq!(
            reply["usage"],
            json!({"input_tokens":used,"output_tokens":0})
        );
        let a = &reply["answers"];
        assert_eq!(
            a["kind"],
            json!({"type":"choice","choice":"ok","confidence":0.5,
            "probabilities":{"ok":0.5,"bad":0.5}})
        );
        assert_eq!(a["how much"]["legend"]["1"], json!({"level":"medium"}));
        assert_eq!(a["how much"]["score"], 1.);
        assert_eq!(a["how much"]["confidence"], 0.3333);
        assert_eq!(a["valid"], json!({"type":"noul","noul":0.7311}));
    }

    #[test]
    fn stable_softmax_and_expected_index() {
        let answer = Answer::Score(vec![json!("low"), json!("high")])
            .decode(&[10000., 10001.])
            .unwrap();
        assert_eq!(answer["score"], 0.7311);
        assert_eq!(answer["confidence"], 0.7311);
        assert_eq!(answer["probabilities"]["0"], 0.2689);
        assert_eq!(
            Answer::Score(vec![json!("only")]).decode(&[0.]).unwrap()["score"],
            0.
        );
        assert!(Answer::Noul.decode(&[f32::NAN, 0.]).is_err());
        assert!(Answer::Noul.decode(&[0.]).is_err());
        let (_, schema) = prepare(body(), "m", &tokenizer(), 4096).unwrap();
        assert!(schema.response("m", vec![]).is_err());
    }

    #[test]
    fn rejects_unsupported_questions_and_bad_request_shapes() {
        let tok = tokenizer();
        assert!(prepare(body(), "other", &tok, 4096).is_err());
        for q in [
            json!({}),
            json!({"":{"type":"noul"}}),
            json!({"q":{"type":"box"}}),
            json!({"q":{"type":"score","criteria":[]}}),
            json!({"q":{"type":"noul","criteria":{"maybe":"yes"}}}),
            json!({"q":{"type":"choice","criteria":{"":"option"}}}),
            json!({"q":{"type":"choice","criteria":["red","blue"]}}),
            json!({"q":{"type":"score","criteria":[1,2]}}),
            json!({"q":{"type":"noul","typo":true}}),
        ] {
            let mut b = body();
            b["questions"] = q;
            assert!(prepare(b, "m", &tok, 4096).is_err());
        }
        let mut b = body();
        b["state"] = Value::Null;
        assert!(prepare(b, "m", &tok, 4096).is_err());
    }

    #[test]
    fn text_only_model_rejects_media_without_losing_json_state() {
        let tok = tokenizer();
        for field in ["assets", "images", "videos", "audio"] {
            let mut b = body();
            b[field] = json!(["file"]);
            assert_eq!(
                prepare(b, "m", &tok, 4096).err().unwrap().to_string(),
                TEXT_ONLY
            );
        }
        let mut b = body();
        b["state"] = json!([{"type":"input_audio","input_audio":{"data":"AA=="}}]);
        assert!(prepare(b.clone(), "m", &tok, 4096).is_err());
        b["state"] = json!([{"audio":"off","cost":5}]);
        assert!(prepare(b, "m", &tok, 4096).is_ok());
    }
}
