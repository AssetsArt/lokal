//! Shared CLI and HTTP inputs for ranking supplied alternatives.
use crate::Result;
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

#[derive(Debug, Default, Deserialize, Clone, Copy, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum Task {
    #[default]
    Qa,
    Story,
}

#[derive(Deserialize)]
pub struct Request {
    #[serde(default)]
    pub task: Task,
    pub prompt: String,
    pub choices: Vec<String>,
}
pub struct Input {
    pub task: Task,
    pub prefix: Vec<u32>,
    pub choices: Vec<(Vec<u32>, usize)>,
}

#[derive(Serialize)]
pub struct Answer {
    pub index: usize,
    pub answer: String,
    pub scores: Vec<f32>,
}

impl Request {
    pub fn encode(&self, tok: &Tokenizer, ctx: usize) -> Result<Input> {
        let prompt = self.prompt.trim();
        if prompt.is_empty() || !(2..=8).contains(&self.choices.len()) {
            return Err("expected a prompt and 2 to 8 choices".into());
        }
        let prefix = match self.task {
            Task::Qa => format!("Question: {prompt}\nAnswer:"),
            Task::Story => prompt.to_owned(),
        };
        let encode =
            |x: String| -> Result<Vec<u32>> { Ok(tok.encode(x, false)?.get_ids().to_vec()) };
        let prefix = encode(prefix)?;
        let mut seen = std::collections::HashSet::new();
        let mut choices = Vec::new();
        for choice in &self.choices {
            let text = choice.trim();
            if text.is_empty() || !seen.insert(text) {
                return Err("expected distinct nonempty choices".into());
            }
            let ids = encode(format!(" {text}"))?;
            // The deployed QA verifier also scores each option with an eight-token null prefix.
            let required = if self.task == Task::Qa {
                prefix.len().max(8)
            } else {
                prefix.len()
            };
            if prefix.is_empty() || ids.is_empty() || required + ids.len() + 1 > ctx {
                return Err(
                    "prompt and each choice must fit the context including the separator".into(),
                );
            }
            choices.push((ids, text.chars().count()));
        }
        Ok(Input {
            task: self.task,
            prefix,
            choices,
        })
    }

    pub fn answer(&self, scores: Vec<f32>) -> Result<Answer> {
        if scores.len() != self.choices.len()
            || scores.is_empty()
            || !scores.iter().all(|v| v.is_finite())
        {
            return Err("invalid choice scores".into());
        }
        let index =
            (1..scores.len()).fold(0, |best, i| if scores[i] > scores[best] { i } else { best });
        Ok(Answer {
            index,
            answer: self.choices[index].trim().to_owned(),
            scores,
        })
    }
}

// Offline evaluation bypasses whitespace trimming and re-tokenization. Validate
// every index before it reaches a CUDA kernel or the token statistics code.
#[derive(Deserialize)]
pub struct TokenRequest {
    pub task: Task,
    pub prefix: Vec<u32>,
    pub options: Vec<(Vec<u32>, usize)>,
}

impl TokenRequest {
    pub fn validate(self, ctx: usize, vocab: usize) -> Result<Input> {
        let valid = |seq: &[u32]| !seq.is_empty() && seq.iter().all(|&x| (x as usize) < vocab);
        let prefix = self
            .prefix
            .len()
            .max(if self.task == Task::Qa { 8 } else { 0 });
        if !valid(&self.prefix)
            || !(2..=8).contains(&self.options.len())
            || self
                .options
                .iter()
                .any(|(seq, n)| !valid(seq) || *n == 0 || seq.len() >= ctx.saturating_sub(prefix))
        {
            return Err("invalid rank-ids token, length or option count".into());
        }
        Ok(Input {
            task: self.task,
            prefix: self.prefix,
            choices: self.options,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokenizers::models::wordlevel::WordLevel;
    #[test]
    fn token_rows_preserve_boundaries_and_check_indices() {
        let row = || TokenRequest {
            task: Task::Qa,
            prefix: vec![3, 4],
            options: vec![(vec![2, 1], 3), (vec![1], 2)],
        };
        assert_eq!(row().validate(11, 5).unwrap().choices[0], (vec![2, 1], 3));
        assert!(row().validate(10, 5).is_err()); // prior + answer + separator
        assert!(row().validate(11, 4).is_err());
        let mut bad = row();
        bad.options[0].0[1] = 5;
        assert!(bad.validate(11, 5).is_err());
        let mut bad = row();
        bad.options[1].1 = 0;
        assert!(bad.validate(11, 5).is_err());
    }

    #[test]
    fn ties_invalid_scores_and_input_checks() {
        let tok = Tokenizer::new(
            WordLevel::builder()
                .vocab([("?", 0)].into_iter().map(|(s, i)| (s.into(), i)).collect())
                .unk_token("?".into())
                .build()
                .unwrap(),
        );
        let mut r = Request {
            task: Task::Qa,
            prompt: "Select".into(),
            choices: vec!["é".into(), "ไทย".into()],
        };
        assert_eq!(r.answer(vec![1., 1.]).unwrap().index, 0);
        assert_eq!(r.encode(&tok, 16).unwrap().choices[1].1, 3);
        assert!(r.encode(&tok, 9).is_err());
        assert!(r.answer(vec![1., f32::NAN]).is_err());
        r.choices[1] = " é ".into();
        assert!(r.encode(&tok, 16).is_err());
    }
}
