//! Token-level inputs shared by System One inference and offline evaluation.
use crate::Result;
use serde::Deserialize;

#[derive(Debug, Default, Deserialize, Clone, Copy, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum Task {
    #[default]
    Qa,
    Story,
}

pub struct Input {
    pub task: Task,
    pub prefix: Vec<u32>,
    pub choices: Vec<(Vec<u32>, usize)>,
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
}
