//! The two fixed supervised choice heads. Statistics are centered over the supplied choices.
//! Answer branches reuse the same KV prefix and overwrite the suffix from its first position.
use super::{archive::Head, Granite, TILE, VOCAB, WIDTH};
use crate::backend::Device;
use crate::decision::{Input, Task};
use crate::models::Model;
use crate::Result;
use half::f16;

mod branches;

fn rounded(x: f32) -> f32 {
    f16::from_f32(x).to_f32()
}

fn distribution(z: &[f32]) -> [f32; 3] {
    let best = z.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let (mut den, mut moment) = (0f64, 0f64);
    for &v in z {
        let d = (v - best) as f64;
        let p = d.exp();
        den += p;
        moment += p * d;
    }
    let log = den.ln() as f32;
    [best, log, log - (moment / den) as f32]
}

fn sample(z: &[f32], id: usize, [best, log, entropy]: [f32; 3]) -> [f32; 4] {
    [
        z[id] - best - log,
        -log,
        entropy,
        (z[id] == best) as u8 as f32,
    ]
}

fn token_stats(z: &[f32], id: usize) -> [f32; 4] {
    sample(z, id, distribution(z))
}

fn statistics(values: &[[f32; 4]], chars: usize, stop: f32) -> Vec<f32> {
    let n = values.len() as f32;
    let mut sums = [0f32; 4];
    let (mut lo, mut hi, mut sq) = (f32::INFINITY, f32::NEG_INFINITY, 0f32);
    for v in values {
        for j in 0..4 {
            sums[j] += v[j];
        }
        lo = lo.min(v[0]);
        hi = hi.max(v[0]);
        sq += v[0] * v[0];
    }
    let total = sums[0];
    let mean = total / n;
    vec![
        total / chars as f32,
        mean,
        total,
        values[0][0],
        values[values.len() - 1][0],
        lo,
        hi,
        (sq / n - mean * mean).max(0.).sqrt(),
        sums[1] / n,
        sums[2] / n,
        sums[3] / n,
        stop,
        n.ln(),
        (chars as f32).ln(),
        total / n.sqrt(),
        (total + stop) / (n + 1.),
    ]
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn pool(sum: &[f32], last: &[f32], sep: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(15 * WIDTH);
    for i in 0..5 {
        for state in [sum, last, sep] {
            let x = &state[i * WIDTH..(i + 1) * WIDTH];
            let scale = 32. / dot(x, x).sqrt().max(1e-12);
            out.extend(x.iter().map(|v| rounded(v * scale)));
        }
    }
    out
}

struct Features {
    scalar: Vec<f32>,
    hidden: Vec<f32>,
}

fn classify(head: &Head, rows: &[Features]) -> Vec<f32> {
    let n = rows.len() as f32;
    let width = head.scalar.len() / 2;
    let mut out: Vec<_> = rows.iter().map(|x| dot(&x.hidden, &head.hidden)).collect();
    for j in 0..width {
        let mean = rows.iter().map(|x| rounded(x.scalar[j])).sum::<f32>() / n;
        let rms = (rows
            .iter()
            .map(|x| (rounded(x.scalar[j]) - mean).powi(2))
            .sum::<f32>()
            / n)
            .sqrt()
            .max(0.01);
        for (score, x) in out.iter_mut().zip(rows) {
            let centered = rounded(x.scalar[j]) - mean;
            *score += centered * head.scalar[j] + (centered / rms) * head.scalar[j + width];
        }
    }
    out
}

impl Granite {
    fn features(
        &mut self,
        slot: usize,
        prefix: &[u32],
        offset: usize,
        input: &Input,
        capture: bool,
        sep: u32,
    ) -> Result<Vec<Features>> {
        self.prefill(slot, prefix, offset, &[])?;
        let first = self.logits(0)?;
        let mut out = Vec::new();
        for (tokens, chars) in &input.choices {
            let mut prev = first.clone();
            let mut stats = Vec::new();
            let mut sum = vec![0f32; 5 * WIDTH];
            let mut last = sum.clone();
            let mut tail = sum.clone();
            let mut ids = tokens.clone();
            if capture {
                ids.push(sep);
            }
            for (chunk, tile) in ids.chunks(TILE).enumerate() {
                let start = chunk * TILE;
                self.tile(
                    slot,
                    tile,
                    offset + prefix.len() + start,
                    Some(0),
                    capture,
                    true,
                )?;
                let mut logits = vec![0f32; tile.len() * VOCAB];
                self.d
                    .read(self.logits, bytemuck::cast_slice_mut(&mut logits))?;
                let mut hidden = vec![0f32; if capture { tile.len() * 5 * WIDTH } else { 0 }];
                if capture {
                    self.d
                        .read(self.taps, bytemuck::cast_slice_mut(&mut hidden))?;
                }
                for (j, &token) in tile.iter().enumerate() {
                    let separator = start + j == tokens.len();
                    if !separator {
                        stats.push(token_stats(&prev, token as usize));
                        prev.copy_from_slice(&logits[j * VOCAB..(j + 1) * VOCAB]);
                    }
                    if capture {
                        for site in 0..5 {
                            let base = (site * tile.len() + j) * WIDTH;
                            let state = &hidden[base..base + WIDTH];
                            let dst = if separator { &mut tail } else { &mut last };
                            dst[site * WIDTH..(site + 1) * WIDTH].copy_from_slice(state);
                            if !separator {
                                for (x, v) in sum[site * WIDTH..].iter_mut().zip(state) {
                                    *x += v;
                                }
                            }
                        }
                    }
                }
            }
            let scalar = statistics(&stats, *chars, token_stats(&prev, sep as usize)[0]);
            let hidden = if capture {
                pool(&sum, &last, &tail)
            } else {
                Vec::new()
            };
            out.push(Features { scalar, hidden });
        }
        Ok(out)
    }

    pub(super) fn score_questions(
        &mut self,
        slot: usize,
        state: &[u32],
        questions: &[Input],
    ) -> Result<Vec<Vec<f32>>> {
        if self.branch_scoring {
            if let Some(tree) =
                branches::Plan::new(self.ctx, state, questions, self.archive.as_ref().unwrap())
            {
                return tree.evaluate(self, slot, questions);
            }
        }
        let sep = self.archive.as_ref().map_or(203, |a| a.sep);
        // The QA head compares choices to a content-free prompt. Compute all
        // those small baselines first, before installing the shared state KV.
        let null = self.archive.as_ref().map(|a| a.null.clone());
        let mut priors = Vec::with_capacity(questions.len());
        for q in questions {
            let prior = match (&null, q.task) {
                (Some(prefix), Task::Qa) => self.features(slot, prefix, 0, q, false, sep)?,
                _ => Vec::new(),
            };
            priors.push(prior);
        }
        if !state.is_empty() {
            self.prefill(slot, state, 0, &[])?;
        }
        let mut results = Vec::with_capacity(questions.len());
        for (q, prior) in questions.iter().zip(priors) {
            // Every question overwrites the same suffix. The prefix and all
            // 48 KV histories below state.len() remain untouched.
            let mut rows =
                self.features(slot, &q.prefix, state.len(), q, self.archive.is_some(), sep)?;
            let Some(a) = &self.archive else {
                results.push(rows.iter().map(|v| v.scalar[0]).collect());
                continue;
            };
            for (x, p) in rows.iter_mut().zip(prior) {
                let diff: Vec<_> = x.scalar.iter().zip(&p.scalar).map(|(a, b)| a - b).collect();
                x.scalar.extend(p.scalar);
                x.scalar.extend(diff);
            }
            let head = if q.task == Task::Qa { &a.qa } else { &a.story };
            results.push(classify(head, &rows));
        }
        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn scalar_features_and_permutation() {
        let z = token_stats(&[0., 0.], 0);
        assert!((z[2] - 2f32.ln()).abs() < 1e-6);
        let f = statistics(&[z, z], 3, -1.);
        assert_eq!(f.len(), 16);
        assert_eq!(f[7], 0.);
        let head = Head {
            scalar: vec![1., 2.],
            hidden: vec![0.5],
        };
        let mut rows = vec![
            Features {
                scalar: vec![3.],
                hidden: vec![1.],
            },
            Features {
                scalar: vec![1.],
                hidden: vec![2.],
            },
        ];
        assert_eq!(classify(&head, &rows), [3.5, -2.]);
        rows.reverse();
        assert_eq!(classify(&head, &rows), [-2., 3.5]);
    }
}
