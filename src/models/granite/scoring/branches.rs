//! Batch disjoint causal paths for a decision. There is no reuse between requests.
use super::*;
use crate::models::granite::archive::Archive;

struct Row {
    token: u32,
    // logical position, shared state length, question start, question length
    path: [u32; 4],
    // Each outgoing edge selects one target from this row's logits.
    targets: Vec<(u32, usize)>,
}

struct Answer {
    first: usize,
    stat: usize,
    prior: Option<usize>,
}

pub(super) struct Plan {
    rows: Vec<Row>,
    answers: Vec<Answer>,
    stats: Vec<[f32; 4]>,
}

impl Plan {
    pub(super) fn new(
        ctx: usize,
        state: &[u32],
        questions: &[Input],
        archive: &Archive,
    ) -> Option<Self> {
        let mut plan = Self {
            rows: Vec::new(),
            answers: Vec::new(),
            stats: Vec::new(),
        };
        let has_qa = questions.iter().any(|q| q.task == Task::Qa);
        let mut total = state.len() + if has_qa { archive.null.len() } else { 0 };
        for q in questions {
            total += q.prefix.len();
            for (tokens, _) in &q.choices {
                total += tokens.len() + 1 + if q.task == Task::Qa { tokens.len() } else { 0 };
            }
        }
        // If simultaneous branches would overflow a slot, use the existing
        // sequential scorer, which reuses the same suffix for every choice.
        if total > ctx || total == 0 {
            return None;
        }
        plan.rows.reserve(total);
        plan.append(state, 0, 0, 0);
        let null = plan.rows.len();
        if has_qa {
            plan.append(&archive.null, 0, 0, 0);
        }
        for q in questions {
            let question = plan.rows.len();
            plan.append(&q.prefix, state.len(), 0, 0);
            for (tokens, _) in &q.choices {
                let prior = if q.task == Task::Qa {
                    Some(plan.option(0, null, archive.null.len(), tokens, archive.sep, false))
                } else {
                    None
                };
                let first = plan.rows.len();
                let stat = plan.option(
                    state.len(),
                    question,
                    q.prefix.len(),
                    tokens,
                    archive.sep,
                    true,
                );
                plan.answers.push(Answer { first, stat, prior });
            }
        }
        debug_assert_eq!(plan.rows.len(), total);
        Some(plan)
    }

    fn append(&mut self, ids: &[u32], state: usize, question: usize, length: usize) {
        for (i, &token) in ids.iter().enumerate() {
            self.rows.push(Row {
                token,
                path: [
                    (state + length + i) as u32,
                    state as u32,
                    question as u32,
                    length as u32,
                ],
                targets: Vec::new(),
            });
        }
    }

    fn option(
        &mut self,
        state: usize,
        question: usize,
        length: usize,
        tokens: &[u32],
        sep: u32,
        capture: bool,
    ) -> usize {
        let first = self.rows.len();
        self.append(tokens, state, question, length);
        if capture {
            self.rows.push(Row {
                token: sep,
                path: [
                    (state + length + tokens.len()) as u32,
                    state as u32,
                    question as u32,
                    length as u32,
                ],
                targets: Vec::new(),
            });
        }
        let start = self.stats.len();
        let mut row = question + length - 1;
        for (j, id) in tokens.iter().copied().chain([sep]).enumerate() {
            self.rows[row].targets.push((id, start + j));
            self.stats.push([0.; 4]);
            row = first + j;
        }
        start
    }

    pub(super) fn evaluate(
        mut self,
        model: &mut Granite,
        slot: usize,
        questions: &[Input],
    ) -> Result<Vec<Vec<f32>>> {
        let mut hidden = vec![0f32; self.rows.len() * 5 * WIDTH];
        model.kv.ensure(&model.d, slot, self.rows.len())?;
        for (i, tile) in self.rows.chunks(TILE).enumerate() {
            let base = i * TILE;
            let n = tile.len();
            let mut params = [0u32; TILE * 6];
            let mut selected = 0;
            for (j, row) in tile.iter().enumerate() {
                params[j] = row.token;
                params[TILE + j * 4..TILE + j * 4 + 4].copy_from_slice(&row.path);
                if !row.targets.is_empty() {
                    params[5 * TILE + selected] = j as u32;
                    selected += 1;
                }
            }
            model
                .d
                .write(model.input_ids, bytemuck::cast_slice(&params))?;
            model.forward(
                n,
                slot,
                base as i32,
                None,
                true,
                false,
                model.table,
                model.input_ids,
                Some(selected),
            )?;
            if selected > 0 {
                let mut z = vec![0f32; selected * VOCAB];
                model
                    .d
                    .read(model.logits, bytemuck::cast_slice_mut(&mut z))?;
                for (logits, row) in z
                    .chunks_exact(VOCAB)
                    .zip(tile.iter().filter(|r| !r.targets.is_empty()))
                {
                    let dist = distribution(logits);
                    for &(token, index) in &row.targets {
                        self.stats[index] = sample(logits, token as usize, dist);
                    }
                }
            }
            model.d.read(
                model.taps,
                bytemuck::cast_slice_mut(&mut hidden[base * 5 * WIDTH..(base + n) * 5 * WIDTH]),
            )?;
        }

        let archive = model.archive.as_ref().unwrap();
        let mut answers = self.answers.iter();
        let mut results = Vec::with_capacity(questions.len());
        for q in questions {
            let mut features = Vec::with_capacity(q.choices.len());
            for (tokens, chars) in &q.choices {
                let answer = answers.next().unwrap();
                let n = tokens.len();
                let scalars = |start: usize| {
                    statistics(
                        &self.stats[start..start + n],
                        *chars,
                        self.stats[start + n][0],
                    )
                };
                let mut scalar = scalars(answer.stat);
                if let Some(start) = answer.prior {
                    let prior = scalars(start);
                    let diff: Vec<_> = scalar.iter().zip(&prior).map(|(a, b)| a - b).collect();
                    scalar.extend(prior);
                    scalar.extend(diff);
                }
                let mut sum = vec![0.; 5 * WIDTH];
                let mut last = sum.clone();
                let mut tail = sum.clone();
                for j in 0..=n {
                    let row = answer.first + j;
                    let base = row / TILE * TILE;
                    let len = (self.rows.len() - base).min(TILE);
                    for site in 0..5 {
                        let off = (base * 5 + site * len + row - base) * WIDTH;
                        let src = &hidden[off..off + WIDTH];
                        let at = site * WIDTH;
                        if j == n {
                            tail[at..at + WIDTH].copy_from_slice(src);
                        } else {
                            if j + 1 == n {
                                last[at..at + WIDTH].copy_from_slice(src);
                            }
                            for (s, v) in sum[at..at + WIDTH].iter_mut().zip(src) {
                                *s += v;
                            }
                        }
                    }
                }
                features.push(Features {
                    scalar,
                    hidden: pool(&sum, &last, &tail),
                });
            }
            let head = if q.task == Task::Qa {
                &archive.qa
            } else {
                &archive.story
            };
            results.push(classify(head, &features));
        }
        Ok(results)
    }
}
