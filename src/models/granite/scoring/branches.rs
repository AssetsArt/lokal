//! Batch disjoint causal paths for a decision. Only the fixed, input-independent QA prompt persists.
use super::*;
use crate::backend::cuda::Args;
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
    prompt_len: usize,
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
            prompt_len: 0,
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
        if has_qa {
            plan.prompt_len = archive.null.len();
        }
        let null = total - plan.prompt_len;
        // Store the constant prefix at the end so all input-dependent rows
        // are contiguous and the shared state still begins at position zero.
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
        if has_qa {
            plan.append(&archive.null, 0, 0, 0);
            for ans in &plan.answers {
                if let Some(start) = ans.prior {
                    let id = plan.rows[ans.first].token;
                    plan.rows[total - 1].targets.push((id, start));
                }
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
            if capture || j != 0 {
                self.rows[row].targets.push((id, start + j));
            }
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
        let active = self.rows.len() - self.prompt_len;
        let mut hidden = vec![0f32; active * 5 * WIDTH];
        model.kv.ensure(&model.d, slot, self.rows.len())?;
        if self.prompt_len != 0 {
            if model.null_stats.is_empty() {
                // Compute the model's fixed null prompt once. No user text,
                // choice token, question, or answer is part of this cache.
                let ids = model.archive.as_ref().unwrap().null.clone();
                model.prefill(slot, &ids, 0, &[])?;
                let logits = model.logits(0)?;
                let size = ids.len() * WIDTH * 4;
                for step in 0..48 {
                    model.d.copy(
                        model.null_kv + (step * size) as u64,
                        model.kv.plane(slot, step),
                        size,
                    )?;
                }
                model.null_stats = (0..VOCAB).map(token_distribution(&logits)).collect();
            }
            model
                .kv
                .install_prompt(&model.d, slot, model.null_kv, active, self.prompt_len)?;
            for &(token, index) in &self.rows.last().unwrap().targets {
                self.stats[index] = model.null_stats[token as usize];
            }
        }
        for (i, tile) in self.rows[..active].chunks(TILE).enumerate() {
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
                Some((
                    selected,
                    tile.iter().enumerate().all(|(j, row)| {
                        let [logical, state, start, len] = row.path.map(|i| i as usize);
                        logical == base + j && (len == 0 || start == state)
                    }),
                )),
            )?;
            if selected > 0 {
                // Once the last layer has finished, Q and attention scratch
                // can hold the edge list and four statistics per edge. One
                // answer edge per plan row bounds both buffers by the context.
                let mut edges = vec![0u32; selected + 1];
                let mut indices = Vec::new();
                for (k, row) in tile.iter().filter(|r| !r.targets.is_empty()).enumerate() {
                    for &(token, index) in &row.targets {
                        edges.push(token);
                        indices.push(index);
                    }
                    edges[k + 1] = indices.len() as u32;
                }
                let mut values = vec![[0f32; 4]; indices.len()];
                if edges.len() > TILE * WIDTH || values.len() * 4 > TILE * WIDTH {
                    return Err("Granite choice statistics exceed scratch space".into());
                }
                model.d.write(model.query, bytemuck::cast_slice(&edges))?;
                model.launch(
                    1,
                    "branch_stats",
                    selected as u32,
                    1024,
                    Args::default()
                        .p(model.logits)
                        .p(model.query)
                        .p(model.attention),
                )?;
                model
                    .d
                    .read(model.attention, bytemuck::cast_slice_mut(&mut values))?;
                for (index, value) in indices.into_iter().zip(values) {
                    self.stats[index] = value;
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
                    let len = (active - base).min(TILE);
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

#[cfg(test)]
mod tests {
    use super::*;

    fn archive() -> Archive {
        let head = || Head {
            scalar: vec![],
            hidden: vec![],
        };
        Archive {
            experts: vec![],
            channel: vec![],
            gains: vec![],
            gates: vec![],
            qa: head(),
            story: head(),
            null: vec![40, 41, 42],
            sep: 203,
            gain: 1.,
        }
    }
    fn question(task: Task, id: u32) -> Input {
        Input {
            task,
            prefix: vec![id, id + 1],
            choices: vec![(vec![5, 6], 2), (vec![5], 1)],
        }
    }
    // Reconstruct a complete visible sequence from a row's four path words.
    fn visible(plan: &Plan, index: usize) -> Vec<u32> {
        let [pos, state, question, len] = plan.rows[index].path.map(|x| x as usize);
        let mut seq = plan.rows[..state]
            .iter()
            .map(|r| r.token)
            .collect::<Vec<_>>();
        seq.extend(plan.rows[question..question + len].iter().map(|r| r.token));
        let first = index + 1 - (pos + 1 - seq.len());
        seq.extend(plan.rows[first..=index].iter().map(|r| r.token));
        seq
    }

    #[test]
    fn isolate_questions_priors_and_answers() {
        let a = archive();
        let qs = [
            question(Task::Qa, 12),
            question(Task::Story, 15),
            question(Task::Qa, 18),
        ];
        let shared = vec![9; 63];
        let p = Plan::new(4096, &shared, &qs, &a).unwrap();
        assert_eq!(p.rows.len(), 63 + 3 + 3 * (2 + 5) + 2 * 3);
        let mut stats = vec![0; p.stats.len()];
        for (i, r) in p.rows.iter().enumerate() {
            for &(token, key) in &r.targets {
                assert_eq!(stats[key], 0);
                stats[key] = token;
                assert_eq!(visible(&p, i).len(), r.path[0] as usize + 1);
            }
        }
        let mut answers = p.answers.iter();
        for q in &qs {
            for (tokens, _) in &q.choices {
                let ans = answers.next().unwrap();
                assert_eq!(ans.prior.is_some(), q.task == Task::Qa);
                let mut suffix = tokens.clone();
                suffix.push(a.sep);
                let mut path = shared.clone();
                path.extend(&q.prefix);
                for (j, &t) in suffix.iter().enumerate() {
                    path.push(t);
                    assert_eq!(visible(&p, ans.first + j), path);
                    assert_eq!(stats[ans.stat + j], t);
                    if let Some(offset) = ans.prior {
                        assert_eq!(stats[offset + j], t);
                        if j < tokens.len() {
                            let mut prior = a.null.clone();
                            prior.extend(&tokens[..=j]);
                            assert_eq!(visible(&p, ans.first - tokens.len() + j), prior);
                        }
                    }
                }
            }
        }
        assert!(answers.next().is_none());
        assert!(!stats.contains(&0));
    }

    #[test]
    fn branch_budget_counts_null_and_separator_rows() {
        let a = archive();
        let qs = [question(Task::Qa, 1)];
        assert!(Plan::new(12, &[], &qs, &a).is_none());
        let p = Plan::new(13, &[], &qs, &a).unwrap();
        assert_eq!(p.rows.len(), 13);
        assert_eq!(visible(&p, 9), vec![1, 2, 5, 203]);
        let qs = [question(Task::Story, 1)];
        assert_eq!(Plan::new(7, &[], &qs, &a).unwrap().rows.len(), 7);
    }
}
