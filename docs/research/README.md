# Low-Rank Expert Compression for Mixture-of-Experts Language Models

AssetsArt Research · 20 December 2026 · Research preprint

[Read the paper](lokal-n1-moe.pdf) · [Cite it](citation.bib) · [Granite model](https://huggingface.co/assetsart/lokal-n1-granite-3.0-1b-a400m)

We study how to divide a storage budget between low-bit expert weights and low-rank corrections. The two case studies use different training objectives and evaluation tasks.

### Granite

The [paired benchmarks](../../bench/lokal-n1-granite.md) cover GPU memory, generation and decision latency. With a shared likelihood rule, the original model scores higher on both choice panels. Trained decision scorers improve the compressed model’s choice scores without changing generated text.

### Inkling 2 Mini

The [downloadable model](https://huggingface.co/assetsart/lokal-n1-inkling-2-mini) is the LittleBit-2 comparison. Direct and Adaptive are text experiments built from the original checkpoint. Their weights are private.

| Model | Main weights | Next-token accuracy | Mean KL ↓ | Top-token agreement |
| --- | ---: | ---: | ---: | ---: |
| Original | 19.526 GB | 71.624% | 0 | 100% |
| LittleBit-2 | 6.484 GB | 70.094% | 0.19128 | 86.763% |
| Direct | 6.459 GB | 67.242% | 0.52022 | 78.170% |
| Adaptive | 6.473 GB | 70.342% | 0.22322 | 85.270% |

Adaptive predicts 20,129 of 28,616 next tokens correctly. Its complete package occupies 6,499,364,914 bytes. Its accuracy difference from LittleBit-2 is +0.248 percentage points, with a paired 95% interval from −0.112 to +0.629. LittleBit-2 better matches the original distribution. Adaptive also missed all eight Thai requests on an additional tool set. These are repeated regression tests on an internal corpus.

[Scores by domain](inkling-scores.csv) · [Paired block totals](inkling-blocks.csv) · [Paired intervals](inkling-intervals.csv)

The block file contains counts and sums. For pooled metrics, exclude the overlapping invocations row in each model and divide the summed totals by the total number of predictions. Exponentiate mean negative log likelihood for perplexity. The interval file reports Adaptive minus each baseline. Accuracy and agreement differences use percentage points. KL uses nats. We resampled eight blocks per domain with replacement across seven domains, pairing models on the same draws for 10,000 replicates.

### Worked example

With NumPy installed, run `python3 docs/research/example.py` from the repository root. It fits synthetic projections, checks their packed byte cost and chooses a configuration within a fixed budget. It requires no model or training data.
