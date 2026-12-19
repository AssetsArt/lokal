# Granite cache memory and speed in lokal v0.4.1

This test compares two runtime versions with the same checkpoint. See the [paired model comparison](https://github.com/AssetsArt/lokal/blob/67ed2ecca70bb7e30d2fce1d33ae86ff631eb21c/bench/lokal-n1-granite.md) for IBM Granite Base and lokal-n1 on v0.4.1.

On one Colab L4, the new defaults reduced peak GPU memory by **46.0%** for the short requests below. With every text cache block in use, the reduction was **23.3%**. Median decision latency increased by about 1 ms. [Recorded samples](granite-kv.csv) · [Cache settings](../docs/guide.md#granite-kv-memory)

Both releases used the same [lokal-n1 Granite](https://huggingface.co/assetsart/lokal-n1-granite-3.0-1b-a400m) weights, three middle passes, one slot and a 4,096-token limit. v0.4.0 reserved a full FP32 cache on startup. v0.4.1 uses FP16 for chat and text generation, and FP32 for System One. Both grow in 64-token blocks.

## GPU memory above idle

| Workload | v0.4.0 | v0.4.1 |
| --- | ---: | ---: |
| Startup | 1.725 GB | 0.920 GB |
| Short System One requests | 1.725 GB | 0.932 GB |
| 64 input and 32 output tokens | 1.725 GB | 0.932 GB |
| All 64 text cache blocks in use | 1.725 GB | 1.322 GB |

The driver was 580.82.07. NVML sampled device memory about every 4 ms from process launch. We subtracted the same 2.222 GB baseline, including the driver and a separate idle server, before each run. Numbers are decimal GB. Brief spikes may fall between samples.

The text test extended one prompt to 512, 1,024, 2,048 and 4,095 input tokens, requesting one new token at each length. A subsequent System One request returned usage to 0.920 GB. A separate 4,054-input-token System One request used all 768 MiB of FP32 cache, bringing the expected total above idle to about 1.73 GB. It released those pages before the next text completion. Additional slots have separate caches.

## Speed

| Test | v0.4.0 | v0.4.1 |
| --- | ---: | ---: |
| One four-way choice, median | 98.89 ms | 99.86 ms |
| One four-way choice, p95 | 99.90 ms | 100.39 ms |
| Three questions in one request, median | 223.83 ms | 226.46 ms |
| Greedy generation, median | 251.6 tok/s | 248.1 tok/s |

Each server ran separately, v0.4.0 first. We sent sequential requests over a persistent loopback HTTP connection. After four warm-ups per case, we measured 60 four-way choices and 20 requests combining a choice, a yes/no question and an ordered score. The [test questions](../tools/check_systemone.py) use the same circuit example. Both releases returned identical answers and probabilities.

For text generation we used 64 repetitions of ` the`, temperature zero and 32 output tokens. Decode speed excludes reading the prompt and uses the median of ten server timings after two warm-ups. These short tests measure one workload on one GPU.

## Numerical checks

Using the frozen token IDs from the [FP32 comparison](lokal-n1-granite.md#numerical-checks), all reported choice scores matched across 1,512 items. The trained scorers chose 716 of 1,000 HellaSwag answers and 283 of 512 reasoning answers correctly. These are offline scores, separate from the repeated HTTP timing examples.

On 48 English and 48 Thai passages, FP16 text generation agreed with the FP32 top token at 9,176 of 9,216 positions. Pooled perplexity was 11.271 with FP16 and 11.273 with FP32. Generated text can differ. These short passages do not establish long-context quality.

## Check the defaults

Run each release from its extracted folder with the same checkpoint. No KV flags are needed.

```sh
./lokal serve -m lokal-n1-granite --ctx 4096 --parallel 1
```

To check shared state and concurrent endpoints, run `python3 tools/check_systemone.py` from the source checkout. [The CUDA checks](../tools/check_granite.py) also exercise a 4,096-position sequence, graph replay, all three KV widths and the static fallback.
