# lokal-n1 Granite and IBM Granite Base

[Research paper](https://huggingface.co/assetsart/lokal-n1-granite-3.0-1b-a400m/resolve/main/lokal-n1-granite.pdf) · [Generation samples](lokal-n1-granite.csv) · [Memory samples](granite-memory.csv) · [System One samples](granite-systemone.csv)

We tested both models with [lokal v0.4.1](https://github.com/AssetsArt/lokal/releases/tag/v0.4.1) on one Colab L4, driver 580.82.07. Both use one slot, a 4,096-token limit, dynamic FP16 KV for text and dynamic FP32 KV for decisions. The original visits 24 layers per token. The compressed model keeps all 768 experts and visits 48 layers by running layers 7–18 three times.

## GPU memory above idle

| Workload | IBM Granite Base | lokal-n1 Granite | Reduction |
| --- | ---: | ---: | ---: |
| Ready to serve | 2.891 GB | 0.920 GB | 68.2% |
| 64 tokens in, 32 out | 2.897 GB | 0.932 GB | 67.8% |
| One four-way choice | 2.897 GB | 0.932 GB | 67.8% |
| All text cache blocks in use | 3.092 GB | 1.322 GB | 57.2% |
| All decision cache blocks in use | 3.294 GB | 1.725 GB | 47.6% |

The full text request used a repeated-token prompt extended to 4,095 tokens with one output token. The full decision request used 4,061 input tokens and generated none. Both occupied all 64 cache blocks. The short choice used 32 input tokens. System One released the pages after each response. Text completion retained the prefix for reuse. Each additional slot needs its own cache.

NVML sampled device use about every 6 ms for the CLI and every 4 ms for the server. We subtracted the 2.222 GB pre-launch reading, including the driver and an idle server. Values are decimal GB. Brief peaks can fall between samples. The full-context tests measure memory use on synthetic inputs.

## Single-stream generation

| Median of seven runs | IBM Granite Base | lokal-n1 Granite |
| --- | ---: | ---: |
| Read 64 tokens | 1,211 tok/s | 1,187 tok/s |
| Write 32 tokens after 64 | 247.0 tok/s | 248.3 tok/s |

Each pair used fresh processes on the same GPU. IBM ran first for three pairs and lokal-n1 first for four. We took the faster of two synchronized reads after one warm-up. Greedy decoding followed a reset. The timers exclude loading and first-use compilation. The 0.5% difference in median generation speed applies to this short test.

## System One latency

| Request | Input tokens | IBM median / p95 (ms) | lokal-n1 median / p95 (ms) |
| --- | ---: | ---: | ---: |
| Yes or no | 25 | 39.9 / 40.4 | 63.3 / 65.2 |
| Four choices | 32 | 57.8 / 58.9 | 99.8 / 102.2 |
| Three score levels | 33 | 55.5 / 56.2 | 92.4 / 94.8 |
| All three together | 68 | 122.5 / 123.6 | 225.9 / 229.0 |

Two resident servers received one request at a time over persistent local HTTP. We repeated the [circuit example](../tools/check_systemone.py) five times for warm-up and 100 times for measurement per model and case. Each round shuffled the cases and alternated which model went first. Timings cover sending a prepared request through reading the response body. IBM was faster in every case. Combining three questions reduced mean time by 20.1% for IBM and 11.6% for lokal-n1. The latency workload is separate from accuracy evaluation.

## Numerical checks

| Test | IBM Granite Base | lokal-n1 Granite |
| --- | ---: | ---: |
| HellaSwag | 647 / 1,000 | 716 / 1,000 |
| Reasoning | 246 / 512 | 283 / 512 |
| English and Thai perplexity | 8.430 | 11.271 |

The offline FP32 choice scores matched the earlier native results on the same token IDs. IBM uses likelihood per character. lokal-n1 uses two trained scorers. An earlier diagnostic using likelihood on both gave lokal-n1 616 and 208 correct, respectively. IBM led under that scoring rule. For language evaluation we used FP16 KV on 9,216 targets across 48 English and 48 Thai passages. Lower perplexity is better. For lokal-n1, switching KV from FP32 to FP16 preserved the top prediction at 9,176 positions.

## Reproduce

Run each generation command seven times from the v0.4.1 release directory, with no other active GPU workloads.

```sh
LOKAL_BENCH_SIZES=64 LOKAL_BENCH_REPS=2 ./lokal bench -m ibm-granite/granite-3.0-1b-a400m-base --ctx 4096 -n 32
LOKAL_BENCH_SIZES=64 LOKAL_BENCH_REPS=2 ./lokal bench -m lokal-n1-granite --ctx 4096 -n 32
```

For latency, start the servers in separate terminals and run the measurement client from the source checkout.

```sh
./lokal serve -m ibm-granite/granite-3.0-1b-a400m-base --port 8001
./lokal serve -m lokal-n1-granite --port 8000
python3 tools/measure_granite_systemone.py --base-port 8001 --lokal-port 8000
```

The [runtime commit](https://github.com/AssetsArt/lokal/commit/02b4a2b683923c0098aa8d89c9f6d920121f83eb), [IBM snapshot](https://huggingface.co/ibm-granite/granite-3.0-1b-a400m-base/tree/d91cbed802d85eb1b32374623331f6ab2b37403a) and [lokal-n1 checksums](https://huggingface.co/assetsart/lokal-n1-granite-3.0-1b-a400m/blob/main/SHA256SUMS) identify the test inputs. A [separate comparison](granite-kv.md) holds the model fixed and compares runtime versions. Its timings come from a different run.
