# lokal-n1 Granite and IBM Granite Base

[Research paper](https://huggingface.co/assetsart/lokal-n1-granite-3.0-1b-a400m/resolve/main/lokal-n1-granite.pdf) · [Generation samples](lokal-n1-granite.csv) · [Memory samples](granite-memory.csv) · [System One samples](granite-systemone.csv)

We tested both models with [lokal v0.4.2](https://github.com/AssetsArt/lokal/releases/tag/v0.4.2) on one Colab L4, driver 580.82.07. Both use one slot, a 4,096-token limit, dynamic FP16 KV for text and dynamic FP32 KV for decisions. The original visits 24 layers per token. The compressed model keeps all 768 experts and visits 48 layers by running layers 7–18 three times.

## GPU memory above idle

| Workload | IBM Granite Base | lokal-n1 Granite | Reduction |
| --- | ---: | ---: | ---: |
| Ready to serve | 2.893 GB | 0.957 GB | 66.9% |
| 64 tokens in, 32 out | 2.899 GB | 0.970 GB | 66.5% |
| One four-way choice | 2.899 GB | 0.970 GB | 66.5% |
| All text cache blocks in use | 3.094 GB | 1.360 GB | 56.0% |
| All decision cache blocks in use | 3.296 GB | 1.763 GB | 46.5% |

The full text request used a repeated-token prompt extended to 4,095 tokens with one output token. We tested decisions at 4,061 and 4,096 input tokens with no generated tokens. Both occupied all 64 cache blocks. The short choice used 32 input tokens. System One released the pages after each response. Text completion retained the prefix for reuse. Each additional slot needs its own cache.

NVML sampled device use roughly every 6 ms for generation and every 4 ms for serving. We subtracted the pre-launch reading of 1.416 GB, including the driver and an idle server. The largest increase for lokal-n1 was 1.763 GB at both 4,061 and 4,096 tokens. NVML separately attributed up to 1.757 GB to the server process. Values are decimal GB. Brief peaks can fall between samples.

## Single-stream generation

| Median of seven runs | IBM Granite Base | lokal-n1 Granite |
| --- | ---: | ---: |
| Read 64 tokens | 1,214 tok/s | 1,181 tok/s |
| Write 32 tokens after 64 | 247.0 tok/s | 247.6 tok/s |

Each pair used fresh processes on the same GPU. IBM ran first for three pairs and lokal-n1 first for four. We took the faster of two synchronized reads after one warm-up. Greedy decoding followed a reset. The timers exclude loading and first-use compilation. The rates apply to this short test.

## System One latency

| Request | Input tokens | IBM median / p95 (ms) | lokal-n1 median / p95 (ms) |
| --- | ---: | ---: | ---: |
| Yes or no | 25 | 39.8 / 40.8 | 24.3 / 25.9 |
| Four choices | 32 | 58.4 / 59.1 | 32.5 / 35.2 |
| Three score levels | 33 | 56.0 / 56.8 | 32.8 / 34.6 |
| All three together | 68 | 122.9 / 123.8 | 71.2 / 74.3 |

Two resident servers received one request at a time over persistent local HTTP. We repeated the [circuit example](../tools/check_systemone.py) five times for warm-up and 100 times for measurement per model and case. Each round shuffled the cases and alternated which model went first. Timings cover sending a prepared request through reading the response body. The four-way choice took 44.3% less time with lokal-n1. Combining all three questions reduced total mean time by 20.3% for IBM and 20.6% for lokal-n1. Answers and probabilities matched between separate and combined calls for each model.

On 192 distinct questions (17–125 tokens), median latency was 73.8 ms for IBM and 54.2 ms for lokal-n1. The compressed model finished first in 192 of 192 pairs. We drew 48 questions per source from the reasoning panel and timed one pair per question in two disjoint batches. [Individual observations](granite-varied.csv)

## System One by context length

Median latency was 8.6–10.6% lower for lokal-n1 at the eight tested lengths from 512 to 4,096 tokens.

| Input tokens | IBM median | lokal-n1 median | Time saved |
| --- | ---: | ---: | ---: |
| 64 | 76.8 ms | 60.0 ms | 21.9% |
| 128 | 125.4 ms | 109.1 ms | 13.0% |
| 256 | 218.1 ms | 196.0 ms | 10.2% |
| 512 | 423.1 ms | 384.5 ms | 9.1% |
| 768 | 640.6 ms | 581.8 ms | 9.2% |
| 1,024 | 871.3 ms | 791.2 ms | 9.2% |
| 1,536 | 1,351.1 ms | 1,219.2 ms | 9.8% |
| 2,048 | 1,864.2 ms | 1,690.2 ms | 9.3% |
| 3,072 | 3,041.7 ms | 2,757.1 ms | 9.4% |
| 4,061 | 4,424.0 ms | 3,953.8 ms | 10.6% |
| 4,096 | 4,451.4 ms | 4,069.8 ms | 8.6% |

We kept the four choices fixed and repeated the token ` the` in the state to reach each input length. We timed five pairs per length, alternating which server went first. The counts include the question and options. The 4,096-token case scores options separately when all paths cannot fit together. These synthetic inputs measure latency at fixed lengths. Other inputs can route to different experts. [Paired measurements](granite-context.csv)

In a second test, we concatenated different English questions to build each state. We ran three pairs each at 512, 1,024, 2,048, 3,072 and 4,096 tokens. lokal-n1 finished first in 15 of 15 pairs. [Individual observations](granite-questions.csv)

| Question context | IBM median | lokal-n1 median | Time saved |
| --- | ---: | ---: | ---: |
| 512 tokens | 490.0 ms | 403.1 ms | 17.7% |
| 1,024 tokens | 1,015.8 ms | 828.9 ms | 18.4% |
| 2,048 tokens | 2,207.7 ms | 1,838.0 ms | 16.7% |
| 3,072 tokens | 3,548.2 ms | 2,995.7 ms | 15.6% |
| 4,096 tokens | 5,063.6 ms | 4,342.7 ms | 14.2% |

The state contains concatenated question prompts from the reasoning panel, truncated to the target length. The final four-way question stays fixed. This is a timing check. We did not evaluate long-context comprehension.

## Numerical checks

| Test | IBM Granite Base | lokal-n1 Granite |
| --- | ---: | ---: |
| HellaSwag | 647 / 1,000 | 716 / 1,000 |
| Reasoning | 246 / 512 | 283 / 512 |
| English and Thai perplexity | 8.430 | 11.271 |

We compared all option scores on 1,512 items with the frozen FP32 results for the same model. Every score matched exactly. IBM uses likelihood per character. lokal-n1 uses two trained scorers. An earlier diagnostic using likelihood on both gave lokal-n1 616 and 208 correct, respectively. IBM led under that scoring rule. For language evaluation we used FP16 KV on 9,216 targets across 48 English and 48 Thai passages. Lower perplexity is better. For lokal-n1, switching KV from FP32 to FP16 preserved the top prediction at 9,176 positions.

## Reproduce

Run each generation command seven times from the v0.4.2 release directory, with no other active GPU workloads.

```sh
LOKAL_BENCH_SIZES=64 LOKAL_BENCH_REPS=2 ./lokal bench -m ibm-granite/granite-3.0-1b-a400m-base --ctx 4096 -n 32
LOKAL_BENCH_SIZES=64 LOKAL_BENCH_REPS=2 ./lokal bench -m lokal-n1-granite --ctx 4096 -n 32
```

For latency, start the servers in separate terminals and run the measurement client from the source checkout.

```sh
./lokal serve -m ibm-granite/granite-3.0-1b-a400m-base --port 8001
./lokal serve -m lokal-n1-granite --port 8000
python3 tools/measure_granite_systemone.py --base-port 8001 --lokal-port 8000
python3 tools/measure_granite_context.py --base-port 8001 --lokal-port 8000
```

The context CSV stores elapsed nanoseconds for IBM in `base_ns` and lokal-n1 in `lab_ns`. The optional `--reference-port` compares all returned decision fields with an independently running reference server outside the timed pair. The `exact` column records this check. Without a reference, the client checks repeatability and leaves that column blank.

The [runtime commit](https://github.com/AssetsArt/lokal/commit/51d9c7696027f451183a41dbbba0a785e5960dab), [IBM snapshot](https://huggingface.co/ibm-granite/granite-3.0-1b-a400m-base/tree/d91cbed802d85eb1b32374623331f6ab2b37403a) and [lokal-n1 checksums](https://huggingface.co/assetsart/lokal-n1-granite-3.0-1b-a400m/blob/main/SHA256SUMS) identify the test inputs. A [separate comparison](granite-kv.md) holds the model fixed and compares runtime versions. Its timings come from a different run.
