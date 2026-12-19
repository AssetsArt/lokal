# lokal-n1 Granite on NVIDIA L4

[Model and weights](https://huggingface.co/assetsart/lokal-n1-granite-3.0-1b-a400m) · [IBM Granite 3.0 1B A400M Base](https://huggingface.co/ibm-granite/granite-3.0-1b-a400m-base) · [Per-run measurements](lokal-n1-granite.csv)

This comparison used FP32 KV throughout. See [v0.4.1 memory and speed](granite-kv.md) for the current defaults.

Both models ran with the same native lokal CUDA implementation on one Colab L4, driver 580.82.07. The checkpoint reuses layers 7–18 three times, making 48 layer visits. The base model makes 24. The runtime uses BF16 for the token table and projection weights only when it can recover every FP32 bit.

## Single-stream performance

Medians of seven fresh processes per model. Each read uses the faster of two timed prefill attempts after warm-up. The decode test uses greedy output. The benchmark excludes model loading and first-use kernel compilation. We ran the base model first for three pairs and reversed the order for four pairs.

| Model | Read 64 tokens (tok/s) | Write 32 tokens (tok/s) | Peak GPU memory (GB) |
|---|---:|---:|---:|
| IBM Granite Base | 1,228 | 247.9 | 3.297 |
| lokal-n1 Granite | 1,170 | 249.4 | 1.728 |

lokal-n1 used 47.6% less GPU memory. Decoding was 0.6% faster in this short test, while prefill was 4.7% slower. In a separate single run with 128 input and 128 output tokens, decode reached 227.7 tok/s for lokal-n1 and 232.2 for IBM Granite Base. The short decode result does not imply a general speedup.

Peak memory is the maximum sampled increase in device use over idle, including loading, the CUDA context and one 4,096-token cache. NVML sampling at roughly 6 ms intervals can miss brief peaks. The driver reserved 471 MiB at idle. A separate full 4,096-token prefill reached 654 tok/s with a peak of 1,648 MiB in `nvidia-smi`'s used-memory column. Additional slots require separate KV caches.

## Reproduce

Use v0.4.1 on an otherwise idle GPU. For v0.3.0 and v0.4.0, omit `--kv-static --kv-bits 32`. Repeat each command seven times to compare medians. For a source build, use `./target/release/lokal` in place of `./lokal`.

```sh
LOKAL_BENCH_SIZES=64 LOKAL_BENCH_REPS=2 ./lokal bench --kv-static --kv-bits 32 -m lokal-n1-granite --ctx 4096 -n 32
LOKAL_BENCH_SIZES=64 LOKAL_BENCH_REPS=2 ./lokal bench --kv-static --kv-bits 32 -m ibm-granite/granite-3.0-1b-a400m-base --ctx 4096 -n 32
LOKAL_BENCH_SIZES=4096 LOKAL_BENCH_NOGEN=1 LOKAL_BENCH_REPS=1 ./lokal bench --kv-static --kv-bits 32 -m lokal-n1-granite --ctx 4096
```

The measurements used [the packed runtime](https://github.com/AssetsArt/lokal/commit/c49c4198936bcc7794db171ed480a6487bc23d82) with local snapshots. The shorthand names above are available in v0.3.0. The IBM snapshot was `d91cbed802d85eb1b32374623331f6ab2b37403a`. The [model checksums](https://huggingface.co/assetsart/lokal-n1-granite-3.0-1b-a400m/blob/main/SHA256SUMS) identify the compressed weights.

## Numerical checks

The native runtime and the checkpoint's PyTorch reference chose identical top tokens across 9,216 next-token predictions in 48 English and 48 Thai passages. Pooled perplexity rounded to 11.273 for lokal and 11.275 for the reference in this check. Small numerical differences can affect close choices.

With frozen token IDs and the checkpoint's trained choice scorers, native execution selected 716 correct answers out of 1,000 on HellaSwag and 283 out of 512 on the reasoning panel. One answer changed from the reference evaluation. The model card reports the reference results and describes the effects of scorer supervision. These checks measure agreement with this specific checkpoint.
