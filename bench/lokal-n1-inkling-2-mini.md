# lokal-n1-inkling-2-mini

Model: [`assetsart/lokal-n1-inkling-2-mini`](https://huggingface.co/assetsart/lokal-n1-inkling-2-mini) ·
drafter: [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)

Hardware: Colab G4 GPU (NVIDIA RTX PRO 6000 Blackwell Server Edition, sm_120). All numbers are tokens written
per second, all requests together, measured through `lokal serve` (OpenAI API) after a warm-up.

## Fixed-length requests

256 tokens per request (`ignore_eos`), greedy, the average of three runs. vLLM is the
[`lokal-n1` fork](https://github.com/AssetsArt/vllm/tree/lokal-n1), measured earlier with requests of the same shape.

| | 1 request | 8 requests | 32 requests |
|---|---|---|---|
| lokal | 182 | 882 | 2,085 |
| lokal `--draft` | 597 | 1,910 | 3,354 |
| vLLM (fork) | 133 | 819 | 2,050 |

The prompt is code (`Write a Python function number N that checks whether a number is prime.`), which the
drafter predicts well. `--draft` at 8 and 32 requests: version `8093cbc`; at 1 request the earlier
measurement (that path did not change: the earlier build and this one measure the same, 564 / 578 / 533 tok/s, in
one session).

## Chat replies

8 different questions (code in Python, Rust, Go, SQL, Bun, HTML; TCP vs UDP; one in Thai), up to 768 tokens,
`reasoning_effort: low`, the average of two runs. Replies end at their own length, so the totals are lower than
with fixed-length requests.

| | 1 request | 8 requests | 32 requests |
|---|---|---|---|
| temperature 0 | 172 | 497 | 1,676 |
| temperature 0, `--draft` | 386 | 633 | 1,718 |
| temperature 1 | 167 | 455 | 851 |
| temperature 1, `--draft` | 332 | 636 | 1,153 |

Chat with `--draft` at 8 and 32 requests above: version `ec24582`, when greedy requests drafted only up to 16
at once. Many greedy chat requests with the current version (the same 8 questions, up to 512 tokens, one run,
`--parallel 64`):

| requests | 16 | 24 | 32 | 48 | 64 |
|---|---|---|---|---|---|
| temperature 0 | 1,104 | 1,524 | 1,925 | 2,074 | 2,180 |
| temperature 0, `--draft` | 1,376 | 1,810 | 2,158 | 2,254 | 2,887 |

## Long prompts

One request, greedy, 300 tokens written after a long prompt (a source file and a question), `--kv-bits 4`.
Writing speed only (prompt reading excluded).

| prompt tokens | 6K | 12K | 24K | 49K | 73K |
|---|---|---|---|---|---|
| lokal | 123 | 122 | 117 | 108 | 103 |
| lokal `--draft` | 288 | 200 | 187 | 184 | 178 |

Prompt reading: about 12,000 tokens/s at 1K tokens, 15,700 at 4K (vLLM 12,600 and 16,200).

## Versions

| Date | lokal | Notes |
|---|---|---|
| 2026-12-05 | `ec24582` | DFlash2 `--draft`; split far-key attention for long conversations |
| 2026-12-06 | `7e82191` | verify attention on tensor cores (long prompts with `--draft`) |
| 2026-12-06 | `8093cbc` | verify steps of many rows on their own kernels; greedy requests draft at any count |
