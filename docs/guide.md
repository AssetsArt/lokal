# lokal guide

[Quick start](../README.md) · [Install](#install-the-linux-binary) · [Build](#build-from-source) · [Inkling](#inkling-quick-start) · [System One](#system-one-for-text-and-json) · [Options](#options) · [API](#api)

## Install the Linux binary

Use Linux x86-64 with glibc 2.30 or newer, an NVIDIA GPU (Ampere or newer), a CUDA 12 or 13 driver and NVRTC. The first run downloads about 809 MB for Granite. The example uses v0.4.2.

```sh
base=https://github.com/AssetsArt/lokal/releases/download/v0.4.2
curl -fLO "$base/lokal-v0.4.2-linux-x86_64.tar.gz"
curl -fLO "$base/SHA256SUMS"
sha256sum -c SHA256SUMS
tar -xzf lokal-v0.4.2-linux-x86_64.tar.gz
cd lokal-v0.4.2-linux-x86_64
./lokal models
```

### Start the server

```sh
./lokal serve -m lokal-n1-granite --port 8000
```

### Ask several questions at once

Leave the server running. From another terminal, ask three questions about the same text.

```sh
curl -sS http://127.0.0.1:8000/v1/systemone -H 'Content-Type: application/json' -d '{
  "model": "lokal-n1-granite",
  "state": "A circuit needs a material that lets electric current flow.",
  "questions": {
    "material": {
      "type": "choice",
      "instructions": "Which material conducts electricity best?",
      "criteria": {"rubber": null, "copper": null, "glass": null, "wood": null}
    },
    "is_metal": {"type": "noul", "instructions": "Is copper a metal?"},
    "conductivity": {
      "type": "score",
      "instructions": "How well does copper conduct electricity?",
      "criteria": ["poorly", "moderately", "very well"]
    }
  }
}'
```

In our NVIDIA L4 run, `answers.material.choice` was `"copper"`, `answers.is_metal.noul` was `0.9568` and `answers.conductivity.score` was `1.6017` on a 0–2 scale. The request used 68 input tokens and zero output tokens. These values describe one example. Test with your own inputs before relying on the scores.

## Supported models

| Model | Repo | Drafter (`--draft`) |
|---|---|---|
| lokal-n1-inkling-2-mini | [`assetsart/lokal-n1-inkling-2-mini`](https://huggingface.co/assetsart/lokal-n1-inkling-2-mini) | [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) |
| lokal-n1 Granite 3.0 1B A400M | [`assetsart/lokal-n1-granite-3.0-1b-a400m`](https://huggingface.co/assetsart/lokal-n1-granite-3.0-1b-a400m) | — |
| IBM Granite 3.0 1B A400M Base | [`ibm-granite/granite-3.0-1b-a400m-base`](https://huggingface.co/ibm-granite/granite-3.0-1b-a400m-base) | — |

Use `lokal models` to list the built-in names. Both `lokal-n1-granite` and `lokal-n1-inkling-2-mini` work with `-m`. You can also supply the full Hugging Face ID or a local model directory. A matching local directory takes priority. See [benchmarks](../bench/) for measurements.

## Build from source

Start with the same NVIDIA setup and a current stable Rust toolchain.

```sh
git clone https://github.com/AssetsArt/lokal && cd lokal
cargo build --release --locked
```

The kernels are compiled for your GPU on first start with NVRTC (cached in `~/.cache/lokal/kernels`). It comes
with the CUDA toolkit, or `pip install nvidia-cuda-nvrtc-cu12`. Set `LOKAL_NVRTC=/path/to/libnvrtc.so` if it is
somewhere unusual.

The remaining examples use the binary built from source. With the Linux release, replace `./target/release/lokal` with `./lokal`.

## Inkling quick start

The first run downloads the model into the Hugging Face cache.

```sh
./target/release/lokal serve -m assetsart/lokal-n1-inkling-2-mini --port 8000
```

For a long context, use the drafter and a 4-bit cache.

```sh
./target/release/lokal serve -m assetsart/lokal-n1-inkling-2-mini \
  --draft incoai/Inkling-2-Mini-DFlash2 \
  --ctx 262144 --kv-bits 4
```

From another terminal, send a chat request.

```sh
curl http://127.0.0.1:8000/v1/chat/completions -H 'content-type: application/json' -d '{
  "model": "assetsart/lokal-n1-inkling-2-mini",
  "messages": [{"role": "user", "content": "What is 17 times 23?"}],
  "reasoning_effort": "low"
}'
```

To chat directly in the terminal, choose one of these commands.

```sh
./target/release/lokal chat -m assetsart/lokal-n1-inkling-2-mini          # /reset, /effort X, /quit
./target/release/lokal chat -m assetsart/lokal-n1-inkling-2-mini --bash   # with a bash tool
```

## Granite text completion and System One decisions

The [lokal-n1 Granite checkpoint](https://huggingface.co/assetsart/lokal-n1-granite-3.0-1b-a400m) uses three passes through the same middle layers and
two trained choice scorers. The download includes `model.safetensors`, `experts.zip` and the
tokenizer (about 809 MB total). lokal downloads the files into the standard Hugging Face cache on first use.

The native CUDA loader keeps experts packed on device. It maps ternary and two-bit codes to
two-bit lanes and three-bit codes to nibbles. The coefficients retain their original values.
The kernel rotates activations using the signed Hadamard transform, then applies each
selected expert and its low-rank correction separately. The token table and projections
use BF16 storage only when every FP32 value in those tensors has zero low bits.
The main arithmetic stays in FP32. During loading, the runtime stages one expert projection at a time.

### Granite KV memory

Starting with v0.4.1, one Granite server automatically selects the cache precision for each request.
Both lokal-n1 Granite and IBM Granite Base use these defaults.

| Request | Default | lokal-n1 cache at 4,096 tokens |
|---|---|---:|
| Chat and text completion, including the CLI | Dynamic FP16 | 384 MiB |
| System One and offline `rank-ids` | Dynamic FP32 | 768 MiB |

Each slot grows in 64-token blocks, rounded to CUDA pages. System One releases its pages
when the request finishes. Text generation retains the conversation for a follow-up
and releases its pages when the slot is replaced or evicted. Requests share model weights.
The table counts only the cache. IBM Base uses half as many KV planes.

In v0.4.2, lokal-n1 evaluates choices together when their separate causal paths fit
in a slot. It shares the input state and caches the model’s fixed reference prompt.
A long contiguous prefix uses 64-token attention tiles with a shared workspace
of up to 32 MiB at 4,096 tokens. If the paths do not fit together, the server
scores the options separately. Both paths keep all three middle passes.
This optimization applies to FP32 decisions with lokal-n1 Granite.

See [IBM and lokal-n1 on one L4](../bench/lokal-n1-granite.md) for total GPU use above idle, or [compare v0.4.1 with v0.4.0](../bench/granite-kv.md) for the same model.

**Overrides.** `--kv-bits 32`, `16` or `8` fixes one precision for all Granite requests.
FP16 and INT8 can change predictions. INT8 uses one scale per head and token, separately for
keys and values, and needs 204 MiB for a full lokal-n1 slot. Use `--kv-static` for an
up-front allocation. With automatic precision, a static slot reserves enough for FP32.
The runtime falls back to static allocation when CUDA virtual memory is unavailable.
Use `--kv-dynamic` to require CUDA virtual memory and fail if it is unavailable.

To reproduce the v0.4.0 cache settings, run

```sh
./target/release/lokal serve -m lokal-n1-granite --kv-static --kv-bits 32
```

### OpenAI Python client

The same server exposes OpenAI-compatible chat and text completions. Use the OpenAI Python client's generic `post` method for the separate [System One endpoint](https://docs.typesafe.ai/api/system-one).

```python
from typing import Any
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")
result = client.post("/systemone", cast_to=dict[str, Any], body={
    "model": "lokal-n1-granite",
    "state": {"wire": "copper", "insulator": "rubber"},
    "questions": {
        "metal": {"type": "noul", "instructions": "Is the wire made of metal?"}
    }
})
print(result["answers"]["metal"]["noul"])
```

### System One for text and JSON

`POST /v1/systemone` accepts the text and JSON subset of [TypeSafe System One](https://docs.typesafe.ai/api/system-one) used by [Clef](https://huggingface.co/Cloudflare/clef). The model remains Granite. The runtime encodes `state` once, branches from that shared context for each question, and scores the alternatives directly. It uses the trained QA head for lokal-n1 and log likelihood per character for IBM Granite Base. The questions run in sequence. There is no generated answer to parse.

Set `model` to the ID from `GET /v1/models`. Use a string, object or array for `state`. Each key in `questions` names a result in `answers`. If you omit `instructions`, the question name serves as the prompt.

| Type | Criteria | Result |
|---|---|---|
| `choice` | Map each label to a description or `null` to use the label alone | `choice` holds the winning label |
| `noul` | Optional descriptions for `"true"` and `"false"` | `noul` gives the probability of yes |
| `score` | An ordered list of level descriptions | `score` gives the expected zero-based index and `legend` describes each level |

For `choice` and `score`, the answer also includes `probabilities` and `confidence` (the largest probability). These are relative softmax values. They can change with the wording or options and have no accuracy calibration. Token usage counts the shared state once, then the rendered questions and alternatives. Internal reference prompts and separators are excluded.

Use uncompressed JSON up to 1 MiB. The full request must fit the context, including room for each branch's internal scoring step. Granite accepts text only. Media attachments and bounding-box questions are unsupported. [Clef Omni](https://huggingface.co/Cloudflare/clef-omni) uses its own vision and audio encoders.

#### TypeSafe Python client

Set the base URL to the server root.

```python
from typesafe_sdk import TypeSafeClient

with TypeSafeClient(base_url="http://127.0.0.1:8000", model="lokal-n1-granite",
                    api_key="local", compression=False) as client:
    result = client.system_one(
        state="A circuit needs a material that lets electric current flow.",
        questions={"material": {
            "type": "choice",
            "instructions": "Which material conducts electricity best?",
            "criteria": {"rubber": None, "copper": None, "glass": None, "wood": None},
        }},
    )
    print(result.answers["material"].choice)
```

With `--api-key` enabled, use the configured key in either client. Run `python3 tools/check_systemone.py` against the server to check the API. Add `--sdks` with `openai` and `typesafe-sdk` installed to check both clients.

#### Migrating from v0.3.0

Version 0.4.0 removes `lokal rank` and `/v1/rank`. Start `lokal serve` once and send questions to `/v1/systemone`. For a standalone multiple-choice question, set `state` to `""`, put the old prompt in `instructions` and put the choices in `criteria` as labels with null descriptions. Read the selected label from `answers.<name>.choice`. The previous story scorer remains available for offline evaluation. Use [v0.3.0](https://github.com/AssetsArt/lokal/releases/tag/v0.3.0) if your application still needs the old story API.

### Text completion and evaluation

```sh
M=lokal-n1-granite
./target/release/lokal run -m "$M" --raw -p 'The morning train arrived at' -t 0 -n 16
```

Both Granite variants use plain text completions and a simple Question/Answer format for chat.
Neither model is instruction-tuned. Use `--raw` or `/v1/completions` to control the exact prefix.
Images, tools, reasoning effort and draft models are unavailable. Granite uses
at most 4,096 positions and one slot by default. More slots have independent caches with
`--parallel`. Their steps run sequentially. The original model uses 24 cache planes and the recurrent model uses 48.

For exact evaluation inputs, `lokal rank-ids -m "$M"` reads one JSON object per line and
writes an array of scores for each. Provide a task, prompt token IDs and a list of
`[token_ids, character_count]` pairs. Include the leading space in answer tokenization.
Exclude the space from the character count. Supply a fully formatted prefix.

```sh
printf '%s\n' '{"task":"story","prefix":[322,124],"options":[[[23],1],[[24],1]]}' | ./target/release/lokal rank-ids -m "$M"
```

Prompt processing runs in tiles of up to 64 tokens. In tiles of 16 or more, up to four
tokens using the same expert share the unpacking of its weights. Single-slot incremental
generation uses a captured CUDA graph. Set `LOKAL_NO_GRAPH=1` for a direct-launch comparison or
`LOKAL_GRANITE_F32=1` to retain FP32 storage for the otherwise losslessly compacted weights.
Both settings retain the compressed experts on lokal-n1 Granite.

To test a local copy of the checkpoint, run the following from the repository root. The check compares synchronized and ordinary loads, FP32 and compact storage, tile
boundaries, reordered requests and greedy completions with and without graph replay.
Add `--kv` to the Python check to compare static and dynamic storage at all three precisions.

```sh
hf download assetsart/lokal-n1-granite-3.0-1b-a400m --local-dir ./granite-files
python3 tools/check_granite.py ./granite-files
LOKAL_BENCH_SIZES=64 ./target/release/lokal bench -m "$M" --ctx 4096 -n 32
```

## Commands

```
lokal models                            list the built-in lokal-n1 names
lokal serve -m MODEL [options]          OpenAI-compatible server
lokal chat  -m MODEL [options]          chat in the terminal
lokal run   -m MODEL [options] -p TEXT  one reply (-p -: from stdin; --image FILE; --raw: no chat template)
lokal bench -m MODEL [options]          prompt-reading and writing speed
```

## Options

| Option | Default | |
|---|---|---|
| `-m, --model REPO\|DIR` | | Built-in name, Hugging Face repo or local folder |
| `--ctx N` | 32768 (Granite 4096) | context length in tokens |
| `--kv-bits N` | 16 (Granite decisions 32) | Override all requests. Inkling supports 16, 8 and 4. Granite supports 32, 16 and 8. |
| `--kv-dynamic` | auto | Require on-demand allocation for Granite. |
| `--kv-static` | off | Reserve the full Granite cache before serving. |
| `--draft REPO\|DIR` | | DFlash2 drafter for speculative decoding |
| `--parallel N` | as many as fit, up to 32 (Granite 1) | conversations written at once |
| `--effort X` | `medium` | thinking effort: 0-0.99 or `none` `minimal` `low` `medium` `high` `xhigh` `max` (names map to numbers in the model's chat template) |
| `-t, --temp X` | 1.0 | temperature (0: greedy) |
| `--top-p X` | 1.0 | |
| `-n, --max-tokens N` | 8192 | |
| `--host H` / `--port N` | 127.0.0.1 / 8000 | server address |
| `--name NAME` | the `-m` value | model name the server reports |
| `--api-key KEY` | `LOKAL_API_KEY` | require `Authorization: Bearer KEY` |
| `--cors ORIGIN` | | allow browser pages from ORIGIN |
| `--allow-image-urls` | off | fetch http(s) image URLs (never private addresses) |

## API

| Endpoint | |
|---|---|
| `POST /v1/chat/completions` | messages with text and images, `tools`, `reasoning_effort`, `temperature`, `top_p`, `max_tokens`, `stop`, `seed`, `stream` |
| `POST /v1/completions` | raw text completion |
| `POST /v1/systemone` | Granite decisions over text and JSON with `choice`, `score` and `noul` |
| `GET /v1/models`, `GET /health` | |

Inkling chat replies can carry `reasoning_content` (the thinking) and `tool_calls`. Images are OpenAI content parts
(`image_url` with a base64 `data:` URL). A request that extends an earlier conversation reuses its cache
(`usage.prompt_tokens_details.cached_tokens`).

<details>
<summary>Speculative decoding</summary>

With `--draft`, each step the drafter proposes 7 tokens from the model's hidden states and the model checks them
in one pass, keeping the ones it accepts (rejection sampling, so sampled replies keep the model's distribution).
`LOKAL_SPEC=N` uses it for greedy requests only while at most N are written together (no limit by default,
`LOKAL_SPEC=0` turns it off). Requests with `top_p` below 1 are written without it. The drafter takes about 1 GB of GPU memory plus 42 MB per
conversation.

</details>

## License

MIT. Model weights keep their own licenses (see each model card).
