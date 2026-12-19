<div align="center">

# lokal

**The native CUDA runtime for [lokal-n1](https://huggingface.co/collections/assetsart/lokal-n1-6b0ee868bdfd056c2fcdfc7b).**

One Rust binary · OpenAI-compatible server · terminal chat · System One decisions

[Download for Linux x86-64](https://github.com/AssetsArt/lokal/releases/tag/v0.4.0) · [Run Granite](#granite-text-completion-and-system-one-decisions) · [Benchmarks](bench/)

</div>

---

## Try lokal-n1 Granite

On Linux x86-64 with an NVIDIA GPU (Ampere or newer), a CUDA 12 or 13 driver and NVRTC, download the release and try a question. The first run downloads about 809 MB from Hugging Face. No Python inference environment is required.

```sh
base=https://github.com/AssetsArt/lokal/releases/download/v0.4.0
curl -fLO "$base/lokal-v0.4.0-linux-x86_64.tar.gz"
curl -fLO "$base/SHA256SUMS"
sha256sum -c SHA256SUMS
tar -xzf lokal-v0.4.0-linux-x86_64.tar.gz
cd lokal-v0.4.0-linux-x86_64
./lokal models
./lokal serve -m lokal-n1-granite --port 8000
```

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

In our NVIDIA L4 run, `answers.material.choice` was `"copper"`, `answers.is_metal.noul` was `0.9568` and `answers.conductivity.score` was `1.6017` on a 0–2 scale. The server read 68 input tokens and generated zero tokens. These values describe one example. Test with your own inputs before relying on the scores.

## Features

- **Granite decisions** with named questions, probabilities and ordered scores over text and JSON
- **OpenAI-compatible server**: chat and text completions, tool calls, reasoning, images, streaming
- **Many conversations at once**, each with its own cache; follow-up requests reuse it
- **Speculative decoding** with a DFlash2 drafter (`--draft`)
- **Long contexts**: up to 1M tokens, with 8- or 4-bit key/value caches
- **Terminal chat**, optionally with a bash tool that asks before every command
- **Downloads models** from Hugging Face by name

## Supported models

| Model | Repo | Drafter (`--draft`) |
|---|---|---|
| lokal-n1-inkling-2-mini | [`assetsart/lokal-n1-inkling-2-mini`](https://huggingface.co/assetsart/lokal-n1-inkling-2-mini) | [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) |
| lokal-n1 Granite 3.0 1B A400M | [`assetsart/lokal-n1-granite-3.0-1b-a400m`](https://huggingface.co/assetsart/lokal-n1-granite-3.0-1b-a400m) | — |
| IBM Granite 3.0 1B A400M Base | [`ibm-granite/granite-3.0-1b-a400m-base`](https://huggingface.co/ibm-granite/granite-3.0-1b-a400m-base) | — |

Use `lokal models` to list the built-in names. Both `lokal-n1-granite` and `lokal-n1-inkling-2-mini` work with `-m`. You can also supply the full Hugging Face ID or a local model directory. A matching local directory takes priority. See [benchmarks](bench/) for measurements.

## Build from source

Linux with an NVIDIA GPU (Ampere or newer), a CUDA 12 or 13 driver and a current stable Rust toolchain:

```sh
git clone https://github.com/AssetsArt/lokal && cd lokal
cargo build --release --locked
```

The kernels are compiled for your GPU on first start with NVRTC (cached in `~/.cache/lokal/kernels`). It comes
with the CUDA toolkit, or `pip install nvidia-cuda-nvrtc-cu12`; set `LOKAL_NVRTC=/path/to/libnvrtc.so` if it is
somewhere unusual.

## Inkling quick start

Serve a model (downloaded into the Hugging Face cache on first use):

```sh
./target/release/lokal serve -m assetsart/lokal-n1-inkling-2-mini --port 8000
```

With the drafter, a long context and a 4-bit cache:

```sh
./target/release/lokal serve -m assetsart/lokal-n1-inkling-2-mini \
  --draft incoai/Inkling-2-Mini-DFlash2 \
  --ctx 262144 --kv-bits 4
```

Send a request:

```sh
curl http://127.0.0.1:8000/v1/chat/completions -H 'content-type: application/json' -d '{
  "model": "assetsart/lokal-n1-inkling-2-mini",
  "messages": [{"role": "user", "content": "What is 17 times 23?"}],
  "reasoning_effort": "low"
}'
```

Or chat in the terminal:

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
The main arithmetic and all 48 KV planes remain FP32.

A single 4,096-position slot needs about 1.45 GB for tensors and scratch buffers, excluding
CUDA context, graph memory and allocator overhead. The [L4 benchmark](bench/lokal-n1-granite.md) measured 1.73 GB total device use above idle with one slot.
Each additional full-length slot needs another 805 MB for its cache.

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

For the TypeSafe Python SDK, set the base URL to the server root.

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

**Migrating from [v0.3.0](https://github.com/AssetsArt/lokal/releases/tag/v0.3.0)**

Version 0.4.0 removes `lokal rank` and `/v1/rank`. Start `lokal serve` once and send questions to `/v1/systemone`. For a standalone multiple-choice question, set `state` to `""`, put the old prompt in `instructions` and put the choices in `criteria` as labels with null descriptions. Read the selected label from `answers.<name>.choice`. The previous story scorer remains available for offline evaluation. Use v0.3.0 if your application still needs the old story API.

### Text completion and evaluation

```sh
M=lokal-n1-granite
./target/release/lokal run -m "$M" --raw -p 'The morning train arrived at' -t 0 -n 16
```

Both Granite variants use plain text completions and a simple Question/Answer format for chat.
Neither model is instruction-tuned. Use `--raw` or `/v1/completions` to control the exact prefix.
Images, tools, reasoning effort, draft models and compressed KV caches are unavailable. Granite uses
FP32 KV, at most 4,096 positions and one slot by default. More slots reserve independent caches with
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
| `--kv-bits 16\|8\|4\|32` | 16 (Granite 32 only) | bits per cached key/value (4: about a quarter of the memory) |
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
`LOKAL_SPEC=N` uses it for greedy requests only while at most N are written together (no limit by default;
`LOKAL_SPEC=0` turns it off); requests with `top_p` below 1 are written without it. The drafter takes about 1 GB of GPU memory plus 42 MB per
conversation.

</details>

## License

MIT. Model weights keep their own licenses (see each model card).
