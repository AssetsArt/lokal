<div align="center">

# lokal

**Run open models on your own GPU, fast.**

One Rust binary with its own CUDA kernels · OpenAI-compatible server · terminal chat

</div>

---

## Features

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

Measured speeds: [bench/](bench/).

## Install

Linux with an NVIDIA GPU (Ampere or newer), a CUDA 12 or 13 driver and a current stable Rust toolchain:

```sh
git clone https://github.com/AssetsArt/lokal && cd lokal
cargo build --release
```

The kernels are compiled for your GPU on first start with NVRTC (cached in `~/.cache/lokal/kernels`). It comes
with the CUDA toolkit, or `pip install nvidia-cuda-nvrtc-cu12`; set `LOKAL_NVRTC=/path/to/libnvrtc.so` if it is
somewhere unusual.

## Quick start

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

## Granite text completion and choice ranking

The [lokal-n1 collection](https://huggingface.co/collections/assetsart/lokal-n1-6b0ee868bdfd056c2fcdfc7b)
includes a text-only research model based on IBM Granite. It uses shared middle layers three times per token
and two trained choice scorers. Its download includes `model.safetensors`, `experts.zip` and the tokenizer.
The complete download is about 809 MB. The native loader reconstructs dense FP32 experts at startup.
Allow about 7 GB of GPU memory for one 4,096-token slot.

```sh
M=assetsart/lokal-n1-granite-3.0-1b-a400m
./target/release/lokal rank -m "$M" --task qa -p 'Which material conducts electricity best?' \
  --choice rubber --choice copper --choice glass --choice wood
./target/release/lokal rank -m "$M" --task story -p 'The gardener planted a seed and then' \
  --choice 'watered the soil.' --choice 'froze the calendar.' --choice 'repainted the clouds.'
./target/release/lokal run -m "$M" --raw -p 'The morning train arrived at' -t 0 -n 16
./target/release/lokal serve -m "$M" --port 8000
```

For a running server, `/v1/rank` is a lokal extension. It returns a zero-based `index`, `answer` and
relative `scores` in the input order. Supply 2–8 distinct choices. The default task is `qa`.

```sh
curl http://127.0.0.1:8000/v1/rank -H 'Content-Type: application/json' -d '{
  "task": "qa", "prompt": "Which material conducts electricity best?",
  "choices": ["rubber", "copper", "glass", "wood"]
}'
```

The example returns `copper`. The QA scorer also measures the choices with a content-free question.
The story scorer uses the supplied context directly. For comparison, set `M=ibm-granite/granite-3.0-1b-a400m-base`
to use the original checkpoint and rank by log likelihood per character. Scores are specific to each question
and model. The two decision rules use different supervision.

Both Granite variants use plain text completions and a simple Question/Answer format for chat.
Neither model is instruction-tuned. Use `--raw` or `/v1/completions` to control the exact prefix.
Images, tools, reasoning effort, draft models and compressed KV caches are unavailable. Granite uses
FP32 KV, at most 4,096 positions and one slot by default. More slots reserve independent caches with
`--parallel`. Their steps run sequentially. The original model uses 24 cache planes and the recurrent model uses 48.

## Commands

```
lokal serve -m MODEL [options]          OpenAI-compatible server
lokal chat  -m MODEL [options]          chat in the terminal
lokal run   -m MODEL [options] -p TEXT  one reply (-p -: from stdin; --image FILE; --raw: no chat template)
lokal rank  -m MODEL -p TEXT --choice X --choice Y  rank choices (Granite)
lokal bench -m MODEL [options]          prompt-reading and writing speed
```

## Options

| Option | Default | |
|---|---|---|
| `-m, --model REPO\|DIR` | | Hugging Face repo or local folder |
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
| `GET /v1/models`, `GET /health` | |

Replies carry `reasoning_content` (the thinking) and `tool_calls`. Images are OpenAI content parts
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
