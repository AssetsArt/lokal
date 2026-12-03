# lokal

**Run [lokal-n1](https://huggingface.co/assetsart/lokal-n1-18B-A3B) on your own GPU, fast.**

One Rust binary: it downloads the model you name, runs it on an NVIDIA GPU with its own CUDA kernels,
and serves it with an OpenAI-compatible API (tool calls, reasoning, streaming) or chats in the terminal.
Supported models: lokal-n1 (more to come).

lokal-n1 is an 18B mixture-of-experts model (about 2.6B active per token) for tool calls, code and
agents, stored in 2 to 4 bits: 6.5 GB of weights, so it fits a 12 GB GPU with room for context.

## Quickstart

```sh
cargo build --release
./target/release/lokal chat  -m assetsart/lokal-n1-18B-A3B          # terminal chat (downloads the model once)
./target/release/lokal chat  -m assetsart/lokal-n1-18B-A3B --bash   # with a bash tool; every command asks y/N first
./target/release/lokal serve -m assetsart/lokal-n1-18B-A3B --port 8000   # OpenAI-compatible server
```

```sh
curl http://127.0.0.1:8000/v1/chat/completions -H 'content-type: application/json' -d '{
  "model": "assetsart/lokal-n1-18B-A3B",
  "messages": [{"role": "user", "content": "What is 17 times 23?"}],
  "reasoning_effort": "low",
  "stream": true
}'
```

## Speed

lokal-n1 on a Colab G4 GPU, tokens written per second through `lokal serve`, all requests
together (256 tokens each, the average of three runs), next to the vLLM fork with the same client:

| | 1 request | 8 requests | 32 requests |
|---|---|---|---|
| lokal | 200 | 1,159 | 2,804 |
| vLLM (fork) | 179 | 999 | 2,775 |

A prompt is read at about 4,400 tokens/s (1K tokens). GPU memory is about 9 GB for one conversation at the
default 32K context; each conversation held at once (`--parallel`) adds its own cache.

## Requirements

- An NVIDIA GPU (Ampere or newer) with a CUDA 12 or 13 driver, on Linux.
- NVRTC, which compiles the kernels for your GPU on first start (cached in `~/.cache/lokal/kernels`):
  part of the CUDA toolkit, or `pip install nvidia-cuda-nvrtc-cu12`. Set `LOKAL_NVRTC=/path/to/libnvrtc.so`
  if it is somewhere unusual.
- Rust 1.80+ to build.

`-m` (required) takes a Hugging Face repo or a local folder. Repos are downloaded into the Hugging Face cache
(`~/.cache/huggingface/hub`, shared with other tools).

## Server

`lokal serve` speaks the OpenAI API:

| endpoint | |
|---|---|
| `POST /v1/chat/completions` | messages (text and images), `tools`, `tool_choice: "none"`, `reasoning_effort` (0-0.99 or none/low/medium/high/max), `temperature`, `top_p`, `max_tokens`, `stop`, `seed`, `stream` (SSE, with `stream_options.include_usage`) |
| `POST /v1/completions` | raw text completion, streaming too |
| `GET /v1/models`, `GET /health` | |

Images go in user (or tool) messages as OpenAI content parts, `{"type": "image_url", "image_url": {"url": ...}}`,
as a base64 `data:` URL (PNG, JPEG, GIF, WebP, BMP; at most 4096 pixels a side, 16 images a request). http(s)
image URLs are fetched only with `--allow-image-urls`, and never from loopback, private or link-local addresses.
As in the vLLM fork, an image is not resized: each 40x40-pixel cell is one prompt token (a 448x336 image is
12 x 9 = 108 tokens), so a large photo takes many tokens of the context.

Replies carry `reasoning_content` (the model's thinking) and `tool_calls`. Requests are written together:
each one token per step, each conversation with its own cache. A short prompt that arrives while others
are being written is read along with them, one token per step. A conversation that extends an earlier
request reuses its cache (`usage.prompt_tokens_details.cached_tokens`).

Options: `--host` (default 127.0.0.1), `--port`, `--ctx` (context length, default 32768), `--parallel N`
(conversations held at once, default as many as fit in GPU memory, up to 32), `--name` (the model
name the server reports, default the `-m` value),
`--api-key KEY` or `LOKAL_API_KEY` (require `Authorization: Bearer KEY`), `--cors ORIGIN` (allow browser pages), `--allow-image-urls` (fetch http(s) image URLs).

## Commands

```
lokal chat  -m MODEL [options]          chat in the terminal (/reset, /effort X, /quit)
lokal serve -m MODEL [options]          OpenAI-compatible server
lokal run   -m MODEL [options] -p TEXT  one reply (--image FILE: with an image)
lokal bench -m MODEL [options]          prompt-reading and writing speed
```

## License

MIT. The lokal-n1 weights are Apache 2.0 (see the model card).
