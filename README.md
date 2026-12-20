<h1 align="center">lokal</h1>

<p align="center">
  Run LLMs on your NVIDIA GPU for chat, text completion and decisions.<br>
  One binary, no Python required.<br>
  <a href="https://github.com/AssetsArt/lokal/releases/latest"><b>Download for Linux</b></a> ·
  <a href="docs/guide.md">Guide</a> ·
  <a href="https://huggingface.co/collections/assetsart/lokal-n1-6b0ee868bdfd056c2fcdfc7b">Models</a> ·
  <a href="bench/">Benchmarks</a>
</p>

## Get started

[Install lokal](docs/guide.md#install-the-linux-binary) on Linux x86-64 with an Ampere or newer GPU, a CUDA 12 or 13 driver and NVRTC. Run the commands below from the extracted folder. Pass a model ID with `-m` to download it on first use.

| Model | Use it for | Model ID |
| --- | --- | --- |
| [Inkling 2 Mini](https://huggingface.co/assetsart/lokal-n1-inkling-2-mini) | Chat, images and tools | `lokal-n1-inkling-2-mini` |
| [lokal-n1 Granite](https://huggingface.co/assetsart/lokal-n1-granite-3.0-1b-a400m) [(research)](docs/research/lokal-n1-moe.pdf) | Text completion and decisions | `lokal-n1-granite` |
| [IBM Granite Base](https://huggingface.co/ibm-granite/granite-3.0-1b-a400m-base) | Base model for text completion | `ibm-granite/granite-3.0-1b-a400m-base` |
| Inkling 2 Mini · adaptive low rank [(research)](docs/research/lokal-n1-moe.pdf) | Text generation experiments | Research only, weights unavailable |

**Chat with Inkling** in the terminal. Type `/quit` to exit.

```sh
./lokal chat -m lokal-n1-inkling-2-mini
```

**Continue a prompt** with Granite (809 MB).

```sh
./lokal run -m lokal-n1-granite --raw -p "The morning train arrived at" -n 6 -t 0
```

## OpenAI-compatible chat

```sh
./lokal serve -m lokal-n1-inkling-2-mini --port 8001
```

Send a message from another terminal. Read the reply in `choices[0].message.content`.

```sh
curl -s http://127.0.0.1:8001/v1/chat/completions \
  -H 'Content-Type: application/json' -d '{
    "model": "lokal-n1-inkling-2-mini",
    "messages": [{"role": "user", "content": "In one sentence, why is the sky blue?"}],
    "reasoning_effort": "none",
    "max_tokens": 512
  }'
```

## Granite API

Start Granite once, then try either example in another terminal.

```sh
./lokal serve -m lokal-n1-granite
```

**v0.4.2** chooses the [KV cache](docs/guide.md#granite-kv-memory) automatically. Text and chat use **FP16**. System One uses **FP32**.

On one L4, System One answered a four-way question in **32.5 ms** versus 58.4 ms for IBM Granite Base. It also finished sooner at all eight tested lengths from 512 to 4,096 tokens. [Results and limits](bench/lokal-n1-granite.md)

The largest sampled increase above idle was **1.763 GB** with one slot. The short decision used **0.970 GB**.

### Text completion · `POST /v1/completions`

```sh
curl -s http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' -d '{
    "model": "lokal-n1-granite",
    "prompt": "The morning train arrived at",
    "max_tokens": 6,
    "temperature": 0
  }'
```

In our test, `choices[0].text` continued the sentence with `10:30`.

### System One decisions · `POST /v1/systemone`

```sh
curl -s http://127.0.0.1:8000/v1/systemone \
  -H 'Content-Type: application/json' -d '{
    "model": "lokal-n1-granite",
    "state": "Copper is a metal used in electrical wires.",
    "questions": {
      "metal": {"type": "noul", "instructions": "Is copper a metal?"}
    }
  }'
```

In our test, `answers.metal.noul` was **0.9784**. Values closer to 1 favor yes.

[More examples](docs/guide.md#system-one-for-text-and-json) cover label selection and ordered scores.

---

[MoE research paper](docs/research/lokal-n1-moe.pdf) · [Results](docs/research/) · [Build from source](docs/guide.md#build-from-source) · [Migrating from v0.3.0](docs/guide.md#migrating-from-v030) · [MIT license](LICENSE)
