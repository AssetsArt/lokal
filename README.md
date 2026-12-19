<h1 align="center">lokal</h1>

<p align="center">
  Run lokal-n1 on your own NVIDIA GPU. One binary, no Python required.<br>
  <a href="https://github.com/AssetsArt/lokal/releases/latest"><b>Download for Linux</b></a> ·
  <a href="docs/guide.md">Guide</a> ·
  <a href="https://huggingface.co/collections/assetsart/lokal-n1-6b0ee868bdfd056c2fcdfc7b">Models</a> ·
  <a href="bench/">Benchmarks</a>
</p>

## Choose a model

| Model | Use it for | Model name |
| --- | --- | --- |
| [Granite](https://huggingface.co/assetsart/lokal-n1-granite-3.0-1b-a400m) | Text completion and decisions | `lokal-n1-granite` |
| [Inkling 2 Mini](https://huggingface.co/assetsart/lokal-n1-inkling-2-mini) | Chat, images and tools | `lokal-n1-inkling-2-mini` |

## Try Granite

[Install lokal](docs/guide.md#install-the-linux-binary) on Linux x86-64 with an Ampere or newer GPU, a CUDA 12 or 13 driver and NVRTC. Start the server from the extracted folder. The first run downloads Granite (809 MB).

```sh
./lokal serve -m lokal-n1-granite
```

In another terminal, ask a yes-or-no question.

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

The server supports [OpenAI-compatible chat and completions](docs/guide.md#api) alongside [System One decisions](docs/guide.md#system-one-for-text-and-json). For terminal chat, run `./lokal chat -m lokal-n1-inkling-2-mini`.

[Granite paper](https://huggingface.co/assetsart/lokal-n1-granite-3.0-1b-a400m/resolve/main/lokal-n1-granite.pdf) · [Build from source](docs/guide.md#build-from-source) · [Migrating from v0.3.0](docs/guide.md#migrating-from-v030) · [MIT license](LICENSE)
