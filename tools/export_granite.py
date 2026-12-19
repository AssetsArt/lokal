"""Combine the frozen expert archive with Granite's non-expert tensors for lokal-n1.

Usage: python tools/export_granite.py experts.zip OUT_DIR [--base LOCAL_IBM_SNAPSHOT]
Packaging only. Inference uses the Rust binary.
"""

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file

BASE = "ibm-granite/granite-3.0-1b-a400m-base"
REVISION = "d91cbed802d85eb1b32374623331f6ab2b37403a"
PACKED_SHA = "14ef65b05bf2e7351021ae90ffb143c4c21d03e45740a13e238a645ae03d35ef"
ARCHIVE = "8ace3056187141a53c2c23bd17b12a9cb9bef8f734b457a0496a94776e922e85"


def pack(archive, path):
    """Preserve the learned tensors and package only runtime metadata."""
    with zipfile.ZipFile(archive) as src, zipfile.ZipFile(path, "w") as dst:

        def write(name, payload, method=zipfile.ZIP_STORED):
            info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o644 << 16
            dst.writestr(info, payload, compress_type=method)

        spec = json.loads(src.read("verifier.json"))
        config = {
            "version": 1,
            "gain": json.loads(src.read("plus_train.json"))["chosen"]["gain"],
            "modes": spec["modes"],
            "prompts": {k: spec["prompts"][k] for k in ("sep", "null")},
        }
        write("experts.safetensors", src.read("plus.safetensors"))
        write(
            "calibration.safetensors",
            src.read("plus_train.safetensors"),
            zipfile.ZIP_LZMA,
        )
        write("heads.safetensors", src.read("heads.safetensors"))
        write("config.json", json.dumps(config, separators=(",", ":")).encode())
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def export(archive, out, base=None):
    with archive.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest not in (ARCHIVE, PACKED_SHA):
        raise ValueError("Expected the frozen lokal-n1 Granite experts.zip")
    with zipfile.ZipFile(archive) as z:
        if z.testzip():
            raise ValueError("Corrupt expert archive")
    base = base or Path(
        snapshot_download(
            BASE, revision=REVISION, allow_patterns=["*.json", "*.safetensors"]
        )
    )
    config = json.loads((base / "config.json").read_text())
    if config["model_type"] != "granitemoe" or config["hidden_size"] != 1024:
        raise ValueError(f"Expected {BASE} at {REVISION}")
    index = json.loads((base / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    tensors = {}
    for filename in sorted(set(index.values())):
        if Path(filename).name != filename:
            raise ValueError("Invalid shard path")
        with safe_open(base / filename, framework="pt") as shard:
            for name in sorted(shard.keys()):
                if (
                    name.endswith((".input_linear.weight", ".output_linear.weight"))
                    or name == "lm_head.weight"
                ):
                    continue
                tensors[name] = shard.get_tensor(name).float().contiguous()
    if len(tensors) != 24 * 7 + 2 or not config["tie_word_embeddings"]:
        raise ValueError("Unexpected Granite non-expert tensors")
    # Keep the signs used by the PyTorch training code, independent of runtime RNG implementation.
    for layer in range(24):
        for offset, (label, size) in enumerate((("gu", 1024), ("down", 512))):
            gen = torch.Generator().manual_seed(90_000 + 2 * layer + offset)
            tensors[f"rotations.{layer}.{label}"] = (
                torch.randint(0, 2, (size,), generator=gen) * 2.0 - 1
            )
    config.update(
        architectures=["LokalN1GraniteForCausalLM"],
        model_type="lokal_n1_granite",
        base_model=BASE,
        base_revision=REVISION,
        expert_sha256=None,
        loop_passes=3,
        torch_dtype="float32",
    )
    out.mkdir(exist_ok=False, parents=True)
    if digest == PACKED_SHA:
        shutil.copyfile(archive, out / "experts.zip")
    elif pack(archive, out / "experts.zip") != PACKED_SHA:
        raise ValueError("Packed expert checksum mismatch")
    config["expert_sha256"] = PACKED_SHA
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    save_file(tensors, out / "model.safetensors", metadata={"format": "pt"})
    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "generation_config.json",
    ):
        shutil.copyfile(base / name, out / name)
    print("Saved", out, sum(f.stat().st_size for f in out.iterdir()), "bytes")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--base", type=Path)
    export(**vars(p.parse_args()))
