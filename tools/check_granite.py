"""Exercise the Granite CUDA runtime using a local model directory."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess


def cases():
    # Exercise the grouped path, the 64-token tile boundary, a short final
    # tile and a separator that lands on a tile of its own.
    for n in (1, 15, 16, 17, 63, 64, 65, 129):
        prefix = [100 + i % 59 for i in range(n)]
        options = [([23, 42], 2), ([808], 1), ([19, 23, 42], 3)]
        yield dict(task="story", prefix=prefix, options=options)
    yield dict(
        task="qa",
        prefix=[322, 124, 203],
        options=[([116, 169] * 32, 64), ([771, 203] * 33, 66)],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--binary", type=Path, default=Path("target/release/lokal"))
    parser.add_argument("--kv", action="store_true", help="also compare static and dynamic KV on CUDA")
    args = parser.parse_args()
    exe = args.binary.resolve(strict=True)
    folder = args.model.resolve(strict=True)
    if not (folder / "experts.zip").is_file():
        parser.error("provide a local lokal-n1 Granite directory with experts.zip")

    def run(command, *extra, stdin=None, **settings):
        env = os.environ.copy()
        for name in ("CUDA_LAUNCH_BLOCKING", "LOKAL_NO_GRAPH", "LOKAL_GRANITE_F32"):
            env.pop(name, None)
        return subprocess.check_output(
            [exe, command, "-m", folder, *extra],
            input=stdin, text=True, env={**env, **settings},
        )

    os.environ.pop("LOKAL_SERIAL_CHOICES", None)
    rows = list(cases())

    def score(inputs, ctx, *flags, **settings):
        out = run("rank-ids", "--ctx", str(ctx), *flags, stdin="".join(
            json.dumps(row) + "\n" for row in inputs
        ), **settings)
        answers = [json.loads(line) for line in out.splitlines()]
        if len(answers) != len(inputs):
            raise ValueError("missing ranking results")
        for row, scores in zip(inputs, answers):
            if len(scores) != len(row["options"]) or not all(map(math.isfinite, scores)):
                raise ValueError("malformed ranking result")
        return answers

    # First compare disjoint causal paths to the pre-existing serial scorer.
    # Include partial projection groups and tiles ending exactly on a boundary.
    branches = [
        dict(task="qa", prefix=[302] * n, options=[([6], 1), ([8, 7], 2), ([8, 1], 2)])
        for n in (1, 2, 3, 4, 42, 43, 44, 106, 107, 108, 127, 128, 129, 191, 256, 511)
    ]
    # 8 null tokens + 3 separators + 10 option tokens = 21 non-prefix rows.
    branch_rows = rows + branches
    serial = score(branch_rows, 4096, LOKAL_SERIAL_CHOICES="1")
    if score(branch_rows, 4096) != serial:
        raise ValueError("batched and serial choice scores differ")
    if score(branch_rows, 4096, "--kv-static", "--kv-bits", "32") != serial:
        raise ValueError("static FP32 choice scores differ from serial")
    print(f"Passed {len(branch_rows)} batched vs serial choices on dynamic and static FP32")

    # Reuse slots in different orders. Compare against forced synchronization
    # to catch initialization mistakes with nonblocking CUDA streams.
    ref = score(rows, 160, CUDA_LAUNCH_BLOCKING="1")
    replay = score(rows + rows[::-1], 4096)
    if replay != ref + ref[::-1]:
        raise ValueError("ranking changed with order, context size or launch timing")
    if score(rows, 160, LOKAL_GRANITE_F32="1") != ref:
        raise ValueError("compact storage changed choice scores")

    prompt = "The train stopped at the station and"
    options = ("--raw", "-t", "0", "-n", "32", "--ctx", "160", "-p", prompt)
    graph = run("run", *options)
    if not graph or graph != run("run", *options, LOKAL_NO_GRAPH="1"):
        raise ValueError("captured and uncaptured greedy completions differ")
    print(f"Passed {len(rows)} ranking cases and greedy graph replay")

    if args.kv:
        # The separator after a one-token option occupies position 4095.
        full = dict(task="story", prefix=[105, 422] * 2047,
                    options=[([23], 1), ([24], 1)])
        # Greedy decoding crosses the first 64-token block boundary.
        decode = ("--raw", "-t", "0", "-n", "32", "--ctx", "161",
                  "-p", " the" * 63)
        if score(rows, 160, LOKAL_VMM="0") != ref:
            raise ValueError("static fallback changed the default decision scores")
        for bits in ("32", "16", "8"):
            fixed = ("--kv-bits", bits, "--kv-static")
            paged = ("--kv-bits", bits, "--kv-dynamic")
            scores = score(rows + [full], 4096, *fixed)
            if bits == "32" and (scores[:-1] != ref or scores != score(rows + [full], 4096)):
                raise ValueError("explicit FP32 differs from default")
            if score([full] + rows, 4096, *paged) != scores[-1:] + scores[:-1]:
                raise ValueError(f"{bits}-bit cache changed scores after a full slot")
            if score(rows, 161, *paged) != scores[:-1]:
                raise ValueError(f"{bits}-bit cache changed scores with an uneven slot")
            expected = run("run", *decode, *fixed)
            if bits == "16" and run("run", *decode) != expected:
                raise ValueError("default text generation differs from explicit FP16")
            if not expected or run("run", *decode, *paged) != expected or run(
                "run", *decode, *paged, LOKAL_NO_GRAPH="1"
            ) != expected:
                raise ValueError(f"{bits}-bit cache changed greedy outputs")
            print(f"Passed static vs dynamic {bits}-bit KV, including a full 4096-token slot")


if __name__ == "__main__":
    main()
