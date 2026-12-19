"""Exercise the private Granite CUDA runtime using a local model directory."""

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

    rows = list(cases())

    def score(inputs, ctx, **settings):
        out = run("rank-ids", "--ctx", str(ctx), stdin="".join(
            json.dumps(row) + "\n" for row in inputs
        ), **settings)
        answers = [json.loads(line) for line in out.splitlines()]
        if len(answers) != len(inputs):
            raise ValueError("missing ranking results")
        for row, scores in zip(inputs, answers):
            if len(scores) != len(row["options"]) or not all(map(math.isfinite, scores)):
                raise ValueError("malformed ranking result")
        return answers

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


if __name__ == "__main__":
    main()
