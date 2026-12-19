"""Time paired four-way System One requests on two 4096-token servers."""

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

from measure_granite_systemone import CASES, EXAMPLE, Server

SIZES = (64, 128, 256, 512, 768, 1024, 1536, 2048, 3072, 4061, 4096)


def issue(server, state):
    request = dict(model=server.model, state=state, questions=CASES["choice"])
    body = json.dumps(request, separators=(",", ":")).encode()
    headers = {"Content-Type": "application/json"}
    start = time.perf_counter_ns()
    server.conn.request("POST", "/v1/systemone", body, headers)
    response = server.conn.getresponse()
    raw = response.read()
    elapsed = time.perf_counter_ns() - start
    assert response.status == 200, raw[:350]
    result = json.loads(raw)
    assert result["model"] == server.model and result["usage"]["output_tokens"] == 0
    return elapsed, result["usage"]["input_tokens"], result["answers"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-port", type=int, default=8001)
    parser.add_argument("--lokal-port", type=int, default=8000)
    parser.add_argument("--reference-port", type=int, help="Optional untimed decision parity check")
    parser.add_argument("--out", type=Path, default=Path("context-l4.csv"))
    args = parser.parse_args()
    assert args.base_port != args.lokal_port
    servers = {"IBM": Server(args.base_port), "lokal-n1": Server(args.lokal_port)}
    control = Server(args.reference_port) if args.reference_port else None
    for server in [*servers.values(), control]:
        if server:
            for _ in range(3):
                issue(server, EXAMPLE["state"])
    with args.out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["tokens", "rep", "first", "base_ns", "lab_ns", "exact"])
        for index, n in enumerate(SIZES):
            # Question and options account for 21 reported input tokens.
            state = " the" * (n - 21)
            samples = {name: [] for name in servers}
            expected = None
            for i in range(5):
                order = list(servers)
                if (i + index) % 2:
                    order.reverse()
                result = {k: issue(servers[k], state) for k in order}
                for key, (ns, tokens, _) in result.items():
                    assert tokens == n
                    samples[key].append(ns / 1e6)
                if i == 0:
                    expected = issue(control, state)[2] if control else result["lokal-n1"][2]
                assert result["lokal-n1"][2] == expected
                writer.writerow([n, i + 1, order[0], result["IBM"][0], result["lokal-n1"][0],
                                 1 if control else ""])
            f.flush()
            print(n, *(round(statistics.median(v), 3) for v in samples.values()), flush=True)


if __name__ == "__main__":
    main()
