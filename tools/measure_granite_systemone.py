"""Measure warm System One HTTP requests using two local Granite servers.

Example command
    python3 tools/measure_granite_systemone.py --base-port 8001 --lokal-port 8000
Run each model with lokal v0.4.2, --ctx 4096 --parallel 1.
Use separate idle ports on the same GPU. Only one request runs at a time.
"""
import argparse
import csv
import http.client
import json
import math
import random
import statistics
import time
from pathlib import Path

EXAMPLE = json.loads('''{"model":"lokal-n1-granite","state":"A circuit needs a material that lets electric current flow.","questions":{"material":{"type":"choice","instructions":"Which material conducts electricity best?","criteria":{"rubber":null,"copper":null,"glass":null,"wood":null}},"is_metal":{"type":"noul","instructions":"Is copper a metal?"},"conductivity":{"type":"score","instructions":"How well does copper conduct electricity?","criteria":["poorly","moderately","very well"]}}}''')
QUESTIONS = EXAMPLE["questions"]
CASES = {q["type"]: {name: q} for name, q in QUESTIONS.items()}
CASES["combined"] = QUESTIONS


class Server:
    def __init__(self, port):
        self.conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        self.conn.request("GET", "/v1/models")
        reply = self.conn.getresponse()
        info = json.loads(reply.read())["data"][0]
        assert info["max_model_len"] == 4096
        self.model = info["id"]
        self.payloads = {name: json.dumps(dict(EXAMPLE, model=self.model, questions=q),
                            separators=(",", ":")).encode() for name, q in CASES.items()}
        self.reference = {}
        print("Serving", self.model, "on", port, flush=True)

    def query(self, case):
        body = self.payloads[case]
        headers = {"Content-Type": "application/json"}
        begin = time.perf_counter_ns()
        self.conn.request("POST", "/v1/systemone", body=body, headers=headers)
        response = self.conn.getresponse()
        data = response.read()
        elapsed = time.perf_counter_ns() - begin
        assert response.status == 200, data[:300]
        result = json.loads(data)
        assert result["model"] == self.model and result["usage"]["output_tokens"] == 0
        answers = result["answers"]
        assert set(answers) == set(CASES[case])
        for name, value in answers.items():
            assert value["type"] == QUESTIONS[name]["type"]
            assert self.reference.setdefault(name, value) == value
        return len(answers), result["usage"]["input_tokens"], elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-port", type=int, default=8001)
    parser.add_argument("--lokal-port", type=int, default=8000)
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--out", default="systemone-l4.csv", type=Path)
    opt = parser.parse_args()
    assert opt.base_port != opt.lokal_port
    servers = {"IBM": Server(opt.base_port), "lokal-n1": Server(opt.lokal_port)}
    rng = random.Random(20261219)
    times = {(name, case): [] for name in servers for case in CASES}
    with opt.out.open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["round", "model", "case", "first", "answers", "input_tokens", "elapsed_ns"])
        for i in range(-opt.warmup, opt.rounds):
            order = list(CASES)
            rng.shuffle(order)
            for case in order:
                names = list(servers)
                if i % 2:
                    names.reverse()
                for j, name in enumerate(names):
                    count, tokens, elapsed = servers[name].query(case)
                    if i >= 0:
                        out.writerow([i + 1, name, case, int(j == 0), count, tokens, elapsed])
                        times[name, case].append(elapsed / 1e6)
            f.flush()
            if i == -1 or (i+1) % 10 == 0:
                print("Round", i+1, time.strftime("%H:%M:%S"), flush=True)
    for name, server in servers.items():
        server.conn.close()
        print(name, json.dumps(server.reference))
    for (name, case), t in times.items():
        p95 = sorted(t)[math.ceil(len(t)*0.95)-1]
        print(name, case, "median_ms %.3f p95_ms %.3f answers/s %.3f" %
              (statistics.median(t), p95, 1000*len(CASES[case])/statistics.mean(t)))
    print("Verified all responses", flush=True)


if __name__ == "__main__":
    main()
