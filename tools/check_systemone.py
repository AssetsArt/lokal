"""Check a running Granite server. Set LOKAL_API_KEY for an authenticated server."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

STATE = "A circuit needs a material that lets electric current flow."
QUESTIONS = {
    "material": {
        "type": "choice",
        "instructions": "Which material conducts electricity best?",
        "criteria": dict.fromkeys(["rubber", "copper", "glass", "wood"]),
    },
    "is_metal": {"type": "noul", "instructions": "Is copper a metal?"},
    "conductivity": {
        "type": "score",
        "instructions": "How well does copper conduct electricity?",
        "criteria": ["poorly", "moderately", "very well"],
    },
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--sdks", action="store_true", help="also test openai and typesafe-sdk")
    args = parser.parse_args()
    url = args.url.rstrip("/")
    key = os.getenv("LOKAL_API_KEY")
    route = "/v1/systemone"

    def call(path, data=None, status=200, auth=key, **headers):
        if auth:
            headers["Authorization"] = f"Bearer {auth}"
        headers.setdefault("Content-Type", "application/json")
        body = None if data is None else json.dumps(data).encode()
        try:
            response = urlopen(Request(url + path, data=body, headers=headers), timeout=60)
        except HTTPError as exc:
            response = exc
        with response:
            result = json.load(response)
            if response.status != status:
                raise ValueError((path, response.status, str(result)[:500]))
            if status != 200:
                assert result["error"]["message"]
            return result

    model = call("/v1/models")["data"][0]["id"]
    payload = dict(model=model, state=STATE, questions=QUESTIONS)
    batch = call(route, payload)
    print(json.dumps(batch), flush=True)
    answers = batch["answers"]
    assert batch["model"] == model and set(answers) == set(QUESTIONS)
    assert batch["usage"]["input_tokens"] > 0 and batch["usage"]["output_tokens"] == 0
    for name, question in QUESTIONS.items():
        answer = answers[name]
        assert answer["type"] == question["type"]
        if question["type"] == "noul":
            assert 0 <= answer["noul"] <= 1
        else:
            p = answer["probabilities"]
            assert abs(sum(p.values()) - 1) < 0.001
            assert all(0 <= v <= 1 for v in p.values())
            assert answer["confidence"] == max(p.values())
            if question["type"] == "score":
                assert answer["legend"] == {str(i): v for i, v in enumerate(question["criteria"])}
                assert abs(answer["score"] - sum(int(i) * v for i, v in p.items())) < 0.001
            else:
                assert set(p) == set(question["criteria"])
                assert p[answer["choice"]] == max(p.values())

    # A preceding question must never affect its neighbors or a concurrent completion.
    for state in [STATE, {"note": "Wire. " * 70, "conductor": "copper"}]:
        together = call(route, dict(payload, state=state))
        tokens = 0
        for name, question in reversed(list(QUESTIONS.items())):
            single = call(route, dict(payload, state=state, questions={name: question}))
            assert single["answers"] == {name: together["answers"][name]}
            tokens += single["usage"]["input_tokens"]
        assert together["usage"]["input_tokens"] < tokens

    def complete():
        result = call("/v1/completions", dict(model=model, prompt="The morning train arrived at",
                                              temperature=0, max_tokens=24))
        return result["choices"][0]["text"]

    expected = complete()
    with ThreadPoolExecutor(max_workers=3) as pool:
        generation = pool.submit(complete)
        decision = pool.submit(call, route, payload)
        chat = call("/v1/chat/completions", dict(model=model, temperature=0, max_tokens=5,
                    messages=[{"role": "user", "content": "What is copper?"}]))
        assert chat["choices"][0]["message"]["role"] == "assistant"
        assert generation.result() == expected and decision.result() == batch

    if key:
        call(route, payload, 401, auth=None)
    call("/v1/rank", {}, 404)
    for invalid in [dict(model="wrong"), dict(questions={}), dict(state="word " * 5000),
                    dict(questions={"q": dict(type="choice", criteria=[])}),
                    dict(images=["a.jpg"]), dict(audio=["b.wav"]), dict(videos=["c.mp4"]),
                    dict(assets={"photo": {"type": "image", "part": "photo"}})]:
        call(route, {**payload, **invalid}, 400)
    call(route, payload, 415, **{"Content-Encoding": "zstd"})
    call(route, payload, 400, **{"Content-Type": "multipart/form-data"})
    assert call(route, payload) == batch
    print("Passed shared state, isolated questions, chat, completion, concurrency and error checks")

    if args.sdks:
        from openai import OpenAI
        from typesafe_sdk import TypeSafeClient

        with OpenAI(base_url=url + "/v1", api_key=key or "local") as client:
            assert client.models.list().data[0].id == model
            assert client.post("/systemone", cast_to=dict[str, Any], body=payload) == batch
        with TypeSafeClient(base_url=url, api_key=key or "local", model=model, compression=False) as client:
            result = client.system_one(state=STATE, questions=QUESTIONS)
            assert result.answers["material"].choice == answers["material"]["choice"]
            assert result.answers["conductivity"].score == answers["conductivity"]["score"]
            assert result.answers["is_metal"].noul == answers["is_metal"]["noul"]
        print("Passed OpenAI and TypeSafe SDK checks")


if __name__ == "__main__":
    main()
