import json
import threading
import time

import pytest
from fastapi.testclient import TestClient

from slotserve import Engine, EngineConfig, Request
from slotserve.server import create_app


class Letters:
    """A stand-in tokenizer: one token per character code, below the test model's 97 tokens."""

    def encode(self, text):
        return [ord(c) % 97 for c in text]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(97 + i % 26) for i in ids)

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return "".join(f"{m['role']}:{m['content']}|" for m in messages) + "assistant:"


def make(model, **kw):
    engine = Engine(model, EngineConfig(slots=2, max_len=200, prefix_blocks=16, prefix_block=8, speculate=4))
    return create_app(engine, Letters(), "tiny", frozenset(), **kw)


@pytest.fixture
def client(model):
    with TestClient(make(model)) as c:
        yield c


def expected(model, text, n):
    ids = Letters().encode(text)
    return Letters().decode(Engine(model, EngineConfig(slots=1, max_len=200)).run([Request(ids, n)])[0].output)


def events(response):
    lines = [x.removeprefix("data: ") for x in response.text.split("\n\n") if x]
    assert lines[-1] == "[DONE]"
    return [json.loads(x) for x in lines[:-1]]


def test_completion(client, model):
    r = client.post("/v1/completions", json={"prompt": "hello world", "max_tokens": 12}).json()
    assert r["choices"][0] == {"index": 0, "text": expected(model, "hello world", 12), "finish_reason": "length"}
    assert r["usage"]["completion_tokens"] == 12


def test_streamed_pieces_add_up_to_the_same_text(client, model):
    chat = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 15}
    whole = client.post("/v1/chat/completions", json=chat).json()["choices"][0]["message"]["content"]
    got = events(client.post("/v1/chat/completions", json=chat | {"stream": True}))
    assert "".join(e["choices"][0]["delta"].get("content", "") for e in got) == whole
    assert whole == expected(model, "user:hi|assistant:", 15)
    assert got[-1]["choices"][0]["finish_reason"] == "length" and got[-1]["usage"]["completion_tokens"] == 15


def test_many_clients_at_once_each_get_their_own_answer(client, model):
    texts, out = [f"question number {i} " * (i + 1) for i in range(8)], {}

    def ask(t):
        out[t] = client.post("/v1/completions", json={"prompt": t, "max_tokens": 10}).json()["choices"][0]["text"]
    threads = [threading.Thread(target=ask, args=(t,)) for t in texts]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert out == {t: expected(model, t, 10) for t in texts}


def test_repeated_prompt_is_reported_as_cached(client):
    body = {"prompt": "the same long prompt again and again", "max_tokens": 2}
    client.post("/v1/completions", json=body)
    assert client.post("/v1/completions", json=body).json()["usage"]["prompt_tokens_details"]["cached_tokens"] == 32


@pytest.mark.parametrize("body,status", [
    ({"prompt": "x", "max_tokens": 500}, 400),          # does not fit
    ({"prompt": "", "max_tokens": 5}, 422),
    ({"prompt": "x", "n": 3}, 422),                     # not supported, so not silently ignored
    ({"prompt": "x", "stop": ["\n"]}, 422)])
def test_bad_requests_get_an_error(client, body, status):
    assert client.post("/v1/completions", json=body).status_code == status


def test_full_queue_answers_429(model):
    app = make(model, max_waiting=0)
    with TestClient(app) as c:
        app.state.worker.pending = 2
        assert c.post("/v1/completions", json={"prompt": "x"}).status_code == 429


def test_a_client_that_leaves_frees_its_slot(model):
    import asyncio
    app = make(model)
    worker = app.state.worker
    worker.start()

    async def leave():
        stream = worker.generate(Request([1, 2, 3], 190))
        await anext(stream)
        await stream.aclose()
    asyncio.run(leave())
    deadline = time.time() + 5
    while worker.engine.running and time.time() < deadline:
        time.sleep(0.01)
    assert not worker.engine.running and worker.pending == 0
    worker.stop()


def test_engine_crash_reaches_clients_and_the_health_check(model, monkeypatch):
    app = make(model)

    def boom():
        raise MemoryError("CUDA out of memory")
    monkeypatch.setattr(app.state.worker.engine, "step", boom)
    with TestClient(app) as c:
        assert c.get("/health").status_code == 200
        r = c.post("/v1/completions", json={"prompt": "x"})
        assert r.status_code == 500 and "out of memory" in r.json()["detail"]
        assert c.get("/health").status_code == 503


def test_metrics(client):
    client.post("/v1/completions", json={"prompt": "hello", "max_tokens": 7})
    text = client.get("/metrics").text
    assert 'slotserve_requests_total{finish_reason="length"} 1' in text
    assert "slotserve_output_tokens_total 7" in text
    assert "slotserve_time_to_first_token_seconds_count 1" in text
