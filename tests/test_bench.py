import pytest

from bench.run import SYSTEMS, offline, online, pct


@pytest.fixture
def work():
    shared = list(range(70))
    return [{"prompt": shared + [i, i + 1] * 3, "max_tokens": 5 + i} for i in range(20)]


@pytest.mark.parametrize("name", SYSTEMS)
def test_every_system_does_the_same_work(model, work, name):
    r, out = offline(model, SYSTEMS[name], work, frozenset())
    assert [len(o) for o in out] == [w["max_tokens"] for w in work]
    assert r["output_tokens"] == sum(map(len, out))
    assert r["prompt_tokens_computed"] + r["prompt_tokens_cached"] == sum(len(w["prompt"]) for w in work)
    assert out == offline(model, SYSTEMS["one at a time"], work, frozenset())[1]


def test_waiting_is_counted_from_the_arrival_time(model, work):
    crowded = online(model, {"slots": 1}, work, frozenset(), rate=1e6, seed=0)
    roomy = online(model, {"slots": 16}, work, frozenset(), rate=1e6, seed=0)
    assert crowded["ttft_p95"] > roomy["ttft_p95"] > 0
    assert crowded["total_p50"] >= crowded["ttft_p50"]


def test_percentiles():
    assert pct([3, 1, 2], .5) == 2 and pct(list(range(100)), .95) == 95
