import itertools
import random

import pytest
import torch

from slotserve import Engine, EngineConfig, Request


def prompts(seed, n=12):
    """Prompts of very different lengths, some sharing a long start, some repeating themselves."""
    rng = random.Random(seed)
    shared = [rng.randrange(97) for _ in range(40)]
    out = []
    for i in range(n):
        own = [rng.randrange(97) for _ in range(rng.randint(1, 45))]
        out.append(shared + own if i % 3 == 0 else own * 2 if i % 3 == 1 else own)
    return out


def alone(model, prompt, max_tokens):
    return Engine(model, EngineConfig(slots=1, max_len=200)).run([Request(prompt, max_tokens)])[0].output


@pytest.mark.parametrize("continuous,chunk,prefix,spec", list(itertools.product(
    [True, False], [5, 512], [0, 64], [0, 6])))
def test_every_combination_gives_the_same_tokens_as_running_alone(model, continuous, chunk, prefix, spec):
    ps = prompts(seed=chunk + prefix + spec)
    limits = [random.Random(i).randint(1, 40) for i in range(len(ps))]
    engine = Engine(model, EngineConfig(slots=4, max_len=200, continuous=continuous, prefill_chunk=chunk,
                                        prefix_blocks=prefix, prefix_block=8, speculate=spec))
    reqs = engine.run([Request(p, m) for p, m in zip(ps, limits, strict=True)])
    for p, m, r in zip(ps, limits, reqs, strict=True):
        assert r.output == alone(model, p, m)
        assert r.finish_reason == "length"
    assert (engine.stats.accepted > 0) == bool(spec)       # the feature under test really ran
    assert (engine.prefix is not None and engine.prefix.hit_tokens > 0) == bool(prefix)


def test_greedy_output_matches_transformers(pair):
    hf, model = pair
    for p in prompts(1, 6):
        want = hf.generate(torch.tensor([p]), max_new_tokens=30, do_sample=False, eos_token_id=None,
                           pad_token_id=0)[0, len(p):].tolist()
        assert alone(model, p, 30) == want


def test_requests_arriving_mid_run_change_nothing(model):
    ps = prompts(7)
    engine = Engine(model, EngineConfig(slots=3, max_len=200, prefix_blocks=32, prefix_block=8, speculate=4))
    reqs, rng = [Request(p, 25) for p in ps], random.Random(0)
    todo = list(reqs)
    while todo or engine.busy:
        if todo and rng.random() < 0.4:
            engine.submit(todo.pop(0))
        engine.step()
    assert [r.output for r in reqs] == [alone(model, p, 25) for p in ps]


def test_a_free_slot_is_refilled_at_once_only_when_continuous(model):
    def steps_until_third_starts(continuous):
        engine = Engine(model, EngineConfig(slots=2, max_len=200, continuous=continuous))
        third = Request([1, 2], 2)
        for r in (Request([1, 2], 30), Request([1, 2], 2), third):
            engine.submit(r)
        n = 0
        while not third.output:
            engine.step()
            n += 1
        return n
    assert steps_until_third_starts(True) == 2
    assert steps_until_third_starts(False) == 30


def test_a_long_prompt_does_not_stall_a_running_request(model):
    engine = Engine(model, EngineConfig(slots=2, max_len=200, prefill_chunk=10))
    first = engine.submit(Request([1, 2, 3], 50))
    engine.step()
    long = engine.submit(Request(list(range(90)), 5))
    before = len(first.output)
    for _ in range(8):
        engine.step()
    assert not long.output and len(first.output) == before + 8


def test_stop_token_ends_the_output_even_inside_an_accepted_guess(model):
    prompt = [5, 6, 7] * 10
    full = alone(model, prompt, 40)
    stop = full[-1]
    want = full[:full.index(stop) + 1]
    r = Engine(model, EngineConfig(slots=1, max_len=200, speculate=8)).run(
        [Request(prompt, 40, stop_ids=frozenset([stop]))])[0]
    assert r.output == want and r.finish_reason == "stop"


def test_sampling_depends_on_the_seed_and_not_on_the_company(model):
    def sample(seed, others):
        reqs = [Request([9, 8, 7], 20, temperature=1.0, top_p=0.9, seed=seed)]
        reqs += [Request(p, 20) for p in others]
        return Engine(model, EngineConfig(slots=8, max_len=200, speculate=4)).run(reqs)[0].output
    assert sample(3, []) == sample(3, prompts(2, 5))
    assert sample(3, []) != sample(4, [])


def test_top_p_never_picks_from_the_tail(model):
    logits = torch.log(torch.tensor([0.5, 0.3, 0.15, 0.05]))
    r = Request([1], temperature=1.0, top_p=0.7, rng=torch.Generator().manual_seed(0))
    picks = [Engine._sample(r, logits) for _ in range(500)]
    assert set(picks) == {0, 1}
    assert 0.55 < picks.count(0) / 500 < 0.70  # 0.5 / 0.8


def test_abort_frees_the_slot_and_leaves_others_alone(model):
    engine = Engine(model, EngineConfig(slots=2, max_len=200))
    a, b, c = (engine.submit(Request(p, 20)) for p in prompts(5, 3))
    engine.step()
    engine.abort(a)
    engine.abort(c)  # still waiting
    while engine.busy:
        engine.step()
    assert a.finish_reason == c.finish_reason == "abort" and not c.output
    assert b.output == alone(model, b.prompt, 20)


@pytest.mark.parametrize("bad", [
    Request([], 5), Request([1], 0), Request([1] * 190, 20), Request([1], 5, temperature=-1),
    Request([1], 5, top_p=0)])
def test_bad_requests_are_refused_up_front(model, bad):
    engine = Engine(model, EngineConfig(slots=1, max_len=200))
    with pytest.raises(ValueError):
        engine.submit(bad)
    assert not engine.busy


def test_a_request_may_fill_the_cache_to_the_last_position(model):
    prompt = list(range(60))
    reqs = Engine(model, EngineConfig(slots=2, max_len=100, speculate=8)).run(
        [Request(prompt, 40), Request([1], 3)])
    assert reqs[0].output == alone(model, prompt, 40)


def test_a_burst_with_the_same_start_reads_it_once(model):
    shared = [i % 97 for i in range(64)]
    ps = [[*shared, i, i + 1] for i in range(8)] + [[90, 91, 92]]
    engine = Engine(model, EngineConfig(slots=9, max_len=200, prefix_blocks=64, prefix_block=8, prefill_chunk=16))
    reqs = [engine.submit(Request(p, 10)) for p in ps]
    engine.step()
    assert reqs[8].output and reqs[1].slot < 0            # the unrelated one overtakes, the rest hold back
    while engine.busy:
        engine.step()
    assert engine.stats.prefill_tokens == 66 + 7 * 2 + 3
    assert [r.cached_tokens for r in reqs] == [0, *[64] * 7, 0]
    assert [r.output for r in reqs] == [alone(model, p, 10) for p in ps]


def test_nobody_waits_for_a_request_that_was_aborted(model):
    shared = [i % 97 for i in range(64)]
    engine = Engine(model, EngineConfig(slots=2, max_len=200, prefix_blocks=64, prefix_block=8, prefill_chunk=16))
    first, second = (engine.submit(Request([*shared, i], 5)) for i in (1, 2))
    engine.step()
    assert second.slot < 0
    engine.abort(first)
    while engine.busy:
        engine.step()
    assert second.output == alone(model, second.prompt, 5)


def test_guesses_get_longer_while_right_and_shorter_when_wrong(model, monkeypatch):
    prompt = [5, 6, 7] * 10
    truth = alone(model, prompt, 60)
    asked = []

    def half_right(tokens, k):
        """Right for the first 30 tokens of output, then right once and wrong after that."""
        at = len(tokens) - len(prompt)
        asked.append(k)
        guess = truth[at:at + k]
        return guess if at < 30 else [guess[0], *[(t + 1) % 97 for t in guess[1:]]]
    monkeypatch.setattr("slotserve.engine.draft", half_right)
    engine = Engine(model, EngineConfig(slots=1, max_len=200, speculate=8))
    assert engine.run([Request(prompt, 60)])[0].output == truth
    assert asked[:4] == [2, 4, 8, 8]
    assert set(asked[-6:-2]) == {2}                       # one right, so two are tried
    assert engine.stats.accepted < engine.stats.drafted


def test_nobody_waits_for_blocks_the_cache_has_no_room_to_keep(model):
    shared = [i % 97 for i in range(64)]
    engine = Engine(model, EngineConfig(slots=2, max_len=200, prefix_blocks=2, prefix_block=8))
    engine.submit(Request([*shared, 1], 40))
    second = engine.submit(Request([*shared, 2], 5))
    engine.step()
    engine.step()
    assert second.output                                  # as soon as the first has been read, not written
