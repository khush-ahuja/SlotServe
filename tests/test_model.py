import pytest
import torch

from slotserve import Config


def run(model, cache, tokens, start, rows=slice(0, 1)):
    t = torch.tensor([tokens])
    return model(t, torch.arange(start, start + len(tokens))[None], cache, rows, start + len(tokens))[0]


@torch.inference_mode()
def test_logits_match_transformers(pair):
    hf, ours = pair
    tokens = torch.randint(0, 97, (1, 60))
    got = run(ours, ours.new_cache(1, 80), tokens[0].tolist(), 0)
    torch.testing.assert_close(got, hf(tokens).logits[0], atol=1e-5, rtol=1e-4)


@torch.inference_mode()
def test_reading_in_pieces_equals_reading_at_once(model):
    tokens = torch.randint(0, 97, (50,)).tolist()
    whole = run(model, model.new_cache(1, 80), tokens, 0)
    cache = model.new_cache(1, 80)
    parts = [run(model, cache, tokens[a:b], a) for a, b in [(0, 7), (7, 8), (8, 33), (33, 50)]]
    torch.testing.assert_close(torch.cat(parts), whole, atol=1e-5, rtol=1e-4)


@torch.inference_mode()
def test_leftovers_at_higher_positions_are_invisible(model):
    tokens = torch.randint(0, 97, (20,)).tolist()
    cache = model.new_cache(1, 80)
    run(model, cache, torch.randint(0, 97, (70,)).tolist(), 0)  # an earlier, longer request
    dirty = run(model, cache, tokens, 0)
    torch.testing.assert_close(dirty, run(model, model.new_cache(1, 80), tokens, 0))


def test_refuses_checkpoints_it_would_get_wrong(pair):
    good = pair[0].config.to_dict()
    for bad in ({"model_type": "llama"}, {"use_sliding_window": True},
                {"rope_parameters": {"rope_type": "yarn", "rope_theta": 1e6}}):
        with pytest.raises(ValueError):
            Config.from_dict(good | bad)


def test_loads_a_checkpoint_folder(pair, tmp_path):
    from slotserve import Qwen2
    hf, ours = pair
    hf.save_pretrained(tmp_path)
    loaded = Qwen2.from_folder(tmp_path)
    assert loaded.cfg == ours.cfg
    for a, b in zip(loaded.parameters(), ours.parameters(), strict=True):
        assert torch.equal(a, b)
