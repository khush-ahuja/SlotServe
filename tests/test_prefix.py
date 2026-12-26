import torch

from slotserve.prefix import PrefixCache
from slotserve.speculate import draft


class FakeCache:
    def __init__(self, slots=2, length=64):
        self.k, self.v = torch.zeros(1, slots, 1, length, 1), torch.zeros(1, slots, 1, length, 1)

    def fill(self, slot):
        self.k[0, slot, 0, :, 0] = torch.arange(self.k.shape[3])
        self.v[0, slot, 0, :, 0] = -torch.arange(self.k.shape[3])


def test_copies_the_shared_blocks_and_always_leaves_a_token_to_compute():
    p, c = PrefixCache(block=4), FakeCache()
    c.fill(0)
    prompt = list(range(12))
    assert p.load(prompt, c, 0) == 0
    p.save(prompt, c, 0)
    assert p.load(prompt, c, 1) == 8                      # not 12: one token must be left
    assert c.k[0, 1, 0, :9, 0].tolist() == [0, 1, 2, 3, 4, 5, 6, 7, 0]
    assert p.load(prompt[:5] + [99] * 10, c, 1) == 4      # only the first block is the same


def test_same_block_after_a_different_start_is_not_a_match():
    p, c = PrefixCache(block=4), FakeCache()
    p.save([1, 1, 1, 1, 7, 7, 7, 7], c, 0)
    assert p.load([2, 2, 2, 2, 7, 7, 7, 7, 0], c, 1) == 0
    assert p.load([7, 7, 7, 7, 0], c, 1) == 0


def test_eviction_removes_ends_before_starts():
    p, c = PrefixCache(block=4, max_blocks=3), FakeCache()
    old = list(range(12))
    p.save(old, c, 0)                                     # three blocks: full
    p.save([50, 51, 52, 53], c, 0)                        # one more: something has to go
    assert len(p.store) == 3
    assert p.load(old + [0], c, 1) == 8                   # the last block went, the start still works


def test_a_prompt_longer_than_the_whole_cache_keeps_its_start():
    p, c = PrefixCache(block=4, max_blocks=2), FakeCache()
    prompt = list(range(20))
    p.save(prompt, c, 0)
    assert len(p.store) == 2 and p.load(prompt, c, 1) == 8


def test_draft_copies_what_followed_the_latest_match():
    assert draft([1, 2, 3, 9, 9, 1, 2, 3, 4, 5, 1, 2, 3], 2) == [4, 5]
    assert draft([1, 2, 3, 4, 8, 2, 3], 4) == [4, 8, 2, 3]   # falls back to a two-token match
    assert draft([1, 2, 3, 4], 4) == []
    assert draft([1, 2, 1, 2], 0) == []
    assert draft([7, 7, 7, 7], 3) == [7, 7, 7]               # goes on copying past the end
    assert draft([8, 9, 8, 9, 8], 5) == [9, 8, 9, 8, 9]
