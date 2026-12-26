"""Prefix cache: requests that start with the same tokens share the work of reading them.

Prompts are cut into fixed-size blocks. A block's key is a hash of its tokens and the previous block's
key, so it only matches when everything in front of it matches too. That is what makes the stored keys
and values reusable: they depend on all earlier tokens and on absolute position.
"""
from __future__ import annotations

import hashlib
from array import array
from collections import OrderedDict

import torch

from .model import KVCache


class PrefixCache:
    def __init__(self, block: int = 32, max_blocks: int = 1024):
        self.block, self.max_blocks = block, max_blocks
        self.store: OrderedDict[bytes, tuple[torch.Tensor, torch.Tensor]] = OrderedDict()
        self.hit_tokens = self.seen_tokens = 0

    def keys(self, tokens: list[int], n_blocks: int) -> list[bytes]:
        out, key = [], b""
        for i in range(n_blocks):
            chunk = array("q", tokens[i * self.block:(i + 1) * self.block]).tobytes()
            # sha256 rather than hash(): a collision would hand one user's context to another
            key = hashlib.sha256(key + chunk).digest()
            out.append(key)
        return out

    def reusable(self, tokens: list[int]) -> list[bytes]:
        """Keys of the blocks this prompt could take from the cache.

        At least one token is always left to compute: its logits choose the first output token.
        """
        return self.keys(tokens, (len(tokens) - 1) // self.block)

    def _touch(self, keys: list[bytes]) -> None:
        # Last block first, so the start of a prefix is always newer than what follows it. Evicting a
        # start before its continuation would leave blocks that can never be reached again.
        for key in reversed(keys):
            self.store.move_to_end(key)

    def cached(self, keys: list[bytes]) -> int:
        """How many blocks from the start are stored."""
        return next((i for i, key in enumerate(keys) if key not in self.store), len(keys))

    def load(self, tokens: list[int], cache: KVCache, slot: int) -> int:
        """Copy the longest cached prefix into `slot`; return how many tokens it covers."""
        self.seen_tokens += len(tokens)
        keys = self.reusable(tokens)
        found = keys[:self.cached(keys)]
        if not found:
            return 0
        n = len(found) * self.block
        cache.k[:, slot, :, :n] = torch.cat([self.store[key][0] for key in found], dim=2)
        cache.v[:, slot, :, :n] = torch.cat([self.store[key][1] for key in found], dim=2)
        self._touch(found)
        self.hit_tokens += n
        return n

    def save(self, tokens: list[int], cache: KVCache, slot: int) -> None:
        """Store every full block of a prompt that has just been read into `slot`."""
        keys = self.keys(tokens, min(len(tokens) // self.block, self.max_blocks))
        for i, key in enumerate(keys):
            if key not in self.store:
                a, b = i * self.block, (i + 1) * self.block
                self.store[key] = (cache.k[:, slot, :, a:b].clone(), cache.v[:, slot, :, a:b].clone())
        self._touch(keys)
        while len(self.store) > self.max_blocks:
            self.store.popitem(last=False)
