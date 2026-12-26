"""Prompt-lookup drafting: guess the next tokens by copying from earlier in the same text.

No second model is needed. It pays off when the output repeats its input, as SQL does with table and
column names, and the engine checks every guess, so a wrong one costs time but never changes the output.
"""
from __future__ import annotations


def draft(tokens: list[int], k: int, max_ngram: int = 3, min_ngram: int = 2) -> list[int]:
    """Up to `k` tokens that followed the most recent earlier copy of the current ending."""
    if k <= 0:
        return []
    for n in range(max_ngram, min_ngram - 1, -1):
        if len(tokens) <= n:
            continue
        tail, first = tokens[-n:], tokens[-n]
        for i in range(len(tokens) - n - 1, -1, -1):
            if tokens[i] == first and tokens[i:i + n] == tail:
                return tokens[i + n:i + n + k]
    return []
