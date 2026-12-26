"""The scheduler: decides, step by step, which requests the GPU works on.

One step does two things: read some more prompt for requests that have just been admitted, then produce
the next token(s) for every request that is already writing. Requests join and leave between steps, so
a short answer never waits for a long one in the same batch.

Every optimisation can be switched off on its own, which is how the benchmark measures what each is worth.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

import torch

from .model import Qwen2
from .prefix import PrefixCache
from .speculate import draft


@dataclass
class EngineConfig:
    slots: int = 16                 # requests worked on at once
    max_len: int = 2048             # longest prompt + output, in tokens
    continuous: bool = True         # refill a slot as soon as it is free; False waits for the whole batch
    prefill_chunk: int = 512        # most prompt tokens per request per step, so long prompts don't stall others
    prefix_blocks: int = 0          # prefix cache size in blocks; 0 turns it off
    prefix_block: int = 32          # tokens per block
    speculate: int = 0              # most tokens guessed per step; 0 turns it off


@dataclass(eq=False)
class Request:
    prompt: list[int]
    max_tokens: int = 128
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int | None = None
    stop_ids: frozenset[int] = frozenset()

    # filled in by the engine
    output: list[int] = field(default_factory=list)
    finish_reason: str | None = None        # "stop", "length", "abort" or "error"
    cached_tokens: int = 0                  # prompt tokens that came from the prefix cache
    submitted: float = 0.0
    token_times: list[float] = field(default_factory=list)
    slot: int = -1
    read: int = 0                           # prompt tokens already in the KV cache
    blocks: list[bytes] = field(default_factory=list)   # prefix-cache keys of the prompt
    guess: int = 2                          # tokens to guess next step; follows how well guessing works
    rng: torch.Generator | None = None

    @property
    def done(self) -> bool:
        return self.finish_reason is not None

    @property
    def writing(self) -> bool:
        return self.slot >= 0 and self.read == len(self.prompt)


@dataclass
class Stats:
    steps: int = 0
    prefill_tokens: int = 0
    decode_steps: int = 0
    decode_rows: int = 0            # requests advanced, summed over decode steps
    output_tokens: int = 0
    drafted: int = 0
    accepted: int = 0


class Engine:
    def __init__(self, model: Qwen2, config: EngineConfig | None = None):
        self.model, self.config = model, config or EngineConfig()
        c = self.config
        if c.slots < 1 or c.prefill_chunk < 1 or c.max_len < 2 or c.speculate < 0:
            raise ValueError(f"invalid engine config: {c}")
        self.cache = model.new_cache(c.slots, c.max_len)
        self.prefix = PrefixCache(c.prefix_block, c.prefix_blocks) if c.prefix_blocks else None
        self.waiting: deque[Request] = deque()
        self.running: dict[int, Request] = {}
        self.stats = Stats()

    # ---- public API ----

    def submit(self, req: Request) -> Request:
        c = self.config
        if not req.prompt:
            raise ValueError("the prompt is empty")
        if req.max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        if len(req.prompt) + req.max_tokens > c.max_len:
            raise ValueError(f"prompt ({len(req.prompt)}) + max_tokens ({req.max_tokens}) is over the "
                             f"{c.max_len}-token limit")
        if req.temperature < 0 or not 0 < req.top_p <= 1:
            raise ValueError("temperature must be >= 0 and top_p in (0, 1]")
        if req.temperature > 0:
            req.rng = torch.Generator()
            req.rng.manual_seed(req.seed) if req.seed is not None else req.rng.seed()
        if self.prefix:
            req.blocks = self.prefix.reusable(req.prompt)
        req.submitted = time.perf_counter()
        self.waiting.append(req)
        return req

    def abort(self, req: Request, reason: str = "abort") -> None:
        if req.done:
            return
        if req.slot >= 0:
            self._finish(req, reason)
        else:
            self.waiting.remove(req)
            req.finish_reason = reason

    @property
    def busy(self) -> bool:
        return bool(self.waiting or self.running)

    def run(self, requests: list[Request]) -> list[Request]:
        for r in requests:
            self.submit(r)
        while self.busy:
            self.step()
        return requests

    @torch.inference_mode()
    def step(self) -> list[Request]:
        """Advance the batch once. Returns the requests that got at least one new token."""
        self.stats.steps += 1
        self._admit()
        moved = self._prefill() + self._decode()
        return list(dict.fromkeys(moved))

    # ---- scheduling ----

    def _admit(self) -> None:
        if not self.config.continuous and self.running:
            return
        free = [s for s in range(self.config.slots) if s not in self.running]
        for slot in free:  # lowest first, which keeps the working slots together
            req = next((r for r in self.waiting if not self._better_to_wait(r)), None)
            if req is None:
                return
            self.waiting.remove(req)
            req.slot, self.running[slot] = slot, req
            if self.prefix:
                req.read = req.cached_tokens = self.prefix.load(req.prompt, self.cache, slot)

    def _better_to_wait(self, req: Request) -> bool:
        """True while another request is reading a start that `req` shares and the cache doesn't have yet.

        Without this, a burst of requests with the same long system prompt all miss the cache, because they
        are admitted together before any of them has stored it. The wait ends when that prompt has been read.
        """
        if not self.prefix or not self.config.continuous:
            return False
        have = self.prefix.cached(req.blocks)
        return any(not r.writing and r.blocks[:have + 1] == req.blocks[:have + 1]
                   for r in self.running.values() if len(req.blocks) > have)

    def _prefill(self) -> list[Request]:
        reqs = [r for r in self.running.values() if not r.writing]
        if not reqs:
            return []
        parts = [r.prompt[r.read:r.read + self.config.prefill_chunk] for r in reqs]
        width = max(map(len, parts))
        tokens = [p + [0] * (width - len(p)) for p in parts]
        pos = [[*range(r.read, r.read + len(p)), *[self.cache.scratch] * (width - len(p))]
               for r, p in zip(reqs, parts, strict=True)]
        logits = self._forward(tokens, pos, self._tensor([r.slot for r in reqs]),
                               upto=max(r.read + len(p) for r, p in zip(reqs, parts, strict=True)),
                               last=self._tensor([len(p) - 1 for p in parts]))
        self.stats.prefill_tokens += sum(map(len, parts))
        greedy, now, ready = logits[:, 0].argmax(-1).tolist(), time.perf_counter(), []
        for i, (r, p) in enumerate(zip(reqs, parts, strict=True)):
            r.read += len(p)
            if r.writing:
                if self.prefix:
                    self.prefix.save(r.prompt, self.cache, r.slot)
                self._emit(r, [greedy[i] if r.temperature == 0 else self._sample(r, logits[i, 0])], now)
                ready.append(r)
        return ready

    def _decode(self) -> list[Request]:
        reqs = [r for r in self.running.values() if r.writing]
        if not reqs:
            return []
        drafts = {r.slot: draft(r.prompt + r.output, self._draft_room(r)) for r in reqs}
        width = 1 + max(map(len, drafts.values()))
        n = max(r.slot for r in reqs) + 1
        tokens = [[0] * width for _ in range(n)]
        pos = [[self.cache.scratch] * width for _ in range(n)]
        upto = 0
        for r in reqs:
            row = [r.output[-1], *drafts[r.slot]]
            at = len(r.prompt) + len(r.output) - 1
            tokens[r.slot][:len(row)] = row
            pos[r.slot][:len(row)] = range(at, at + len(row))
            upto = max(upto, at + len(row))
        logits = self._forward(tokens, pos, slice(0, n), upto)
        self.stats.decode_steps += 1
        self.stats.decode_rows += len(reqs)
        greedy, now = logits.argmax(-1).tolist(), time.perf_counter()
        for r in reqs:
            if r.temperature > 0:
                new = [self._sample(r, logits[r.slot, 0])]
            else:
                # greedy[i] is the model's own choice after token i, so a guess is right exactly when it
                # equals that choice. The first wrong guess is replaced by the choice itself.
                guess, choice = drafts[r.slot], greedy[r.slot]
                ok = 0
                while ok < len(guess) and guess[ok] == choice[ok]:
                    ok += 1
                new = choice[:ok + 1]
                if guess:  # all right: be bolder. Otherwise: one more than what worked.
                    r.guess = min(r.guess * 2, self.config.speculate) if ok == len(guess) else ok + 1
                self.stats.drafted += len(guess)
                self.stats.accepted += ok
            self._emit(r, new, now)
        return reqs

    # ---- helpers ----

    def _draft_room(self, r: Request) -> int:
        if r.temperature > 0:  # sampled requests take one token per step, so a guess would be wasted work
            return 0
        # A step is as wide as its longest guess, and every row pays for that width, so a request whose
        # guesses keep failing must not go on asking for eight tokens.
        return min(self.config.speculate, r.guess, r.max_tokens - len(r.output) - 1)

    def _tensor(self, x) -> torch.Tensor:
        return torch.tensor(x, device=self.model.device)

    def _forward(self, tokens, pos, rows, upto, last=None) -> torch.Tensor:
        return self.model(self._tensor(tokens), self._tensor(pos), self.cache, rows, upto, last)

    @staticmethod
    def _sample(r: Request, logits: torch.Tensor) -> int:
        probs = torch.softmax(logits.float().cpu() / r.temperature, -1)
        if r.top_p < 1:
            p, idx = probs.sort(descending=True)
            p[p.cumsum(0) - p >= r.top_p] = 0  # keep the smallest set that reaches top_p
            return int(idx[torch.multinomial(p, 1, generator=r.rng)])
        return int(torch.multinomial(probs, 1, generator=r.rng))

    def _emit(self, r: Request, new: list[int], now: float) -> None:
        for t in new:
            r.output.append(t)
            r.token_times.append(now)
            self.stats.output_tokens += 1
            if t in r.stop_ids:
                return self._finish(r, "stop")
            if len(r.output) >= r.max_tokens:
                return self._finish(r, "length")

    def _finish(self, r: Request, reason: str) -> None:
        r.finish_reason = reason
        del self.running[r.slot]
        r.slot = -1
