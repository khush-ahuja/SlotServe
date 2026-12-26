"""OpenAI-style HTTP API on top of the engine.

The engine runs in one thread and owns the GPU. Web handlers never touch it: they put work on a queue
and read tokens back from their own asyncio queue.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import queue
import threading
import time
import uuid
from collections import Counter
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from .engine import Engine, Request

TTFT_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)


class Overloaded(Exception):
    pass


class Worker:
    """Runs the engine loop in a thread and passes tokens back to the event loop."""

    def __init__(self, engine: Engine, max_waiting: int = 256):
        self.engine, self.max_waiting = engine, max_waiting
        self.inbox: queue.Queue = queue.Queue()
        self.listeners: dict[Request, tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = {}
        self.finished: Counter = Counter()
        self.started: set[Request] = set()
        self.ttft = [0] * (len(TTFT_BUCKETS) + 1)
        self.ttft_sum = 0.0
        self.error: str | None = None
        self.stopping = False
        self.pending = 0                        # accepted and not finished; the event loop's own count
        self.thread = threading.Thread(target=self._loop, name="engine", daemon=True)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.stopping = True
        self.inbox.put(None)
        self.thread.join(timeout=10)

    async def generate(self, req: Request):
        """Yield new token ids as they appear. Closing the generator early cancels the request."""
        if self.error:
            raise RuntimeError(self.error)
        if self.pending >= self.max_waiting + self.engine.config.slots:
            raise Overloaded
        out: asyncio.Queue = asyncio.Queue()
        self.listeners[req] = (asyncio.get_running_loop(), out)
        self.pending += 1
        self.inbox.put(("submit", req))
        try:
            sent = 0
            while True:
                item = await out.get()
                if isinstance(item, Exception):
                    raise item
                count, done = item
                if count > sent:
                    yield req.output[sent:count]
                    sent = count
                if done:
                    return
        finally:
            self.pending -= 1
            self.listeners.pop(req, None)
            if not req.done:
                self.inbox.put(("abort", req))

    def _tell(self, req: Request, item) -> None:
        listener = self.listeners.get(req)
        if listener:
            loop, out = listener
            with contextlib.suppress(RuntimeError):  # the web server is already shutting down
                loop.call_soon_threadsafe(out.put_nowait, item)

    def _handle(self, msg) -> None:
        kind, req = msg
        if kind == "submit":
            try:
                self.engine.submit(req)
            except ValueError as e:
                self._tell(req, e)
        elif not req.done and (req.slot >= 0 or req in self.engine.waiting):
            self.engine.abort(req)
            self.finished["abort"] += 1
            self.started.discard(req)

    def _loop(self) -> None:
        try:
            while not self.stopping:
                # Sleep when idle; when busy, only pick up what has already arrived.
                if not self.engine.busy:
                    msg = self.inbox.get()
                    if msg:
                        self._handle(msg)
                while not self.inbox.empty():
                    msg = self.inbox.get()
                    if msg:
                        self._handle(msg)
                if not self.engine.busy:
                    continue
                for req in self.engine.step():
                    if req not in self.started:
                        self.started.add(req)
                        self._observe_ttft(req.token_times[0] - req.submitted)
                    if req.done:
                        self.finished[req.finish_reason] += 1
                        self.started.discard(req)
                    self._tell(req, (len(req.output), req.done))
        except Exception as e:  # out of memory, a CUDA error: don't leave clients hanging
            self.error = f"the engine stopped: {type(e).__name__}: {e}"
            for req in list(self.listeners):
                self._tell(req, RuntimeError(self.error))

    def _observe_ttft(self, seconds: float) -> None:
        self.ttft_sum += seconds
        self.ttft[next((i for i, b in enumerate(TTFT_BUCKETS) if seconds <= b), len(TTFT_BUCKETS))] += 1

    def metrics(self) -> str:
        e, s = self.engine, self.engine.stats
        lines = ["# TYPE slotserve_requests_total counter"]
        lines += [f'slotserve_requests_total{{finish_reason="{k}"}} {v}' for k, v in sorted(self.finished.items())]
        for name, kind, value in [
            ("prompt_tokens_computed_total", "counter", s.prefill_tokens),
            ("prompt_tokens_cached_total", "counter", e.prefix.hit_tokens if e.prefix else 0),
            ("output_tokens_total", "counter", s.output_tokens),
            ("draft_tokens_total", "counter", s.drafted),
            ("draft_tokens_accepted_total", "counter", s.accepted),
            ("requests_running", "gauge", len(e.running)),
            ("requests_waiting", "gauge", len(e.waiting)),
        ]:
            lines += [f"# TYPE slotserve_{name} {kind}", f"slotserve_{name} {value}"]
        lines.append("# TYPE slotserve_time_to_first_token_seconds histogram")
        total = 0
        for bound, count in zip([*TTFT_BUCKETS, "+Inf"], self.ttft, strict=True):
            total += count
            lines.append(f'slotserve_time_to_first_token_seconds_bucket{{le="{bound}"}} {total}')
        lines += [f"slotserve_time_to_first_token_seconds_sum {self.ttft_sum}",
                  f"slotserve_time_to_first_token_seconds_count {total}"]
        return "\n".join(lines) + "\n"


class Params(BaseModel):
    # An unknown parameter is an error, not something to ignore: a client that asks for `stop` or `n=3`
    # and silently doesn't get it is harder to debug than one that is told.
    model_config = ConfigDict(extra="forbid")
    model: str | None = None
    max_tokens: int = Field(128, ge=1)
    temperature: float = Field(0.0, ge=0)
    top_p: float = Field(1.0, gt=0, le=1)
    seed: int | None = None
    stream: bool = False


class CompletionParams(Params):
    prompt: str = Field(min_length=1)


class Message(BaseModel):
    role: str
    content: str


class ChatParams(Params):
    messages: list[Message] = Field(min_length=1)


def create_app(engine: Engine, tokenizer, model_name: str, stop_ids: frozenset[int], max_waiting: int = 256):
    """`tokenizer` needs encode(text), decode(ids, skip_special_tokens) and apply_chat_template(...)."""
    worker = Worker(engine, max_waiting)

    @asynccontextmanager
    async def lifespan(_):
        worker.start()
        yield
        worker.stop()

    app = FastAPI(title="SlotServe", lifespan=lifespan)
    app.state.worker = worker

    def text_of(ids: list[int]) -> str:
        return tokenizer.decode(ids, skip_special_tokens=True)

    async def pieces(req: Request):
        sent = ""
        async for _ in worker.generate(req):
            text = text_of(req.output)
            # A character can be split over several tokens; hold it back until it is whole.
            if text.endswith("\ufffd") and not req.done:
                continue
            if len(text) > len(sent):
                yield text[len(sent):]
                sent = text

    async def respond(p: Params, ids: list[int], kind: str):
        req = Request(ids, p.max_tokens, p.temperature, p.top_p, p.seed, stop_ids)
        chat = kind == "chat.completion"
        base = {"id": f"{'chatcmpl' if chat else 'cmpl'}-{uuid.uuid4().hex[:24]}", "created": int(time.time()),
                "model": model_name}
        stream = pieces(req)
        # Wait for the first piece before answering, so that errors get a proper status code.
        try:
            first = await anext(stream, None)
        except Overloaded:
            raise HTTPException(429, "too many requests are waiting") from None
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        except RuntimeError as e:
            raise HTTPException(500, str(e)) from None

        def usage():
            return {"prompt_tokens": len(ids), "completion_tokens": len(req.output),
                    "total_tokens": len(ids) + len(req.output),
                    "prompt_tokens_details": {"cached_tokens": req.cached_tokens}}

        if not p.stream:
            text = first or ""
            try:
                async for piece in stream:
                    text += piece
            except RuntimeError as e:
                raise HTTPException(500, str(e)) from None
            body = {"message": {"role": "assistant", "content": text}} if chat else {"text": text}
            return {**base, "object": kind, "usage": usage(),
                    "choices": [{"index": 0, **body, "finish_reason": req.finish_reason}]}

        def event(piece: str | None, **extra) -> str:
            delta = {} if piece is None else {"content": piece}
            body = {"delta": delta} if chat else {"text": piece or ""}
            choice = {"index": 0, **body, "finish_reason": None if piece is not None else req.finish_reason}
            return "data: " + json.dumps({**base, "object": f"{kind}.chunk" if chat else kind,
                                          "choices": [choice], **extra}) + "\n\n"

        async def events():
            try:
                if first is not None:
                    yield event(first)
                async for piece in stream:
                    yield event(piece)
                yield event(None, usage=usage())
            except RuntimeError as e:
                yield "data: " + json.dumps({"error": {"message": str(e)}}) + "\n\n"
            finally:
                await stream.aclose()  # the client may have gone away: free the slot
            yield "data: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    @app.post("/v1/completions")
    async def completions(p: CompletionParams):
        return await respond(p, tokenizer.encode(p.prompt), "text_completion")

    @app.post("/v1/chat/completions")
    async def chat(p: ChatParams):
        text = tokenizer.apply_chat_template([m.model_dump() for m in p.messages], tokenize=False,
                                             add_generation_prompt=True)
        return await respond(p, tokenizer.encode(text), "chat.completion")

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": model_name, "object": "model"}]}

    @app.get("/health")
    async def health():
        if worker.error:
            return JSONResponse({"status": "error", "detail": worker.error}, 503)
        return {"status": "ok"}

    @app.get("/metrics", response_class=PlainTextResponse)
    async def metrics():
        return worker.metrics()

    return app
