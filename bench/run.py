"""Measure what each serving optimisation is worth, one at a time.

python bench/run.py --model Qwen/Qwen2.5-0.5B-Instruct --out results
python bench/run.py --device cpu --requests 16 --slots 6 --repeats 1 --rates --out results_cpu  # slow, no GPU
"""
from __future__ import annotations

import argparse
import gc
import json
import platform
import random
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))
from bench.workloads import build  # noqa: E402
from slotserve import Engine, EngineConfig, Qwen2, Request  # noqa: E402
from slotserve.__main__ import fetch, stop_ids  # noqa: E402

SYSTEMS = {  # name -> settings; each of the last three adds to "continuous"
    "one at a time": {"slots": 1},
    "static batch": {"continuous": False},
    "continuous": {},
    "+ prefix cache": {"prefix_blocks": 1024},
    "+ speculation": {"speculate": 8},
    "+ both": {"prefix_blocks": 1024, "speculate": 8},
}


def requests(work: list[dict], stop: frozenset[int]) -> list[Request]:
    return [Request(w["prompt"], w["max_tokens"], stop_ids=stop) for w in work]


def sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def engine_for(model, settings: dict, slots: int) -> Engine:
    return Engine(model, EngineConfig(**{"slots": slots, "max_len": 1536} | settings))


def offline(model, settings, work, stop, slots: int) -> tuple[dict, list[list[int]]]:
    """Everything is waiting at the start: how fast does the queue empty?"""
    engine = engine_for(model, settings, slots)
    sync()
    t = time.perf_counter()
    done = engine.run(requests(work, stop))
    sync()
    secs = time.perf_counter() - t
    s = engine.stats
    return {"seconds": secs, "output_tokens": s.output_tokens, "tokens_per_s": s.output_tokens / secs,
            "requests_per_s": len(done) / secs, "prompt_tokens_computed": s.prefill_tokens,
            "prompt_tokens_cached": engine.prefix.hit_tokens if engine.prefix else 0,
            "drafted": s.drafted, "accepted": s.accepted, "decode_steps": s.decode_steps,
            "mean_batch": s.decode_rows / s.decode_steps}, [r.output for r in done]


def online(model, settings, work, stop, slots: int, rate: float, seed: int) -> dict:
    """Requests arrive at random moments, `rate` per second on average: how long do people wait?"""
    rng, at, arrivals = random.Random(seed), 0.0, []
    for _ in work:
        at += rng.expovariate(rate)
        arrivals.append(at)
    engine, reqs, i = engine_for(model, settings, slots), requests(work, stop), 0
    start = time.perf_counter()
    while i < len(reqs) or engine.busy:
        now = time.perf_counter() - start
        while i < len(reqs) and arrivals[i] <= now:
            engine.submit(reqs[i])
            i += 1
        if engine.busy:
            engine.step()
        else:
            time.sleep(max(0.0, arrivals[i] - now))
    # Counted from when the request was due, not from when the busy loop got round to accepting it.
    ttft = [r.token_times[0] - start - a for r, a in zip(reqs, arrivals, strict=True)]
    total = [r.token_times[-1] - start - a for r, a in zip(reqs, arrivals, strict=True)]
    gaps = [b - a for r in reqs for a, b in zip(r.token_times, r.token_times[1:], strict=False) if b > a]
    return {"rate": rate, "ttft_p50": pct(ttft, .5), "ttft_p95": pct(ttft, .95), "total_p50": pct(total, .5),
            "total_p95": pct(total, .95), "gap_p50": pct(gaps, .5), "gap_p95": pct(gaps, .95)}


def transformers_generate(hf, tok, work, stop, slots: int) -> tuple[dict, list[list[int]]]:
    """The usual baseline: model.generate on left-padded batches of the same size."""
    out, t = [], time.perf_counter()
    for i in range(0, len(work), slots):
        batch = work[i:i + slots]
        width = max(len(w["prompt"]) for w in batch)
        pad = [width - len(w["prompt"]) for w in batch]
        ids = torch.tensor([[tok.pad_token_id] * p + w["prompt"] for p, w in zip(pad, batch, strict=True)])
        mask = torch.tensor([[0] * p + [1] * (width - p) for p in pad])
        with torch.inference_mode():
            gen = hf.generate(ids.to(hf.device), attention_mask=mask.to(hf.device),
                              max_new_tokens=batch[0]["max_tokens"], do_sample=False, repetition_penalty=1.0,
                              eos_token_id=sorted(stop), pad_token_id=tok.pad_token_id)
        for row in gen[:, width:].tolist():
            end = next((j for j, x in enumerate(row) if x in stop), len(row) - 1)
            out.append(row[:end + 1])
    secs, n = time.perf_counter() - t, sum(map(len, out))
    return {"seconds": secs, "output_tokens": n, "tokens_per_s": n / secs, "requests_per_s": len(work) / secs}, out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--requests", type=int, default=128)
    p.add_argument("--slots", type=int, default=16)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--rates", type=float, nargs="*", default=[2, 4, 8, 16])
    p.add_argument("--out", default="results")
    a = p.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    folder = fetch(a.model)
    tok, stop = AutoTokenizer.from_pretrained(folder), stop_ids(folder)
    work = build(tok, a.requests)
    gpu = a.device.startswith("cuda")
    dtype = torch.float16 if gpu else torch.float32
    model = Qwen2.from_folder(folder, a.device, dtype)
    offline(model, {}, work["sql"][:a.requests][:32], stop, a.slots)  # warm-up, not recorded

    device = torch.cuda.get_device_name(0) if gpu else f"CPU, {torch.get_num_threads()} threads"
    result = {"model": a.model, "device": device, "dtype": str(dtype).removeprefix("torch."),
              "torch": torch.__version__, "python": platform.python_version(), "slots": a.slots, "requests": a.requests,
              "repeats": a.repeats,
              "prompt_tokens": {k: sum(len(w["prompt"]) for w in v) for k, v in work.items()},
              "offline": {}, "online": {}}
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    outputs: dict[str, dict[str, list]] = {k: {} for k in work}
    runs: dict[tuple, list[dict]] = {}
    def save() -> None:
        for (w, s), rs in runs.items():
            speed = [r["tokens_per_s"] for r in rs]
            same = [x == y for x, y in zip(outputs[w][s], outputs[w]["one at a time"], strict=True)]
            mid = sorted(rs, key=lambda r: r["tokens_per_s"])[len(rs) // 2]
            result["offline"].setdefault(w, {})[s] = mid | {
                "tokens_per_s": statistics.median(speed), "tokens_per_s_range": [min(speed), max(speed)],
                "same_output_as_alone": sum(same) / len(same)}
        (out_dir / "summary.json").write_text(json.dumps(result, indent=1))

    for rep in range(a.repeats):
        order = [(w, s) for w in work for s in SYSTEMS]
        random.Random(rep).shuffle(order)  # so that a GPU warming up or slowing down doesn't favour one system
        for w, s in order:
            r, out = offline(model, SYSTEMS[s], work[w], stop, a.slots)
            runs.setdefault((w, s), []).append(r)
            outputs[w][s] = out
            print(f"[{rep}] {w:10} {s:16} {r['tokens_per_s']:7.0f} tok/s", flush=True)
    for rate in a.rates:
        for s in ("static batch", "continuous", "+ both"):
            r = online(model, SYSTEMS[s], work["assistant"], stop, a.slots, rate, seed=1)
            result["online"].setdefault(s, []).append(r)
            print(f"{rate}/s {s:16} first token p50 {r['ttft_p50']:.2f}s p95 {r['ttft_p95']:.2f}s", flush=True)
    if gpu:
        result["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
    save()  # keep these even if the baseline below fails

    del model
    gc.collect()
    torch.cuda.empty_cache()
    hf = AutoModelForCausalLM.from_pretrained(folder, dtype=dtype).to(a.device).eval()
    transformers_generate(hf, tok, work["sql"][:16], stop, a.slots)
    for rep in range(a.repeats):
        for w in work:
            r, outputs[w]["transformers generate"] = transformers_generate(hf, tok, work[w], stop, a.slots)
            runs.setdefault((w, "transformers generate"), []).append(r)
            print(f"[{rep}] {w:10} transformers     {r['tokens_per_s']:7.0f} tok/s", flush=True)

    save()
    print(json.dumps(result["offline"], indent=1))


if __name__ == "__main__":
    main()
