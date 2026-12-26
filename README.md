# SlotServe

[![tests](https://github.com/khush-ahuja/SlotServe/actions/workflows/tests.yml/badge.svg)](https://github.com/khush-ahuja/SlotServe/actions/workflows/tests.yml)

An LLM inference server built from PyTorch up: its own Qwen2 implementation, KV cache, scheduler and OpenAI-style API. It answers one question: **continuous batching, prefix caching and speculative decoding all promise faster serving, so what is each one worth on a real workload?** Every optimisation can be switched off on its own, and all of them must return exactly the same tokens as running each request alone.

For production, use [vLLM](https://github.com/vllm-project/vllm) or [SGLang](https://github.com/sgl-project/sglang). They support many models and GPUs and have custom kernels. SlotServe is small enough to read in one sitting (about 900 lines), which makes it a place to see how those systems work and to measure one idea at a time.

## Results

The full GPU benchmark has not been run yet. Its numbers, including the cases where an optimisation makes things slower, will be published here.

## How it works

```
HTTP request ─► queue ─► free slot? ─► copy cached prefix ─► read the rest of the prompt, in chunks
                             ▲                                              │
                             │                                              ▼
                        slot is free ◄── finished ◄── keep the correct ◄── write: one batched step for all slots
                                                      guesses, stream       (last token + guessed tokens per slot)
```

| Part | What it does | Detail that matters |
|---|---|---|
| [`model.py`](slotserve/model.py) | Qwen2 in plain PyTorch, loads Hugging Face weights | Logits are tested against `transformers`. Shared key/value heads are not copied once per query head, so attention reads the cache in place |
| [`engine.py`](slotserve/engine.py) | **Continuous batching:** requests join and leave between steps | Long prompts are read in chunks, so a new request doesn't freeze the ones already writing |
| [`prefix.py`](slotserve/prefix.py) | **Prefix cache:** prompts that start the same share the work | Blocks are keyed by a hash of everything before them, and the end of a prefix is evicted before its start |
| [`speculate.py`](slotserve/speculate.py) | **Speculative decoding** without a second model: guess by copying from earlier text | A guess is kept only if it equals the model's own choice, so it can cost time but never change the answer |
| [`server.py`](slotserve/server.py) | OpenAI-style completions and chat, streaming, Prometheus metrics | A client that disconnects frees its slot. A full queue answers 429. Unsupported parameters are an error, not ignored |

**One masking rule does most of the work.** A token may look at cache positions up to its own, and nothing else. That covers causality, requests of different lengths, padding, and leftovers from rejected guesses or the slot's previous request, because all of those sit at higher positions and are overwritten before anything can see them.

## Run it

```bash
pip install -e .
slotserve --model Qwen/Qwen2.5-0.5B-Instruct --prefix-blocks 512 --speculate 8

curl http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Name three uses of a KV cache."}], "max_tokens": 80, "stream": true}'
```

Any OpenAI client works by pointing `base_url` at `http://127.0.0.1:8000/v1`. Any Qwen2 or Qwen2.5 checkpoint without RoPE scaling loads, including fine-tunes merged into the base weights.

## How it is measured

- **Three workloads**, 128 requests each, from public datasets: `sql` (text-to-SQL, short answers that repeat table and column names), `assistant` (open questions behind one long shared system prompt), `chat` (no shared prompt, answers of very different lengths). They are chosen so that each optimisation meets work that suits it and work that doesn't.
- **Throughput:** all requests waiting at the start, 16 slots, three repeats in shuffled order, median and range.
- **Waiting time:** requests arrive at random moments at a set rate. Time to first token counts from when the request was due, so a server that falls behind can't hide its queue.
- **Baseline:** `transformers` `generate` on batches of the same size.
- **Same answers:** greedy output is compared with running each request alone. In 32-bit it is identical, and the tests enforce that for every combination of settings. On the GPU the model runs in 16-bit, where the size of a batch changes rounding and a near-tie can go the other way, so the share of identical outputs is reported.

Reproduce it on any CUDA GPU:

```bash
pip install -e . datasets
python bench/run.py --model Qwen/Qwen2.5-0.5B-Instruct --out results
```

## Tests

60 CPU tests on a tiny random model, no downloads: logits against `transformers`, every combination of the four switches against running alone, requests arriving mid-run, stop tokens inside an accepted guess, eviction order, disconnecting clients, an engine crash reaching both clients and the health check.

```bash
pip install -e ".[dev]" && pytest
```

## Limitations

- One GPU, one model family, fixed number of slots. Cache memory is reserved for the longest request in every slot; paged memory, as in vLLM, wastes much less.
- No custom kernels or compiled graphs, so absolute speed is well below vLLM. The comparison between the settings is the point, not the top number.
- Speculation covers greedy requests only. Sampled requests are served one token per step.
- Stop strings, several answers per request and log-probabilities are not supported.

## License

MIT
