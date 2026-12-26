"""python -m slotserve --model Qwen/Qwen2.5-0.5B-Instruct"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .engine import Engine, EngineConfig
from .model import Qwen2


def fetch(model: str) -> Path:
    if Path(model).is_dir():
        return Path(model)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model, allow_patterns=["*.json", "*.safetensors", "merges.txt", "*.jinja"]))


def stop_ids(folder: Path) -> frozenset[int]:
    for name in ("generation_config.json", "config.json"):
        f = folder / name
        eos = json.loads(f.read_text()).get("eos_token_id") if f.exists() else None
        if eos is not None:
            return frozenset(eos if isinstance(eos, list) else [eos])
    return frozenset()


def main() -> None:
    p = argparse.ArgumentParser(prog="slotserve", description="Serve a Qwen2 model over an OpenAI-style API.")
    p.add_argument("--model", required=True, help="checkpoint folder or Hugging Face model id")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--slots", type=int, default=16, help="requests worked on at once")
    p.add_argument("--max-len", type=int, default=2048, help="longest prompt + output, in tokens")
    p.add_argument("--prefix-blocks", type=int, default=512, help="prefix cache size, 32 tokens each; 0 = off")
    p.add_argument("--speculate", type=int, default=0, help="most tokens guessed per step; 0 = off")
    p.add_argument("--max-waiting", type=int, default=256, help="queue length before answering 429")
    a = p.parse_args()

    import uvicorn
    from transformers import AutoTokenizer

    from .server import create_app

    folder = fetch(a.model)
    model = Qwen2.from_folder(folder, a.device, torch.float16 if a.device.startswith("cuda") else torch.float32)
    engine = Engine(model, EngineConfig(slots=a.slots, max_len=a.max_len, prefix_blocks=a.prefix_blocks,
                                        speculate=a.speculate))
    app = create_app(engine, AutoTokenizer.from_pretrained(folder), a.model, stop_ids(folder), a.max_waiting)
    uvicorn.run(app, host=a.host, port=a.port)


if __name__ == "__main__":
    main()
