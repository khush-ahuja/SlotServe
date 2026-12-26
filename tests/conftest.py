import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from slotserve import Config, Qwen2


@pytest.fixture(scope="session")
def pair():
    """A tiny random Qwen2 from transformers, and the same weights in our implementation."""
    torch.manual_seed(0)
    torch.set_num_threads(1)
    hf = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=97, hidden_size=64, intermediate_size=96, num_hidden_layers=3, num_attention_heads=8,
        num_key_value_heads=2, max_position_embeddings=512, tie_word_embeddings=True,
        rope_parameters={"rope_type": "default", "rope_theta": 1e6})).eval()
    ours = Qwen2.from_state_dict(Config.from_dict(hf.config.to_dict()), hf.state_dict())
    return hf, ours


@pytest.fixture(scope="session")
def model(pair):
    return pair[1]
