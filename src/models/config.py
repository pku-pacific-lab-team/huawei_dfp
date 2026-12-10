"""Model structure and runtime Decode request dimensions."""
from dataclasses import dataclass
from math import isfinite
import json
from pathlib import Path


CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs" / "models"
DEFAULT_INITIAL_KV = {"llama3_70b": 4096, "deepseek_r1": 131072}
MODEL_FIELDS = {
    "llama3_70b": {
        "hidden_size", "intermediate_size", "max_position_embeddings", "num_attention_heads",
        "num_hidden_layers", "num_key_value_heads", "rms_norm_eps", "tie_word_embeddings",
        "vocab_size",
    },
    "deepseek_r1": {
        "first_k_dense_replace", "hidden_size", "intermediate_size", "kv_lora_rank",
        "max_position_embeddings", "moe_intermediate_size", "moe_layer_freq", "n_group",
        "n_routed_experts", "n_shared_experts", "num_attention_heads", "num_experts_per_tok",
        "num_hidden_layers", "q_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim",
        "rms_norm_eps", "rope_scaling", "routed_scaling_factor", "topk_group",
        "v_head_dim", "vocab_size",
    },
}


def load_model(name):
    if name not in MODEL_FIELDS:
        raise ValueError(f"Unknown model: {name}")
    config = json.loads((CONFIG_DIR / f"{name}.json").read_bytes())
    if set(config) != set(MODEL_FIELDS[name]):
        raise ValueError(f"Unexpected model parameters for {name}")
    for key, value in config.items():
        if key == "tie_word_embeddings":
            valid = type(value) is bool
        elif key == "rope_scaling":
            valid = (isinstance(value, dict) and set(value) == {"factor", "mscale_all_dim"}
                     and all(type(x) in (float, int) and isfinite(x) and x >= 0 for x in value.values())
                     and value["factor"] >= 1)
        elif key in ("rms_norm_eps", "routed_scaling_factor"):
            valid = type(value) in (float, int) and isfinite(value) and value > 0
        else:
            valid = type(value) is int and value >= (0 if key == "first_k_dense_replace" else 1)
        if not valid:
            raise ValueError(f"{name}.{key}: invalid value {value!r}")
    return config


def model_source(name):
    return {"config": f"configs/models/{name}.json"}


@dataclass(frozen=True)
class DecodeRequest:
    batch: int
    sequence_length: int
    decode_steps: int

    @classmethod
    def for_model(cls, model, batch, sequence_length, decode_steps):
        initial = DEFAULT_INITIAL_KV[model] if sequence_length is None else sequence_length
        return cls(batch, initial, decode_steps)

    def __post_init__(self):
        for name in ("batch", "sequence_length", "decode_steps"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")

    def effective_lengths(self, config):
        end = self.sequence_length + self.decode_steps
        if end > config["max_position_embeddings"]:
            raise ValueError("Final Decode length exceeds the model context limit")
        return range(self.sequence_length + 1, end + 1)
