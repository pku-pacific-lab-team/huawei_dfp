"""Decode simulators used by the report's workload sweep."""
from .deepseek_model import run_deepseek_model
from .llama_model import run_llama_model


SIMULATORS = {"llama3_70b": run_llama_model, "deepseek_r1": run_deepseek_model}
