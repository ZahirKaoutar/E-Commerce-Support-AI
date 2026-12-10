"""Chargement du modèle et du tokenizer Qwen."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.config import load_config

def load_model(name: str | None = None):
    name = name or load_config()["model"]["name"]

    tokenizer = AutoTokenizer.from_pretrained(name)

    model = AutoModelForCausalLM.from_pretrained(
        name,
        torch_dtype=torch.float16,
        device_map={"": 0},
    )

    return model, tokenizer
