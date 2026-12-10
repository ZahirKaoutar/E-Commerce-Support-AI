"""Chargement du modèle et du tokenizer Qwen."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.config import load_config


def load_model(name: str | None = None):
    name = name or load_config()["model"]["name"]
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(
        name,
        dtype=torch.bfloat16,  # 2 octets / paramètre au lieu de 4
        device_map="auto",     # GPU si disponible, sinon CPU
    )
    return model, tokenizer
