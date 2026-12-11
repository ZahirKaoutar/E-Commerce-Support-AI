"""Chargement du modèle et du tokenizer Qwen."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.config import load_config


def load_model(name: str | None = None, quantization_config=None):
    name = name or load_config()["model"]["name"]
    tokenizer = AutoTokenizer.from_pretrained(name)

    if torch.cuda.is_available():
        # Tout le modèle sur le GPU 0 : aucun poids déchargé sur "meta"/disque -> backward possible.
        # bf16 (RTX 30xx/40xx, A100...) = même plage de valeurs que fp32, pas d'overflow comme en fp16.
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
        device_map = {"": 0}
    else:
        # CPU : inférence seulement (étape 2). "auto" peut décharger des poids sur le disque
        # (tenseurs "meta") quand la RAM manque -> l'entraînement est alors impossible.
        dtype, device_map = torch.bfloat16, "auto"

    # quantization_config : BitsAndBytesConfig pour QLoRA (étape 4), None = modèle complet
    model = AutoModelForCausalLM.from_pretrained(
        name, dtype=dtype, device_map=device_map, quantization_config=quantization_config
    )
    return model, tokenizer
