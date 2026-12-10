"""Chargement de la configuration YAML, partagé par tous les modules."""
from pathlib import Path

import yaml

# Racine du projet = dossier parent de src/
ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT_DIR / "configs" / "config.yaml"


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)
