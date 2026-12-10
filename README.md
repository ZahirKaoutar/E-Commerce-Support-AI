# E-Commerce Support AI

Chatbot de service client basé sur **Qwen2.5-1.5B-Instruct**, fine-tuné avec **LoRA** et **QLoRA**
sur le dataset **Bitext Customer Support**, puis servi avec **vLLM**.

## Architecture du projet

```
E-Commerce-Support-AI/
├── configs/config.yaml     # tous les paramètres (données, modèle, LoRA, entraînement)
├── data/
│   ├── raw/                # dataset brut téléchargé (non versionné)
│   └── processed/          # train / validation / test prêts (non versionné)
├── notebooks/              # exploration + explications, une par étape
│   ├── 01_exploration_preprocessing.ipynb
│   ├── 02_transformers_llm.ipynb
│   ├── 03_lora_finetuning.ipynb
│   ├── 04_qlora_evaluation.ipynb
│   └── 05_vllm_inference.ipynb
├── src/                    # code réutilisable (importé par notebooks et scripts)
│   ├── config.py
│   ├── data/               # chargement, nettoyage, formatage chat, split
│   ├── model/              # chargement du modèle, configs LoRA / QLoRA
│   ├── training/           # SFTTrainer + early stopping
│   ├── evaluation/         # BLEU, ROUGE, BERTScore, éval humaine
│   └── inference/          # serveur vLLM + client API
├── scripts/                # points d'entrée CLI (prepare_data.py, train_lora.py, ...)
├── outputs/                # adaptateurs, checkpoints, logs (non versionné)
├── reports/figures/        # graphiques et résultats pour la présentation
└── tests/                  # tests unitaires
```

**Principe :** les notebooks servent à *explorer et expliquer* ; la logique vit dans `src/`
pour être testable et réutilisable par les scripts d'entraînement.

## Installation (local, étape 1)

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install datasets transformers pandas matplotlib seaborn pyyaml jupyter
```

Les étapes 3 à 5 nécessitent un GPU (Google Colab / Kaggle).

## Avancement

- [x] Étape 1 — Exploration & preprocessing NLP
- [ ] Étape 2 — Transformers & préparation du LLM
- [ ] Étape 3 — Fine-tuning LoRA
- [ ] Étape 4 — QLoRA & évaluation comparative
- [ ] Étape 5 — Inférence vLLM
