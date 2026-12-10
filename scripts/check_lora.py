"""Vérifie le pipeline LoRA avant un entraînement complet.

Usage : python scripts/check_lora.py [nom_ou_chemin_du_modele]
"""
import math
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import torch
from datasets import load_from_disk
from peft import LoraConfig, get_peft_model
from trl import SFTConfig, SFTTrainer

from src.config import ROOT_DIR
from src.model.load import load_model

# 1-3. Chargement : aucun poids sur "meta", un seul device
model, tokenizer = load_model(sys.argv[1] if len(sys.argv) > 1 else None)
meta = [n for n, p in model.named_parameters() if p.is_meta]
assert not meta, f"{len(meta)} poids sur 'meta' (offload disque) : {meta[:3]}"
devices = {str(p.device) for p in model.parameters()}
print(f"[1] Chargement OK  | devices={devices} | dtype={model.dtype} | meta=0")

model = get_peft_model(model, LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM",
))
lora = {n: p for n, p in model.named_parameters() if p.requires_grad}
assert lora and all("lora_" in n for n in lora), "Les paramètres entraînables ne sont pas tous LoRA"
print(f"[2] LoRA OK        | {sum(p.numel() for p in lora.values()):,} paramètres entraînables")

# 4-6. Forward + backward sur un vrai exemple
data = load_from_disk(ROOT_DIR / "data/processed/bitext_chat")
batch = tokenizer(data["train"][0]["text"], return_tensors="pt").to(model.device)
loss = model(**batch, labels=batch["input_ids"]).loss
loss.backward()
grads_B = [p.grad for n, p in lora.items() if "lora_B" in n]
assert all(g is not None and g.device == model.device for g in grads_B), "Gradient manquant ou mauvais device"
norm_B = math.sqrt(sum(g.float().norm() ** 2 for g in grads_B))
assert math.isfinite(loss.item()) and norm_B > 0, "Loss non finie ou gradients nuls"
print(f"[3] Forward/backward OK | loss={loss.item():.4f} | norme grad lora_B={norm_B:.4e} | device={model.device}")
model.zero_grad()

# 7-8. Un step de SFTTrainer (mêmes réglages que le notebook)
def to_prompt_completion(ex):
    return {"prompt": ex["messages"][:2], "completion": ex["messages"][2:]}

train = data["train"].select(range(8)).map(to_prompt_completion)
avant = {n: p.detach().clone() for n, p in lora.items()}
trainer = SFTTrainer(
    model=model,
    args=SFTConfig(
        output_dir=str(ROOT_DIR / "outputs/check_lora"), max_steps=1,
        per_device_train_batch_size=8, learning_rate=2e-4, max_length=512,
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        logging_steps=1, save_strategy="no", report_to="none",
    ),
    train_dataset=train,
    processing_class=tokenizer,
)
labels = next(iter(trainer.get_train_dataloader()))["labels"]
print(f"[4] Masque de loss | {(labels == -100).float().mean():.0%} des tokens ignorés (prompt + padding)")

trainer.train()
step_loss = trainer.state.log_history[0]["loss"]
modifies = [n for n, p in lora.items() if not torch.equal(p.detach(), avant[n])]
assert math.isfinite(step_loss), "Loss du step non finie"
assert modifies, "Aucun poids LoRA n'a changé après le step"
print(f"[5] 1 step OK      | loss={step_loss:.4f} | {len(modifies)}/{len(lora)} tenseurs LoRA modifiés")
print("\nTOUS LES TESTS SONT PASSÉS")
