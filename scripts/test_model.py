"""Sanity check du modèle : forward, loss, génération, VRAM."""
import torch
from src.model import GPT, GPTConfig, count_params

config = GPTConfig()
model = GPT(config).cuda()
print(f"Paramètres: {count_params(model):,}")

# Forward + loss
idx = torch.randint(0, config.vocab_size, (4, config.block_size), device="cuda")
logits, loss = model(idx, targets=idx)
print(f"Logits: {logits.shape}, Loss init: {loss.item():.4f}")
assert abs(loss.item() - torch.log(torch.tensor(config.vocab_size))) < 0.5
# Loss init ≈ ln(8192) ≈ 9.01 : le modèle prédirait au hasard

# Génération
out = model.generate(idx[:1, :10], max_new_tokens=50, temperature=0.8, top_k=50)
print(f"Génération: {out.shape}")

print(f"VRAM allouée: {torch.cuda.max_memory_allocated() / 1e9:.2f} Go")
print("ALL_CHECKS_OK")