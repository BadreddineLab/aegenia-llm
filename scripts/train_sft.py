import json
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from src.model import GPT, GPTConfig
from pathlib import Path

SFT_PATH = Path("data/processed/sft_data.jsonl")
CHECKPOINT = "checkpoints/best.pt"
DEVICE = "cuda"
BATCH_SIZE = 16
BLOCK_SIZE = 256
LR = 1e-4          # 6x plus bas que le pré-entraînement : on affine, on ne réapprend pas
STEPS = 3_000
PROMPT_TEMPLATE = "Instruction: {instruction}\nStory: {story}<|end|>"

def encode_example(tokenizer, record):
    """Encode prompt+response avec cibles DÉCALÉES : y[t] = plein[t+1],
    masquées (-100) sur tout le prompt."""
    prompt_ids = tokenizer.encode(record["prompt"]).ids
    full_ids = tokenizer.encode(
        record["prompt"] + "\n" + record["response"] + "<|end|>"
    ).ids
    x = full_ids[:-1]
    # y[t] doit être le token suivant ; on ne prédit qu'à partir de la
    # fin du prompt : le premier token prédit est le "\n" puis l'histoire
    y = [-100] * (len(prompt_ids) - 1) + full_ids[len(prompt_ids):]
    y = y[:BLOCK_SIZE]
    x = x[:BLOCK_SIZE]
    return x, y

def main():
    tokenizer = Tokenizer.from_file("tokenizer/tokenizer.json")
    ckpt = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=False)
    config = GPTConfig(**ckpt["config"])
    model = GPT(config).to(DEVICE)
    model.load_state_dict(ckpt["model_state"])

    records = [json.loads(l) for l in SFT_PATH.open(encoding="utf-8")]
    print(f"{len(records)} exemples SFT")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.1,
                                  betas=(0.9, 0.95), fused=True)
    model.train()
    for step in range(STEPS):
        batch_x, batch_y = [], []
        while len(batch_x) < BATCH_SIZE:
            rec = records[torch.randint(len(records), (1,)).item()]
            x, y = encode_example(tokenizer, rec)
            if len(x) > 10:  # ignore les exemples trop courts
                batch_x.append(torch.tensor(x))
                batch_y.append(torch.tensor(y))
        # Padding à droite avec 0 (pad_id)
        max_len = max(len(x) for x in batch_x)
        x = torch.zeros(BATCH_SIZE, max_len, dtype=torch.long)
        y = torch.full((BATCH_SIZE, max_len), -100, dtype=torch.long)
        for i, (bx, by) in enumerate(zip(batch_x, batch_y)):
            x[i, :len(bx)] = bx
            y[i, :len(by)] = by
        x, y = x.to(DEVICE), y.to(DEVICE)

        _, loss = model(x, targets=y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % 100 == 0:
            print(f"sft step {step:4d} | loss {loss.item():.4f}")

    torch.save({"model_state": model.state_dict(), "config": config.__dict__,
                "eval_loss": None, "sft": True},
               "checkpoints/sft.pt")
    print("SFT terminé -> checkpoints/sft.pt")

if __name__ == "__main__":
    main()