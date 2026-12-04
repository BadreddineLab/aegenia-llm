"""Génère du texte avec le modèle entraîné aegenia-llm."""
import torch
from tokenizers import Tokenizer
from src.model import GPT, GPTConfig

CHECKPOINT = "checkpoints/sft.pt"
TOKENIZER_PATH = "tokenizer/tokenizer.json"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
END_TOKEN = None  # résolu au chargement


def load_model():
    ckpt = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=False)
    config = GPTConfig(**ckpt["config"])
    model = GPT(config).to(DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"Modèle chargé (eval loss {ckpt.get('eval_loss', 'n/a')})")
    return model, config

END_TOKEN = None  # résolu au chargement

def generate(model, config, tokenizer, prompt, max_new_tokens=400,
             temperature=0.7, top_k=50):
    global END_TOKEN
    if END_TOKEN is None:
        END_TOKEN = tokenizer.token_to_id("<|end|>")
    idx = torch.tensor([tokenizer.encode(prompt).ids], device=DEVICE)
    for _ in range(max_new_tokens):
        out = model.generate(idx, 1, temperature=temperature, top_k=top_k)
        next_id = out[0, -1].item()
        idx = out
        if next_id == END_TOKEN:
            break
    text = tokenizer.decode(idx[0].tolist())
    # Nettoyage des artefacts résiduels
    for artifact in ["Random sentence:", "<|end|>"]:
        text = text.replace(artifact, "").strip()
    return text

def main():
    model, config = load_model()
    tokenizer = Tokenizer.from_file(TOKENIZER_PATH)

    prompt = "Instruction: Write a story about a cat who makes a friend.\nStory:"
    print(f"\n--- Prompt: '{prompt}' ---")
    text = generate(model, config, tokenizer, prompt)
    print(text)

if __name__ == "__main__":
    main()