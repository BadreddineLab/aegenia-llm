"""Génère du texte avec le modèle entraîné aegenia-llm."""
import torch
from tokenizers import Tokenizer
from src.model import GPT, GPTConfig

CHECKPOINT = "checkpoints/sft.pt"
TOKENIZER_PATH = "tokenizer/tokenizer.json"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def load_model():
    ckpt = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=False)
    config = GPTConfig(**ckpt["config"])
    model = GPT(config).to(DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"Modèle chargé (eval loss {ckpt.get('eval_loss', 'n/a')})")
    return model, config

def generate(model, config, tokenizer, prompt, max_new_tokens=400,
             temperature=0.7, top_k=50):
    # Encode le prompt ; s'il est vide, on démarre avec le token EOS
    if prompt:
        idx = torch.tensor([tokenizer.encode(prompt).ids], device=DEVICE)
    else:
        idx = torch.tensor([[2]], device=DEVICE)  # EOS_ID = 2
    out = model.generate(idx, max_new_tokens, temperature=temperature, top_k=top_k)
    return tokenizer.decode(out[0].tolist())

def main():
    model, config = load_model()
    tokenizer = Tokenizer.from_file(TOKENIZER_PATH)

    prompt = "Instruction: Write a story about a cat who makes a friend.\nStory:"
    print(f"\n--- Prompt: '{prompt}' ---")
    text = generate(model, config, tokenizer, prompt)
    print(text)

if __name__ == "__main__":
    main()