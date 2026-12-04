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
    idx = torch.tensor([tokenizer.encode(prompt).ids], device=DEVICE)
    out = model.generate(idx, max_new_tokens, temperature=temperature, top_k=top_k)
    text = tokenizer.decode(out[0].tolist())
    # L'histoire s'arrête au premier marqueur de fin, quelle que soit
    # sa tokenisation (<|end|> est découpé en sous-tokens par le tokenizer)
    text = text.split("<|end|>")[0]
    # Nettoyage des artefacts résiduels du format d'entraînement
    for artifact in ["Random sentence:", "Summary:"]:
        if artifact in text.split("\nStory:")[-1][:30]:
            # artefact collé juste après "Story:" → on le retire
            lines = text.split("\n")
            text = "\n".join(l for l in lines if not l.startswith(artifact))
    return text.strip()

def main():
    model, config = load_model()
    tokenizer = Tokenizer.from_file(TOKENIZER_PATH)

    prompt = "Instruction: Write a story about a cat who makes a friend.\nStory:"
    print(f"\n--- Prompt: '{prompt}' ---")
    text = generate(model, config, tokenizer, prompt)
    print(text)

if __name__ == "__main__":
    main()