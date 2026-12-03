"""Télécharge TinyStories et exporte un sous-échantillon en texte brut."""
from datasets import load_dataset
from pathlib import Path

RAW_DIR = Path("data/raw")
N_STORIES = 100_000  # ~500 Mo de texte, suffisant pour l'étape 1

def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("roneneldan/TinyStories", split="train[:100000]")
    out = RAW_DIR / "tinystories_train.txt"
    with out.open("w", encoding="utf-8") as f:
        for story in ds["text"]:
            f.write(story.strip() + "\n<|endoftext|>\n")
    size_mb = out.stat().st_size / 1e6
    print(f"OK: {out} ({size_mb:.1f} Mo, {N_STORIES} histoires)")

if __name__ == "__main__":
    main()