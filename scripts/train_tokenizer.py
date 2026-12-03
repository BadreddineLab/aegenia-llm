"""Entraîne un tokenizer byte-level BPE et encode le corpus en uint16."""
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from tokenizers.processors import TemplateProcessing
from pathlib import Path
import numpy as np

CORPUS = Path("data/raw/tinystories_train.txt")
TOKENIZER_PATH = Path("tokenizer/tokenizer.json")
OUTPUT_PATH = Path("data/processed/tinystories_train.bin")
VOCAB_SIZE = 8192          # petit vocab = modèle plus léger, idéal pour débuter
EOS_ID = 2                 # id du token <|endoftext|>

def train_tokenizer() -> Tokenizer:
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=2,
        special_tokens=["<pad>", "<unk>", "<|endoftext|>"],
        show_progress=True,
    )
    tokenizer.train([str(CORPUS)], trainer)
    tokenizer.post_processor = TemplateProcessing(
        single="$A <|endoftext|>",
        pair="$A $B <|endoftext|>",
        special_tokens=[("<|endoftext|>", EOS_ID)],
    )
    TOKENIZER_PATH.parent.mkdir(exist_ok=True)
    tokenizer.save(str(TOKENIZER_PATH))
    return tokenizer

def encode_corpus(tokenizer: Tokenizer) -> None:
    ids = tokenizer.encode(CORPUS.read_text(encoding="utf-8")).ids
    arr = np.array(ids, dtype=np.uint16)  # uint16 suffit pour vocab <= 65535
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    arr.tofile(OUTPUT_PATH)
    print(f"OK: {OUTPUT_PATH} — {len(arr):,} tokens "
          f"({arr.nbytes / 1e6:.1f} Mo sur disque)")

if __name__ == "__main__":
    tok = train_tokenizer()
    encode_corpus(tok)
    sample = "Once upon a time, there was a tiny dragon."
    enc = tok.encode(sample)
    print("Round-trip OK:", tok.decode(enc.ids) == sample)