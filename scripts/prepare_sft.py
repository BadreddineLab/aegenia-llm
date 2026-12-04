"""Reconstruit les exemples de TinyStoriesInstruct (flux de fragments)
et les formate en paires prompt/réponse pour le SFT."""
import re
import json
from pathlib import Path

from datasets import load_dataset

SFT_PATH = Path("data/processed/sft_data.jsonl")
N_ROWS = 400_000
TARGET_EXAMPLES = 20_000
MIN_STORY_LEN = 100

META_RE = re.compile(
    r"^(Words:.*|Features:.*|Dialogue:.*|Moral:.*|Keywords:.*)\n?", re.MULTILINE
)


def clean_story(story: str) -> str:
    """Retire les lignes de métadonnées (Words:, Features:, etc.)
    collées au début ou à l'intérieur de l'histoire."""
    return META_RE.sub("", story).strip()


def main():
    ds = load_dataset("roneneldan/TinyStoriesInstruct", split="train")
    print(f"Dataset chargé: {len(ds):,} lignes brutes (on en parcourt {N_ROWS:,})")

    # Phase 1 : regrouper les fragments en exemples complets
    examples = []
    current = []
    in_story = False

    for i in range(N_ROWS):
        line = ds[i]["text"]

        starts_new = (
            line.startswith("Features:")
            or line.startswith("Words:")
            or line.startswith("Summary:")
            or line.startswith("Instructions:")
        )
        if starts_new and in_story and any(current):
            examples.append("\n".join(current))
            current = []
            in_story = False
            if len(examples) >= TARGET_EXAMPLES * 2:
                break

        if line.startswith("Story:"):
            in_story = True
            rest = line[len("Story:"):].strip()
            if rest:
                current.append(rest)
            continue

        current.append(line)

    if current and any(current):
        examples.append("\n".join(current))
    print(f"Exemples reconstruits: {len(examples):,}")

    # Phase 2 : extraire (instruction, histoire) — l'histoire suit le Summary
    SFT_PATH.parent.mkdir(parents=True, exist_ok=True)
    n_written, n_skipped = 0, 0
    with SFT_PATH.open("w", encoding="utf-8") as f:
        for ex in examples:
            summary, story = None, None
            lines = ex.split("\n")
            for j, line in enumerate(lines):
                if line.startswith("Summary:"):
                    summary = line[len("Summary:"):].strip()
                    story = clean_story("\n".join(lines[j + 1:]))
                    break
                elif line.startswith("Instructions:"):
                    summary = line[len("Instructions:"):].strip()
                    story = clean_story("\n".join(lines[j + 1:]))
                    break
            if not summary or not story or len(story) < MIN_STORY_LEN:
                n_skipped += 1
                continue
            record = {
                "prompt": f"Instruction: Write a story based on this summary: {summary}\nStory:",
                "response": story,
            }
            f.write(json.dumps(record) + "\n")
            n_written += 1

    print(f"OK: {SFT_PATH}")
    print(f"  écrits : {n_written:,}")
    print(f"  ignorés: {n_skipped:,}")


if __name__ == "__main__":
    main()