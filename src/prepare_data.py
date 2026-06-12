"""Prepare a 10K+ financial sentiment dataset for instruction fine-tuning.

Combines three public datasets from the Hugging Face Hub:
  - Financial PhraseBank (sentences_allagree)        ~2.3K
  - Twitter Financial News Sentiment                 ~11.9K
  - FiQA Sentiment (continuous scores, bucketed)     ~1.1K

Outputs train/val/test JSONL in instruction format under data/.
"""

import argparse
import json
import random
from pathlib import Path

from datasets import load_dataset

LABELS = ["negative", "neutral", "positive"]
PROMPT = (
    "Classify the sentiment of the following financial text as "
    "negative, neutral, or positive.\n\nText: {text}\n\nSentiment:"
)


def to_example(text: str, label: str) -> dict:
    return {"prompt": PROMPT.format(text=text.strip()), "completion": f" {label}"}


def load_phrasebank() -> list[dict]:
    ds = load_dataset("takala/financial_phrasebank", "sentences_allagree",
                      split="train", trust_remote_code=True)
    return [to_example(r["sentence"], LABELS[r["label"]]) for r in ds]


def load_twitter_fin() -> list[dict]:
    # labels: 0=bearish, 1=bullish, 2=neutral
    mapping = {0: "negative", 1: "positive", 2: "neutral"}
    out = []
    for split in ["train", "validation"]:
        ds = load_dataset("zeroshot/twitter-financial-news-sentiment", split=split)
        out += [to_example(r["text"], mapping[r["label"]]) for r in ds]
    return out


def load_fiqa() -> list[dict]:
    ds = load_dataset("ChanceFocus/fiqa-sentiment-classification", split="train")
    out = []
    for r in ds:
        score = float(r["score"])
        label = "negative" if score < -0.1 else "positive" if score > 0.1 else "neutral"
        out.append(to_example(r["sentence"], label))
    return out


def main(out_dir: Path, seed: int = 42):
    random.seed(seed)
    examples = load_phrasebank() + load_twitter_fin() + load_fiqa()
    random.shuffle(examples)
    print(f"Total examples: {len(examples):,}")

    n = len(examples)
    splits = {
        "train": examples[: int(0.85 * n)],
        "val": examples[int(0.85 * n): int(0.925 * n)],
        "test": examples[int(0.925 * n):],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        path = out_dir / f"{name}.jsonl"
        with path.open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"  {name}: {len(rows):,} -> {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    main(ap.parse_args().out)
