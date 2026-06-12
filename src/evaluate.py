"""Evaluate financial sentiment classification on the held-out test set.

Compares:
  - Base Gemma 2B, zero-shot (constrained decoding over the 3 label tokens)
  - Base + QLoRA adapter (fine-tuned)

Writes accuracy, macro-F1, per-class F1, and the relative F1 improvement
to reports/eval.json. These are the numbers to cite — run it, don't guess it.
"""

import argparse
import json
from pathlib import Path

import torch
from datasets import load_dataset
from peft import PeftModel
from sklearn.metrics import accuracy_score, classification_report, f1_score
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "google/gemma-2b"
LABELS = ["negative", "neutral", "positive"]


def load_model(adapter: Path | None):
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, quantization_config=bnb, device_map="auto",
        attn_implementation="eager")
    if adapter is not None:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model


@torch.no_grad()
def predict(model, tokenizer, prompts: list[str], label_ids: list[int],
            batch_size: int = 16) -> list[str]:
    """Constrained classification: compare next-token logits over label tokens."""
    preds = []
    for i in tqdm(range(0, len(prompts), batch_size)):
        batch = prompts[i: i + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True,
                        truncation=True, max_length=192).to(model.device)
        logits = model(**enc).logits  # [B, T, V]
        last = enc["attention_mask"].sum(dim=1) - 1
        next_logits = logits[torch.arange(len(batch)), last]      # [B, V]
        label_logits = next_logits[:, label_ids]                  # [B, 3]
        preds += [LABELS[j] for j in label_logits.argmax(dim=-1).tolist()]
    return preds


def evaluate(model, tokenizer, rows):
    prompts = [r["prompt"] for r in rows]
    gold = [r["completion"].strip() for r in rows]
    label_ids = [tokenizer(f" {l}", add_special_tokens=False)["input_ids"][0]
                 for l in LABELS]
    preds = predict(model, tokenizer, prompts, label_ids)
    return {
        "accuracy": round(accuracy_score(gold, preds), 4),
        "macro_f1": round(f1_score(gold, preds, average="macro"), 4),
        "report": classification_report(gold, preds, output_dict=True, zero_division=0),
    }


def main(args):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, padding_side="left")
    tokenizer.pad_token = tokenizer.eos_token
    rows = list(load_dataset("json", data_files=str(ROOT / "data" / "test.jsonl"))["train"])
    if args.limit:
        rows = rows[: args.limit]

    results = {}
    print("== Base model (zero-shot) ==")
    base = load_model(None)
    results["base_zero_shot"] = evaluate(base, tokenizer, rows)
    del base
    torch.cuda.empty_cache()

    adapter = ROOT / "outputs" / "gemma2b-finsent-qlora" / "adapter"
    print("== Fine-tuned (QLoRA adapter) ==")
    tuned = load_model(adapter)
    results["qlora_finetuned"] = evaluate(tuned, tokenizer, rows)

    b, t = results["base_zero_shot"]["macro_f1"], results["qlora_finetuned"]["macro_f1"]
    results["relative_f1_improvement_pct"] = round(100 * (t - b) / b, 1)

    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "eval.json").write_text(json.dumps(results, indent=2))
    print(json.dumps({k: v for k, v in results.items() if k != "base_zero_shot"}, indent=2))
    print(f"\nBase F1={b:.4f}  Tuned F1={t:.4f}  "
          f"(+{results['relative_f1_improvement_pct']}%)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="cap test examples for a quick run")
    main(ap.parse_args())
