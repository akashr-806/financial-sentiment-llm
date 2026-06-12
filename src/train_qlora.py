"""QLoRA fine-tuning of Gemma 2B for financial sentiment classification.

4-bit NF4 quantization (bitsandbytes) + LoRA adapters (PEFT) — trains on a single
T4/L4 GPU (free Colab tier) in roughly 1–2 hours. Logs peak GPU memory so the
parameter-efficiency claim is measured, not assumed.

Usage:
    python src/train_qlora.py --epochs 2 --batch-size 8
Requires: `huggingface-cli login` and accepting the Gemma license on the Hub.
"""

import argparse
import json
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          BitsAndBytesConfig, DataCollatorForLanguageModeling,
                          Trainer, TrainingArguments)

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "google/gemma-2b"
MAX_LEN = 192


def build_model():
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, quantization_config=bnb, device_map="auto",
        attn_implementation="eager",  # recommended for Gemma
    )
    model = prepare_model_for_kbit_training(model)
    lora = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    return model


def tokenize_fn(tokenizer):
    def fn(batch):
        texts = [p + c + tokenizer.eos_token
                 for p, c in zip(batch["prompt"], batch["completion"])]
        enc = tokenizer(texts, truncation=True, max_length=MAX_LEN)
        # Mask the prompt tokens so loss is computed only on the completion
        labels = []
        for prompt, ids in zip(batch["prompt"], enc["input_ids"]):
            n_prompt = len(tokenizer(prompt, truncation=True, max_length=MAX_LEN)["input_ids"])
            labels.append([-100] * min(n_prompt, len(ids)) + ids[n_prompt:])
        enc["labels"] = labels
        return enc
    return fn


def main(args):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.pad_token = tokenizer.eos_token

    data = load_dataset("json", data_files={
        "train": str(ROOT / "data" / "train.jsonl"),
        "val": str(ROOT / "data" / "val.jsonl"),
    })
    data = data.map(tokenize_fn(tokenizer), batched=True,
                    remove_columns=["prompt", "completion"])

    model = build_model()
    out_dir = ROOT / "outputs" / "gemma2b-finsent-qlora"

    targs = TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        logging_steps=25,
        eval_strategy="steps",
        eval_steps=200,
        save_strategy="steps",
        save_steps=200,
        save_total_limit=2,
        load_best_model_at_end=True,
        gradient_checkpointing=True,
        report_to="none",
    )
    trainer = Trainer(
        model=model, args=targs,
        train_dataset=data["train"], eval_dataset=data["val"],
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
    )

    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    peak_gb = torch.cuda.max_memory_allocated() / 1e9

    model.save_pretrained(out_dir / "adapter")
    tokenizer.save_pretrained(out_dir / "adapter")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    stats = {
        "peak_gpu_memory_gb": round(peak_gb, 2),
        "trainable_params": trainable,
        "total_params": total,
        "trainable_pct": round(100 * trainable / total, 3),
        "note": "Full bf16 fine-tuning of a 2B model needs ~40GB+ (weights, grads, "
                "Adam states); compare against peak_gpu_memory_gb for the memory-saving figure.",
    }
    (out_dir / "train_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    main(ap.parse_args())
