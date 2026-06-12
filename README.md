# Fine-Tuned Financial Sentiment LLM (Gemma 2B + QLoRA)

Parameter-efficient fine-tuning of **Gemma 2B** for financial sentiment classification
using **QLoRA** (4-bit NF4 quantization + LoRA adapters), with end-to-end data prep,
evaluation, and a Streamlit inference app.

**Stack:** PyTorch · Hugging Face Transformers · PEFT · bitsandbytes · Streamlit

## What's in here

| Stage | Script | What it does |
|---|---|---|
| Data | `src/prepare_data.py` | Merges 3 public datasets (Financial PhraseBank, Twitter Financial News, FiQA) into 10K+ instruction-format examples, 85/7.5/7.5 split |
| Train | `src/train_qlora.py` | 4-bit QLoRA fine-tune of Gemma 2B (r=16 adapters on all attention + MLP projections), prompt-masked loss, logs **measured** peak GPU memory and trainable-parameter % |
| Eval | `src/evaluate.py` | Held-out test comparison: base zero-shot vs. fine-tuned, constrained decoding over label tokens; reports accuracy, macro-F1, and relative F1 improvement |
| Serve | `app/streamlit_app.py` | Real-time sentiment app with class probabilities and per-request latency |

## Run it (Colab T4 / any 16GB GPU)

```bash
pip install -r requirements.txt
huggingface-cli login            # accept the Gemma license on the Hub first

python src/prepare_data.py       # builds data/{train,val,test}.jsonl (~15K examples)
python src/train_qlora.py --epochs 2          # ~1-2h on a T4; writes outputs/.../adapter
python src/evaluate.py                        # writes reports/eval.json
streamlit run app/streamlit_app.py
```

Results (accuracy, macro-F1, base-vs-tuned improvement, peak GPU memory) are written to
`reports/eval.json` and `outputs/.../train_stats.json` — commit them after your run.

## Why QLoRA

- Base weights frozen in 4-bit NF4 with double quantization; only low-rank adapters
  (~0.5–1% of parameters) train in bf16.
- Full fine-tuning of a 2B model needs ~40GB+ for weights, gradients, and optimizer
  states; QLoRA fits comfortably on a free Colab T4. `train_stats.json` records the
  measured peak so the memory-reduction figure is empirical.
- Loss is masked to the completion tokens only, so the model learns the label mapping
  rather than memorizing prompts.

## Evaluation design

Instead of free-form generation (which needs fragile string parsing), classification is
done by comparing next-token logits across the three label tokens — deterministic,
fast, and directly comparable between the base and fine-tuned model.

## Repo structure

```
src/prepare_data.py     dataset construction (3 public HF datasets)
src/train_qlora.py      QLoRA training with memory instrumentation
src/evaluate.py         base vs fine-tuned comparison on held-out test
app/streamlit_app.py    real-time inference UI
reports/                eval metrics (generated)
outputs/                adapters + training stats (generated, git-ignored)
```
