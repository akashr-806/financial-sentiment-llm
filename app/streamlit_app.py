"""Streamlit app: real-time financial sentiment analysis with the QLoRA model.

Run:  streamlit run app/streamlit_app.py
Needs a GPU (or a patient CPU) and the trained adapter in outputs/.
"""

import time
from pathlib import Path

import streamlit as st
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "google/gemma-2b"
ADAPTER = ROOT / "outputs" / "gemma2b-finsent-qlora" / "adapter"
LABELS = ["negative", "neutral", "positive"]
PROMPT = ("Classify the sentiment of the following financial text as "
          "negative, neutral, or positive.\n\nText: {text}\n\nSentiment:")


@st.cache_resource(show_spinner="Loading Gemma 2B + QLoRA adapter…")
def load():
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, quantization_config=bnb, device_map="auto",
        attn_implementation="eager")
    if ADAPTER.exists():
        model = PeftModel.from_pretrained(model, ADAPTER)
    model.eval()
    ids = [tok(f" {l}", add_special_tokens=False)["input_ids"][0] for l in LABELS]
    return tok, model, ids


@torch.no_grad()
def classify(text: str):
    tok, model, label_ids = load()
    enc = tok(PROMPT.format(text=text), return_tensors="pt",
              truncation=True, max_length=192).to(model.device)
    logits = model(**enc).logits[0, -1]
    probs = torch.softmax(logits[label_ids], dim=-1).tolist()
    return dict(zip(LABELS, probs))


st.set_page_config(page_title="Financial Sentiment — Gemma 2B QLoRA", page_icon="📈")
st.title("📈 Financial Sentiment Analyzer")
st.caption("Gemma 2B fine-tuned with QLoRA on 10K+ financial texts "
           "(Financial PhraseBank, Twitter Financial News, FiQA)")

if not ADAPTER.exists():
    st.warning("No trained adapter found — running the **base** model. "
               "Train with `python src/train_qlora.py` first.")

examples = [
    "Q3 revenue surged 24% year-over-year, beating analyst estimates.",
    "The company announced layoffs affecting 12% of its workforce.",
    "Shares were flat in after-hours trading following the announcement.",
]
text = st.text_area("Enter financial text", examples[0], height=110)
cols = st.columns(len(examples))
for col, ex in zip(cols, examples):
    if col.button(ex[:32] + "…", use_container_width=True):
        text = ex

if st.button("Analyze", type="primary") and text.strip():
    t0 = time.time()
    probs = classify(text)
    latency = time.time() - t0
    pred = max(probs, key=probs.get)
    emoji = {"negative": "🔻", "neutral": "➖", "positive": "🔺"}[pred]
    st.subheader(f"{emoji} {pred.capitalize()}  ({probs[pred]:.1%} confidence)")
    st.bar_chart(probs)
    st.caption(f"Inference latency: {latency*1000:.0f} ms")
