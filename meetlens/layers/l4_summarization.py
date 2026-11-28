"""L4 — خلاصه‌سازی چندزبانه (mT5) به‌صورت map-reduce برای متن‌های بلند."""
from ..config import SUMMARY_MODEL


def chunk_words(text, max_words=300):
    w = text.split()
    return [" ".join(w[i:i + max_words]) for i in range(0, len(w), max_words)] or [""]


def summarize_long(summarizer, text, max_words=300):
    """خلاصه هر تکه، سپس خلاصه‌ی خلاصه‌ها (اگر بیش از یک تکه بود)."""
    chunks = chunk_words(text, max_words)
    parts = [summarizer(c) for c in chunks]
    if len(parts) == 1:
        return parts[0]
    return summarizer(" ".join(parts))


class Summarizer:
    def __init__(self, model_name=SUMMARY_MODEL, max_input=512, max_len=100):
        import torch
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.dev)
        self.max_input, self.max_len = max_input, max_len

    def __call__(self, text):
        x = self.tok(text, return_tensors="pt", truncation=True, max_length=self.max_input).to(self.dev)
        y = self.model.generate(**x, max_length=self.max_len, num_beams=4, no_repeat_ngram_size=2)
        return self.tok.decode(y[0], skip_special_tokens=True)
