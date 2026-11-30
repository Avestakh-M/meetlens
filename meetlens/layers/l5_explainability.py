"""L5 — تفسیرپذیری: ردیابی شواهد (هر جمله خلاصه → بخش‌های گفتگو با گوینده و زمان) و پرچم «نیازمند بازبینی»."""
import re
import numpy as np
from ..config import SBERT_MODEL, CONF_THRESHOLD


def split_sentences(text):
    s = [x.strip() for x in re.split(r"(?<=[.!?؟])\s+", text) if len(x.split()) > 2]
    return s or [text.strip()]


def load_encoder(name=SBERT_MODEL):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(name)
    return lambda texts: m.encode(list(texts), normalize_embeddings=True)


def evidence_trace(summary, segments, encoder, threshold=CONF_THRESHOLD, top_k=2):
    """segments: [{speaker,start,end,text}]. encoder: لیست متن → ماتریس نرمال‌شده."""
    sents = split_sentences(summary)
    a, b = np.asarray(encoder(sents)), np.asarray(encoder([s["text"] for s in segments]))
    sims = a @ b.T
    items = []
    for i, s in enumerate(sents):
        order = np.argsort(-sims[i])[:top_k]
        items.append({"sentence": s, "support": float(sims[i, order[0]]),
                      "evidence": [{"speaker": segments[j]["speaker"], "start": segments[j]["start"],
                                    "end": segments[j]["end"], "text": segments[j]["text"],
                                    "similarity": float(sims[i, j])} for j in order]})
    mean_support = float(np.mean([it["support"] for it in items]))
    weak = [it["sentence"] for it in items if it["support"] < threshold]
    return {"support_score": mean_support, "threshold": threshold, "items": items,
            "weak_sentences": weak, "needs_review": mean_support < threshold or bool(weak)}
