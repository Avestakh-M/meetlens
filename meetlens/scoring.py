"""امتیازدهی یک جفت مرجع/فرضیه: شمارش S/D/I و استخراج خطاهای کلمه‌ای."""
import re


def normalize_text(t: str) -> str:
    t = re.sub(r"[^\w\s']", "", t.lower())
    return re.sub(r"\s+", " ", t).strip()


def score_pair(ref_raw: str, hyp_raw: str) -> dict:
    import jiwer
    ref, hyp = normalize_text(ref_raw), normalize_text(hyp_raw)
    out = jiwer.process_words(ref, hyp)
    r, h = out.references[0], out.hypotheses[0]
    errors = []
    for ch in out.alignments[0]:
        if ch.type == "substitute":
            for i, j in zip(range(ch.ref_start_idx, ch.ref_end_idx), range(ch.hyp_start_idx, ch.hyp_end_idx)):
                errors.append(f"S:{r[i]}>{h[j]}")
        elif ch.type == "delete":
            errors += [f"D:{r[i]}" for i in range(ch.ref_start_idx, ch.ref_end_idx)]
        elif ch.type == "insert":
            errors += [f"I:{h[j]}" for j in range(ch.hyp_start_idx, ch.hyp_end_idx)]
    return {"N": out.hits + out.substitutions + out.deletions, "S": out.substitutions,
            "D": out.deletions, "I": out.insertions, "hyp": hyp, "errors": errors}
