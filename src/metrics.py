import numpy as np
from jiwer import wer
from transformers.models.whisper.english_normalizer import BasicTextNormalizer

_whisper_norm = BasicTextNormalizer()


def normalize_text(text: str) -> str:
    return _whisper_norm(text).strip()


def detect_hallucination(pred_text: str, ref_text: str = "") -> bool:
    """Flags Whisper n-gram repetition loops or phantom text expansions."""
    words = normalize_text(pred_text).split()
    if not ref_text and len(words) >= 3:
        return True

    # Repeated 3-gram loop check
    if len(words) >= 6:
        trigrams = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
        if len(set(trigrams)) < len(trigrams) * 0.65:
            return True

    # Severe length explosion check (>1.8x reference length)
    if ref_text and len(words) > max(6, int(len(normalize_text(ref_text).split()) * 1.8)):
        return True

    return False


def summarize_metrics(hallucination_count: int, total_stress: int, refs: list[str], hyps: list[str], latencies: list[float]) -> dict:
    return {
        "hallucination_rate_pct": round((hallucination_count / max(total_stress, 1)) * 100.0, 2),
        "code_mix_wer_pct": round(wer(refs, hyps) * 100.0, 2),
        "p50_latency_ms": round(float(np.percentile(latencies, 50)), 2),
        "p90_latency_ms": round(float(np.percentile(latencies, 90)), 2),
    }