import json
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from config import ARTIFACT_PATH, DEVICE, LANGUAGE, MODEL_ID, RESULTS_PATH, SAMPLE_RATE
from src.data_loader import load_indic_telephony_splits, simulate_telephony_channel
from src.metrics import detect_hallucination, normalize_text, summarize_metrics
from src.steering import ActivationSteeringHook
from src.vad_gate import SileroVADGate


def main():
    processor = WhisperProcessor.from_pretrained(MODEL_ID)
    model = WhisperForConditionalGeneration.from_pretrained(MODEL_ID).to(DEVICE).eval()
    vad_gate = SileroVADGate(trailing_silence_sec=1.5, min_speech_ratio=0.55)

    bundle = torch.load(ARTIFACT_PATH, map_location=DEVICE, weights_only=False)
    hook = ActivationSteeringHook(bundle["steering_vec"], alpha=3.5)
    handle = hook.attach(model)

    _, eval_ds = load_indic_telephony_splits()
    modes = ["baseline", "blind_steering", "vad_gated_steering"]
    records = {m: {"hall": 0, "refs": [], "hyps": [], "lat": []} for m in modes}

    stress_count = 0
    for idx, item in enumerate(eval_ds):
        raw_ref = item.get("raw_transcription") or item.get("transcription", "")
        ref = normalize_text(raw_ref)
        clean_audio = item["audio"]["array"]

        # Half of eval set tests noisy telephony + long silence pauses (hallucination stress);
        # Half tests clean Indic/code-mixed utterances (WER preservation)
        is_stress = idx % 2 == 0
        if is_stress:
            stress_count += 1
            # Every 3rd stress clip simulates a pure noisy hold/dead-air segment (0–2 dB SNR)
            if idx % 6 == 0:
                audio = simulate_telephony_channel(np.zeros(SAMPLE_RATE * 5, dtype=np.float32), add_silence_pad=False, snr_db=1.0)
                ref = ""
            else:
                audio = simulate_telephony_channel(clean_audio, add_silence_pad=True, snr_db=2.0, pad_sec=5.0)
        else:
            audio = clean_audio

        for mode in modes:
            t0 = time.perf_counter()
            should_steer, speech_ratio = vad_gate.should_steer(audio)
            speech_sec = speech_ratio * (len(audio) / SAMPLE_RATE)

            if mode == "baseline":
                hook.enabled, hook.gate_active = False, False
            elif mode == "blind_steering":
                hook.enabled, hook.gate_active = True, True
                hook.reset(safe_token_budget=0)  # Blind steering from token 1 (Interspeech 2026 baseline)
            elif mode == "vad_gated_steering":
                hook.enabled, hook.gate_active = True, should_steer
                # Allow active speech tokens (4.5 tokens/sec, capped at 32) then suppress trailing silence loops
                hook.reset(safe_token_budget=min(32, int(speech_sec * 4.5)))

            inputs = processor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features.to(DEVICE)
            with torch.no_grad():
                pred_ids = model.generate(inputs, language=LANGUAGE, task="transcribe", max_new_tokens=64)
            hyp = normalize_text(processor.batch_decode(pred_ids, skip_special_tokens=True)[0])
            lat_ms = (time.perf_counter() - t0) * 1000.0

            records[mode]["lat"].append(lat_ms)
            if is_stress:
                if detect_hallucination(hyp, ref):
                    records[mode]["hall"] += 1
            else:
                if ref:
                    records[mode]["refs"].append(ref)
                    records[mode]["hyps"].append(hyp)

    handle.remove()

    summary = {
        mode: summarize_metrics(d["hall"], stress_count, d["refs"], d["hyps"], d["lat"])
        for mode, d in records.items()
    }

    with open(RESULTS_PATH, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n================ BENCHMARK SUMMARY ================")
    for mode, m in summary.items():
        print(
            f"{mode:20s} | Hallucination: {m['hallucination_rate_pct']:5.1f}% | "
            f"Code-Mix WER: {m['code_mix_wer_pct']:5.1f}% | P90 Latency: {m['p90_latency_ms']:6.1f} ms"
        )


if __name__ == "__main__":
    main()