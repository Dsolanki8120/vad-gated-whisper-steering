import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from config import ARTIFACT_PATH, DEVICE, MODEL_ID, SAMPLE_RATE
from src.data_loader import load_indic_telephony_splits, simulate_telephony_channel
from src.steering import extract_pooled_decoder_hidden, fit_steering_and_probe


def main():
    print(f"[1/3] Loading {MODEL_ID} on {DEVICE}...")
    processor = WhisperProcessor.from_pretrained(MODEL_ID)
    model = WhisperForConditionalGeneration.from_pretrained(MODEL_ID).to(DEVICE).eval()

    cal_ds, _ = load_indic_telephony_splits()
    clean_states, hall_states = [], []

    print(f"[2/3] Extracting decoder hidden states across {len(cal_ds)} calibration pairs...")
    for item in cal_ds:
        clean_audio = item["audio"]["array"]
        noise_only = simulate_telephony_channel(np.zeros(SAMPLE_RATE * 5), add_silence_pad=False, snr_db=0.0)

        clean_states.append(extract_pooled_decoder_hidden(model, processor, clean_audio))
        hall_states.append(extract_pooled_decoder_hidden(model, processor, noise_only))

    clean_mat = np.stack(clean_states)
    hall_mat = np.stack(hall_states)

    print("[3/3] Computing steering vector & fitting linear hallucination probe...")
    steering_vec, probe = fit_steering_and_probe(clean_mat, hall_mat)

    Path(ARTIFACT_PATH).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "steering_vec": steering_vec,
            "probe_coef": probe.coef_,
            "probe_intercept": probe.intercept_,
        },
        ARTIFACT_PATH,
    )
    print(f"Saved calibrated steering bundle to {ARTIFACT_PATH}")


if __name__ == "__main__":
    main()