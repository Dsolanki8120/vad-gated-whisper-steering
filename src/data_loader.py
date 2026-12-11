import io
import librosa
import numpy as np
import soundfile as sf
import torch
import torchaudio
from datasets import Audio, load_dataset
from config import (
    CALIBRATION_SAMPLES,
    DATASET_CONFIG,
    DATASET_NAME,
    EVAL_SAMPLES,
    SAMPLE_RATE,
    SILENCE_PAD_SEC,
    TARGET_SNR_DB,
    TELEPHONY_SR,
)


def load_indic_telephony_splits():
    """Streams 120 samples from Google FLEURS (hi_in) and decodes audio via soundfile/librosa."""
    total = CALIBRATION_SAMPLES + EVAL_SAMPLES
    stream_ds = load_dataset(DATASET_NAME, DATASET_CONFIG, split="train", streaming=True)
    # Bypass torchcodec by keeping raw audio bytes and decoding manually
    stream_ds = stream_ds.cast_column("audio", Audio(decode=False))

    samples = []
    for idx, row in enumerate(stream_ds):
        if idx >= total:
            break

        audio_info = row["audio"]
        if audio_info.get("bytes") is not None:
            wav, sr = sf.read(io.BytesIO(audio_info["bytes"]), dtype="float32")
        else:
            wav, sr = sf.read(audio_info["path"], dtype="float32")

        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != SAMPLE_RATE:
            wav = librosa.resample(wav, orig_sr=sr, target_sr=SAMPLE_RATE)

        samples.append(
            {
                "audio": {"array": wav.astype(np.float32), "sampling_rate": SAMPLE_RATE},
                "transcription": row.get("raw_transcription") or row.get("transcription", ""),
            }
        )

    cal_ds = samples[:CALIBRATION_SAMPLES]
    eval_ds = samples[CALIBRATION_SAMPLES:]
    return cal_ds, eval_ds


def simulate_telephony_channel(
    audio_np: np.ndarray,
    add_silence_pad: bool = True,
    snr_db: float = TARGET_SNR_DB,
    pad_sec: float = SILENCE_PAD_SEC,
) -> np.ndarray:
    """Simulates narrowband 8kHz Indian telephony audio + low-SNR noise + silence padding."""
    wav = torch.tensor(audio_np, dtype=torch.float32)

    # 8kHz narrowband resampling
    wav_8k = torchaudio.functional.resample(wav, SAMPLE_RATE, TELEPHONY_SR)
    wav_tele = torchaudio.functional.resample(wav_8k, TELEPHONY_SR, SAMPLE_RATE)

    # Inject background channel noise at target SNR
    sig_power = wav_tele.pow(2).mean().clamp(min=1e-8)
    noise = torch.randn_like(wav_tele)
    noise_power = noise.pow(2).mean().clamp(min=1e-8)
    scale = torch.sqrt(sig_power / (noise_power * (10.0 ** (snr_db / 10.0))))
    noisy = wav_tele + scale * noise

    # Append trailing noisy silence (primary trigger for Whisper looping hallucinations)
    if add_silence_pad and pad_sec > 0:
        pad_samples = int(SAMPLE_RATE * pad_sec)
        silence_bed = (scale * 0.8) * torch.randn(pad_samples)
        noisy = torch.cat([noisy, silence_bed], dim=0)

    return noisy.numpy()