import numpy as np
import torch
from silero_vad import get_speech_timestamps, load_silero_vad
from config import SAMPLE_RATE


class SileroVADGate:
    """Detects low-SNR silence/noise segments and trailing silence tails to gate steering."""

    def __init__(self, trailing_silence_sec: float = 1.5, min_speech_ratio: float = 0.55):
        self.model = load_silero_vad()
        self.trailing_silence_sec = trailing_silence_sec
        self.min_speech_ratio = min_speech_ratio

    def analyze_audio(self, audio_np: np.ndarray) -> tuple[bool, float, float]:
        wav = torch.tensor(audio_np, dtype=torch.float32)
        total_sec = len(audio_np) / SAMPLE_RATE
        timestamps = get_speech_timestamps(wav, self.model, sampling_rate=SAMPLE_RATE)

        if not timestamps:
            return True, 0.0, total_sec

        speech_samples = sum(t["end"] - t["start"] for t in timestamps)
        speech_ratio = float(speech_samples) / max(len(audio_np), 1)
        last_speech_sec = timestamps[-1]["end"] / SAMPLE_RATE
        trailing_silence = max(0.0, total_sec - last_speech_sec)

        # Trigger steering if clip is mostly noise OR has a long noisy silence tail (>= 1.5s)
        should_steer = (speech_ratio < self.min_speech_ratio) or (trailing_silence >= self.trailing_silence_sec)
        return should_steer, speech_ratio, trailing_silence

    def should_steer(self, audio_np: np.ndarray) -> tuple[bool, float]:
        should_steer, ratio, _ = self.analyze_audio(audio_np)
        return should_steer, ratio