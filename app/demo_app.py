import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import gradio as gr
import librosa
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from config import ARTIFACT_PATH, DEVICE, LANGUAGE, MODEL_ID, SAMPLE_RATE
from src.data_loader import simulate_telephony_channel
from src.steering import ActivationSteeringHook
from src.vad_gate import SileroVADGate

processor = WhisperProcessor.from_pretrained(MODEL_ID)
model = WhisperForConditionalGeneration.from_pretrained(MODEL_ID).to(DEVICE).eval()
vad_gate = SileroVADGate()

bundle = torch.load(ARTIFACT_PATH, map_location=DEVICE, weights_only=False)
hook = ActivationSteeringHook(bundle["steering_vec"])
hook.attach(model)


def compare_asr(audio_path: str, inject_telephony_noise: bool):
    if not audio_path:
        return "Please upload or record an audio clip.", "", ""

    wav, _ = librosa.load(audio_path, sr=SAMPLE_RATE)
    if inject_telephony_noise:
        wav = simulate_telephony_channel(wav, add_silence_pad=True)

    should_steer, speech_ratio = vad_gate.should_steer(wav)
    inputs = processor(wav, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features.to(DEVICE)

    # 1. Baseline
    hook.enabled, hook.gate_active = False, False
    with torch.no_grad():
        base_txt = processor.batch_decode(model.generate(inputs, language=LANGUAGE), skip_special_tokens=True)[0]

    # 2. VAD-Gated Steering
    hook.enabled, hook.gate_active = True, should_steer
    with torch.no_grad():
        gated_txt = processor.batch_decode(model.generate(inputs, language=LANGUAGE), skip_special_tokens=True)[0]

    telemetry = f"Silero-VAD Speech Ratio: {speech_ratio:.2f} | Steering Gate Active: {should_steer}"
    return telemetry, base_txt, gated_txt


demo = gr.Interface(
    fn=compare_asr,
    inputs=[
        gr.Audio(type="filepath", label="Upload / Record Indic or Hinglish Speech"),
        gr.Checkbox(value=True, label="Simulate Noisy 8kHz Telephony + 4s Silence Padding"),
    ],
    outputs=[
        gr.Textbox(label="VAD & Gate Telemetry"),
        gr.Textbox(label="Baseline Whisper Output"),
        gr.Textbox(label="VAD-Gated Steered Output (Dialect-Safe)"),
    ],
    title="VAD-Gated Representation Steering for Noisy Indic Telephony ASR",
)

if __name__ == "__main__":
    demo.launch()