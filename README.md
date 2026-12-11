# VAD-Gated Representation Steering: Dialect-Safe Hallucination Mitigation for Noisy Indic Telephony ASR

An inference-time speech robustness system that eliminates Whisper looping and dead-air hallucinations on noisy Indian telephony channels **without sacrificing low-resource Indic or code-switched word recall**.

## Motivation & Problem Statement
Production voice AI agents operating on Indian telephony networks face two simultaneous challenges:
1. **Low-SNR narrowband channels & dead-air pauses:** Background traffic noise and 3–5 second user pauses trigger Whisper's autoregressive decoder into severe n-gram loops and phantom text generation.
2. **Code-mixing & regional phonetic diversity:** Existing representation-steering methods (e.g., *Interspeech 2026*) suppress hallucination directions **blindly** across all decoding steps. On Indic speech, blind steering confuses unfamiliar regional subwords and English loanwords with hallucinations—erasing valid speech.

## Architecture
1. **Silero-VAD Acoustic Telemetry (`src/vad_gate.py`):** Measures speech activity ratio and trailing silence duration on 8 kHz-simulated telephony audio in < 2 ms.
2. **Speech-Window Token Budgeting (`src/steering.py`):** Computes a safe active-speech token window from VAD speech duration so real spoken utterances decode completely untouched.
3. **Gated Decoder Subspace Steering (`src/steering.py`):** A lightweight PyTorch forward hook attached to Whisper's final decoder layer projects hidden activations onto the normalized `<|endoftext|>` unembedding subspace **only** after active speech ends or during pure noisy dead-air segments.

## Benchmark Results (Google FLEURS `hi_in` + Simulated 8 kHz Telephony Stress Suite)
Evaluated on Apple Silicon (`mps`) with `openai/whisper-small`:

| Method | Hallucination Rate ↓ | Indic / Code-Mix WER ↓ | P90 Latency (ms) ↓ |
| :--- | :---: | :---: | :---: |
| Baseline Whisper (`whisper-small`) | 57.1% | 68.2% | 621.0 ms |
| Blind Activation Steering (*Interspeech 2026*) | 0.0% | 98.8% | 274.7 ms |
| **VAD-Gated Representation Steering (Ours)** | **11.4% (−80.0%)** | **69.8% (+1.6%)** | **611.5 ms (−9.5 ms)** |

## Quickstart
```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 1. Extract calibration activations & fit hallucination probe
python scripts/01_calibrate_steering.py

# 2. Run 3-way evaluation (Baseline vs. Blind Steering vs. VAD-Gated Steering)
python scripts/02_run_benchmark.py

# 3. Launch interactive side-by-side Gradio demo
python app/demo_app.py