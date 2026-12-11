import torch

# Hardware & Model
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
MODEL_ID = "openai/whisper-small"
SAMPLE_RATE = 16000
LANGUAGE = "hi"

# Dataset (Open Indic ASR dataset via streaming so download is fast & lightweight)
DATASET_NAME = "google/fleurs"
DATASET_CONFIG = "hi_in"
CALIBRATION_SAMPLES = 50
EVAL_SAMPLES = 70

# Telephony Noise Simulation
TELEPHONY_SR = 8000
TARGET_SNR_DB = 2.0
SILENCE_PAD_SEC = 4.0

# VAD-Gated Steering Hyperparameters
STEERING_ALPHA = 2.8
VAD_SPEECH_RATIO_THRESHOLD = 0.45
PROBE_PROB_THRESHOLD = 0.75

# Artifact Paths
ARTIFACT_PATH = "artifacts/steering_bundle.pt"
RESULTS_PATH = "artifacts/benchmark_results.json"