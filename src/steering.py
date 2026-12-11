import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from config import DEVICE, LANGUAGE, SAMPLE_RATE, STEERING_ALPHA


def extract_pooled_decoder_hidden(model, processor, audio_np: np.ndarray) -> np.ndarray:
    """Extracts mean-pooled final decoder layer hidden states during generation."""
    inputs = processor(audio_np, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features.to(DEVICE)
    with torch.no_grad():
        out = model.generate(
            inputs,
            language=LANGUAGE,
            task="transcribe",
            output_hidden_states=True,
            return_dict_in_generate=True,
            max_new_tokens=48,
        )
    step_hiddens = [step[-1][:, -1, :] for step in out.decoder_hidden_states]
    pooled = torch.stack(step_hiddens, dim=0).mean(dim=0).squeeze(0)
    return pooled.cpu().numpy()


def fit_steering_and_probe(clean_states: np.ndarray, hall_states: np.ndarray):
    """Computes normalized difference-in-means steering vector and fits a linear hallucination probe."""
    raw_dir = hall_states.mean(axis=0) - clean_states.mean(axis=0)
    norm_dir = raw_dir / (np.linalg.norm(raw_dir) + 1e-8)
    steering_vec = torch.tensor(norm_dir, dtype=torch.float32)

    X = np.vstack([clean_states, hall_states])
    y = np.array([0] * len(clean_states) + [1] * len(hall_states))
    probe = LogisticRegression(max_iter=500).fit(X, y)
    return steering_vec, probe


class ActivationSteeringHook:
    """PyTorch forward hook that steers decoder hidden states toward <|endoftext|> when gated ON."""

    def __init__(self, steering_vec: torch.Tensor, alpha: float = 18.0):
        self.steering_vec = steering_vec.to(DEVICE)
        self.eos_dir = None
        self.alpha = alpha
        self.enabled = False
        self.gate_active = False
        self.step_count = 0
        self.safe_token_budget = 0

    def reset(self, safe_token_budget: int = 0):
        self.step_count = 0
        self.safe_token_budget = safe_token_budget

    def __call__(self, module, inputs, output):
        if not (self.enabled and self.gate_active):
            return output
        self.step_count += 1
        # Preserve active speech tokens 100% untouched (protects regional dialect & loanword recall)
        if self.step_count <= self.safe_token_budget:
            return output

        target_vec = self.eos_dir if self.eos_dir is not None else self.steering_vec
        if isinstance(output, tuple):
            steered = output[0] + self.alpha * target_vec
            return (steered,) + output[1:]
        return output + self.alpha * target_vec

    def attach(self, model):
        # Extract the exact unembedding direction for <|endoftext|> from Whisper's output projection
        eos_id = model.config.eos_token_id
        with torch.no_grad():
            eos_w = model.proj_out.weight[eos_id].detach().clone()
            self.eos_dir = (eos_w / (eos_w.norm() + 1e-8)).to(DEVICE)
        return model.model.decoder.layers[-1].register_forward_hook(self) 

