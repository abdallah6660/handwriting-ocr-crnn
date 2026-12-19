"""Model loading (once per server process) and prediction."""
from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import streamlit as st
import torch

from . import config, decoding, preprocessing
from .model import CRNN


@dataclass
class Prediction:
    greedy: str
    beam: str
    beam_width: int
    prep: preprocessing.PreprocessResult


def select_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Engine:
    """A loaded CRNN plus the device it runs on."""

    def __init__(self, model: CRNN, device: torch.device, meta: dict):
        self.model = model
        self.device = device
        self.meta = meta
        self._lock = threading.Lock()   # Streamlit sessions run in threads that share this one model

    @property
    def device_label(self) -> str:
        if self.device.type == "cuda":
            return f"CUDA GPU: {torch.cuda.get_device_name(self.device)}"
        return "CPU"

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    def predict(self, gray: np.ndarray, autocrop: bool = True, beam_width: int = config.BEAM_WIDTH) -> Prediction:
        prep = preprocessing.prepare(gray, autocrop)
        x = torch.from_numpy(prep.model_input).unsqueeze(0).to(self.device)   # (1, 1, H, W)
        with self._lock, torch.inference_mode():
            log_probs = self.model(x)[:, 0, :].float().cpu().numpy()          # (T, C)
        greedy = decoding.greedy_decode(log_probs.argmax(1).tolist())
        beam = decoding.beam_decode(log_probs, beam_width)
        return Prediction(greedy=greedy, beam=beam, beam_width=beam_width, prep=prep)


def load_engine(path: Path | str = config.CHECKPOINT_PATH) -> Engine:
    """Build the CRNN, load `best.pt` into it (strict), and put it in eval mode."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}\nPut your trained best.pt next to app.py "
            f"or set the HWR_CHECKPOINT environment variable."
        )
    device = select_device()
    try:
        ckpt = torch.load(path, map_location=device, weights_only=True)
    except Exception:
        # The checkpoint also stores optimizer/scheduler state; fall back for older torch versions.
        # Only do this for files you trained yourself.
        ckpt = torch.load(path, map_location=device, weights_only=False)

    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model = CRNN().to(device)
    model.load_state_dict(state, strict=True)
    model.eval()
    meta = {
        "epoch": ckpt.get("epoch") if isinstance(ckpt, dict) else None,
        "best_cer": ckpt.get("best_cer") if isinstance(ckpt, dict) else None,
        "file": path.name,
    }
    return Engine(model, device, meta)


@st.cache_resource(show_spinner="Loading the model…")
def get_engine() -> Engine:
    """Load once per server process and reuse across reruns and sessions."""
    return load_engine()


@st.cache_data(show_spinner=False, max_entries=64)
def predict_cached(gray: np.ndarray, autocrop: bool, beam_width: int) -> Prediction:
    """Memoised prediction so that widget interactions (typing the ground truth, etc.) don't re-run the model."""
    return get_engine().predict(gray, autocrop, beam_width)
