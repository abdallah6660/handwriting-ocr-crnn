"""Per-session prediction history (kept in st.session_state, gone when the session ends)."""
from __future__ import annotations

import io
import time
import uuid

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from . import config

_KEY = "history_entries"
_SEEN = "history_seen_keys"


def init() -> None:
    st.session_state.setdefault(_KEY, [])
    st.session_state.setdefault(_SEEN, {})


def entries() -> list[dict]:
    return st.session_state.get(_KEY, [])


def count() -> int:
    return len(entries())


def get(entry_id: str) -> dict | None:
    return next((e for e in entries() if e["id"] == entry_id), None)


def clear() -> None:
    st.session_state[_KEY] = []
    st.session_state[_SEEN] = {}


def png_bytes(image: np.ndarray, max_width: int | None = None) -> bytes:
    """Encode an RGB or grayscale uint8 array as PNG, optionally shrinking it for storage."""
    if max_width and image.shape[1] > max_width:
        scale = max_width / image.shape[1]
        image = cv2.resize(image, (max_width, max(1, int(image.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format="PNG")
    return buf.getvalue()


def log_prediction(*, content_key: str, source: str, original_rgb: np.ndarray, prediction) -> tuple[dict, bool]:
    """Add a prediction to the history unless this exact input/settings combo was already logged.

    Returns (entry, is_new).
    """
    seen: dict = st.session_state[_SEEN]
    existing = get(seen.get(content_key, ""))
    if existing is not None:
        return existing, False

    entry = {
        "id": uuid.uuid4().hex[:8],
        "time": time.strftime("%H:%M:%S"),
        "source": source,
        "original_png": png_bytes(original_rgb, max_width=640),
        "model_png": png_bytes(prediction.prep.model_input_image),
        "greedy": prediction.greedy,
        "beam": prediction.beam,
        "beam_width": prediction.beam_width,
        "inverted": prediction.prep.inverted,
        "cropped": prediction.prep.cropped,
        "truth": "",
        "ignore_case": False,
    }
    items: list[dict] = st.session_state[_KEY]
    items.insert(0, entry)                       # newest first
    del items[config.MAX_HISTORY:]
    seen[content_key] = entry["id"]
    return entry, True
