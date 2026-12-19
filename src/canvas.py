"""Drawing canvas: a tiny self-contained Streamlit component (no third-party package).

The frontend (canvas_frontend/index.html) draws black strokes on a white canvas with the mouse,
a finger, or a pen, and sends the PNG back to Python after every stroke.
"""
from __future__ import annotations

from pathlib import Path

import streamlit.components.v1 as components

_FRONTEND = Path(__file__).parent / "canvas_frontend"
_component = components.declare_component("word_canvas", path=str(_FRONTEND))


def word_canvas(*, key: str, width: int = 960, height: int = 240, stroke: int = 10) -> dict | None:
    """Render the canvas. Returns None until the first stroke, then {"png": data_url, "strokes": n, "seq": k}."""
    return _component(width=width, height=height, stroke=stroke, key=key, default=None)
