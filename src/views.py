"""Shared result view used by the Upload and Draw pages (and the History dialog)."""
from __future__ import annotations

import hashlib

import cv2
import numpy as np
import streamlit as st

from . import config, history, inference, metrics, preprocessing, ui
from .charset import ALPHABET, unsupported_chars


def content_hash(*parts: bytes | str) -> str:
    h = hashlib.sha1()
    for p in parts:
        h.update(p if isinstance(p, bytes) else p.encode())
    return h.hexdigest()[:16]


def _upscale(img: np.ndarray, factor: int) -> np.ndarray:
    """Nearest-neighbour upscale so individual pixels stay visible."""
    return cv2.resize(img, (img.shape[1] * factor, img.shape[0] * factor), interpolation=cv2.INTER_NEAREST)


def _settings() -> tuple[bool, int]:
    return bool(st.session_state.get("opt_autocrop", True)), int(st.session_state.get("opt_beam", config.BEAM_WIDTH))


def recognize_and_render(rgb: np.ndarray, *, source: str, content_key: str) -> None:
    """Run the model on `rgb`, log it to the history, and render predictions, preview and evaluation."""
    autocrop, beam_width = _settings()
    gray = preprocessing.rgb_to_gray(rgb)

    try:
        with st.spinner("Reading the handwriting…"):
            pred = inference.predict_cached(gray, autocrop, beam_width)
    except preprocessing.InputError as err:
        st.error(str(err), icon=":material/image_not_supported:")
        return
    except Exception as err:   # unexpected failure: keep the app alive and show what happened
        st.error("The model could not process this image.", icon=":material/error:")
        with st.expander("Technical details"):
            st.exception(err)
        return

    entry, is_new = history.log_prediction(
        content_key=f"{content_key}|{autocrop}|{beam_width}", source=source, original_rgb=rgb, prediction=pred
    )
    if is_new:
        st.toast("Saved to history", icon=":material/history:")

    for message in pred.prep.warnings:
        st.warning(message, icon=":material/straighten:")

    left, right = st.columns([5, 6], gap="large")
    with left:
        st.markdown('<div class="pred-label">Your image</div>', unsafe_allow_html=True)
        st.image(rgb, **ui.STRETCH)
    with right:
        ui.prediction_card("Greedy decoding", pred.greedy, key="greedy")
        ui.prediction_card(f"Beam search (width {pred.beam_width})", pred.beam, key="beam")
        if pred.greedy != pred.beam:
            st.caption("The two decoders disagree on this image. Beam search usually gets closer to the real spelling.")

    render_preprocessing(pred.prep, rgb)
    render_evaluation(entry, key_prefix="live")


def render_preprocessing(prep: preprocessing.PreprocessResult, rgb: np.ndarray | None = None) -> None:
    ui.section(
        "Preprocessing preview",
        "The model never sees your original file. It sees the small, normalized image on the right.",
    )
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        st.image(rgb if rgb is not None else prep.original_gray, **ui.STRETCH)
        h, w = prep.original_gray.shape
        st.caption(f"**1. Original** · {w}×{h} px")
    with c2:
        st.image(prep.cleaned, **ui.STRETCH, clamp=True)
        steps = []
        if prep.inverted:
            steps.append("colors inverted")
        steps.append("cropped to the ink" if prep.cropped else "no crop")
        st.caption(f"**2. Cleaned** · grayscale, {', '.join(steps)}")
    with c3:
        st.image(_upscale(prep.model_input_image, 4), **ui.STRETCH)
        st.caption(f"**3. Model input** · resized to height {config.IMG_HEIGHT}, padded to {config.IMG_WIDTH} px wide, scaled to [-1, 1]")


def render_evaluation(entry: dict, key_prefix: str) -> None:
    """Ground-truth input and per-decoder CER / WER / exact match / character diff."""
    ui.section(
        "Check the result",
        "Type the word that is actually written to see how far each decoder is from it.",
    )
    uid = f"{key_prefix}_{entry['id']}"
    col_a, col_b = st.columns([3, 2], gap="medium", vertical_alignment="bottom")
    with col_a:
        truth = st.text_input(
            "Actual word",
            value=entry.get("truth", ""),
            key=f"truth_{uid}",
            placeholder="For example: world",
            max_chars=64,
        )
    with col_b:
        ignore_case = st.checkbox("Ignore upper/lower case", value=entry.get("ignore_case", False), key=f"case_{uid}")

    truth = truth.strip()
    entry["truth"], entry["ignore_case"] = truth, ignore_case
    if not truth:
        st.caption("Enter the actual word to compute CER, WER and an exact-match check.")
        return

    missing = unsupported_chars(truth)
    if missing:
        shown = " ".join(f"“{c}”" for c in missing)
        st.warning(
            f"The model was trained on a fixed character set and can never output {shown}. "
            "Those characters will always count as errors.",
            icon=":material/spellcheck:",
        )

    results = {
        "Greedy decoding": metrics.evaluate(entry["greedy"], truth, ignore_case),
        f"Beam search (width {entry['beam_width']})": metrics.evaluate(entry["beam"], truth, ignore_case),
    }
    cols = st.columns(2, gap="large")
    for col, (label, ev) in zip(cols, results.items()):
        with col, st.container(border=True):
            badge = ui.chip("Exact match", "ok") if ev.exact else ui.chip("Not an exact match", "bad")
            st.markdown(f'<div class="pred-label">{label}</div>{badge}', unsafe_allow_html=True)
            m1, m2 = st.columns(2)
            m1.metric("CER", f"{ev.cer * 100:.1f}%", help="Character error rate: character edits needed ÷ length of the actual word.")
            m2.metric("WER", f"{ev.wer * 100:.0f}%", help="Word error rate. With one word per image this is either 0% or 100%.")
            st.markdown(ui.diff_html(ev.ops), unsafe_allow_html=True)
            st.caption(
                f"{ev.substitutions} wrong · {ev.deletions} missed · {ev.insertions} extra"
            )
    st.markdown(ui.diff_legend(), unsafe_allow_html=True)

    g, b = list(results.values())
    if g.cer != b.cer:
        better = "Beam search" if b.cer < g.cer else "Greedy decoding"
        st.caption(f"{better} is closer to the actual word on this image (CER {min(g.cer, b.cer) * 100:.1f}% vs {max(g.cer, b.cer) * 100:.1f}%).")
