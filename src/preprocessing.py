"""Image preprocessing.

`preprocess_image` and `crop_to_ink` are copied unchanged from the training notebook, and
`prepare` chains the steps exactly like the notebook's `predict_array`:
invert dark backgrounds -> optional crop to ink -> resize to H=32 -> pad/crop to W=256 -> [-1, 1].
"""
from __future__ import annotations

import base64
import io
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from . import config


class InputError(ValueError):
    """The image cannot be used. The message is written for end users."""


# --------------------------------------------------------------------------- loading
def load_rgb(data: bytes) -> np.ndarray:
    """Decode uploaded bytes into an RGB uint8 array (transparency is flattened onto white)."""
    if not data:
        raise InputError("The file is empty. Choose another image.")
    if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise InputError(f"The file is larger than {config.MAX_UPLOAD_MB} MB. Use a smaller image.")
    try:
        img = Image.open(io.BytesIO(data))
        width, height = img.size
        if width * height > config.MAX_PIXELS:
            raise InputError("The image has too many pixels. Resize it to under 25 megapixels.")
        img.load()
        img = ImageOps.exif_transpose(img)
        has_alpha = img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info)
        if has_alpha:
            rgba = img.convert("RGBA")
            background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            img = Image.alpha_composite(background, rgba)
        return np.array(img.convert("RGB"), dtype=np.uint8)
    except InputError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        raise InputError("This file could not be read as an image. It may be corrupted or not a real PNG/JPG.")


def decode_data_url(data_url: str) -> np.ndarray:
    """Decode a `data:image/png;base64,...` string produced by the drawing canvas."""
    try:
        payload = data_url.split(",", 1)[1]
        return load_rgb(base64.b64decode(payload))
    except (IndexError, ValueError):
        raise InputError("The drawing could not be read. Press Clear and draw the word again.")


def rgb_to_gray(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


# --------------------------------------------------------------------------- notebook code
def preprocess_image(img: np.ndarray, target_h: int = None, target_w: int = None) -> np.ndarray:
    """Resize to target_h (keep aspect), pad/crop width to target_w. Returns float32 (1, H, W) in [-1, 1]."""
    target_h = target_h or config.IMG_HEIGHT
    target_w = target_w or config.IMG_WIDTH
    h, w = img.shape
    scale = target_h / h
    new_w = max(1, int(w * scale))
    img = cv2.resize(img, (new_w, target_h), interpolation=cv2.INTER_AREA)

    if new_w < target_w:
        img = np.pad(img, ((0, 0), (0, target_w - new_w)), mode="constant", constant_values=255)
    else:
        img = img[:, :target_w]

    img = img.astype(np.float32) / 255.0      # [0, 1]
    img = (img - 0.5) / 0.5                   # [-1, 1]
    return img[np.newaxis, :, :]              # (1, H, W)


def crop_to_ink(gray: np.ndarray, thresh: int = 200, pad_ratio: float = 0.1) -> np.ndarray:
    """Crop a white-background image to the bounding box of the dark strokes (+ small margin)."""
    ys, xs = np.where(gray < thresh)
    if len(ys) == 0:
        return gray
    h, w = gray.shape
    pad = max(4, int(pad_ratio * (ys.max() - ys.min() + 1)))
    return gray[max(0, ys.min() - pad):min(h, ys.max() + pad + 1), max(0, xs.min() - pad):min(w, xs.max() + pad + 1)]


# --------------------------------------------------------------------------- pipeline
@dataclass
class PreprocessResult:
    original_gray: np.ndarray
    cleaned: np.ndarray            # grayscale after the optional invert and crop (uint8)
    model_input: np.ndarray        # (1, H, W) float32 in [-1, 1]; this is what the network receives
    inverted: bool
    cropped: bool
    warnings: list[str] = field(default_factory=list)

    @property
    def model_input_image(self) -> np.ndarray:
        """The model input converted back to a uint8 image for display."""
        return np.clip((self.model_input[0] * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)


def prepare(gray: np.ndarray, autocrop: bool = True) -> PreprocessResult:
    """Validate a grayscale image and run the training preprocessing on it."""
    if gray.ndim != 2:
        raise InputError("Expected a single-channel image.")
    gray = gray.astype(np.uint8, copy=False)
    h, w = gray.shape
    if h < config.MIN_SIDE or w < config.MIN_SIDE:
        raise InputError(f"The image is too small ({w}x{h} px). Use an image at least {config.MIN_SIDE} px on each side.")

    inverted = bool(gray.mean() < 127)          # dark background -> invert (same rule as the notebook)
    work = 255 - gray if inverted else gray
    if not (work < config.INK_THRESHOLD).any():
        raise InputError("No handwriting was found. Use dark ink on a light background and try again.")

    cropped = False
    if autocrop:
        tight = crop_to_ink(work)
        cropped = tight.shape != work.shape
        work = tight

    warnings: list[str] = []
    ch, cw = work.shape
    if cw / ch > config.MAX_ASPECT_RATIO:
        warnings.append(
            "This image is much wider than a single word. The model reads one word at a time, "
            "so everything past the first few characters may be cut off. Crop to one word."
        )
    return PreprocessResult(
        original_gray=gray,
        cleaned=work,
        model_input=preprocess_image(work),
        inverted=inverted,
        cropped=cropped,
        warnings=warnings,
    )
