"""Central configuration. Values mirror the training notebook's `config` namespace."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Checkpoint location. Override with the HWR_CHECKPOINT environment variable if needed.
CHECKPOINT_PATH = Path(os.environ.get("HWR_CHECKPOINT", ROOT / "best.pt"))

# Image / model geometry (must match training)
IMG_HEIGHT = 32
IMG_WIDTH = 256
RNN_HIDDEN = 256
RNN_LAYERS = 2
RNN_DROPOUT = 0.1

# Decoding
BEAM_WIDTH = 5

# Input validation
MAX_UPLOAD_MB = 10
MAX_PIXELS = 25_000_000
MIN_SIDE = 8
INK_THRESHOLD = 200            # same threshold as the notebook's crop_to_ink
MAX_ASPECT_RATIO = IMG_WIDTH / IMG_HEIGHT   # wider than this gets cropped by the model input

# History
MAX_HISTORY = 50

# Results reported for the trained model (shown on the Model Info page)
REPORTED = {
    "parameters": 10_831_760,
    "val_cer": 11.68,
    "test_cer_beam": 9.12,
    "test_wer_beam": 24.33,
}
