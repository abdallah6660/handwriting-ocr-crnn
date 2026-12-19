"""Run this once after installing the requirements to confirm everything is wired up:

    python check_setup.py
"""
import sys
import time

import numpy as np

from src import config

print(f"Checkpoint path : {config.CHECKPOINT_PATH}")
if not config.CHECKPOINT_PATH.is_file():
    sys.exit("FAILED: best.pt was not found. Copy it next to app.py and run this again.")

from src.inference import load_engine  # noqa: E402  (imports torch, so keep it after the path check)

t0 = time.time()
engine = load_engine()
print(f"Device          : {engine.device_label}")
print(f"Loaded in       : {time.time() - t0:.1f}s")
print(f"Epoch / best CER: {engine.meta['epoch']} / {engine.meta['best_cer']:.4f}")
n = engine.num_parameters
print(f"Parameters      : {n:,}  " + ("(matches 10,831,760)" if n == config.REPORTED["parameters"] else "(DIFFERENT from 10,831,760!)"))

# A synthetic image with a dark stroke on white. We only check that the pipeline runs end to end.
img = np.full((120, 360), 255, np.uint8)
img[50:70, 40:320] = 20
pred = engine.predict(img, autocrop=True, beam_width=config.BEAM_WIDTH)
print(f"Model input     : {pred.prep.model_input.shape}")
print(f"Greedy / Beam   : {pred.greedy!r} / {pred.beam!r}  (text is meaningless for a bar; this is only a smoke test)")
print("\nOK. Start the app with:  streamlit run app.py")
