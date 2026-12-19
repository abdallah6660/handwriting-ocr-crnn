# Handwriting Word Recognition (Streamlit GUI)

A dark-themed web interface for a trained **CRNN** (CNN + BiLSTM) handwritten **word** recognizer.
The model was trained with CTC loss on the IAM Handwriting Word Dataset. This app only runs
inference with the existing `best.pt`; it contains no training code and does not need the dataset.

> **Scope:** the model reads **one handwritten word per image**. It is not a line or full-page OCR.

## Features

| Page | What it does |
|---|---|
| **Upload** | PNG / JPG / JPEG upload, preview, Greedy and Beam Search predictions |
| **Draw** | Canvas for mouse, touch or pen, same pipeline and results |
| **Check the result** (on both pages) | Enter the real word: CER, WER, exact match, character-level diff |
| **Preprocessing preview** (on both pages) | Original → cleaned → the 32×256 image the network actually receives |
| **History** | Session history with thumbnails and both outputs; open any entry for details |
| **Model info** | Architecture, dataset, parameters, validation/test results |

Predictions are shown in large copyable boxes (hover a box and click the copy icon).

## Setup

Requires Python 3.9+.

```bash
# 1. create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

# 2. install PyTorch (pick the command for your machine at https://pytorch.org/get-started/locally/)
#    CPU only:
pip install torch --index-url https://download.pytorch.org/whl/cpu
#    NVIDIA GPU: use the CUDA command from the PyTorch site instead

# 3. install the rest
pip install -r requirements.txt

# 4. put best.pt in this folder (next to app.py), then verify
python check_setup.py

# 5. run
streamlit run app.py
```

The app opens at http://localhost:8501. It uses the GPU automatically when CUDA is available,
otherwise the CPU (the sidebar shows which one).

## Project structure

```
handwriting_gui/
├── app.py                # entry point: theme, model loading, sidebar, navigation
├── best.pt               # your trained checkpoint (you add this)
├── check_setup.py        # one-off sanity check for the checkpoint and pipeline
├── requirements.txt
├── .streamlit/config.toml  # dark theme and upload limit
├── assets/logo.svg
├── pages/
│   ├── 1_Upload.py
│   ├── 2_Draw.py
│   ├── 3_History.py
│   └── 4_Model_Info.py
└── src/
    ├── config.py         # sizes, paths, reported results
    ├── charset.py        # character mapping (CTC blank = 0)
    ├── model.py          # CRNN, identical to the training notebook
    ├── preprocessing.py  # training preprocessing + validation
    ├── decoding.py       # greedy and beam search
    ├── inference.py      # one-time model loading, device selection, prediction
    ├── metrics.py        # CER, WER, character alignment
    ├── history.py        # session history
    ├── views.py          # result, preprocessing and evaluation sections
    ├── ui.py             # CSS, cards, sidebar
    ├── canvas.py         # drawing canvas component
    └── canvas_frontend/index.html
```

## How preprocessing matches training

`preprocess_image` and `crop_to_ink` are copied from the notebook. For each image the app:
converts to grayscale (transparency becomes white) → inverts it if the background is dark →
optionally crops to the ink (sidebar toggle, on by default, as in the notebook's inference code) →
resizes to height 32 keeping the aspect ratio → pads with white or crops to width 256 →
scales to [-1, 1].

## Configuration

* `HWR_CHECKPOINT` environment variable: use a checkpoint at a different path.
* `src/config.py`: `IMG_WIDTH` (256, must match training), `BEAM_WIDTH` (5), upload limits.
* `.streamlit/config.toml`: colors and `maxUploadSize`.

## Troubleshooting

* **"Checkpoint not found"**: `best.pt` must sit next to `app.py`, or set `HWR_CHECKPOINT`.
* **"Missing key / size mismatch" when loading**: the checkpoint was trained with a different
  architecture or `IMG_WIDTH`/`RNN_*` settings than `src/config.py` and `src/model.py`.
* **Predictions look wrong on photos**: use dark ink on light paper, one word per image, and
  keep "Crop to the handwriting" on.
* **Fonts look different offline**: the UI font loads from Google Fonts and falls back to system fonts.

## Known limits

Words wider than about 8:1 are cut at the right edge; mouse drawings have constant stroke width so
accuracy is usually lower than on scans; there is no language model, so unclear words can come out
as non-words; only the 79 training characters can be predicted.
