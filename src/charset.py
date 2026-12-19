"""Character mapping. Copied unchanged from the training notebook (CTC blank = 0)."""

ALPHABET = " !\"#&'()*+,-./0123456789:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
BLANK_IDX = 0
CHAR2IDX = {c: i + 1 for i, c in enumerate(ALPHABET)}
IDX2CHAR = {i + 1: c for i, c in enumerate(ALPHABET)}
IDX2CHAR[BLANK_IDX] = "<B>"
NUM_CLASSES = len(ALPHABET) + 1  # 79 characters + CTC blank = 80


def unsupported_chars(text: str) -> list[str]:
    """Characters in `text` that the model can never output (not in the training alphabet)."""
    seen: list[str] = []
    for ch in text:
        if ch not in CHAR2IDX and ch not in seen:
            seen.append(ch)
    return seen
