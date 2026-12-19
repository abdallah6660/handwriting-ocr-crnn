"""CTC decoders. Logic copied unchanged from the training notebook; only the torch dependency is
removed (callers pass numpy arrays)."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from . import config
from .charset import BLANK_IDX, IDX2CHAR


def greedy_decode(indices: list) -> str:
    """Collapse repeated tokens and remove blanks."""
    prev, chars = BLANK_IDX, []
    for idx in indices:
        if idx != BLANK_IDX and idx != prev:
            chars.append(IDX2CHAR.get(idx, ""))
        prev = idx
    return "".join(chars)


def beam_decode(log_probs, beam_width: int = None, prune: float = 1e-4) -> str:
    """
    Prefix beam search (no language model) on ONE sample.
    log_probs: (T, num_classes) array of log-softmax scores.
    Each beam keeps (p_blank, p_non_blank): probability of the prefix ending in blank / non-blank.
    """
    beam_width = beam_width or config.BEAM_WIDTH
    lp = log_probs.detach().float().cpu().numpy() if hasattr(log_probs, "detach") else np.asarray(log_probs)
    probs = np.exp(lp)
    T, C = probs.shape
    blank = BLANK_IDX

    beams = {(): (1.0, 0.0)}
    for t in range(T):
        p_t = probs[t]
        cand = np.nonzero(p_t > prune)[0]                  # skip near-zero characters (big speed-up)
        cand = cand[cand != blank]
        new = defaultdict(lambda: [0.0, 0.0])

        for prefix, (p_b, p_nb) in beams.items():
            p_tot = p_b + p_nb
            new[prefix][0] += p_tot * p_t[blank]                           # 1) extend with blank
            if prefix:
                new[prefix][1] += p_nb * p_t[prefix[-1]]                   # 2) repeat last char -> collapses, same prefix
            for c in cand:                                                 # 3) append a new char
                c = int(c)
                if prefix and prefix[-1] == c:
                    new[prefix + (c,)][1] += p_b * p_t[c]                  #    same char needs a blank in between
                else:
                    new[prefix + (c,)][1] += p_tot * p_t[c]

        beams = dict(sorted(new.items(), key=lambda kv: kv[1][0] + kv[1][1], reverse=True)[:beam_width])

    best = max(beams, key=lambda p: beams[p][0] + beams[p][1])
    return "".join(IDX2CHAR.get(i, "") for i in best)
