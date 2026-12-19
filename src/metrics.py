"""CER / WER and a character-level alignment used to highlight differences.

CER and WER follow the notebook's definitions (edit distance divided by the length of the ground
truth, with a minimum divisor of 1). For one word per image, WER is 0% or 100%.
The alignment is a Levenshtein backtrace, so substitutions + deletions + insertions always equals
the edit distance behind the CER.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


def edit_distance(a: Sequence, b: Sequence) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def cer(pred: str, truth: str) -> float:
    return edit_distance(pred, truth) / max(len(truth), 1)


def wer(pred: str, truth: str) -> float:
    return edit_distance(pred.split(), truth.split()) / max(len(truth.split()), 1)


def align(truth: str, pred: str) -> list[tuple[str, str, str]]:
    """Return a list of (op, truth_char, pred_char).

    op is one of:  match | sub (wrong character) | del (character the model missed) |
                   ins (extra character the model added).
    """
    n, m = len(truth), len(pred)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (truth[i - 1] != pred[j - 1]))

    ops: list[tuple[str, str, str]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (truth[i - 1] != pred[j - 1]):
            ops.append(("match" if truth[i - 1] == pred[j - 1] else "sub", truth[i - 1], pred[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            ops.append(("del", truth[i - 1], ""))
            i -= 1
        else:
            ops.append(("ins", "", pred[j - 1]))
            j -= 1
    return ops[::-1]


@dataclass
class Evaluation:
    pred: str
    truth: str
    cer: float
    wer: float
    exact: bool
    substitutions: int
    deletions: int
    insertions: int
    ops: list[tuple[str, str, str]]


def evaluate(pred: str, truth: str, ignore_case: bool = False) -> Evaluation:
    if ignore_case:
        pred, truth = pred.lower(), truth.lower()
    ops = align(truth, pred)
    count = lambda name: sum(1 for op, _, _ in ops if op == name)
    return Evaluation(
        pred=pred,
        truth=truth,
        cer=cer(pred, truth),
        wer=wer(pred, truth),
        exact=pred == truth,
        substitutions=count("sub"),
        deletions=count("del"),
        insertions=count("ins"),
        ops=ops,
    )
