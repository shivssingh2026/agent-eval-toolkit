"""Agreement statistics for checking an LLM judge against human graders.

- cohen_kappa: chance-corrected agreement for categorical labels (pass/fail, error categories).
- weighted_kappa: for ordinal rubric scores (1-5), where a 4-vs-5 disagreement is milder than 1-vs-5.
- swap_consistency: for pairwise judges, does the verdict survive swapping the order of A and B?
"""
from __future__ import annotations

from collections import Counter
from typing import Hashable, Sequence


def confusion_matrix(a: Sequence[Hashable], b: Sequence[Hashable], labels: Sequence[Hashable] | None = None):
    """Return (labels, matrix) where matrix[i][j] counts items rated labels[i] by a and labels[j] by b."""
    if len(a) != len(b) or not a:
        raise ValueError("ratings must be non-empty and the same length")
    labels = list(labels) if labels is not None else sorted(set(a) | set(b), key=str)
    idx = {l: i for i, l in enumerate(labels)}
    m = [[0] * len(labels) for _ in labels]
    for x, y in zip(a, b):
        m[idx[x]][idx[y]] += 1
    return labels, m


def _kappa(m, weights):
    n = sum(map(sum, m))
    k = len(m)
    row = [sum(r) for r in m]
    col = [sum(m[i][j] for i in range(k)) for j in range(k)]
    observed = sum(weights[i][j] * m[i][j] for i in range(k) for j in range(k)) / n
    expected = sum(weights[i][j] * row[i] * col[j] for i in range(k) for j in range(k)) / (n * n)
    if expected == 0:
        return 1.0
    return 1.0 - observed / expected


def cohen_kappa(a, b, labels=None) -> float:
    """Cohen's kappa. 1 = perfect agreement, 0 = chance level, < 0 = worse than chance."""
    labels, m = confusion_matrix(a, b, labels)
    k = len(labels)
    w = [[0.0 if i == j else 1.0 for j in range(k)] for i in range(k)]
    return _kappa(m, w)


def weighted_kappa(a, b, labels=None, scheme: str = "quadratic") -> float:
    """Weighted kappa for ordinal labels. `labels` must be in order; defaults to sorted values."""
    labels, m = confusion_matrix(a, b, labels if labels is not None else sorted(set(a) | set(b)))
    k = len(labels)
    if k == 1:
        return 1.0
    p = 2 if scheme == "quadratic" else 1
    if scheme not in ("quadratic", "linear"):
        raise ValueError("scheme must be 'linear' or 'quadratic'")
    w = [[(abs(i - j) / (k - 1)) ** p for j in range(k)] for i in range(k)]
    return _kappa(m, w)


def percent_agreement(a, b) -> float:
    return sum(x == y for x, y in zip(a, b)) / len(a)


def swap_consistency(original: Sequence[str], swapped: Sequence[str]) -> dict:
    """Pairwise-judge position bias check.

    `original[i]` is the verdict ("A", "B" or "tie") when response 1 was shown as A; `swapped[i]` is the
    verdict for the same pair with the order reversed. A consistent judge flips A<->B (ties stay ties).
    """
    if len(original) != len(swapped) or not original:
        raise ValueError("need two non-empty verdict lists of the same length")
    flip = {"A": "B", "B": "A", "tie": "tie"}
    consistent = sum(flip[o] == s for o, s in zip(original, swapped))
    first = Counter()
    for o, s in zip(original, swapped):
        if flip[o] != s:
            first["A" if (o == "A" and s == "A") else "B" if (o == "B" and s == "B") else "other"] += 1
    n = len(original)
    return {"pairs": n, "consistency": consistent / n,
            "prefers_first_position": first["A"] / n, "prefers_second_position": first["B"] / n}
