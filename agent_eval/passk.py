"""pass@k and pass^k estimators with bootstrap confidence intervals.

pass@k: probability that at least one of k sampled trials succeeds (unbiased estimator from
Chen et al., 2021, "Evaluating Large Language Models Trained on Code").
pass^k: probability that all k sampled trials succeed (the reliability metric used by tau-bench).
Both are estimated per task from n trials with c successes, then averaged over tasks.
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from math import comb
from typing import Iterable


def _check(n: int, c: int, k: int) -> None:
    if not (0 <= c <= n) or n < 1:
        raise ValueError(f"need 0 <= c <= n and n >= 1, got n={n}, c={c}")
    if not 1 <= k <= n:
        raise ValueError(f"need 1 <= k <= n, got k={k}, n={n}")


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k = 1 - C(n-c, k) / C(n, k), computed as a stable product."""
    _check(n, c, k)
    if n - c < k:
        return 1.0
    prob_all_fail = 1.0
    for i in range(n - c + 1, n + 1):
        prob_all_fail *= 1.0 - k / i
    return 1.0 - prob_all_fail


def pass_hat_k(n: int, c: int, k: int) -> float:
    """Unbiased pass^k = C(c, k) / C(n, k): chance that k trials drawn without replacement all pass."""
    _check(n, c, k)
    return comb(c, k) / comb(n, k)


def load_results(lines: Iterable[str], threshold: float = 1.0) -> dict[str, tuple[int, int]]:
    """Read JSONL rows {"task": str, "reward": float} into {task: (n_trials, n_successes)}."""
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for raw in lines:
        raw = raw.strip()
        if not raw:
            continue
        row = json.loads(raw)
        counts[row["task"]][0] += 1
        counts[row["task"]][1] += int(float(row["reward"]) >= threshold)
    return {t: (n, c) for t, (n, c) in counts.items()}


def bootstrap_ci(values: list[float], iters: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean, resampling tasks (not trials)."""
    if not values:
        raise ValueError("no values")
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(iters))
    lo = means[int(alpha / 2 * iters)]
    hi = means[min(iters - 1, int((1 - alpha / 2) * iters))]
    return lo, hi


def summarize(results: dict[str, tuple[int, int]], ks: Iterable[int] = (1, 3, 5), **ci_kwargs) -> dict:
    """Mean pass@k and pass^k over tasks with bootstrap CIs. Tasks with fewer than k trials are skipped for that k."""
    out = {"tasks": len(results), "metrics": {}}
    for k in ks:
        for name, fn in (("pass@", pass_at_k), ("pass^", pass_hat_k)):
            vals = [fn(n, c, k) for n, c in results.values() if n >= k]
            if not vals:
                continue
            lo, hi = bootstrap_ci(vals, **ci_kwargs)
            out["metrics"][f"{name}{k}"] = {"mean": sum(vals) / len(vals), "ci95": [lo, hi], "tasks": len(vals)}
    return out
