from math import comb

import pytest

from agent_eval import bootstrap_ci, pass_at_k, pass_hat_k, summarize
from agent_eval.passk import load_results


@pytest.mark.parametrize("n,c,k", [(10, 3, 1), (10, 3, 5), (8, 0, 3), (8, 8, 8), (20, 7, 4), (5, 4, 2)])
def test_pass_at_k_matches_closed_form(n, c, k):
    assert pass_at_k(n, c, k) == pytest.approx(1 - comb(n - c, k) / comb(n, k))


def test_known_values():
    assert pass_at_k(10, 3, 1) == pytest.approx(0.3)
    assert pass_at_k(10, 3, 5) == pytest.approx(1 - 21 / 252)
    assert pass_hat_k(10, 3, 1) == pytest.approx(0.3)
    assert pass_hat_k(10, 3, 2) == pytest.approx(3 / 45)
    assert pass_hat_k(10, 3, 4) == 0.0


def test_pass_at_k_is_one_when_failures_fewer_than_k():
    assert pass_at_k(5, 3, 3) == 1.0


def test_pass_hat_k_never_exceeds_pass_at_k():
    for n in range(1, 12):
        for c in range(n + 1):
            for k in range(1, n + 1):
                assert pass_hat_k(n, c, k) <= pass_at_k(n, c, k) + 1e-12


@pytest.mark.parametrize("args", [(0, 0, 1), (5, 6, 1), (5, 2, 0), (5, 2, 6)])
def test_invalid_inputs(args):
    with pytest.raises(ValueError):
        pass_at_k(*args)


def test_load_results_threshold():
    rows = ['{"task": "a", "reward": 1}', '{"task": "a", "reward": 0.5}', "", '{"task": "b", "reward": 0}']
    assert load_results(rows) == {"a": (2, 1), "b": (1, 0)}
    assert load_results(rows, threshold=0.5) == {"a": (2, 2), "b": (1, 0)}


def test_bootstrap_ci_is_deterministic_and_brackets_mean():
    vals = [0.0, 0.2, 0.5, 0.9, 1.0, 0.4]
    lo, hi = bootstrap_ci(vals, seed=3)
    assert (lo, hi) == bootstrap_ci(vals, seed=3)
    assert lo <= sum(vals) / len(vals) <= hi


def test_summarize_skips_tasks_with_too_few_trials():
    out = summarize({"a": (5, 2), "b": (2, 2)}, ks=[1, 3])
    assert out["metrics"]["pass@1"]["tasks"] == 2
    assert out["metrics"]["pass@3"]["tasks"] == 1
