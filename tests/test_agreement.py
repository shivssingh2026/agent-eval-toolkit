import pytest

from agent_eval import cohen_kappa, confusion_matrix, swap_consistency, weighted_kappa

# Reference values were computed with sklearn.metrics.cohen_kappa_score when these tests were written.
H = [1, 2, 3, 4, 5, 3, 4, 2, 5, 1, 4, 4, 3, 2, 5]
J = [1, 3, 3, 4, 4, 3, 5, 2, 5, 2, 4, 3, 3, 1, 5]


def test_cohen_kappa_textbook_example():
    a = ["y"] * 25 + ["n"] * 25
    b = ["y"] * 20 + ["n"] * 5 + ["y"] * 10 + ["n"] * 15
    assert cohen_kappa(a, b) == pytest.approx(0.4)


def test_weighted_kappa_matches_sklearn():
    assert weighted_kappa(H, J, scheme="quadratic") == pytest.approx(0.8818897637795275)
    assert weighted_kappa(H, J, scheme="linear") == pytest.approx(0.7272727272727273)


def test_perfect_and_constant_agreement():
    assert cohen_kappa([1, 2, 3], [1, 2, 3]) == 1.0
    assert cohen_kappa(["x", "x"], ["x", "x"]) == 1.0


def test_confusion_matrix():
    labels, m = confusion_matrix(["a", "b", "a"], ["a", "a", "b"])
    assert labels == ["a", "b"] and m == [[1, 1], [1, 0]]
    with pytest.raises(ValueError):
        confusion_matrix([], [])


def test_swap_consistency():
    out = swap_consistency(["A", "B", "tie", "A"], ["B", "A", "tie", "A"])
    assert out["consistency"] == 0.75
    assert out["prefers_first_position"] == 0.25
    assert out["prefers_second_position"] == 0.0
