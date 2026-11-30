import json
from pathlib import Path

from agent_eval.cli import main

EX = Path(__file__).resolve().parents[1] / "examples"


def test_passk_json(capsys):
    main(["passk", str(EX / "results_model_a.jsonl"), "-k", "1", "5", "--json"])
    out = json.loads(capsys.readouterr().out)
    assert out["tasks"] == 30 and {"pass@1", "pass^1", "pass@5", "pass^5"} <= set(out["metrics"])


def test_tag_json(capsys):
    main(["tag", str(EX / "trajectories"), "--json"])
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == 6 and rows[0]["primary"] == "PASS"


def test_agree_ordinal(capsys):
    main(["agree", str(EX / "judge_vs_human.csv"), "--ordinal"])
    out = json.loads(capsys.readouterr().out)
    assert out["items"] == 20 and 0 < out["weighted_kappa_quadratic"] <= 1


def test_swap(capsys):
    main(["swap", str(EX / "pairwise_swap.csv")])
    assert json.loads(capsys.readouterr().out)["pairs"] == 12
