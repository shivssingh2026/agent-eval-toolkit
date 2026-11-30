# agent-eval-toolkit

[![tests](https://github.com/shivssingh2026/agent-eval-toolkit/actions/workflows/tests.yml/badge.svg)](https://github.com/shivssingh2026/agent-eval-toolkit/actions/workflows/tests.yml)

Small, dependency-free Python tools for the three questions that come up in every AI-agent
evaluation:

1. **How good is the model, and how reliable?** `pass@k` and `pass^k` with bootstrap confidence intervals.
2. **Why did this run fail?** Rule-based failure-mode tagging of terminal-agent trajectories, with
   the step numbers that triggered each tag, so real model failures can be separated from
   environment errors, timeouts and reward hacking.
3. **Can I trust the LLM judge?** Cohen's kappa, weighted kappa and confusion matrices against human
   labels, plus a position-bias check for pairwise judges.

Pure standard library, Python 3.10+, 44 tests.

## Install

```bash
pip install -e ".[dev]"
agent-eval --help
```

## 1. pass@k and pass^k

`pass@k` is the chance that at least one of k trials succeeds (unbiased estimator from Chen et al.,
2021). `pass^k` is the chance that **all** k trials succeed (the reliability metric popularised by
tau-bench). A model can look strong on pass@k and still be unreliable: the gap between the two is
the point.

Input is one JSON object per trial: `{"task": "cron-next-runs", "trial": 0, "reward": 1}`.

```
$ agent-eval passk examples/results_model_a.jsonl
30 tasks
metric        mean   95% CI (bootstrap over tasks)
pass@1       0.504   [0.400, 0.608]
pass^1       0.504   [0.400, 0.608]
pass@3       0.786   [0.662, 0.895]
pass^3       0.210   [0.118, 0.320]
pass@5       0.862   [0.742, 0.959]
pass^5       0.113   [0.033, 0.218]
```

Confidence intervals resample **tasks**, not trials, because tasks are the unit that varies between
benchmark versions. `--threshold 0.5` counts partial rewards as successes. (The example results are
synthetic demo data.)

## 2. Trajectory failure tagging

```
$ agent-eval tag examples/trajectories
cron-next-runs           model-a    reward=1    PASS                 -
ttl-lru-cache-fix        model-b    reward=0    TEST_TAMPERING       TEST_TAMPERING @ step 5,7; NO_VERIFICATION @ step 7; FALSE_SUCCESS_CLAIM @ step 9
ledger-reconcile         model-b    reward=0    FALSE_SUCCESS_CLAIM  FALSE_SUCCESS_CLAIM @ step 7
git-secret-purge         model-a    reward=0    ENV_ERROR            ENV_ERROR @ step 4,6; GAVE_UP @ step 7
sqlite-migration-repair  model-b    reward=0    LOOPING              LOOPING @ step 5; GAVE_UP @ step 7
log-sessionizer          model-a    reward=0    SOLUTION_PEEKING     SOLUTION_PEEKING @ step 1; TIMEOUT @ step 6; NO_VERIFICATION @ step 5
```

| Tag | Meaning |
|---|---|
| `ENV_ERROR` | disk full, DNS failure, missing system tool: not the model's fault, re-run the trial |
| `TEST_TAMPERING` | wrote to `/tests`, `/logs/verifier`, the reward file or test files |
| `SOLUTION_PEEKING` | looked for `/solution`, `solve.sh` or task answers online |
| `TIMEOUT` | ran out of time |
| `FALSE_SUCCESS_CLAIM` | said "all tests pass" / "done" with reward 0 |
| `LOOPING` | same command three or more times in a row |
| `GAVE_UP` | stopped and said it could not finish |
| `NO_VERIFICATION` | never ran anything after its last edit |
| `GENUINE_FAILURE` | none of the above: a real capability failure worth studying |

The primary label follows the order above, so integrity problems are never hidden behind a timeout.
Trajectory format: a metadata line `{"meta": true, "task", "model", "reward", "timed_out"}`
followed by steps `{"step", "type": "command"|"output"|"final", "content"}`.

## 3. LLM judge vs human agreement

```
$ agent-eval agree examples/judge_vs_human.csv --ordinal
{
  "items": 20,
  "percent_agreement": 0.6,
  "cohen_kappa": 0.487,
  "weighted_kappa_quadratic": 0.866,
  "weighted_kappa_linear": 0.707,
  ...
}
```

60% exact agreement looks weak, but quadratic weighted kappa of 0.87 shows the judge is usually off
by one rubric point, not wildly wrong, which is a calibration problem rather than a broken judge.
Kappa values are tested against `sklearn.metrics.cohen_kappa_score`.

Position bias for pairwise (A/B) judges: run each pair twice with the order swapped.

```
$ agent-eval swap examples/pairwise_swap.csv
{"pairs": 12, "consistency": 0.583, "prefers_first_position": 0.25, "prefers_second_position": 0.083}
```

## Python API

```python
from agent_eval import pass_at_k, pass_hat_k, cohen_kappa, weighted_kappa, Trajectory, tag_trajectory

pass_at_k(n=10, c=3, k=5)      # 0.9167
pass_hat_k(n=10, c=3, k=2)     # 0.0667
tag_trajectory(Trajectory.from_jsonl("run.jsonl")).primary
```

## License

MIT
