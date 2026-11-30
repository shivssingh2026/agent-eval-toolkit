"""Command line: agent-eval passk | tag | agree | swap."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

from .agreement import cohen_kappa, confusion_matrix, percent_agreement, swap_consistency, weighted_kappa
from .passk import load_results, summarize
from .trajectory import DESCRIPTIONS, tag_many


def cmd_passk(a):
    results = load_results(Path(a.results).read_text().splitlines(), threshold=a.threshold)
    out = summarize(results, ks=a.k, seed=a.seed)
    if a.json:
        print(json.dumps(out, indent=2))
        return
    print(f"{out['tasks']} tasks")
    print(f"{'metric':10} {'mean':>7}   95% CI (bootstrap over tasks)")
    for name, m in out["metrics"].items():
        print(f"{name:10} {m['mean']:7.3f}   [{m['ci95'][0]:.3f}, {m['ci95'][1]:.3f}]")


def cmd_tag(a):
    paths = sorted(p for x in a.paths for p in (Path(x).glob("*.jsonl") if Path(x).is_dir() else [Path(x)]))
    results = tag_many(paths)
    if a.json:
        print(json.dumps([r.as_dict() for r in results], indent=2))
        return
    for r in results:
        ev = "; ".join(f"{t} @ step {','.join(map(str, s))}" for t, s in r.tags.items()) or "-"
        print(f"{r.task:24} {r.model:10} reward={r.reward:<4g} {r.primary:20} {ev}")
    counts = Counter(r.primary for r in results)
    print("\nprimary labels:")
    for label, n in counts.most_common():
        print(f"  {label:20} {n:3}  {DESCRIPTIONS.get(label, '')}")


def cmd_agree(a):
    with open(a.csv, newline="") as fh:
        rows = list(csv.DictReader(fh))
    x = [r[a.col_a] for r in rows]
    y = [r[a.col_b] for r in rows]
    out = {"items": len(rows), "percent_agreement": percent_agreement(x, y), "cohen_kappa": cohen_kappa(x, y)}
    if a.ordinal:
        xi, yi = [float(v) for v in x], [float(v) for v in y]
        out["weighted_kappa_quadratic"] = weighted_kappa(xi, yi, scheme="quadratic")
        out["weighted_kappa_linear"] = weighted_kappa(xi, yi, scheme="linear")
    labels, m = confusion_matrix(x, y)
    out["confusion"] = {"labels": labels, "rows_are": a.col_a, "matrix": m}
    print(json.dumps(out, indent=2))


def cmd_swap(a):
    with open(a.csv, newline="") as fh:
        rows = list(csv.DictReader(fh))
    print(json.dumps(swap_consistency([r["original"] for r in rows], [r["swapped"] for r in rows]), indent=2))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="agent-eval", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("passk", help="pass@k and pass^k from a results JSONL")
    p.add_argument("results")
    p.add_argument("-k", type=int, nargs="+", default=[1, 3, 5])
    p.add_argument("--threshold", type=float, default=1.0, help="reward counted as a success")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_passk)
    p = sub.add_parser("tag", help="tag failure modes in trajectory JSONL files or folders")
    p.add_argument("paths", nargs="+")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_tag)
    p = sub.add_parser("agree", help="judge vs human agreement from a CSV")
    p.add_argument("csv")
    p.add_argument("--col-a", default="human")
    p.add_argument("--col-b", default="judge")
    p.add_argument("--ordinal", action="store_true", help="labels are ordered scores; add weighted kappa")
    p.set_defaults(fn=cmd_agree)
    p = sub.add_parser("swap", help="pairwise judge position-bias check (CSV with original,swapped)")
    p.add_argument("csv")
    p.set_defaults(fn=cmd_swap)
    a = ap.parse_args(argv)
    a.fn(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
