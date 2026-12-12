#!/usr/bin/env python3
"""Merge parity shard JSONs, print the report, and gate on agreement.

Usage: parity_gate.py --min-agree 0.97 --report parity_report.json shard-*.json
Exit 1 if fp32 or int8 agreement with the PyTorch reference is below the
threshold, or if the merged set is incomplete (--expect-prompts).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

KEYS = ("pytorch", "onnx_fp32", "onnx_int8")


def summarize(docs: list[dict]) -> dict:
    rows = [r for d in docs for r in d["rows"]]
    n = len(rows)
    by_pair: dict[str, dict] = {}
    for r in rows:
        by_pair.setdefault(r["pair_id"], {})[r["side"]] = r

    def strict(k):
        return sum(
            int(p.get("original", {}).get(k) == p.get("original", {}).get("gold")
                and p.get("perturbed", {}).get(k) == p.get("perturbed", {}).get("gold"))
            for p in by_pair.values()
        )

    m32 = np.array([r["margin_fp32"] for r in rows]) if rows else np.zeros(1)
    m8 = np.array([r["margin_int8"] for r in rows]) if rows else np.zeros(1)
    return {
        "pairs": len(by_pair),
        "prompts": n,
        "gold_accuracy": {k: sum(r[k] == r["gold"] for r in rows) for k in KEYS},
        "strict_flips": {k: strict(k) for k in KEYS},
        "agree_with_pytorch": {k: sum(r[k] == r["pytorch"] for r in rows) for k in KEYS[1:]},
        "true_false_margin_absdiff_fp32_vs_int8_max": float(np.max(np.abs(m32 - m8))),
        "int8_min_abs_margin": float(np.min(np.abs(m8))),
        "labels_seen": sorted({r[k] for r in rows for k in KEYS}),
        "timing_per_shard": [d.get("timing", {}) for d in docs],
        "disagreements": [r for r in rows if len({r[k] for k in KEYS}) > 1],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("shards", nargs="+", type=Path)
    ap.add_argument("--min-agree", type=float, default=0.97)
    ap.add_argument("--expect-prompts", type=int, default=0)
    ap.add_argument("--report", type=Path, default=None)
    args = ap.parse_args()
    docs = [json.loads(p.read_text()) for p in args.shards]
    rep = summarize(docs)
    print(json.dumps(rep, indent=2))
    if args.report:
        args.report.write_text(json.dumps(rep, indent=2))
    n = rep["prompts"]
    lines = [
        "## Parity (smoke set)",
        f"pairs={rep['pairs']} prompts={n}",
        "| path | agree w/ PyTorch | gold acc | strict flips |",
        "|---|---|---|---|",
        f"| pytorch | - | {rep['gold_accuracy']['pytorch']}/{n} | {rep['strict_flips']['pytorch']}/{rep['pairs']} |",
    ]
    for k in KEYS[1:]:
        lines.append(f"| {k} | {rep['agree_with_pytorch'][k]}/{n} | {rep['gold_accuracy'][k]}/{n} | {rep['strict_flips'][k]}/{rep['pairs']} |")
    summary = "\n".join(lines)
    print(summary)
    import os

    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(summary + "\n")
    if args.expect_prompts and n != args.expect_prompts:
        print(f"PARITY FAIL: expected {args.expect_prompts} prompts, got {n}", file=sys.stderr)
        raise SystemExit(1)
    worst = min(rep["agree_with_pytorch"].values()) / max(1, n)
    if worst < args.min_agree:
        print(f"PARITY FAIL: worst agreement {worst:.3f} < {args.min_agree}", file=sys.stderr)
        raise SystemExit(1)
    print(f"PARITY OK: worst agreement {worst:.3f} >= {args.min_agree}")


if __name__ == "__main__":
    main()
