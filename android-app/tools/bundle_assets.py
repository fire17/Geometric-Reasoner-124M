#!/usr/bin/env python3
"""Copy the exported int8 model + tables and a benchmark-pair sample into the APK assets.

assets/model/   blocks_int8.onnx, readout_int8.onnx, tok_emb_f16.bin, pos_emb_f32.bin, model_meta.json
assets/pairs.json  N pairs per (level, family) cell (default 5 -> 300 pairs)
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import APP, OUT, smoke_pairs  # noqa: E402

MODEL_FILES = ["blocks_int8.onnx", "readout_int8.onnx", "tok_emb_f16.bin", "pos_emb_f32.bin", "model_meta.json"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--art", type=Path, default=OUT)
    ap.add_argument("--per-cell", type=int, default=5)
    ap.add_argument("--pairs-only", action="store_true")
    args = ap.parse_args()
    assets = APP / "android" / "app" / "src" / "main" / "assets"
    (assets / "model").mkdir(parents=True, exist_ok=True)
    if not args.pairs_only:
        for f in MODEL_FILES:
            shutil.copy2(args.art / f, assets / "model" / f)
            print(f"copied {f} ({(args.art / f).stat().st_size / 1e6:.1f} MB)")
    pairs = [
        {
            "pair_id": r["pair_id"],
            "level": r["ext"]["x-demo-level-label"],
            "family": r["family"],
            "role": r["ext"].get("x-minibench-perturbation-role", ""),
            "changed_before": r["ext"].get("x-demo-changed-before", ""),
            "changed_after": r["ext"].get("x-demo-changed-after", ""),
            "original": r["original"],
            "perturbed": r["perturbed"],
        }
        for r in smoke_pairs(args.per_cell)
    ]
    (assets / "pairs.json").write_text(json.dumps(pairs, ensure_ascii=False))
    test_res = APP / "android" / "app" / "src" / "test" / "resources"
    test_res.mkdir(parents=True, exist_ok=True)
    (test_res / "pairs.json").write_text(json.dumps(pairs, ensure_ascii=False))
    print(f"pairs.json: {len(pairs)} pairs")


if __name__ == "__main__":
    main()
