#!/usr/bin/env python3
"""Parity: original PyTorch path vs fp32 ONNX vs int8 ONNX on the smoke set.

Smoke set = first pair of every (level, family) cell in test-curriculum.jsonl
(10 levels x 6 families = 60 pairs = 120 prompts: original + perturbed).

(a) PyTorch: the UPSTREAM adapter function `_predict_batch` from
    demo/models/pytorch/sophontic_geometric_reasoning.py (batched, padded,
    v5_chain_forward) -- unmodified reference.
(b)/(c) ONNX: a host-side K=4 latent loop in numpy that mirrors exactly what
    the Kotlin app does (OnnxReasoner.kt): gather token rows + position rows,
    4 update passes (slot lp_i <- hidden[lp_i - 1]), 1 readout pass,
    lm_head on hidden[answer_position].

Sharding: --shard i --shards n evaluates pairs i, i+n, ... and writes
per-pair rows to --out-json; tools/parity_gate.py merges shards and gates.
Without sharding it does both and gates itself (--min-agree).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, RUNTIME, encode_prompt, load_reference, shard, smoke_pairs  # noqa: E402


class OnnxReasoner:
    def __init__(self, art: Path, variant: str):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        prov = ["CPUExecutionProvider"]
        self.blocks = ort.InferenceSession(str(art / f"blocks_{variant}.onnx"), so, providers=prov)
        self.readout = ort.InferenceSession(str(art / f"readout_{variant}.onnx"), so, providers=prov)
        meta = json.loads((art / "model_meta.json").read_text())
        V, D, P = meta["vocab_rows"], meta["n_embd"], meta["position_rows"]
        # int8 ships the fp16 table (what the APK uses); fp32 uses the fp32 table.
        if variant == "int8":
            self.te = np.fromfile(art / "tok_emb_f16.bin", dtype="<f2").reshape(V, D)
        else:
            self.te = np.fromfile(art / "tok_emb_f32.bin", dtype="<f4").reshape(V, D)
        self.pe = np.fromfile(art / "pos_emb_f32.bin", dtype="<f4").reshape(P, D)

    def run(self, ids, lpos, apos):
        T = len(ids)
        emb = (self.te[np.asarray(ids)].astype(np.float32) + self.pe[:T])[None]
        am = np.ones((1, T), dtype=np.int64)
        for lp in lpos:
            h = self.blocks.run(["hidden"], {"inputs_embeds": emb, "attention_mask": am})[0]
            emb = emb.copy()
            emb[0, lp] = h[0, lp - 1]  # shifted prior-token feedback (lp >= 1 always)
        h = self.blocks.run(["hidden"], {"inputs_embeds": emb, "attention_mask": am})[0]
        return self.readout.run(["logits"], {"hidden": h[:, apos]})[0][0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp32-art", type=Path, default=OUT)
    ap.add_argument("--int8-art", type=Path, default=OUT)
    ap.add_argument("--per-cell", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--min-agree", type=float, default=0.97)
    args = ap.parse_args()

    import torch

    sys.path.insert(0, str(RUNTIME))
    from sophontic_geometric_reasoning import _predict_batch

    torch.set_num_threads(max(1, torch.get_num_threads()))
    model, tok, max_len = load_reference()
    pairs = shard(smoke_pairs(args.per_cell), args.shard, args.shards)
    prompts, gold, pair_ids = [], [], []
    for r in pairs:
        prompts += [r["original"]["prompt"], r["perturbed"]["prompt"]]
        gold += [r["original"]["answer"], r["perturbed"]["answer"]]
        pair_ids += [r["pair_id"], r["pair_id"]]
    print(f"shard {args.shard}/{args.shards}: {len(pairs)} pairs, {len(prompts)} prompts", flush=True)

    t0 = time.time()
    torch_out: list[str] = []
    for i in range(0, len(prompts), 8):
        torch_out += _predict_batch(model, tok, prompts[i : i + 8], max_len, torch.device("cpu"))
    timing = {"pytorch_s_per_prompt": (time.time() - t0) / max(1, len(prompts))}
    print(f"pytorch done in {time.time() - t0:.1f}s", flush=True)

    outs = {"pytorch": torch_out}
    margins = {}
    for variant, art in (("fp32", args.fp32_art), ("int8", args.int8_art)):
        r = OnnxReasoner(art, variant)
        o, ms, mg = [], [], []
        for p in prompts:
            ids, lpos, apos = encode_prompt(tok, p)
            s = time.time()
            logits = r.run(ids, lpos, apos)
            ms.append(time.time() - s)
            o.append(tok.decode([int(np.argmax(logits))]).strip())
            mg.append(float(logits[17821] - logits[25101]))
        outs[f"onnx_{variant}"] = o
        margins[variant] = mg
        timing[f"onnx_{variant}_s_per_prompt"] = float(np.mean(ms)) if ms else 0.0
        print(f"onnx {variant} done", flush=True)

    rows = [
        {
            "pair_id": pair_ids[i],
            "side": "original" if i % 2 == 0 else "perturbed",
            "gold": gold[i],
            **{k: v[i] for k, v in outs.items()},
            "margin_fp32": margins["fp32"][i],
            "margin_int8": margins["int8"][i],
        }
        for i in range(len(prompts))
    ]
    shard_doc = {"shard": args.shard, "shards": args.shards, "timing": timing, "rows": rows}
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(shard_doc, indent=1))

    from parity_gate import summarize

    report = summarize([shard_doc])
    print(json.dumps(report, indent=2))
    if args.shards == 1:
        worst = min(report["agree_with_pytorch"].values()) / max(1, report["prompts"])
        if worst < args.min_agree:
            print(f"PARITY FAIL: worst agreement {worst:.3f} < {args.min_agree}", file=sys.stderr)
            raise SystemExit(1)
        print(f"PARITY OK: worst agreement {worst:.3f} >= {args.min_agree}")


if __name__ == "__main__":
    main()
