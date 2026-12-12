#!/usr/bin/env python3
"""Export the Sophontic Geometric Reasoner 124M to ONNX for on-device use.

Design choice (robustness): we export ONE pass graph `blocks + ln_f` that takes
`inputs_embeds [1,T,768]` + `attention_mask [1,T]` and returns post-ln_f hidden
`[1,T,768]`. The K=4 latent loop (shifted prior-token feedback, one slot per
pass) and the final readout run in the host (Kotlin / numpy) exactly like
holodiff.v5_chain_forward. This avoids data-dependent scatter ops inside ONNX,
keeps the graph tiny and standard, and lets the app show the latent trajectory.

The embedding tables and lm_head are exported SEPARATELY:
  * token_embedding  [50260,768]  (fp16 .bin, little-endian)  -> host gathers rows
  * position_embedding [1024,768] (fp32 .bin)
  * lm_head is NOT tied (checked below); we export a second tiny graph
    `readout.onnx`: hidden [1,768] -> logits [1,50260], int8-quantizable.

Outputs (to $GR_OUT, default app/build-artifacts):
  blocks_fp32.onnx (+ .data), blocks_int8.onnx, readout_fp32.onnx,
  readout_int8.onnx, tok_emb_f16.bin, pos_emb_f32.bin, model_meta.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, WEIGHTS, load_reference  # noqa: E402


class BlocksLnF(torch.nn.Module):
    """inputs_embeds [B,T,D] + attention_mask [B,T] -> post-ln_f hidden [B,T,D]."""

    def __init__(self, model):
        super().__init__()
        self.blocks = model.blocks
        self.ln_f = model.ln_f

    def forward(self, inputs_embeds, attention_mask):
        T = inputs_embeds.shape[1]
        pos = torch.arange(T, device=inputs_embeds.device)
        causal = pos[None, :] > pos[:, None]
        key_pad = (attention_mask == 0)[:, None, None, :]
        blocked = causal[None, None, :, :] | key_pad
        # finite large negative instead of -inf: identical softmax for any row
        # with >=1 allowed key (always true under causal masking: self key).
        mask = torch.zeros(blocked.shape, dtype=inputs_embeds.dtype).masked_fill(
            blocked, -1e9
        )
        x = inputs_embeds
        for block in self.blocks:
            x = block(x, mask)
        return self.ln_f(x)


class Readout(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.lm_head = model.lm_head

    def forward(self, hidden):  # [B, D] -> [B, V]
        return self.lm_head(hidden)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def export(model, out: Path, opset: int) -> None:
    import os

    # The pure-math SDPA path exports cleanly; force it off flash kernels.
    os.environ.setdefault("HOLODIFF_ALLOW_FLASH_SDPA", "0")
    blocks = BlocksLnF(model).eval()
    T = 48
    emb = torch.randn(1, T, 768) * 0.1
    am = torch.ones(1, T, dtype=torch.int64)
    torch.onnx.export(
        blocks,
        (emb, am),
        str(out / "blocks_fp32.onnx"),
        input_names=["inputs_embeds", "attention_mask"],
        output_names=["hidden"],
        dynamic_axes={
            "inputs_embeds": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "hidden": {0: "batch", 1: "seq"},
        },
        opset_version=opset,
        dynamo=False,
    )
    readout = Readout(model).eval()
    torch.onnx.export(
        readout,
        (torch.randn(1, 768),),
        str(out / "readout_fp32.onnx"),
        input_names=["hidden"],
        output_names=["logits"],
        dynamic_axes={"hidden": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=opset,
        dynamo=False,
    )


def quantize(out: Path, per_channel: bool) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    for name in ("blocks", "readout"):
        quantize_dynamic(
            str(out / f"{name}_fp32.onnx"),
            str(out / f"{name}_int8.onnx"),
            weight_type=QuantType.QInt8,
            per_channel=per_channel,
            op_types_to_quantize=["MatMul", "Gemm"],
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--per-channel", action="store_true")
    ap.add_argument("--variant", choices=["fp32", "int8", "all"], default="all",
                    help="fp32: keep fp32 graphs + f32 token table; int8: quantized graphs + f16 table")
    args = ap.parse_args()
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)

    model, tok, pos_rows = load_reference()
    te = model.token_embedding.weight.detach().numpy()
    pe = model.position_embedding.weight.detach().numpy()
    lm = model.lm_head.weight.detach().numpy()
    tied = bool(np.array_equal(te, lm))
    print(f"lm_head tied to token_embedding: {tied}  (max|diff|={np.abs(te - lm).max():.4g})")

    export(model, out, args.opset)
    pe.astype("<f4").tofile(out / "pos_emb_f32.bin")
    if args.variant in ("fp32", "all"):
        te.astype("<f4").tofile(out / "tok_emb_f32.bin")
    if args.variant in ("int8", "all"):
        # fp16 token table: 77MB instead of 154MB; the host upcasts rows.
        te.astype("<f2").tofile(out / "tok_emb_f16.bin")
        quantize(out, args.per_channel)
        if args.variant == "int8":
            for f in ("blocks_fp32.onnx", "readout_fp32.onnx"):
                (out / f).unlink()
    for junk in out.glob("*-inferred.onnx"):
        junk.unlink()

    meta = {
        "source_checkpoint": WEIGHTS.name,
        "source_sha256": "07ec2e4489b3bfdfaf5aa19e5b39221908ae73eae186ea2b7148fb35c78ce843",
        "vocab_rows": int(te.shape[0]),
        "n_embd": int(te.shape[1]),
        "position_rows": int(pos_rows),
        "n_latent": 4,
        "lm_head_tied": tied,
        "special_tokens": tok.special_token_ids,
        "eos_id": tok.eos_token_id,
        "hash_id": 21017,
        "space_id": 220,
        "true_id": 17821,
        "false_id": 25101,
        "variant": args.variant,
        "quant": {"per_channel": bool(args.per_channel), "weight_type": "QInt8"},
        "files": {},
    }
    for p in sorted(out.iterdir()):
        if p.suffix in (".onnx", ".bin", ".data"):
            meta["files"][p.name] = {"bytes": p.stat().st_size, "sha256": sha256(p)}
    (out / "model_meta.json").write_text(json.dumps(meta, indent=2))
    for k, v in meta["files"].items():
        print(f"{k:28s} {v['bytes'] / 1e6:8.1f} MB")


if __name__ == "__main__":
    main()
