"""Shared helpers for the export / parity / golden-token tools.

Everything here re-uses the upstream PyTorch runtime from the cloned repo
(src/demo/models/pytorch/holodiff) so the reference path is the original code,
not a re-implementation.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
APP = HERE.parent
LAB = APP.parent
# In the fork, android-app/ sits at the repo root next to demo/; locally fall back to ../src.
_DEFAULT_SRC = APP.parent if (APP.parent / "demo" / "models").is_dir() else LAB / "src"
SRC = Path(os.environ.get("GR_SRC", _DEFAULT_SRC))
RUNTIME = SRC / "demo" / "models" / "pytorch"
CURRICULUM = SRC / "demo" / "data" / "curriculum" / "test-curriculum.jsonl"
WEIGHTS = Path(
    os.environ.get(
        "GR_WEIGHTS", LAB / "weights" / "sophontic-reasoner-phase4b-step1000.safetensors"
    )
)
OUT = Path(os.environ.get("GR_OUT", APP / "build-artifacts"))

# The upstream adapter uses max_total_len = position rows (1024).
MAX_TOTAL_LEN = 1024
N_LATENT = 4

if str(RUNTIME) not in sys.path:
    sys.path.insert(0, str(RUNTIME))


def load_reference():
    """Load model + tokenizer exactly like sophontic_geometric_reasoning._load_model."""
    import torch  # noqa: F401
    from safetensors.torch import load_file

    from holodiff.gpt2 import GPT2CoconutConfig, GPT2CoconutModel
    from holodiff.tokenizer import build_gpt2_coconut_tokenizer

    tok = build_gpt2_coconut_tokenizer()
    state = load_file(str(WEIGHTS), device="cpu")
    rows, dim = state["token_embedding.weight"].shape
    pos_rows = state["position_embedding.weight"].shape[0]
    n_layer = 1 + max(int(k.split(".")[1]) for k in state if k.startswith("blocks."))
    cfg = GPT2CoconutConfig(
        vocab_size=int(rows),
        max_seq_len=int(pos_rows),
        n_layer=n_layer,
        n_head=12,
        n_embd=int(dim),
        layer_norm_epsilon=1e-5,
    )
    model = GPT2CoconutModel(cfg, latent_token_id=tok.latent_token_id)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, tok, int(pos_rows)


def encode_prompt(tok, prompt: str):
    """Exact upstream inference encoding for one prompt (no padding)."""
    from holodiff.v5_phase3_data import encode_v5_phase3_sequence

    ids, lpos, apos, _rstart, slen = encode_v5_phase3_sequence(
        tok, prompt, None, None, max_total_len=MAX_TOTAL_LEN
    )
    return ids, lpos, apos


def shard(items, index: int, count: int):
    """Deterministic round-robin shard."""
    return [x for i, x in enumerate(items) if i % count == index]


def smoke_pairs(per_cell: int = 1):
    """First `per_cell` pairs for each (level, family) cell, in file order."""
    seen: dict[tuple[str, str], int] = {}
    out = []
    for line in CURRICULUM.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        key = (r["ext"]["x-demo-level-id"], r["family"])
        if seen.get(key, 0) >= per_cell:
            continue
        seen[key] = seen.get(key, 0) + 1
        out.append(r)
    return out
