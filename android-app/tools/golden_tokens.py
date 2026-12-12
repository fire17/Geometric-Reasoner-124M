#!/usr/bin/env python3
"""Export the tokenizer + prompt template for Kotlin, plus golden test vectors.

Writes (to app/tools/ and app/android/app/src/main/assets/tokenizer/):
  vocab.json        GPT-2 byte-level BPE vocab (token string -> id), 50257 entries
  merges.txt        GPT-2 merges, rank order (built from tiktoken mergeable ranks)
  template.json     special ids + the exact inference layout
  golden_tokens.json  [{prompt, input_ids, latent_positions, answer_position}]

The reference is the UPSTREAM code path (holodiff.tokenizer via tiktoken +
holodiff.v5_phase3_data.encode_v5_phase3_sequence), not a re-implementation.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import APP, CURRICULUM, encode_prompt  # noqa: E402


def bytes_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(
        range(ord("®"), ord("ÿ") + 1)
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


def build_vocab_merges(enc):
    """Reconstruct HF-style vocab.json + merges.txt from tiktoken's gpt2 ranks."""
    b2u = bytes_to_unicode()
    ranks: dict[bytes, int] = enc._mergeable_ranks  # noqa: SLF001
    to_str = lambda b: "".join(b2u[x] for x in b)  # noqa: E731
    vocab = {to_str(tb): r for tb, r in ranks.items()}
    vocab["<|endoftext|>"] = 50256
    # Recover each merge: the token's bytes split into two existing tokens
    # whose BPE (using only lower ranks) reproduces it. Standard tiktoken trick.
    merges = []
    for tb, rank in sorted(ranks.items(), key=lambda kv: kv[1]):
        if len(tb) == 1:
            continue
        parts = [bytes([b]) for b in tb]
        while len(parts) > 2:
            best = None
            for i in range(len(parts) - 1):
                r = ranks.get(parts[i] + parts[i + 1])
                if r is not None and r < rank and (best is None or r < best[0]):
                    best = (r, i)
            if best is None:
                break
            i = best[1]
            parts = parts[:i] + [parts[i] + parts[i + 1]] + parts[i + 2 :]
        assert len(parts) == 2, (tb, parts)
        merges.append(f"{to_str(parts[0])} {to_str(parts[1])}")
    return vocab, merges


def main() -> None:
    from holodiff.tokenizer import build_gpt2_coconut_tokenizer

    tok = build_gpt2_coconut_tokenizer()
    enc = tok.base_tokenizer
    vocab, merges = build_vocab_merges(enc)
    assets = APP / "android" / "app" / "src" / "main" / "assets" / "tokenizer"
    assets.mkdir(parents=True, exist_ok=True)
    (assets / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False))
    (assets / "merges.txt").write_text("#version: 0.2\n" + "\n".join(merges) + "\n")
    print(f"vocab={len(vocab)} merges={len(merges)}")

    template = {
        "base_vocab": tok.base_vocab_size,
        "n_vocab": tok.n_vocab,
        "eos_id": tok.eos_token_id,
        "pad_id": tok.pad_token_id,
        "start_latent_id": tok.start_latent_token_id,
        "latent_id": tok.latent_token_id,
        "end_latent_id": tok.end_latent_token_id,
        "hash_id": 21017,
        "space_id": 220,
        "true_id": 17821,
        "false_id": 25101,
        "n_latent": 4,
        "max_total_len": 1024,
        "pretokenize_regex": enc._pat_str,  # noqa: SLF001
        "layout": (
            "encode_ordinary(question + '\\n') + [start_latent] + [latent]*4 + "
            "[end_latent] + [21017 '###'] + [220 ' ']; latent_positions = "
            "[q+1..q+4]; answer_position = len-1 (the ' ' slot); question is "
            "truncated to 1024-8 tokens"
        ),
    }
    (assets / "template.json").write_text(json.dumps(template, indent=2))

    # Golden prompts: curriculum originals + perturbed + edge cases.
    prompts: list[str] = []
    rows = [json.loads(l) for l in CURRICULUM.read_text().splitlines() if l.strip()]
    for r in rows[::300][:8]:
        prompts += [r["original"]["prompt"], r["perturbed"]["prompt"]]
    prompts += [
        "Cats are mammals. Mammals are warm. Tom is a cat. True or false: Tom is warm.",
        "Every glorp is a zib.  Zibs are not  shiny!\nIs it true?  Émile's café — naïve 'quotes' 123,456.78 🙂",
        "x",
        "   leading spaces and trailing   ",
    ]
    golden = []
    for p in prompts:
        ids, lpos, apos = encode_prompt(tok, p)
        golden.append(
            {"prompt": p, "input_ids": ids, "latent_positions": lpos, "answer_position": apos}
        )
    out = APP / "tools" / "golden_tokens.json"
    out.write_text(json.dumps(golden, indent=1, ensure_ascii=False))
    test_res = APP / "android" / "app" / "src" / "test" / "resources"
    test_res.mkdir(parents=True, exist_ok=True)
    (test_res / "golden_tokens.json").write_text(json.dumps(golden, ensure_ascii=False))

    # Self-check: a pure-python BPE over the exported vocab/merges must match tiktoken.
    import regex

    ranks = {tuple(m.split(" ")): i for i, m in enumerate(merges)}
    b2u = bytes_to_unicode()
    pat = regex.compile(enc._pat_str)  # noqa: SLF001

    def bpe(word: str) -> list[str]:
        parts = list(word)
        while len(parts) > 1:
            pairs = [(ranks.get((parts[i], parts[i + 1]), 1 << 30), i) for i in range(len(parts) - 1)]
            r, i = min(pairs)
            if r == 1 << 30:
                break
            parts = parts[:i] + [parts[i] + parts[i + 1]] + parts[i + 2 :]
        return parts

    bad = 0
    for p in prompts + [r["original"]["prompt"] for r in rows[:400]]:
        text = p + "\n"
        ids = []
        for m in pat.findall(text):
            u = "".join(b2u[b] for b in m.encode("utf-8"))
            ids += [vocab[t] for t in bpe(u)]
        if ids != enc.encode_ordinary(text):
            bad += 1
    print(f"python-BPE-from-exported-files vs tiktoken mismatches: {bad}")
    print(f"wrote {out} ({len(golden)} prompts)")
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
