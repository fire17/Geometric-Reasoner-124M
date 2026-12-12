# Geometric Reasoner — Android (on-device)

An Android app that runs the **Sophontic Geometric Reasoner 124M** (GPT-2 124M + 4 COCONUT latent
passes) fully on the phone with ONNX Runtime. It needs no network. The model is a single-token
classifier-reasoner: you give it facts plus a question ending in `True or false: …`, and it returns
one token (`True` / `False`).

## What's in the app

| Tab | What it does |
|---|---|
| **Chat** | Type facts + question, or dictate them with the 🎤 button (Android `SpeechRecognizer`, offline preferred). Shows the answer token, the top-5 token probabilities, P(True)/P(False), latency and token count. The local rule checker's verdict appears beside it as verification. Answers are read aloud with Android TTS (toggle). |
| **Flip Lab** | 300 bundled benchmark pairs (5 per level×family cell from `demo/data/curriculum/test-curriculum.jsonl`). Runs the original and the perturbed prompt, then shows whether the answer flipped and whether it was a *strict* flip (both answers correct). Keeps a session tally. |
| **Tools** | A symbolic forward-chaining checker for the rule-chain format (`X are Y`, `Every/Each X is (not) a Y`, `X are not Y`, `Every thing that is both a X and a Y is Z`, `Xs are older than Ys`, `Name is a X`). It shows the derivation trace. |

## How inference works (exactly like `holodiff.v5_chain_forward`)

```
ids = encode_ordinary(question + "\n") + [<|start-latent|>] + [<|latent|>]*4 + [<|end-latent|>] + [### (21017)] + [" " (220)]
latent_positions = [q+1 .. q+4]     answer_position = len(ids)-1   (the " " slot)

emb = tok_emb[ids] + pos_emb[0..T)
repeat 4×:  h = blocks+ln_f(emb);  emb[lp_i] = h[lp_i - 1]     # shifted prior-token feedback, one slot per pass
h = blocks+ln_f(emb);  logits = lm_head(h[answer_position])    # readout
```

The exported files are:

- `blocks_int8.onnx`: the 12 GPT-2 blocks + ln_f, `inputs_embeds[1,T,768] + attention_mask[1,T] → hidden[1,T,768]`, with int8 dynamic quantization of MatMul weights.
- `readout_int8.onnx`: the untied `lm_head`, `hidden[1,768] → logits[1,50260]`. The checkpoint's lm_head is **not** tied to the token embedding (max |Δ| = 0.155).
- `tok_emb_f16.bin` (fp16, memory-mapped) and `pos_emb_f32.bin`.

The latent loop runs in Kotlin (`OnnxReasoner.kt`). This keeps data-dependent scatter out of the ONNX
graph, and `tools/parity.py` mirrors the Kotlin loop line for line in numpy.

## Layout

```
android-app/
  android/                Gradle project (Kotlin + Jetpack Compose, minSdk 26, onnxruntime-android 1.32.0)
    app/src/main/kotlin/dev/fire17/geometric/
      ml/Gpt2Tokenizer.kt     exact GPT-2 byte-level BPE + V5 template (unit-tested vs golden_tokens.json)
      ml/OnnxReasoner.kt      K=4 latent loop + readout on ONNX Runtime
      tools/RuleChecker.kt    symbolic checker
      MainActivity.kt         Chat / Flip Lab / Tools (Compose), STT + TTS
      ModelStore.kt           assets → filesDir unpack, lazy session load
    app/src/main/assets/tokenizer/{vocab.json,merges.txt,template.json}
    app/src/main/assets/pairs.json
    app/src/main/assets/model/   (filled by CI; git-ignored)
  tools/
    export_onnx.py        checkpoint → ONNX (fp32 | int8) + embedding tables + model_meta.json
    parity.py             PyTorch (upstream adapter) vs ONNX fp32 vs ONNX int8, shardable
    parity_gate.py        merge shards, print table, fail below threshold
    golden_tokens.py      vocab.json/merges.txt/template.json + golden_tokens.json from the upstream tokenizer
    bundle_assets.py      local helper: copy model + pairs into assets
    requirements.txt      pinned Python deps (torch CPU)
.github/workflows/android-apk.yml
```

## CI: two independent workflows

**`android-apk.yml` (fast build, nothing blocks it).** It restores the int8 model from `actions/cache`. The key is the weights sha256 plus the hash of the export tooling and tokenizer template. Only on a cache miss does it download the weights (sha256-checked) and export int8. It then runs a single `assembleRelease` for arm64-v8a, debug-key signed, with `-x lint -x test` and the Gradle build/configuration cache. It writes the APK size and sha256 to the job summary and updates the **`android-latest`** release.

**`android-tests.yml` (parallel, non-blocking).** It runs:
- Kotlin unit tests.
- The ONNX caches (same key; export on a miss).
- 4 parity shards (PyTorch vs ONNX fp32 vs int8) plus a gate.
- **android-runtime**: an x86_64 API 34 emulator runs instrumented tests on the real Android runtime. They check the tokenizer against `golden_tokens.json` under ICU regex and run int8 inference on one original/perturbed pair. This catches Android-only failures such as the `UNICODE_CHARACTER_CLASS` crash. The x86_64 APK is built only here (`-Pabi=x86_64`).

On any failure a final job opens or comments on the issue "CI tests failing".

## Local use

```bash
uv venv --python 3.12 .venv && VIRTUAL_ENV=.venv uv pip install -r android-app/tools/requirements.txt
GR_WEIGHTS=/path/to/sophontic-reasoner-phase4b-step1000.safetensors \
  .venv/bin/python android-app/tools/export_onnx.py --variant all
.venv/bin/python android-app/tools/parity.py          # gates at 0.97 agreement
.venv/bin/python android-app/tools/bundle_assets.py   # copy model + pairs into assets
cd android-app/android && ./gradlew testDebugUnitTest assembleDebug
```
