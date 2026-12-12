# STATUS: Geometric Reasoner Android

## Verification status (honest)

### Verified locally (Mac, 2026-12-12)
- Weights downloaded from the upstream release; sha256 `07ec2e44…ce843` matches the manifest.
- `tools/export_onnx.py` ran: `blocks_fp32.onnx` 340.4 MB → `blocks_int8.onnx` 85.7 MB; `readout_fp32.onnx` 154.4 MB → `readout_int8.onnx` 38.6 MB; `tok_emb_f16.bin` 77.2 MB; `pos_emb_f32.bin` 3.1 MB. The int8 model ships about **205 MB** to the device (85.7 + 38.6 + 77.2 + 3.1).
- lm_head is **untied** from the token embedding (max |Δ| = 0.155), so it is exported as its own graph.
- `tools/golden_tokens.py` ran: it rebuilt `vocab.json` (50257) + `merges.txt` (50000) from tiktoken's gpt2 ranks. A pure-Python BPE over the exported files matched tiktoken on **420/420** prompts (0 mismatches). It also wrote `golden_tokens.json` (20 prompts).

### Downloads (fork release `android-latest`, produced by CI)
- https://github.com/fire17/Geometric-Reasoner-124M/releases/download/android-latest/geometric-reasoner.apk (release build signed with the debug key, 295 MB)
- https://github.com/fire17/Geometric-Reasoner-124M/releases/download/android-latest/geometric-reasoner-debug.apk (298 MB)
- The APK is larger than the ~205 MB of model files because ONNX Runtime native libraries for arm64-v8a and x86_64 are added on top. Dropping x86_64 would shrink it.

### Not verified locally (by instruction: CI is the source of truth)
- Parity (PyTorch vs ONNX fp32 vs ONNX int8): the local run was stopped when the plan moved to CI. See the CI parity-gate job for the numbers.
- The Kotlin unit tests and the APK build were not run locally. CI job A runs the tests and CI job D builds the APK.
- Nothing has run on a physical phone yet: on-device latency, memory, STT and TTS are all untested.

### CI results: run 48950491522 (commit 7135f5c), from real CI logs
Run 48951317488 (commit 5bda6fd) also passed: all 9 jobs green, and it refreshed the `android-latest` release.
https://github.com/fire17/Geometric-Reasoner-124M/actions/runs/48950491522

| Job | Result |
|---|---|
| A · Kotlin tests + shell APK | ✅ success. RuleCheckerTest 5/5 and TokenizerGoldenTest 3/3 pass: the Kotlin BPE matches all 20 golden prompts token for token. BUILD SUCCESSFUL |
| B · export ONNX fp32 / int8 | ✅ success (both) |
| C · parity shards 0-3 | ✅ success (all 4) |
| G · parity gate | ✅ success: worst agreement 1.000 ≥ 0.97 |
| D · APK with int8 model | ✅ assembleDebug + assembleRelease; the APKs were uploaded as artifacts and attached to release `android-latest` |

**Parity on the smoke set** (first pair of every level×family cell: 60 pairs / 120 prompts):

| path | agrees with PyTorch | gold accuracy | strict flips |
|---|---|---|---|
| PyTorch (upstream adapter) | – | 120/120 | 60/60 |
| ONNX fp32 | 120/120 | 120/120 | 60/60 |
| ONNX int8 (+ fp16 token table) | 120/120 | 120/120 | 60/60 |

- No disagreements. Max |ΔTrue−False margin| between fp32 and int8 is 3.51 logits, and the smallest int8 |margin| is 5.58 logits, so no prediction comes close to flipping.
- int8 dynamic quantization is per-tensor (not per-channel). No fallback was needed.
- The rule checker (baseline commit) scored 530/600 = 0.883 on the 300 bundled pairs. Its misses were `If a X is P then it is a Y` and `Things that are both Xs and Ys are …`. Both forms were added in follow-up commit 5bda6fd. CI run 48951317488 job A then reported RuleCheckerTest 6/6 and **600/600 = 1.000** on the bundled pairs.

## 2026-12-12: CI split (commit 2e487af)
- **android-apk.yml** (fast build): the cold run 48952823374 took 2m32s, with a cache miss that exported int8 in 39s. The warm run 48953164735 took **67s** end to end: cache hit, export skipped, 22s assembleRelease with Gradle FROM-CACHE tasks. Both passed.
- APK: arm64-v8a only, **250,225,487 bytes** (was 295 MB with x86_64), sha256 `67a61e753e1d9efcbe76e698894dec85b9151d3a6e7c1e9609f3700e3edaf4fb`. It is on release `android-latest` (target 2e487af, which includes the ICU fix 3277ff4).
- **android-tests.yml** run 48952823360 (6m31s, non-blocking), all green:
  - Unit tests: RuleCheckerTest 6/6 (600/600 on the bundled pairs) and TokenizerGoldenTest 3/3.
  - Parity: fp32 and int8 each agree with PyTorch on 120/120; strict flips are 60/60 for all three paths.
  - **Emulator (x86_64, API 34)**: instrumented `OK (2 tests)`. The tokenizer matches all 20 golden prompts on the real Android ICU runtime. One int8 inference gave orig=True (p=0.996, 3.2 s cold) and pert=False (p=0.997, 1.3 s).
  - report-failure was skipped because nothing failed. Issues are disabled on the fork, so on a failure that job falls back to the job summary.
