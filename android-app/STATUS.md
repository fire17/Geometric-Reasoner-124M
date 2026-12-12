# STATUS: Geometric Reasoner Android

## Verification status (honest)

### Verified locally (Mac, 2026-12-12)
- Weights downloaded from the upstream release; sha256 `07ec2e44…ce843` matches the manifest.
- `tools/export_onnx.py` ran: `blocks_fp32.onnx` 340.4 MB → `blocks_int8.onnx` 85.7 MB; `readout_fp32.onnx` 154.4 MB → `readout_int8.onnx` 38.6 MB; `tok_emb_f16.bin` 77.2 MB; `pos_emb_f32.bin` 3.1 MB. The int8 model ships about **205 MB** to the device (85.7 + 38.6 + 77.2 + 3.1).
- lm_head is **untied** from the token embedding (max |Δ| = 0.155), so it is exported as its own graph.
- `tools/golden_tokens.py` ran: it rebuilt `vocab.json` (50257) + `merges.txt` (50000) from tiktoken's gpt2 ranks. A pure-Python BPE over the exported files matched tiktoken on **420/420** prompts (0 mismatches). It also wrote `golden_tokens.json` (20 prompts).

### Not verified locally (by instruction: CI is the source of truth)
- Parity (PyTorch vs ONNX fp32 vs ONNX int8): the local run was stopped when the plan moved to CI. See the CI parity-gate job for the numbers.
- The Kotlin unit tests and the APK build were not run locally. CI job A runs the tests and CI job D builds the APK.
- Nothing has run on a physical phone yet: on-device latency, memory, STT and TTS are all untested.

### CI results
(filled in from real CI logs below)
