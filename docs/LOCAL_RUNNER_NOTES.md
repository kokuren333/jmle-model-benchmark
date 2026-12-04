# Local Runner — Implementation Notes

Branch: `feat/local-runner` (base: upstream HEAD `3037d1f`).
Status as of 2026-12-04: implementation complete for the Transformers
reference route; **no GPU inference has been run through this code yet**
(GPU was reserved for the Phase 0.2 verification job). All validation so
far is CPU-only (see "Verification" below).

## What was built

| File | Role |
|---|---|
| `scripts/runners/base.py` | Backend interface (`Backend` protocol, `LogprobVector`, `GenerationResult`). Backends never see gold answers. |
| `scripts/runners/probability.py` | Token-boundary verification + option-score extraction (logsumexp normalization, `option_probability_mass`, missing = `None`, never zero-filled). |
| `scripts/runners/prompt.py` | User-turn rendering identical to the Jev protocol / Phase 0.1; answer prefix appended by manual string concatenation. |
| `scripts/runners/runner_core.py` | Per-item Direct / Reasoned scoring and items.jsonl record assembly (Jev fields + extension fields). |
| `scripts/runners/transformers_backend.py` | Reference backend: raw logits via a single forward pass; greedy `generate` for the Reasoned trace. torch/transformers imported lazily at `load()`. |
| `scripts/runners/mock_backend.py` | Deterministic CPU mock (char tokenizer, hash-based pseudo-logprobs) for dry runs and tests. Its outputs are not measurements. |
| `scripts/runners/llama_cpp_backend.py` | Stub with the implementation plan for the production route. |
| `scripts/run_local_benchmark.py` | YAML-matrix CLI runner: one run dir per matrix entry, resumable (skips question ids already in items.jsonl), writes manifest with model/weights/template/reasoning/probability-extraction metadata. |
| `scripts/convert_phase0_1.py` | Converts Phase 0.1 validation records (one prefix) into an items.jsonl run for score.py compatibility checks. |
| `configs/local_matrix.example.yaml` | Annotated example matrix (D + R entries). |
| `configs/medgemma2_e4b_bf16.yaml` | E4B BF16 matrix for the ai-server (paths point at the SSD weights dir). |
| `protocol/MEDGEMMA2_EXTENSION.md` | Protocol extension for generative local models. |
| `tests/test_local_runner.py` | CPU unit tests (probability math, boundary failure, prompt format, mock end-to-end, config parse). |

## Design decisions

- **Prefix is configuration, not code.** Candidates P00–P04 live in the
  run YAML (`prefixes:` map). Phase 0.1 measured P01 "回答：**" as the
  best-fitting candidate on MedGemma 2 E4B (mass median 99.94% over 20
  questions), with P02 "正解は **" also passing all criteria. The prefix
  is *not frozen*: cross-model validation (26B, Gemma 4 pair) and the
  dev-100 comparison are still open, so the runner takes the prefix id
  per matrix entry.
- **Manual concatenation instead of `continue_final_message=True`.**
  Phase 0.1 measured that the template API strips the trailing space of
  P04 ("Answer: "), silently changing the boundary under evaluation.
  The runner therefore renders the generation prompt as text and appends
  the prefix string directly.
- **Reasoned = two-stage, token ids preserved.** Generation runs with the
  model's thinking template; scoring reads logprobs at
  `prompt_ids + generated_ids + prefix_ids` without re-templating.
  Boundary assurance at token level: (a) the assembled id sequence must
  round-trip through decode→tokenize unchanged
  (`reasoning_boundary_verified`), (b) each label must be exactly one
  canonical token. This path is implemented but **not yet exercised on a
  real model** (GPU was unavailable during implementation).
- **Failures are counted, not converted.** Any label whose logprob cannot
  be acquired, or a backend exception, produces `status: "error"` records
  with the partial data preserved; existing scoring only consumes
  `status == "ok"` rows, and run success rate stays visible.
- **Latency separation.** `model_load_ms` is recorded once per run (and
  mirrored into each record); per-item `latency_ms` = generation +
  scoring forward time, excluding load. `prompt_eval_ms` is currently
  folded into `scoring_ms` in the Transformers route (recorded as null).
- **Weights manifest.** Full SHA-256 only for small metadata files
  (config/tokenizer/index); large shards are recorded by size. The
  llama.cpp route should hash the single GGUF file instead.
- **Manifest protocol hash** points at `protocol/PROTOCOL.md` (the real
  location), not the repo-root path the upstream Jev runner references.
- Existing scripts (`score.py`, `statistical_analysis.py`, `report.py`,
  `visualize.py`, `official_reconstruction.py`) are **unmodified**.

## Verification (all CPU-only, 2026-12-04)

1. `pytest tests/` — 12 passed (8 new + 4 pre-existing).
2. Real-tokenizer boundary check: `probability.verify_label_boundaries`
   with the actual MedGemma 2 E4B tokenizer (no weights loaded) on the
   Phase 0.1 five questions × P01/P02 reproduced the GPU-measured
   records exactly — label token ids (a=236746, b=236763, c=236755,
   d=236753, e=236744), boundary verdicts, and prompt token counts:
   **10/10 match**.
3. Mock dry run (`--dry-run --limit 3`, example config): both Direct and
   Reasoned entries produced items.jsonl + manifest, and the unmodified
   `scripts/score.py` summarized both runs.
4. Phase 0.1 conversion: `convert_phase0_1.py` (P01) produced 5-item and
   20-item runs; unmodified `score.py` consumed both (exact-set 2/5 and
   10/20 on those format-validation subsets — sanity values, not
   benchmark results). Converted runs carry `latency_ms = 0.0`
   placeholders because Phase 0.1 recorded no per-item latency.

## Not yet implemented / open

- **llama.cpp backend** (`llama_cpp_backend.py` is a stub): implement
  `/completion` with `n_probs` / `post_sampling_probs: false` /
  `return_tokens`, retry with larger `n_probs` on missing labels, and
  cross-check option logprobs against the Transformers reference on a
  fixed question set before any production run. (Per the project log,
  the ai-server toolchain blocker — sudo apt for cmake/gcc/nvcc — was
  resolved by Ren on 2026-12-04, so the llama.cpp CUDA build can proceed
  as a separate task.)
- **GPU smoke test of this runner** (5 → 20 questions, E4B BF16, D and R)
  once the GPU is free; in particular the Reasoned token-boundary
  round-trip on the real Gemma 4 template and `generate()` behavior of
  `Gemma4ForConditionalGeneration` under this code path.
- **Stratified subset selection** for the 100/300-question stages (the
  runner currently supports `limit`, explicit `ids`, and `ids_file`).
- **Paired statistics** vs Jev (McNemar, paired bootstrap, reasoning
  transition matrix) — analysis-side additions, not runner work.
- **Peak VRAM/RAM per item**: only run-level peak VRAM (Transformers
  route) is recorded in the manifest today.
- **GGUF quantization entries** (26B Q4_K_M etc.) in the matrix configs,
  once the llama.cpp route exists; E4B pair's primary quantization
  (BF16 vs Q8_0) is still to be frozen after the 20-question stability
  check under production context/reasoning settings.
- `weights_manifest` hashes only files < 100 MB; decide whether full
  shard hashes are wanted for the archival runs.
