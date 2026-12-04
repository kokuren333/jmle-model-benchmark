# Local Runner — Implementation Notes

Repository: kokuren333/jmle-model-benchmark `main` (forked from jev-jmle-benchmark HEAD `3037d1f`).
Status as of 2026-12-04 (updated): both backends are implemented. The
Transformers route is the raw-logit reference; the llama.cpp route
(llama-server) is the production route and passed a GPU smoke test on
MedGemma 2 E4B BF16 (Direct bit-exact against the Phase 0.3 cross-check;
Reasoned two-stage verified). See "Verification" below.

## What was built

| File | Role |
|---|---|
| `scripts/runners/base.py` | Backend interface (`Backend` protocol, `LogprobVector`, `GenerationResult`). Backends never see gold answers. |
| `scripts/runners/probability.py` | Token-boundary verification + option-score extraction (logsumexp normalization, `option_probability_mass`, missing = `None`, never zero-filled). |
| `scripts/runners/prompt.py` | User-turn rendering identical to the Jev protocol / Phase 0.1; answer prefix appended by manual string concatenation. |
| `scripts/runners/runner_core.py` | Per-item Direct / Reasoned scoring and items.jsonl record assembly (Jev fields + extension fields). |
| `scripts/runners/transformers_backend.py` | Reference backend: raw logits via a single forward pass; greedy `generate` for the Reasoned trace. torch/transformers imported lazily at `load()`. |
| `scripts/runners/mock_backend.py` | Deterministic CPU mock (char tokenizer, hash-based pseudo-logprobs) for dry runs and tests. Its outputs are not measurements. |
| `scripts/runners/llama_cpp_backend.py` | Production backend: spawns (or attaches to) llama-server, /completion-based logprob acquisition with `n_probs` escalation, `return_tokens` generation for the Reasoned trace. |
| `configs/medgemma2_llama_cpp.yaml` | llama.cpp matrix for the ai-server (E4B BF16 + 26B Q4_K_M, D + R each). |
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
  (config/tokenizer/index); large shards are recorded by size. For the
  llama.cpp route the model path is the single GGUF file, which
  `weights_manifest` now hashes in full (verified in the smoke run:
  the recorded hash matches the Phase 0.3 GGUF hash).
- **llama.cpp logprob acquisition.** `/completion` with a token-id
  prompt, `n_predict: 1`, `temperature: 0`, `n_probs: 200`,
  `post_sampling_probs: false` (the Phase 0.3-verified shape). The
  returned vector is lazy: a label outside the fetched top-N triggers a
  re-fetch with a larger `n_probs` (×8 ladder up to `max_n_probs`); a
  label still missing raises `LogprobUnavailableError` and the item is
  recorded as an error — never zero-filled.
- **BOS restoration at render time.** llama.cpp's `/apply-template`
  omits the BOS token (the server adds it for text prompts), while the
  HF rendering starts with `<bos>`; with token-id prompts the BOS would
  never be fed. The backend discovers the BOS id from the server's own
  vocab at load (`/tokenize` of an empty string with `add_special`) and
  prepends the BOS piece to the rendered prompt when it is missing.
  Without this, the first smoke run's prompts were all one token short
  and normalized option probabilities shifted by up to 0.30 against
  Phase 0.3; with it, agreement is exact (see Verification).
- **`return_tokens: true` for generation.** Without it llama-server
  leaves the response `tokens` field empty while `content` is full
  (first smoke run: Reasoned items silently scored trace-free). The
  backend now requests it and raises if a non-empty generation ever
  returns an empty token list.
- **One live spawned backend at a time.** A spawned llama-server holds
  ~9.5 GiB of VRAM; when the runner's backend cache misses, cached
  backends exposing `close()` are retired before the next backend is
  created (the first smoke run OOM'd a second server otherwise).
  Transformers/mock backends have no `close()` and keep the previous
  cache behaviour. `ctx_size` is a per-model server property: the
  llama.cpp config uses 8192 for both conditions of a model.
- **Manifest protocol hash** points at `protocol/PROTOCOL.md` (the real
  location), not the repo-root path the upstream Jev runner references.
- Existing scripts (`score.py`, `statistical_analysis.py`, `report.py`,
  `visualize.py`, `official_reconstruction.py`) are **unmodified**.

## Verification

CPU-only (2026-12-04):

1. `pytest tests/` — 23 passed (19 local-runner tests: 8 pre-existing
   plus 11 new llama.cpp tests against a fake in-memory llama-server —
   tokenize / detokenize round-trip, `enable_thinking` kwargs, BOS
   restoration, `n_probs` escalation, unavailable-label error,
   stop-reason mapping, Direct and Reasoned end-to-end, config wiring —
   plus 4 pre-existing repository tests).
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

GPU smoke test through this runner (2026-12-04, MedGemma 2 E4B BF16
GGUF, P01; config in /tmp, run ids `smoke-llamacpp-e4b-*`):

5. Direct, 2018A001–A005: all `status: ok`; prompt token counts
   (69/60/70/86/78), `option_probability_mass` and the normalized
   distributions reproduce the Phase 0.3 llama.cpp cross-check
   **exactly** (max normalized diff 0.0 on all five). Unmodified
   `score.py` aggregated the run (exact-set 2/5, matching the Phase 0.1
   sanity value for the same questions — not a benchmark result).
6. Reasoned, 2018A001–A003 (budget 1024): all `status: ok`, generated
   token ids preserved (1021 / 730 / 1024 tokens; stop reasons
   eos / eos / budget), `reasoning_boundary_verified` true on all,
   two-stage scoring on prompt ids + trace ids + prefix ids without
   re-templating. Unmodified `score.py` aggregated the run.
7. Server lifecycle: peak VRAM 9,522 MiB (Direct) / 9,590 MiB
   (Reasoned) for the server process; GPU temperature 42–66 °C across
   the smoke runs (peak during Reasoned generation at ~95% util);
   no llama-server process left running afterwards.

## Not yet implemented / open

- **Transformers-route GPU smoke test of this runner** (the llama.cpp
  route is verified; the reference route has only CPU/tokenizer-level
  verification so far): in particular the Reasoned token-boundary
  round-trip on the real Gemma 4 template and `generate()` behavior of
  `Gemma4ForConditionalGeneration` under this code path.
- **Gemma 4 26B matrix entries** for the llama.cpp config, once its
  GGUF conversion exists (separate task; download was still running).
- **Stratified subset selection** for the 100/300-question stages (the
  runner currently supports `limit`, explicit `ids`, and `ids_file`).
- **Paired statistics** vs Jev (McNemar, paired bootstrap, reasoning
  transition matrix) — analysis-side additions, not runner work.
- **Peak VRAM/RAM per item**: only run-level peak VRAM (Transformers
  route) is recorded in the manifest today.
- E4B pair's primary quantization (BF16 vs Q8_0) is still to be frozen
  after the 20-question stability check under production
  context/reasoning settings. (26B Q4_K_M entries are already in
  `configs/medgemma2_llama_cpp.yaml`.)
- `weights_manifest` hashes only files < 100 MB on the directory
  (Transformers) route; decide whether full shard hashes are wanted
  for the archival runs. The GGUF route already hashes in full.
- `prompt_eval_ms` is still recorded as null on both routes; the
  llama.cpp timings payload could populate it.
