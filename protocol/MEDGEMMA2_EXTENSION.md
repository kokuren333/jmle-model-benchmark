# Protocol Extension: Generative Local Models (MedGemma 2 / Gemma 4)

This document extends `PROTOCOL.md` for locally-run generative models. The
base protocol is unchanged: same dataset (JMedQA 2018–2026), same input
information, same option space, same top-k / exact-set scoring, and the
same calibration and selective-prediction analyses.

What changes is only the probability-extraction layer (Layer 2 of 4):
Jev returns native option probabilities from a structured decisions API,
whereas generative models are scored through a model-specific adapter —
next-token likelihood at a fixed answer position. Reports must describe
this as a *shared evaluation protocol with model-specific probability
extraction*, not as an identical inference protocol.

## Probability extraction

```yaml
probability_extraction:
  method: next_token_likelihood
  scoring_position: first_answer_label
  normalization: original_option_set

answer_prefix:
  selected: null            # frozen after Phase 0.1/0.2 validation
  candidates:
    - "回答："
    - "回答：**"
    - "正解は **"
    - "正解は"
    - "Answer: "
  shared_across_models: preferred
  shared_across_direct_reasoned: true
  freeze_before_main_run: true

label_policy:
  original_option_labels: true
  canonical_case: lowercase
  verify_token_boundary: true
  aliases: disabled_by_default
  fixed_five_options: false

logit_processing:
  source: raw_model_logits
  grammar: false
  logit_bias: false
  temperature_rescaling: false
```

## Rules

- The answer prefix is a fixed, semantically neutral assistant prefill,
  appended by manual concatenation to the rendered generation prompt
  (chat-template `continue_final_message` is not used; it was measured to
  strip a trailing space and thereby change the evaluated boundary).
- For every option label, the token boundary is verified in the
  concatenated state: prefix tokens must be a strict prefix of
  prefix+label tokens, and the label must contribute exactly one token.
- Both the normalized distribution and the pre-normalization
  `option_probability_mass` are stored for every item.
- A label whose logprob cannot be acquired is a probability-acquisition
  failure for that item. Missing values are never zero-filled, and
  constrained (grammar / logit-bias) distributions are never substituted
  for the model's raw distribution.
- Direct and Reasoned conditions share the same final answer prefix.
  Reasoned scoring is two-stage: the generated reasoning token ids are
  preserved (no re-templating), and option logprobs are read at
  prompt ids + reasoning ids + answer-prefix ids.
- The prefix is selected by format-fit criteria (acquisition success,
  boundary success, option probability mass), never by accuracy alone,
  and is frozen before the main run. Prefix candidates are configured in
  the run YAML, not hard-coded.

## Additional items.jsonl fields

`answer_prefix_id`, `answer_prefix_text`, `answer_prefix_token_ids`,
`option_token_ids`, `option_logprobs`, `option_probability_mass`,
`top_non_option_tokens`, `boundary`, `boundary_all_ok`,
`probability_semantics` (`normalized_option_token_likelihood`),
`scoring_mode` (`direct` / `reasoned`), `reasoning_tokens`,
`reasoning_truncated`, `reasoning_stop_reason`,
`reasoning_boundary_verified`, `prompt_tokens`, `scoring_ms`,
`generation_ms`, `model_load_ms`, `quantization`, `backend`.

## Additional manifest fields

Model id and declared revision, weights file inventory, quantization,
backend and version/commit, GPU model and driver, chat-template SHA-256,
answer-prefix id/text/token ids, reasoning budget, probability-extraction
method, evaluated question-id set hash, model load time (kept separate
from per-item inference latency).
