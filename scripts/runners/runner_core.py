"""Per-item scoring logic shared by the CLI runner and the tests.

Two conditions (protocol/MEDGEMMA2_EXTENSION.md):

- ``direct``   — no explicit reasoning generation; option logprobs are read
  at the first answer-label position after the fixed answer prefix.
- ``reasoned`` — two-stage: (1) greedy generation of the reasoning trace
  with the model's thinking template, keeping the generated token ids;
  (2) option logprobs read at prompt ids + generated ids + answer-prefix
  ids, without re-templating the trace.

The scoring functions receive only the question and its options. Gold
answers are joined afterwards by :func:`assemble_record`; they never reach
the backend.
"""
from __future__ import annotations

import time
from typing import Optional

from . import probability, prompt as prompt_mod
from .base import Backend

PROBABILITY_SEMANTICS = "normalized_option_token_likelihood"


def score_direct(backend: Backend, item: dict, answer_prefix: str) -> dict:
    """Direct condition: score options at the fixed answer prefix."""
    labels = list(item["options"].keys())
    text = prompt_mod.build_scoring_text(
        backend, item, answer_prefix, enable_thinking=False
    )
    base_ids, boundary, label_tok = probability.verify_label_boundaries(
        backend.tokenize, backend.decode, text, labels
    )
    t0 = time.perf_counter()
    vec = backend.next_token_logprobs(base_ids)
    scoring_ms = (time.perf_counter() - t0) * 1e3
    scores = probability.extract_option_scores(vec, label_tok, labels)
    return {
        "scoring_text": text,
        "prompt_tokens": len(base_ids),
        "boundary": boundary,
        "boundary_all_ok": all(b["boundary_ok"] for b in boundary.values()),
        "option_token_ids": label_tok,
        "scoring_ms": scoring_ms,
        "generation_ms": None,
        "reasoning": None,
        **scores,
    }


def score_reasoned(
    backend: Backend, item: dict, answer_prefix: str, reasoning_budget: int
) -> dict:
    """Reasoned condition: generate a trace, then score on preserved ids."""
    labels = list(item["options"].keys())
    gen_prompt = backend.render_generation_prompt(
        prompt_mod.render_user_text(item), enable_thinking=True
    )
    prompt_ids = backend.tokenize(gen_prompt)

    t0 = time.perf_counter()
    gen = backend.generate(prompt_ids, max_new_tokens=reasoning_budget)
    generation_ms = (time.perf_counter() - t0) * 1e3

    prefix_ids = backend.tokenize(answer_prefix)
    scoring_ids = prompt_ids + list(gen.token_ids) + prefix_ids

    # Token-level boundary verification: the trace is preserved as token ids
    # (no re-templating). We verify (a) the assembled sequence round-trips
    # through decode->tokenize unchanged, and (b) every label is exactly one
    # canonical token in this backend's tokenizer.
    roundtrip_ok = backend.tokenize(backend.decode(scoring_ids)) == scoring_ids
    boundary: dict[str, dict] = {}
    label_tok: dict[str, int] = {}
    for lab in labels:
        ids = backend.tokenize(lab)
        ok = len(ids) == 1
        boundary[lab] = {
            "boundary_ok": bool(ok and roundtrip_ok),
            "prefix_property": True,  # token-level assembly by construction
            "n_extra_tokens": (len(ids) if ok else None),
            "next_token_id": (ids[0] if ok else None),
            "next_token_str": (backend.decode(ids) if ok else None),
            "is_canonical_label_token": bool(ok),
            "extra_token_ids": (ids if ok else None),
        }
        if ok:
            label_tok[lab] = ids[0]

    t0 = time.perf_counter()
    vec = backend.next_token_logprobs(scoring_ids)
    scoring_ms = (time.perf_counter() - t0) * 1e3
    scores = probability.extract_option_scores(vec, label_tok, labels)
    return {
        "scoring_text": None,  # token-level assembly; see raw record
        "prompt_tokens": len(prompt_ids),
        "boundary": boundary,
        "boundary_all_ok": all(b["boundary_ok"] for b in boundary.values()),
        "option_token_ids": label_tok,
        "scoring_ms": scoring_ms,
        "generation_ms": generation_ms,
        "reasoning": {
            "token_ids": list(gen.token_ids),
            "text": gen.text,
            "n_tokens": gen.n_tokens,
            "stop_reason": gen.stop_reason,
            "truncated": gen.stop_reason == "budget",
            "budget_tokens": reasoning_budget,
            "answer_prefix_token_ids": prefix_ids,
            "boundary_verified": bool(roundtrip_ok),
            "time_to_first_token_ms": gen.time_to_first_token_ms,
        },
        **scores,
    }


def assemble_record(
    item: dict,
    condition: str,
    answer_prefix_id: Optional[str],
    answer_prefix: str,
    result: dict,
    backend_meta: dict,
    model_load_ms: Optional[float],
) -> dict:
    """Join a scoring result with item metadata and gold (post-hoc).

    Mirrors the field layout of ``scripts/run_benchmark.py`` items.jsonl so
    the existing score / statistics / report pipeline consumes local runs
    unchanged, and adds the local-runner extension fields.
    """
    from common import topk_from_probs  # scripts/ is on sys.path in the CLI

    rec = {
        k: item.get(k)
        for k in [
            "question_id",
            "year",
            "block",
            "number",
            "clinical_area",
            "image_dependency",
            "has_image_reference",
            "is_calc",
            "is_linked",
            "is_case_based",
            "has_unpublished_image",
            "select_k",
        ]
    }
    rec.update(
        {
            "n_original_choices": len(item["options"]),
            "gold": list(item["gold"]),
        }
    )
    probs = result.get("probabilities")
    reasoning = result.get("reasoning")
    latency_ms = (result.get("generation_ms") or 0.0) + (
        result.get("scoring_ms") or 0.0
    )
    rec.update(
        {
            "provider": f"local-{backend_meta.get('backend', 'unknown')}",
            "response_model": backend_meta.get("model_path"),
            "usage": {},
            "attempts": [],
            "latency_ms": latency_ms,
            "elapsed_total_ms": latency_ms,
            # --- extension fields (protocol/MEDGEMMA2_EXTENSION.md) ---
            "probability_semantics": PROBABILITY_SEMANTICS,
            "scoring_mode": condition,
            "answer_prefix_id": answer_prefix_id,
            "answer_prefix_text": answer_prefix,
            "answer_prefix_token_ids": (
                reasoning["answer_prefix_token_ids"] if reasoning else None
            ),
            "option_token_ids": result.get("option_token_ids"),
            "option_logprobs": result.get("option_logprobs"),
            "option_probability_mass": result.get("option_probability_mass"),
            "top_non_option_tokens": result.get("top_non_option_tokens"),
            "boundary": result.get("boundary"),
            "boundary_all_ok": result.get("boundary_all_ok"),
            "prompt_tokens": result.get("prompt_tokens"),
            "prompt_eval_ms": None,  # folded into scoring_ms in this route
            "scoring_ms": result.get("scoring_ms"),
            "generation_ms": result.get("generation_ms"),
            "model_load_ms": model_load_ms,
            "reasoning_enabled": condition == "reasoned",
            "reasoning_tokens": (reasoning["n_tokens"] if reasoning else None),
            "reasoning_truncated": (
                reasoning["truncated"] if reasoning else False
            ),
            "reasoning_stop_reason": (
                reasoning["stop_reason"] if reasoning else None
            ),
            "reasoning_boundary_verified": (
                reasoning["boundary_verified"] if reasoning else None
            ),
            "quantization": backend_meta.get("quantization"),
            "backend": backend_meta.get("backend"),
            "backend_commit": backend_meta.get("backend_commit"),
        }
    )
    if probs is None:
        # Probability acquisition failure: counted separately, never
        # silently converted into a wrong answer.
        rec.update(
            {
                "status": "error",
                "error": "probability_acquisition_failed",
                "missing_labels": result.get("missing_labels"),
                "prediction": None,
                "correct": None,
                "probabilities": None,
                "api_top1_choice": None,
            }
        )
    else:
        pred = topk_from_probs(probs, item["select_k"])
        top1 = sorted(probs.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        rec.update(
            {
                "status": "ok",
                "prediction": list(pred),
                "correct": list(pred) == list(item["gold"]),
                "probabilities": probs,
                "api_top1_choice": top1,
            }
        )
    return rec
