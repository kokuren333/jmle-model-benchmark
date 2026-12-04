"""Option-probability extraction from next-token logprobs.

Protocol rules (protocol/MEDGEMMA2_EXTENSION.md):

- The answer position is fixed by a configurable assistant prefill prefix.
  For every option label we verify, in the *concatenated* state
  (prompt + prefix + label), that the prefix tokens are a strict prefix of
  the full tokenization and that the label contributes exactly one token.
- All option logprobs are taken from the raw model distribution. Grammar
  constraints and logit bias are never applied.
- A label whose logprob cannot be acquired is recorded as missing
  (``None``); it is never zero-filled. If any label is missing, the whole
  item is a probability-acquisition failure.
- Both the normalized distribution (over the original option set) and the
  pre-normalization ``option_probability_mass`` are returned.
"""
from __future__ import annotations

import math
from typing import Callable, Optional

from .base import LogprobVector


def verify_label_boundaries(
    tokenize: Callable[[str], list[int]],
    decode: Callable[[list[int]], str],
    base_text: str,
    labels: list[str],
) -> tuple[list[int], dict, dict[str, int]]:
    """Verify token boundaries for ``base_text`` (= prompt + answer prefix).

    Returns ``(base_ids, boundary_info, label_token_ids)`` where
    ``boundary_info[label]`` mirrors the Phase 0.1 verification records and
    ``label_token_ids`` contains only labels whose boundary holds.
    """
    base_ids = tokenize(base_text)
    boundary: dict[str, dict] = {}
    label_token_ids: dict[str, int] = {}
    for lab in labels:
        full = tokenize(base_text + lab)
        pref_ok = full[: len(base_ids)] == base_ids
        extra = full[len(base_ids):] if pref_ok else None
        ok = bool(pref_ok and extra is not None and len(extra) == 1)
        canonical = tokenize(lab)
        boundary[lab] = {
            "boundary_ok": ok,
            "prefix_property": bool(pref_ok),
            "n_extra_tokens": (len(extra) if extra is not None else None),
            "next_token_id": (extra[0] if ok else None),
            "next_token_str": (decode([extra[0]]) if ok else None),
            "is_canonical_label_token": bool(ok and canonical == [extra[0]]),
            "extra_token_ids": extra,
        }
        if ok:
            label_token_ids[lab] = extra[0]
    return base_ids, boundary, label_token_ids


def extract_option_scores(
    vec: LogprobVector,
    label_token_ids: dict[str, int],
    labels: list[str],
    top_scan: int = 64,
    n_top_non_option: int = 5,
) -> dict:
    """Extract per-option logprobs, mass and the normalized distribution.

    ``label_token_ids`` must come from :func:`verify_label_boundaries`.
    Labels absent from it are acquisition failures (recorded as ``None``).
    """
    option_logprobs: dict[str, Optional[float]] = {}
    missing: list[str] = []
    for lab in labels:
        tid = label_token_ids.get(lab)
        if tid is None:
            option_logprobs[lab] = None
            missing.append(lab)
        else:
            option_logprobs[lab] = float(vec.logprob_of(tid))

    top_non_option = vec.top_tokens(
        top_scan, exclude=set(label_token_ids.values())
    )[:n_top_non_option]

    if missing:
        return {
            "option_logprobs": option_logprobs,
            "option_probability_mass": None,
            "probabilities": None,
            "missing_labels": missing,
            "top_non_option_tokens": top_non_option,
        }

    vals = [option_logprobs[lab] for lab in labels]
    peak = max(vals)
    log_mass = peak + math.log(sum(math.exp(v - peak) for v in vals))
    mass = math.exp(log_mass) if log_mass > -math.inf else 0.0
    if not (mass > 0.0) or not math.isfinite(mass):
        return {
            "option_logprobs": option_logprobs,
            "option_probability_mass": None,
            "probabilities": None,
            "missing_labels": list(labels),
            "top_non_option_tokens": top_non_option,
        }
    probabilities = {
        lab: math.exp(option_logprobs[lab] - log_mass) for lab in labels
    }
    return {
        "option_logprobs": option_logprobs,
        "option_probability_mass": mass,
        "probabilities": probabilities,
        "missing_labels": [],
        "top_non_option_tokens": top_non_option,
    }
