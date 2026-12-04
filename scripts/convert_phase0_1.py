"""Convert Phase 0.1 format-validation records into an items.jsonl run.

Phase 0.1 (runs/phase0_1/*.jsonl) stored per-question, per-prefix scoring
records in its own schema. This converter re-expresses one prefix's records
in the existing items.jsonl layout so the unmodified ``scripts/score.py``
pipeline can consume them — a format-compatibility check for the extension
fields, not a benchmark result.

Caveats recorded in the generated manifest:

- Phase 0.1 did not record per-item latency; ``latency_ms`` is 0.0.
- Metadata absent from Phase 0.1 records (clinical_area, image flags) is
  filled with neutral values; block/number are parsed from the question id.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import RUNS, dump_json, topk_from_probs  # noqa: E402

QID_RE = re.compile(r"^(\d{4})([A-F])(\d+)$")


def convert(stage: str, prefix: str, out_run: str) -> Path:
    src = RUNS / "phase0_1" / f"phase0_1_stage{stage}.jsonl"
    rows = [json.loads(x) for x in src.read_text(encoding="utf-8").splitlines() if x.strip()]
    rows = [r for r in rows if r["prefix_id"] == prefix]
    run_dir = RUNS / out_run
    run_dir.mkdir(parents=True, exist_ok=True)

    items = []
    for r in rows:
        m = QID_RE.match(r["question_id"])
        block = m.group(2) if m else None
        number = int(m.group(3)) if m else 0
        norm = r.get("normalized")
        option_logprobs = {
            lab: (v.get("logprob") if isinstance(v, dict) else None)
            for lab, v in (r.get("labels") or {}).items()
        }
        option_token_ids = {
            lab: b.get("next_token_id")
            for lab, b in (r.get("boundary") or {}).items()
            if b.get("boundary_ok")
        }
        rec = {
            "question_id": r["question_id"],
            "year": r["year"],
            "block": block,
            "number": number,
            "clinical_area": None,
            "image_dependency": None,
            "has_image_reference": False,
            "is_calc": r.get("is_calc", False),
            "is_linked": False,
            "is_case_based": r.get("is_case_based", False),
            "has_unpublished_image": False,
            "select_k": r["select_k"],
            "n_original_choices": len(r.get("labels") or {}),
            "gold": list(r["gold"]),
            "provider": "local-transformers",
            "response_model": "google/medgemma-2-E4B-it",
            "usage": {},
            "attempts": [],
            "latency_ms": 0.0,
            "elapsed_total_ms": 0.0,
            "probability_semantics": "normalized_option_token_likelihood",
            "scoring_mode": "direct",
            "answer_prefix_id": r["prefix_id"],
            "answer_prefix_text": r["prefix_text"],
            "answer_prefix_token_ids": None,
            "option_token_ids": option_token_ids,
            "option_logprobs": option_logprobs,
            "option_probability_mass": r.get("option_probability_mass"),
            "top_non_option_tokens": r.get("top_non_option_tokens"),
            "boundary": r.get("boundary"),
            "boundary_all_ok": r.get("boundary_all_ok"),
            "prompt_tokens": r.get("prompt_tokens"),
            "reasoning_enabled": False,
        }
        if norm:
            pred = topk_from_probs(norm, r["select_k"])
            rec.update(
                {
                    "status": "ok",
                    "prediction": list(pred),
                    "correct": list(pred) == sorted(r["gold"]),
                    "probabilities": norm,
                    "api_top1_choice": r.get("pred_top1"),
                }
            )
        else:
            rec.update(
                {
                    "status": "error",
                    "error": "probability_acquisition_failed",
                    "prediction": None,
                    "correct": None,
                    "probabilities": None,
                    "api_top1_choice": None,
                }
            )
        items.append(rec)

    with (run_dir / "items.jsonl").open("w", encoding="utf-8") as f:
        for rec in items:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    manifest = {
        "run_id": out_run,
        "runner": "converted-phase0_1",
        "dataset_mode": "multi-year",
        "image_mode": "no-image",
        "requested_model": "google/medgemma-2-E4B-it",
        "answer_prefix": {"id": prefix},
        "notes": (
            "Converted from runs/phase0_1 format-validation records for "
            "score.py compatibility checking. latency_ms is a 0.0 placeholder "
            "(Phase 0.1 recorded no per-item latency). Not a benchmark result."
        ),
    }
    dump_json(run_dir / "manifest.json", manifest)
    print(f"{out_run}: {len(items)} items "
          f"({sum(1 for r in items if r['status'] == 'ok')} ok)")
    return run_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["five", "twenty"], required=True)
    ap.add_argument("--prefix", default="P01")
    ap.add_argument("--out-run", default=None)
    a = ap.parse_args()
    convert(a.stage, a.prefix, a.out_run or f"phase0_1_as_items_{a.prefix.lower()}_{a.stage}")


if __name__ == "__main__":
    main()
