"""Tests for the stratified R-condition evaluation splits (splits/).

Verifies sizes, mutual disjointness of the three development/evaluation
sets, per-group allocation sums, sampling-weight consistency, and exact
seed reproducibility of scripts/generate_stratified_split.py.
CPU-only; no GPU, no model weights.
"""

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import generate_stratified_split as gen  # noqa: E402

SPLITS = ROOT / "splits"


def _load(name: str) -> dict:
    return json.loads((SPLITS / name).read_text(encoding="utf-8"))


def _ids(name: str) -> list[str]:
    return _load(name)["question_ids"]


def test_split_sizes():
    assert len(_ids("jev_primary_3556.json")) == 3556
    assert len(_ids("format_dev_100.json")) == 100
    assert len(_ids("eligible_population.json")) == 3432
    assert len(_ids("reasoning_eval_300_v1.json")) == 300
    assert len(_ids("reasoning_budget_dev_100.json")) == 100
    budget = _load("reasoning_budget_dev_100.json")
    assert len(budget["initial_exploration_ids"]) == 20
    assert set(budget["initial_exploration_ids"]) <= set(budget["question_ids"])
    # Budget file order: the initial-exploration subset comes first.
    assert budget["question_ids"][:20] == budget["initial_exploration_ids"]


def test_sets_are_mutually_disjoint():
    primary = set(_ids("jev_primary_3556.json"))
    eligible = set(_ids("eligible_population.json"))
    format_dev = set(_ids("format_dev_100.json"))
    eval300 = set(_ids("reasoning_eval_300_v1.json"))
    budget = set(_ids("reasoning_budget_dev_100.json"))
    excluded = {
        e["question_id"] for e in _load("excluded_ids.json")["exclusions"]
    }

    assert format_dev.isdisjoint(eval300)
    assert format_dev.isdisjoint(budget)
    assert eval300.isdisjoint(budget)
    assert excluded.isdisjoint(eval300)
    assert excluded.isdisjoint(budget)
    assert format_dev <= excluded
    assert eval300 <= eligible
    assert budget <= eligible
    assert eligible == primary - excluded
    assert len(excluded) == 124


def test_stratum_allocation_sums():
    rows = list(csv.DictReader((SPLITS / "stratum_allocation.csv").open()))
    for split, total in (
        ("reasoning_eval_300_v1", 300),
        ("reasoning_budget_dev_100", 100),
    ):
        # 'allocated' is a per-sampling-group value repeated on each member
        # stratum row of a merged group; sum over distinct groups.
        groups = {}
        for r in rows:
            if r["split"] == split:
                groups[r["sampling_group"]] = int(r["allocated"])
        assert sum(groups.values()) == total


def test_sampling_weights_reconstruct_group_populations():
    rows = list(csv.DictReader((SPLITS / "sampling_weights.csv").open()))
    assert len(rows) == 400
    by_group: dict[tuple, float] = {}
    group_pop: dict[tuple, int] = {}
    for r in rows:
        key = (r["split"], r["sampling_group"])
        by_group[key] = by_group.get(key, 0.0) + float(r["weight"])
        group_pop[key] = int(r["group_population"])
    for key, total_weight in by_group.items():
        assert abs(total_weight - group_pop[key]) < 0.01


def test_seed_reproducibility(tmp_path):
    manifest = gen.generate(ROOT, tmp_path)
    for name in ("reasoning_eval_300_v1.json", "reasoning_budget_dev_100.json"):
        regenerated = json.loads((tmp_path / name).read_text(encoding="utf-8"))
        committed = _load(name)
        assert regenerated["question_ids"] == committed["question_ids"]
    committed_manifest = _load("sampling_manifest.json")
    assert (
        manifest["splits"]["reasoning_eval_300_v1"]["sha256_ids"]
        == committed_manifest["splits"]["reasoning_eval_300_v1"]["sha256_ids"]
    )
    assert (
        manifest["population"]["sha256_eligible_ids"]
        == committed_manifest["population"]["sha256_eligible_ids"]
    )


def test_dataset_diff_25_all_numeric():
    diff = _load("excluded_ids.json")["jev_primary_vs_dataset_diff"]
    assert diff["n"] == 25
    assert all(item["answer_mode"] == "numeric" for item in diff["items"])
    primary = set(_ids("jev_primary_3556.json"))
    assert all(item["question_id"] not in primary for item in diff["items"])
