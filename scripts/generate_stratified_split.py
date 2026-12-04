#!/usr/bin/env python3
"""Generate stratified evaluation splits for the R-condition benchmark.

Spec: CHATGPT_OPINION_BENCH_SAMPLING_2026-12-04.md, sections 8 and 10.

- Population: jev primary 3,556 items (runs/regression-primary/items.jsonl);
  the question_id set of that file is the canonical population.
- Exclusions: every question ID used for format/protocol tuning
  (prefix-selection dev-100, Phase 0/0.1 validation questions, Phase 0.2
  thinking-length questions, plus any ID found in smoke/example artifacts).
- Strata: 12 = period (2018-2020 / 2021-2023 / 2024-2026)
             x select_k group (single: k=1 / multiple: k>=2)
             x image group (text_sufficient: image_dependency in
                            {none, enough text} / text_insufficient: other).
- Allocation: proportional, largest-remainder rounding. A non-empty sampling
  group whose allocation is < 2 is merged into the adjacent-period group
  with the same select/image group (pre-registered rule; merges recorded).
- Draws use a single random.Random(42) stream, in this order:
    1. reasoning_eval_300_v1     (300 from the eligible population)
    2. reasoning_budget_dev_100  (100 from the remaining pool)
    3. initial-exploration subset (20 of the budget dev, stratified)
  Within each sampling group, IDs are sorted ascending before shuffling.

Re-running this script reproduces the exact same splits.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import random
import re
from datetime import datetime
from pathlib import Path

SEED = 42
EVAL_N = 300
BUDGET_N = 100
INITIAL_N = 20

PERIODS = ["2018-2020", "2021-2023", "2024-2026"]
IMAGE_DEPENDENCIES = {
    "none",
    "enough text",
    "image question",
    "not enough text",
    "image only",
}
TEXT_SUFFICIENT = {"none", "enough text"}
QID_RE = re.compile(r"^(\d{4})([A-F])(\d+)$")

ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------
# Loading and validation
# --------------------------------------------------------------------------

def load_primary(root: Path) -> dict[str, dict]:
    """Load jev primary items keyed by question_id, with validation."""
    items: dict[str, dict] = {}
    path = root / "runs" / "regression-primary" / "items.jsonl"
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        qid = row["question_id"]
        m = QID_RE.match(qid)
        if not m:
            raise ValueError(f"unparsable question_id: {qid}")
        q_year, q_block = int(m.group(1)), m.group(2)
        if int(row["year"]) != q_year:
            raise ValueError(f"year mismatch for {qid}")
        if row["block"] != q_block:
            raise ValueError(f"block mismatch for {qid}")
        if row["image_dependency"] not in IMAGE_DEPENDENCIES:
            raise ValueError(
                f"unknown image_dependency label for {qid}: {row['image_dependency']}"
            )
        if int(row["select_k"]) not in (1, 2, 3, 4):
            raise ValueError(f"unknown select_k for {qid}: {row['select_k']}")
        if qid in items:
            raise ValueError(f"duplicate question_id: {qid}")
        items[qid] = {
            "year": int(row["year"]),
            "block": row["block"],
            "select_k": int(row["select_k"]),
            "image_dependency": row["image_dependency"],
            "clinical_area": row["clinical_area"],
            "is_calc": bool(row["is_calc"]),
            "is_case_based": bool(row["is_case_based"]),
            "is_linked": bool(row["is_linked"]),
            "has_image_reference": bool(row["has_image_reference"]),
            "has_unpublished_image": bool(row["has_unpublished_image"]),
        }
    return items


def stratum_of(meta: dict) -> tuple[str, str, str]:
    year = meta["year"]
    if 2018 <= year <= 2020:
        period = PERIODS[0]
    elif 2021 <= year <= 2023:
        period = PERIODS[1]
    elif 2024 <= year <= 2026:
        period = PERIODS[2]
    else:
        raise ValueError(f"year out of range: {year}")
    select_group = "single" if meta["select_k"] == 1 else "multiple"
    image_group = (
        "text_sufficient"
        if meta["image_dependency"] in TEXT_SUFFICIENT
        else "text_insufficient"
    )
    return (period, select_group, image_group)


def group_key(stratum: tuple[str, str, str]) -> str:
    return "|".join(stratum)


# --------------------------------------------------------------------------
# Exclusions
# --------------------------------------------------------------------------

def _ids_from_jsonl(path: Path) -> list[str]:
    return [
        json.loads(line)["question_id"]
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def collect_exclusions(root: Path) -> tuple[dict[str, dict], list[str]]:
    """Return ({qid: {"reasons": [...], "sources": [...]}}, format_dev_ids)."""
    exclusions: dict[str, dict] = {}

    def add(qid: str, reason: str, source: str) -> None:
        entry = exclusions.setdefault(qid, {"reasons": [], "sources": []})
        if reason not in entry["reasons"]:
            entry["reasons"].append(reason)
        if source not in entry["sources"]:
            entry["sources"].append(source)

    # 1. Prefix-selection dev-100.
    dev100_path = root / "runs" / "phase0_2" / "dev100_selection.json"
    format_dev_ids = list(json.loads(dev100_path.read_text(encoding="utf-8"))["ids"])
    for qid in format_dev_ids:
        add(qid, "format_dev_prefix_selection", "runs/phase0_2/dev100_selection.json")

    # 2. Phase 0 / 0.1 validation questions (the prior 20).
    twenty_path = root / "runs" / "phase0_1" / "phase0_1_stagetwenty.jsonl"
    for qid in sorted(set(_ids_from_jsonl(twenty_path))):
        add(qid, "phase0_format_validation", "runs/phase0_1/phase0_1_stagetwenty.jsonl")

    # 3. Phase 0.2 thinking-length measurement questions.
    thinking_path = root / "runs" / "phase0_2" / "thinking_length_e4b_partial.json"
    thinking = json.loads(thinking_path.read_text(encoding="utf-8"))
    for rec in thinking["records"]:
        add(
            rec["question_id"],
            "phase0_2_thinking_length_measurement",
            "runs/phase0_2/thinking_length_e4b_partial.json",
        )

    # 4. Any other tuning artifacts (smoke / example / cross-check files).
    #    IDs already excluded above keep their original reason; anything new
    #    is added with its own source so no tuning use goes unrecorded.
    extra_files: list[Path] = []
    runs_dir = root / "runs"
    for pattern in ("smoke-*", "example-*"):
        for d in sorted(runs_dir.glob(pattern)):
            p = d / "items.jsonl"
            if p.exists():
                extra_files.append(p)
    for rel in (
        "runs/phase0_3/crosscheck_p01.json",
        "runs/phase0_4/check_26b_q4km_p01.json",
        "runs/phase0_5/phase0_5_stagefive.jsonl",
    ):
        p = root / rel
        if p.exists():
            extra_files.append(p)
    for p in extra_files:
        rel = str(p.relative_to(root))
        if p.suffix == ".jsonl":
            ids = _ids_from_jsonl(p)
        else:
            data = json.loads(p.read_text(encoding="utf-8"))
            ids = [r["question_id"] for r in data] if isinstance(data, list) else []
        for qid in sorted(set(ids)):
            if qid not in exclusions:
                add(qid, "additional_tuning_artifact", rel)

    return exclusions, format_dev_ids


def dataset_diff(root: Path, primary_ids: set[str]) -> list[dict]:
    """IDs present in the full JMedQA dataset but absent from jev primary."""
    dataset = json.loads((root / "data" / "jmedqa_all.json").read_text(encoding="utf-8"))
    out = []
    for it in dataset:
        qid = it["problem_unique_id"]
        if qid not in primary_ids:
            out.append(
                {
                    "question_id": qid,
                    "year": it["year"],
                    "section": it["section"],
                    "answer_mode": it["answer_mode"],
                    "answer_count": it["answer_count"],
                    "image_dependency": it["image_dependency"],
                    "has_unpublished_image": it["has_unpublished_image"],
                    "is_calc": it["is_calc"],
                    "is_linked": it["is_linked"],
                    "is_case_based": it["is_case_based"],
                    "clinical_area": it["clinical_area"],
                }
            )
    return sorted(out, key=lambda r: r["question_id"])


# --------------------------------------------------------------------------
# Allocation and sampling
# --------------------------------------------------------------------------

def largest_remainder(pop: dict, total: int) -> dict:
    """Proportional allocation with largest-remainder integer rounding."""
    n_total = sum(pop.values())
    if n_total <= 0:
        raise ValueError("empty population for allocation")
    ideal = {k: total * v / n_total for k, v in pop.items()}
    alloc = {k: int(math.floor(v)) for k, v in ideal.items()}
    remainder = total - sum(alloc.values())
    order = sorted(pop.keys(), key=lambda k: (-(ideal[k] - alloc[k]), str(k)))
    for k in order[:remainder]:
        alloc[k] += 1
    return alloc


def _adjacent_periods(period: str) -> list[str]:
    i = PERIODS.index(period)
    out = []
    if i > 0:
        out.append(PERIODS[i - 1])
    if i < len(PERIODS) - 1:
        out.append(PERIODS[i + 1])
    return out


def apply_merge_rule(pop: dict, total: int):
    """Merge non-empty groups with allocation < 2 into an adjacent-period
    group with the same select/image group. Returns (groups, alloc, merges)
    where groups maps representative stratum -> list of member strata."""
    groups: dict[tuple, list[tuple]] = {k: [k] for k in pop}
    merges: list[dict] = []
    accepted_small: set[tuple] = set()
    while True:
        group_pop = {g: sum(pop[s] for s in members) for g, members in groups.items()}
        alloc = largest_remainder(group_pop, total)
        small = [
            g
            for g in groups
            if group_pop[g] > 0 and alloc[g] < 2 and g not in accepted_small
        ]
        if not small:
            return groups, alloc, merges
        target = sorted(small, key=lambda g: (alloc[g], group_pop[g], str(g)))[0]
        period, sel, img = target
        neighbours = [
            (p, sel, img) for p in _adjacent_periods(period) if (p, sel, img) in groups
        ]
        if not neighbours:
            # The whole (select, image) column has already been merged into
            # this single group and its allocation is still < 2. No further
            # merge is possible under the pre-registered rule, so the small
            # allocation is accepted and recorded.
            accepted_small.add(target)
            merges.append(
                {
                    "merged_strata": [],
                    "into_group": group_key(target),
                    "reason": "no_adjacent_group_remaining_allocation_accepted",
                    "target_allocation_before_merge": alloc[target],
                    "target_population": group_pop[target],
                }
            )
            continue
        dest = sorted(
            neighbours, key=lambda g: (-group_pop[g], PERIODS.index(g[0]))
        )[0]
        moved = groups.pop(target)
        groups[dest] = groups[dest] + moved
        merges.append(
            {
                "merged_strata": [group_key(s) for s in moved],
                "into_group": group_key(dest),
                "reason": "allocation_below_2",
                "target_allocation_before_merge": alloc[target],
                "target_population": group_pop[target],
            }
        )


def draw(pool_by_stratum: dict[tuple, list[str]], total: int, rng: random.Random):
    """Stratified draw. Returns (selected, groups, alloc, merges, group_pop)."""
    pop = {k: len(v) for k, v in pool_by_stratum.items() if v}
    groups, alloc, merges = apply_merge_rule(pop, total)
    group_pop = {g: sum(pop[s] for s in members) for g, members in groups.items()}
    selected: list[dict] = []
    for g in sorted(groups.keys(), key=str):
        ids = sorted(qid for s in groups[g] for qid in pool_by_stratum[s])
        rng.shuffle(ids)
        take = ids[: alloc[g]]
        for qid in take:
            selected.append(
                {
                    "question_id": qid,
                    "sampling_group": group_key(g),
                    "group_population": group_pop[g],
                    "group_sample_n": alloc[g],
                }
            )
    if len(selected) != total:
        raise AssertionError(f"drew {len(selected)} != {total}")
    return selected, groups, alloc, merges, group_pop


def linked_groups(items: dict[str, dict], population: set[str]) -> list[list[str]]:
    """Maximal runs of consecutive-numbered is_linked items within a
    (year, block). Singleton linked items form a group of one."""
    linked = []
    for qid in population:
        if items[qid]["is_linked"]:
            m = QID_RE.match(qid)
            linked.append((int(m.group(1)), m.group(2), int(m.group(3)), qid))
    linked.sort()
    groups: list[list[str]] = []
    cur: list[tuple] = []
    for entry in linked:
        if cur and not (
            entry[0] == cur[-1][0] and entry[1] == cur[-1][1] and entry[2] == cur[-1][2] + 1
        ):
            groups.append([e[3] for e in cur])
            cur = []
        cur.append(entry)
    if cur:
        groups.append([e[3] for e in cur])
    return groups


def sha256_of_ids(ids) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------
# Main generation
# --------------------------------------------------------------------------

def generate(root: Path, output_dir: Path) -> dict:
    items = load_primary(root)
    primary_ids = set(items)
    exclusions, format_dev_ids = collect_exclusions(root)
    excluded_ids = set(exclusions)
    if not excluded_ids <= primary_ids:
        raise ValueError("exclusion IDs outside the primary population")
    eligible_ids = primary_ids - excluded_ids

    meta = {qid: items[qid] for qid in eligible_ids}
    strata = {qid: stratum_of(meta[qid]) for qid in eligible_ids}

    pool_by_stratum: dict[tuple, list[str]] = {}
    for qid in eligible_ids:
        pool_by_stratum.setdefault(strata[qid], []).append(qid)

    rng = random.Random(SEED)

    # Draw 1: reasoning_eval_300_v1 from the eligible population.
    eval_sel, eval_groups, eval_alloc, eval_merges, eval_gpop = draw(
        pool_by_stratum, EVAL_N, rng
    )
    eval_ids = [r["question_id"] for r in eval_sel]

    # Draw 2: reasoning_budget_dev_100 from the remaining pool.
    remaining = {
        s: [q for q in ids if q not in set(eval_ids)]
        for s, ids in pool_by_stratum.items()
    }
    budget_sel, budget_groups, budget_alloc, budget_merges, budget_gpop = draw(
        remaining, BUDGET_N, rng
    )
    budget_ids = [r["question_id"] for r in budget_sel]

    # Draw 3: initial-exploration subset (20) of the budget dev, stratified
    # by original stratum, proportional via largest remainder.
    budget_by_stratum: dict[tuple, list[str]] = {}
    for r in budget_sel:
        budget_by_stratum.setdefault(strata[r["question_id"]], []).append(
            r["question_id"]
        )
    init_alloc = largest_remainder(
        {k: len(v) for k, v in budget_by_stratum.items()}, INITIAL_N
    )
    initial_ids: list[str] = []
    for s in sorted(budget_by_stratum.keys(), key=str):
        ids = sorted(budget_by_stratum[s])
        rng.shuffle(ids)
        initial_ids.extend(ids[: init_alloc[s]])
    initial_set = set(initial_ids)
    budget_ordered = initial_ids + [q for q in budget_ids if q not in initial_set]

    # Linked-group split analysis (groups within the eligible population).
    groups_linked = linked_groups(items, eligible_ids)
    eval_set, budget_set = set(eval_ids), set(budget_ids)
    split_groups = []
    for g in groups_linked:
        in_eval = [q for q in g if q in eval_set]
        in_budget = [q for q in g if q in budget_set]
        if in_eval and in_budget:
            split_groups.append(
                {"group": g, "in_eval_300": in_eval, "in_budget_dev": in_budget}
            )

    diff25 = dataset_diff(root, primary_ids)

    # ------------------------------------------------------------------
    # Write outputs
    # ------------------------------------------------------------------
    output_dir.mkdir(parents=True, exist_ok=True)

    def dump(name: str, obj) -> None:
        (output_dir / name).write_text(
            json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    dump(
        "jev_primary_3556.json",
        {
            "name": "jev_primary_3556",
            "source": "runs/regression-primary/items.jsonl",
            "n": len(primary_ids),
            "question_ids": sorted(primary_ids),
        },
    )
    dump(
        "format_dev_100.json",
        {
            "name": "format_dev_100",
            "source": "runs/phase0_2/dev100_selection.json",
            "role": "prefix/format selection dev; excluded from evaluation population",
            "n": len(format_dev_ids),
            "question_ids": format_dev_ids,
        },
    )
    dump(
        "excluded_ids.json",
        {
            "n_excluded_total": len(excluded_ids),
            "exclusions": [
                {
                    "question_id": qid,
                    "reasons": exclusions[qid]["reasons"],
                    "sources": exclusions[qid]["sources"],
                }
                for qid in sorted(excluded_ids)
            ],
            "jev_primary_vs_dataset_diff": {
                "n": len(diff25),
                "note": (
                    "IDs in data/jmedqa_all.json (3,581) but not in jev primary "
                    "(3,556). All 25 have answer_mode='numeric' in the dataset, "
                    "while every is_calc item inside primary has "
                    "answer_mode='option'. This is the observed data pattern; "
                    "no exclusion rationale beyond the recorded metadata is "
                    "asserted."
                ),
                "items": diff25,
            },
        },
    )
    dump(
        "eligible_population.json",
        {
            "name": "eligible_population",
            "definition": "jev primary minus all format/protocol tuning IDs",
            "n": len(eligible_ids),
            "question_ids": sorted(eligible_ids),
        },
    )

    def split_obj(name: str, selected: list[dict], ordered_ids: list[str]) -> dict:
        by_id = {r["question_id"]: r for r in selected}
        return {
            "name": name,
            "n": len(ordered_ids),
            "seed": SEED,
            "question_ids": ordered_ids,
            "items": [
                {
                    "question_id": qid,
                    "stratum": {
                        "period": strata[qid][0],
                        "select_group": strata[qid][1],
                        "image_group": strata[qid][2],
                    },
                    "sampling_group": by_id[qid]["sampling_group"],
                }
                for qid in ordered_ids
            ],
        }

    dump("reasoning_eval_300_v1.json", split_obj("reasoning_eval_300_v1", eval_sel, eval_ids))
    budget_obj = split_obj("reasoning_budget_dev_100", budget_sel, budget_ordered)
    budget_obj["initial_exploration_ids"] = initial_ids
    for item in budget_obj["items"]:
        item["initial_exploration"] = item["question_id"] in initial_set
    dump("reasoning_budget_dev_100.json", budget_obj)

    # Plain-text ID files for the runner's ids_file option.
    (output_dir / "reasoning_eval_300_v1.ids.txt").write_text(
        "\n".join(eval_ids) + "\n", encoding="utf-8"
    )
    (output_dir / "reasoning_budget_dev_100.ids.txt").write_text(
        "\n".join(budget_ordered) + "\n", encoding="utf-8"
    )

    # stratum_allocation.csv
    with open(output_dir / "stratum_allocation.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "split",
                "stratum_period",
                "stratum_select_group",
                "stratum_image_group",
                "sampling_group",
                "stratum_population",
                "group_population",
                "allocated",
            ]
        )
        for split_name, groups, alloc, gpop, pool in (
            ("reasoning_eval_300_v1", eval_groups, eval_alloc, eval_gpop, pool_by_stratum),
            (
                "reasoning_budget_dev_100",
                budget_groups,
                budget_alloc,
                budget_gpop,
                remaining,
            ),
        ):
            stratum_group = {}
            for g, members in groups.items():
                for s in members:
                    stratum_group[s] = g
            for s in sorted(pool.keys(), key=str):
                if not pool[s]:
                    continue
                g = stratum_group[s]
                w.writerow(
                    [
                        split_name,
                        s[0],
                        s[1],
                        s[2],
                        group_key(g),
                        len(pool[s]),
                        gpop[g],
                        alloc[g],
                    ]
                )

    # sampling_weights.csv
    with open(output_dir / "sampling_weights.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "split",
                "question_id",
                "stratum_period",
                "stratum_select_group",
                "stratum_image_group",
                "sampling_group",
                "reference_population",
                "group_population",
                "group_sample_n",
                "weight",
            ]
        )
        for split_name, selected, ref_pop in (
            ("reasoning_eval_300_v1", eval_sel, "eligible_population"),
            ("reasoning_budget_dev_100", budget_sel, "eligible_minus_eval_300"),
        ):
            for r in selected:
                s = strata[r["question_id"]]
                weight = r["group_population"] / r["group_sample_n"]
                w.writerow(
                    [
                        split_name,
                        r["question_id"],
                        s[0],
                        s[1],
                        s[2],
                        r["sampling_group"],
                        ref_pop,
                        r["group_population"],
                        r["group_sample_n"],
                        f"{weight:.6f}",
                    ]
                )

    # balance_diagnostics.csv (population = eligible population)
    diag_vars = {
        "year": lambda m: str(m["year"]),
        "select_k": lambda m: str(m["select_k"]),
        "image_dependency": lambda m: m["image_dependency"],
        "block": lambda m: m["block"],
        "clinical_area": lambda m: m["clinical_area"],
        "is_calc": lambda m: str(m["is_calc"]),
        "is_case_based": lambda m: str(m["is_case_based"]),
    }
    with open(output_dir / "balance_diagnostics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "variable",
                "category",
                "population_n",
                "population_share",
                "eval300_n",
                "eval300_share",
                "budget100_n",
                "budget100_share",
            ]
        )
        for var, fn in diag_vars.items():
            cats = sorted({fn(meta[q]) for q in eligible_ids})
            for cat in cats:
                pop_n = sum(1 for q in eligible_ids if fn(meta[q]) == cat)
                e_n = sum(1 for q in eval_ids if fn(meta[q]) == cat)
                b_n = sum(1 for q in budget_ids if fn(meta[q]) == cat)
                w.writerow(
                    [
                        var,
                        cat,
                        pop_n,
                        f"{pop_n / len(eligible_ids):.6f}",
                        e_n,
                        f"{e_n / EVAL_N:.6f}",
                        b_n,
                        f"{b_n / BUDGET_N:.6f}",
                    ]
                )

    manifest = {
        "spec": "CHATGPT_OPINION_BENCH_SAMPLING_2026-12-04.md sections 8 and 10",
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "generator_script": "scripts/generate_stratified_split.py",
        "seed": SEED,
        "rng": {
            "generator": "random.Random",
            "algorithm": "Mersenne Twister",
            "python_version": platform.python_version(),
            "id_order_before_shuffle": "ascending lexicographic within sampling group",
            "draw_order": [
                "reasoning_eval_300_v1",
                "reasoning_budget_dev_100",
                "initial_exploration_subset",
            ],
        },
        "population": {
            "source": "runs/regression-primary/items.jsonl",
            "n_primary": len(primary_ids),
            "n_excluded_tuning": len(excluded_ids),
            "n_eligible": len(eligible_ids),
            "sha256_primary_ids": sha256_of_ids(primary_ids),
            "sha256_eligible_ids": sha256_of_ids(eligible_ids),
            "sha256_excluded_ids": sha256_of_ids(excluded_ids),
        },
        "exclusion_sources": {
            reason: sum(1 for e in exclusions.values() if reason in e["reasons"])
            for reason in sorted(
                {r for e in exclusions.values() for r in e["reasons"]}
            )
        },
        "stratification": {
            "variables": {
                "period": PERIODS,
                "select_group": {"single": "select_k == 1", "multiple": "select_k >= 2"},
                "image_group": {
                    "text_sufficient": sorted(TEXT_SUFFICIENT),
                    "text_insufficient": "all other image_dependency labels",
                },
            },
            "allocation": "proportional, largest-remainder rounding",
            "small_group_rule": (
                "non-empty sampling group with allocation < 2 is merged into "
                "the adjacent-period group with the same select/image group "
                "(larger population wins; earlier period breaks ties); if the "
                "whole select/image column has been merged into one group "
                "and the allocation is still < 2, that allocation is "
                "accepted and recorded in merges"
            ),
        },
        "merges": {
            "reasoning_eval_300_v1": eval_merges,
            "reasoning_budget_dev_100": budget_merges,
        },
        "splits": {
            "reasoning_eval_300_v1": {
                "n": len(eval_ids),
                "sha256_ids": sha256_of_ids(eval_ids),
            },
            "reasoning_budget_dev_100": {
                "n": len(budget_ids),
                "sha256_ids": sha256_of_ids(budget_ids),
                "initial_exploration_n": len(initial_ids),
                "initial_exploration_ids": initial_ids,
            },
        },
        "linked_groups": {
            "definition": (
                "maximal runs of consecutive-numbered is_linked items within "
                "the same (year, block), computed on the eligible population; "
                "a singleton linked item is a group of one"
            ),
            "n_groups": len(groups_linked),
            "n_linked_items_eligible": sum(len(g) for g in groups_linked),
            "n_groups_split_between_budget_dev_and_eval_300": len(split_groups),
            "split_groups": split_groups,
        },
        "dataset_diff": {
            "dataset": "data/jmedqa_all.json",
            "n_dataset": len(primary_ids) + len(diff25),
            "n_not_in_primary": len(diff25),
            "observed_pattern": (
                "all 25 have answer_mode='numeric'; all is_calc items inside "
                "primary have answer_mode='option'"
            ),
            "detail_file": "excluded_ids.json:jev_primary_vs_dataset_diff",
        },
    }
    dump("sampling_manifest.json", manifest)
    return manifest


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "splits",
        help="where to write the split artifacts (default: <repo>/splits)",
    )
    args = parser.parse_args()
    manifest = generate(ROOT, args.output_dir)
    print(json.dumps(manifest["splits"], ensure_ascii=False, indent=2))
    print(f"eligible: {manifest['population']['n_eligible']}")


if __name__ == "__main__":
    main()
