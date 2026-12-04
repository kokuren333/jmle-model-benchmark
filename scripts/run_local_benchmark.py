"""YAML-driven local-model benchmark runner.

Usage:
    .venv/bin/python scripts/run_local_benchmark.py \
        --config configs/medgemma2_e4b_bf16.yaml [--dry-run] [--limit N]

Each matrix entry in the YAML produces one run directory
``runs/<run_id>/`` with ``items.jsonl`` + ``manifest.json`` in the existing
Jev-compatible layout, so ``scripts/score.py`` and the statistics pipeline
consume local runs unchanged.

Runs are resumable: question ids already present in an existing
``items.jsonl`` are skipped.

``--dry-run`` replaces every backend with the deterministic CPU mock
backend; use it to validate configs and the full pipeline without a GPU.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import DATA, RUNS, dump_json, sha256_file  # noqa: E402
from run_benchmark import load_multiyear, load_official120  # noqa: E402
from runners import runner_core  # noqa: E402
from runners.mock_backend import MockBackend  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def parse_years(spec: str) -> set[int]:
    years: set[int] = set()
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = map(int, part.split("-", 1))
            years.update(range(a, b + 1))
        else:
            years.add(int(part))
    return years


def make_backend(model_cfg: dict, dry_run: bool):
    if dry_run:
        return MockBackend(model_path=model_cfg.get("path", "mock://local"))
    kind = str(model_cfg.get("backend", "transformers")).lower()
    if kind == "transformers":
        from runners.transformers_backend import TransformersBackend

        return TransformersBackend(
            model_path=model_cfg["path"],
            dtype=model_cfg.get("dtype", "bfloat16"),
            device=model_cfg.get("device", "cuda"),
            model_class=model_cfg.get("model_class", "auto"),
            declared_revision=model_cfg.get("revision"),
        )
    if kind in ("llama_cpp", "llama.cpp", "llamacpp"):
        from runners.llama_cpp_backend import LlamaCppBackend

        return LlamaCppBackend(
            gguf_path=model_cfg.get("gguf_path") or model_cfg.get("path"),
            server_url=model_cfg.get("server_url"),
            server_binary=model_cfg.get("server_binary"),
            host=model_cfg.get("host", "127.0.0.1"),
            port=model_cfg.get("port"),
            n_gpu_layers=model_cfg.get(
                "n_gpu_layers", model_cfg.get("ngl", 99)
            ),
            ctx_size=model_cfg.get("ctx_size", 4096),
            initial_n_probs=model_cfg.get("n_probs", 200),
        )
    if kind == "mock":
        return MockBackend(model_path=model_cfg.get("path", "mock://local"))
    raise ValueError(f"unknown backend: {kind}")


def weights_manifest(model_path: str | None) -> dict:
    """File inventory of a local weights directory.

    Full SHA-256 is recorded for small metadata files (config, tokenizer,
    safetensors index); large weight shards are recorded by size only —
    hashing tens of GB on every run is wasteful, and the llama.cpp route
    will hash the single GGUF file instead.
    """
    if not model_path:
        return {}
    p = Path(model_path)
    if p.is_file():
        size = p.stat().st_size
        return {
            "path": str(p),
            "total_bytes": size,
            "files": [{"name": p.name, "bytes": size, "sha256": sha256_file(p)}],
        }
    if not p.is_dir():
        return {"path": model_path, "exists": False}
    files = []
    total = 0
    for f in sorted(p.rglob("*")):
        if f.is_file():
            size = f.stat().st_size
            total += size
            entry = {"name": str(f.relative_to(p)), "bytes": size}
            if size < 100 * 1024 * 1024:
                entry["sha256"] = sha256_file(f)
            files.append(entry)
    return {"path": str(p), "total_bytes": total, "files": files}


def gpu_info() -> dict | None:
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if out.returncode == 0:
            name, mem, drv = [x.strip() for x in out.stdout.strip().split(",")]
            return {"name": name, "memory_total": mem, "driver": drv}
    except Exception:
        pass
    return None


def select_questions(eligible: list[dict], q_cfg: dict, limit_override):
    qs = eligible
    ids = q_cfg.get("ids")
    if q_cfg.get("ids_file"):
        ids = [
            line.strip()
            for line in Path(q_cfg["ids_file"]).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    if ids:
        wanted = set(ids)
        qs = [q for q in qs if q["question_id"] in wanted]
    limit = limit_override if limit_override is not None else q_cfg.get("limit")
    if limit:
        qs = qs[: int(limit)]
    return qs


def run_entry(entry: dict, cfg: dict, eligible: list[dict], src, excluded: list,
              dry_run: bool, limit_override, backend_cache: dict) -> Path:
    model_cfg = entry["model"]
    condition = entry["condition"]
    prefixes = cfg.get("prefixes", {})
    prefix_id = entry.get("answer_prefix_id")
    if prefix_id is not None:
        answer_prefix = prefixes[prefix_id]
    else:
        answer_prefix = entry.get("answer_prefix", "")
        prefix_id = entry.get("answer_prefix_id", "custom")
    reasoning_cfg = entry.get("reasoning", {}) or {}
    budget = int(reasoning_cfg.get("budget_tokens", 1024))

    cache_key = json.dumps(
        {
            k: model_cfg.get(k)
            for k in (
                "backend", "path", "dtype", "device",
                "gguf_path", "server_url", "port", "ctx_size",
            )
        },
        sort_keys=True,
    )
    if cache_key not in backend_cache:
        # A spawned backend (llama.cpp) holds the whole GPU, so only one
        # can be live at a time: retire cached backends that expose
        # close() before creating the next one. Backends without close()
        # (transformers, mock) keep the previous cache behaviour.
        for key, (old_backend, _) in list(backend_cache.items()):
            close = getattr(old_backend, "close", None)
            if callable(close):
                close()
                del backend_cache[key]
        backend = make_backend(model_cfg, dry_run)
        load_info = backend.load()
        backend_cache[cache_key] = (backend, load_info)
    backend, load_info = backend_cache[cache_key]

    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = entry.get("run_id") or f"{stamp}_local_{condition}"
    run_dir = RUNS / run_id
    (run_dir / "raw").mkdir(parents=True, exist_ok=True)

    questions = select_questions(eligible, entry.get("questions", {}) or {}, limit_override)

    done_ids: set[str] = set()
    items_path = run_dir / "items.jsonl"
    if items_path.exists():
        for line in items_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_ids.add(json.loads(line)["question_id"])

    backend_meta = dict(backend.metadata())
    backend_meta.update(
        {
            "quantization": model_cfg.get("quantization"),
            "backend_commit": backend_meta.get("backend_commit")
            or backend_meta.get("transformers_version"),
        }
    )
    template = backend.chat_template_text()
    ds_cfg = cfg.get("dataset", {})
    manifest = {
        "run_id": run_id,
        "runner": "local",
        "condition_id": entry.get("condition_id") or run_id,
        "dataset_mode": ds_cfg.get("mode", "multi-year"),
        "image_mode": ds_cfg.get("image_mode", "no-image"),
        "years": sorted(parse_years(ds_cfg.get("years", "2018-2026"))),
        "endpoint": None,
        "requested_model": model_cfg.get("id") or model_cfg.get("path"),
        "provider": f"local-{backend_meta.get('backend')}",
        "backend": backend_meta,
        "model_load_ms": load_info.get("load_ms"),
        "weights": weights_manifest(model_cfg.get("path")),
        "dataset_sha256": sha256_file(src) if src else None,
        "protocol_sha256": sha256_file(ROOT / "protocol" / "PROTOCOL.md"),
        "extension_protocol_sha256": (
            sha256_file(ROOT / "protocol" / "MEDGEMMA2_EXTENSION.md")
            if (ROOT / "protocol" / "MEDGEMMA2_EXTENSION.md").exists()
            else None
        ),
        "chat_template_sha256": (
            hashlib.sha256(template.encode("utf-8")).hexdigest() if template else None
        ),
        "gpu": gpu_info(),
        "started_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "concurrency": 1,
        "probability_extraction": {
            "method": "next_token_likelihood",
            "scoring_position": "first_answer_label",
            "normalization": "original_option_set",
            "grammar": False,
            "logit_bias": False,
        },
        "answer_prefix": {
            "id": prefix_id,
            "text": answer_prefix,
            "token_ids": backend.tokenize(answer_prefix),
            "shared_across_direct_reasoned": True,
        },
        "condition": condition,
        "reasoning": (
            {"enabled": True, "budget_tokens": budget} if condition == "reasoned" else {"enabled": False}
        ),
        "sampling": {"temperature": None, "seed": None, "note": "greedy scoring; no sampling applied to scored distribution"},
        "multi_select_rule": "top-k over original-option probabilities; k=gold answer_count / exam metadata",
        "resumed_from_existing": len(done_ids),
    }
    dump_json(run_dir / "manifest.json", manifest)
    dump_json(run_dir / "excluded.json", excluded)

    todo = [q for q in questions if q["question_id"] not in done_ids]
    print(f"[{run_id}] {len(todo)} to run ({len(done_ids)} already recorded)", flush=True)
    with items_path.open("a", encoding="utf-8") as out:
        for idx, q in enumerate(todo, 1):
            slim = {"question": q["question"], "options": q["options"]}
            try:
                if condition == "reasoned":
                    result = runner_core.score_reasoned(
                        backend, slim, answer_prefix, budget
                    )
                else:
                    result = runner_core.score_direct(backend, slim, answer_prefix)
                rec = runner_core.assemble_record(
                    q, condition, prefix_id, answer_prefix, result,
                    backend_meta, load_info.get("load_ms"),
                )
                raw = {
                    "question_id": q["question_id"],
                    "scoring_text": result.get("scoring_text"),
                    "reasoning_text": (
                        result["reasoning"]["text"] if result.get("reasoning") else None
                    ),
                }
            except Exception as e:  # backend failure: record, never fabricate
                rec = {
                    k: q.get(k)
                    for k in [
                        "question_id", "year", "block", "number", "clinical_area",
                        "image_dependency", "has_image_reference", "is_calc",
                        "is_linked", "is_case_based", "has_unpublished_image",
                        "select_k",
                    ]
                }
                rec.update(
                    {
                        "n_original_choices": len(q["options"]),
                        "gold": list(q["gold"]),
                        "status": "error",
                        "error": repr(e),
                        "prediction": None,
                        "correct": None,
                        "probabilities": None,
                        "latency_ms": 0.0,
                        "elapsed_total_ms": 0.0,
                        "attempts": [],
                        "provider": f"local-{backend_meta.get('backend')}",
                        "response_model": model_cfg.get("path"),
                        "usage": {},
                        "scoring_mode": condition,
                    }
                )
                raw = {"question_id": q["question_id"], "error": repr(e)}
            dump_json(run_dir / "raw" / f"{q['question_id']}.json", raw)
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            print(f"[{idx}/{len(todo)}] {q['question_id']} {rec['status']}", flush=True)

    qids = [q["question_id"] for q in questions]
    manifest.update(
        {
            "finished_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "n_eligible": len(questions),
            "n_excluded": len(excluded),
            "evaluated_question_ids_sha256": hashlib.sha256(
                "\n".join(sorted(qids)).encode("utf-8")
            ).hexdigest(),
            "peak_vram_mib": (
                backend.peak_vram_mib() if hasattr(backend, "peak_vram_mib") else None
            ),
        }
    )
    dump_json(run_dir / "manifest.json", manifest)
    (RUNS / "LATEST").write_text(run_id, encoding="utf-8")
    print(run_dir)
    return run_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--dry-run", action="store_true",
                    help="use the CPU mock backend regardless of config")
    ap.add_argument("--limit", type=int, default=None,
                    help="override per-entry question limit")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    ds_cfg = cfg.get("dataset", {})
    mode = ds_cfg.get("mode", "multi-year")
    image_mode = ds_cfg.get("image_mode", "no-image")
    if mode == "official120":
        src, eligible, excluded = load_official120(image_mode)
    else:
        src, eligible, excluded = load_multiyear(
            parse_years(ds_cfg.get("years", "2018-2026")), image_mode
        )
    print(f"dataset: {len(eligible)} eligible, {len(excluded)} excluded", flush=True)

    backend_cache: dict = {}
    for entry in cfg.get("matrix", []):
        run_entry(entry, cfg, eligible, src, excluded, args.dry_run, args.limit,
                  backend_cache)


if __name__ == "__main__":
    main()
