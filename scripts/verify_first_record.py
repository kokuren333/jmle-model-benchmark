#!/usr/bin/env python3
"""Verify the first items record of a run is a real llama_cpp generation.

Usage: verify_first_record.py <run_dir>

Checks (all must pass):
- first items.jsonl record: provider == "local-llama_cpp",
  backend == "llama_cpp", status == "ok", reasoning_tokens > 0
- raw/<question_id>.json reasoning_text: present, >= 50 chars,
  contains no mock markers ("モック" / "mock")
Exits 0 on PASS, 1 on FAIL (reasons printed).
"""
import json
import pathlib
import sys
import time

run_dir = pathlib.Path(sys.argv[1])
items_path = run_dir / "items.jsonl"

failures = []
if not items_path.exists() or items_path.stat().st_size == 0:
    print("FAIL: items.jsonl missing/empty")
    sys.exit(1)

rec = json.loads(items_path.read_text().splitlines()[0])
if rec.get("provider") != "local-llama_cpp":
    failures.append(f"provider={rec.get('provider')!r} != 'local-llama_cpp'")
if rec.get("backend") != "llama_cpp":
    failures.append(f"backend={rec.get('backend')!r} != 'llama_cpp'")
if rec.get("status") != "ok":
    failures.append(f"status={rec.get('status')!r} != 'ok'")
rt = rec.get("reasoning_tokens")
if not isinstance(rt, int) or rt <= 0:
    failures.append(f"reasoning_tokens={rt!r} not a positive int")

qid = rec.get("question_id")
raw_path = run_dir / "raw" / f"{qid}.json"
# raw file may lag the items line slightly; wait up to ~30 s
for _ in range(15):
    if raw_path.exists():
        break
    time.sleep(2)
if not raw_path.exists():
    failures.append(f"raw file missing: {raw_path}")
else:
    raw = json.loads(raw_path.read_text())
    text = raw.get("reasoning_text") or ""
    if len(text) < 50:
        failures.append(f"reasoning_text too short ({len(text)} chars)")
    if "モック" in text or "mock" in text.lower():
        failures.append("reasoning_text contains mock marker")
    print(f"reasoning_text head: {text[:100]!r}")

if failures:
    print("FAIL:", "; ".join(failures))
    sys.exit(1)
print(f"PASS: {run_dir.name} first record {qid} provider=local-llama_cpp "
      f"reasoning_tokens={rt} truncated={rec.get('reasoning_truncated')}")
