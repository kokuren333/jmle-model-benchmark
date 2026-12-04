#!/usr/bin/env bash
# run_budgetdev_stage2.sh — sequential driver for budget dev stage 2.
#
# For each run (single-entry config), launches the runner under the
# thermal guard, verifies the first items record as soon as it appears
# (scripts/verify_first_record.py; FAIL aborts the whole batch), and on
# a thermal stop (guard exit 86) cools down 10 min and resumes the same
# run (runner skips completed items). Per-attempt temperature summaries
# are preserved as runs/<run_id>/temp_attempt<N>.txt.
#
# Progress is appended to runs/stage2_driver.log. Markers:
#   runs/STAGE2_DONE      all runs finished OK
#   runs/STAGE2_ABORTED   verification failure or runner error
set -u
cd /home/kokuren/jmle-model-benchmark
LOG=runs/stage2_driver.log
exec >>"$LOG" 2>&1
echo "=== stage2 driver start $(date -Is) ==="
rm -f runs/STAGE2_DONE runs/STAGE2_ABORTED

RUNS="
budget_dev_stage2_medgemma2-26b-q4km_r2048.yaml budgetdev2-medgemma2-26b-q4km-r2048
budget_dev_stage2_gemma4-26b-q4km_r2048.yaml budgetdev2-gemma4-26b-q4km-r2048
budget_dev_stage2_medgemma2-26b-q4km_r4096.yaml budgetdev2-medgemma2-26b-q4km-r4096
budget_dev_stage2_gemma4-26b-q4km_r4096.yaml budgetdev2-gemma4-26b-q4km-r4096
budget_dev_stage2_gemma4-e4b-bf16_r2048.yaml budgetdev2-gemma4-e4b-bf16-r2048
budget_dev_stage2_gemma4-e4b-bf16_r4096.yaml budgetdev2-gemma4-e4b-bf16-r4096
budget_dev_stage2_medgemma2-e4b-bf16_r2048.yaml budgetdev2-medgemma2-e4b-bf16-r2048
budget_dev_stage2_medgemma2-e4b-bf16_r4096.yaml budgetdev2-medgemma2-e4b-bf16-r4096
"

abort_all() {
  echo "ABORT: $1 ($(date -Is))"
  pkill -f run_local_benchmark.py 2>/dev/null
  sleep 3
  pkill -x llama-server 2>/dev/null
  touch runs/STAGE2_ABORTED
  exit 3
}

echo "$RUNS" | while read -r cfg rid; do
  [ -n "${cfg:-}" ] || continue
  echo "--- RUN $rid (config $cfg) start $(date -Is) ---"
  attempt=0
  while true; do
    attempt=$((attempt + 1))
    if [ "$attempt" -gt 6 ]; then
      echo "RUN $rid: too many attempts"
      touch runs/STAGE2_ABORTED
      exit 5
    fi
    bash scripts/run_with_thermal_guard.sh "$rid" "runs/$rid" \
      .venv/bin/python scripts/run_local_benchmark.py --config "configs/$cfg" &
    guard_pid=$!

    # verify first record as soon as it exists (once per run)
    items="runs/$rid/items.jsonl"
    if [ ! -s "$items" ]; then
      waited=0
      while [ ! -s "$items" ]; do
        sleep 10; waited=$((waited + 10))
        if ! kill -0 "$guard_pid" 2>/dev/null; then
          echo "RUN $rid: runner exited before first item (attempt $attempt)"
          break
        fi
        if [ "$waited" -gt 1800 ]; then
          echo "RUN $rid: no first item within 1800 s"
          pkill -f run_local_benchmark.py 2>/dev/null
          break
        fi
      done
    fi
    if [ -s "$items" ]; then
      if ! .venv/bin/python scripts/verify_first_record.py "runs/$rid"; then
        echo "RUN $rid: FIRST-RECORD VERIFICATION FAILED"
        pkill -f run_local_benchmark.py 2>/dev/null
        sleep 3
        pkill -x llama-server 2>/dev/null
        touch runs/STAGE2_ABORTED
        exit 3
      fi
      echo "RUN $rid: first-record verification PASS (attempt $attempt)"
    fi

    wait "$guard_pid"; st=$?
    [ -f "runs/$rid/${rid}_temp_summary.txt" ] && \
      cp "runs/$rid/${rid}_temp_summary.txt" "runs/$rid/temp_attempt${attempt}.txt"
    echo "RUN $rid attempt $attempt exit=$st $(date -Is)"
    if [ "$st" = "0" ]; then
      break
    elif [ "$st" = "86" ]; then
      echo "RUN $rid: THERMAL STOP — cooling down 600 s, then resume"
      sleep 600
      continue
    else
      echo "RUN $rid: runner failed exit=$st"
      touch runs/STAGE2_ABORTED
      exit 5
    fi
  done
  n=$(wc -l < "runs/$rid/items.jsonl")
  echo "--- RUN $rid complete: $n items $(date -Is) ---"
  if [ "$n" != "80" ]; then
    echo "RUN $rid: expected 80 items, got $n"
    touch runs/STAGE2_ABORTED
    exit 6
  fi
done
driver_status=$?
if [ "$driver_status" != "0" ]; then
  echo "=== stage2 driver aborted status=$driver_status $(date -Is) ==="
  exit "$driver_status"
fi
touch runs/STAGE2_DONE
echo "=== stage2 driver ALL DONE $(date -Is) ==="
