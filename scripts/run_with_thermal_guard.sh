#!/usr/bin/env bash
# run_with_thermal_guard.sh <tag> <outdir> <command...>
#
# Runs <command> while sampling GPU temperature every 5 s into
# <outdir>/<tag>_temp.csv (epoch,temp_c). If the temperature stays at or
# above 84 C for 6 consecutive samples (30 s), the command's whole
# process group is terminated (TERM, then KILL after 10 s), a marker
# file <outdir>/<tag>_THERMAL_STOP is written, and the wrapper exits 86.
# On completion, <outdir>/<tag>_temp_summary.txt records the peak
# temperature and the command's exit status.
set -u
TAG="${1:?tag required}"
OUTDIR="${2:?outdir required}"
shift 2
mkdir -p "$OUTDIR"
TEMPLOG="$OUTDIR/${TAG}_temp.csv"
SUMMARY="$OUTDIR/${TAG}_temp_summary.txt"
rm -f "$OUTDIR/${TAG}_THERMAL_STOP"
: > "$TEMPLOG"

sampler() {
  while true; do
    t=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
    [ -n "$t" ] && echo "$(date +%s),${t}" >> "$TEMPLOG"
    sleep 5
  done
}
sampler &
SAMPLER_PID=$!

setsid "$@" &
CMD_PID=$!

over=0
status=""
while kill -0 "$CMD_PID" 2>/dev/null; do
  sleep 5
  last=$(tail -1 "$TEMPLOG" 2>/dev/null | cut -d, -f2)
  if [ -n "$last" ] && [ "$last" -ge 84 ] 2>/dev/null; then
    over=$((over + 1))
  else
    over=0
  fi
  if [ "$over" -ge 6 ]; then
    echo "thermal stop at $(date -Is): temp >= 84C for 30s" > "$OUTDIR/${TAG}_THERMAL_STOP"
    kill -TERM -"$CMD_PID" 2>/dev/null
    sleep 10
    kill -KILL -"$CMD_PID" 2>/dev/null
    status=86
    break
  fi
done
if [ -z "$status" ]; then
  wait "$CMD_PID"
  status=$?
fi
kill "$SAMPLER_PID" 2>/dev/null
peak=$(cut -d, -f2 "$TEMPLOG" 2>/dev/null | sort -n | tail -1)
{
  echo "tag=${TAG}"
  echo "peak_temp_c=${peak:-unknown}"
  echo "samples=$(wc -l < "$TEMPLOG")"
  echo "exit_status=${status}"
} > "$SUMMARY"
exit "$status"
