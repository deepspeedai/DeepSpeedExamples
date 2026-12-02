#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
# run.sh <screen|final> <id regex> [STEPS]: on node 1 in ~/rdsp, the configs.tsv rows of that
# stage whose id matches, one at a time in file order. STEPS defaults to 15 (screen) or 50
# (final). Each command runs with MODEL (Qwen3.5-<model>), LOG
# (logs/<stage>/<model>/<framework>/<id>.log) and STEPS set and lib.sh loaded; everything it
# prints goes to $LOG.out. A run whose log already finished (table.py --status: ok) is
# skipped, so the same line resumes a queue after a lost node; a short or failed one runs
# again. A failed run never stops the queue. Each run appends "<id> <status> <seconds> rc=<exit>
# <time>" to logs/<stage>/done.txt. DRY=1 lists what would run.
# M16_TIMEOUT: seconds a run may take (default 2700 screen, 5400 final); past it the run's
# processes are killed (limit.py), it is recorded with rc=124, the containers and torchrun on
# both nodes are cleared (bench/cluster/both.sh --cleanup, on a two-node pair) and the queue
# goes on. M16_CONFIGS and M16_LOGS: another config list or log folder (tests).
set -uo pipefail
M16=$(cd "$(dirname "$0")" && pwd)
CONFIGS=${M16_CONFIGS:-$M16/configs.tsv}
LOGROOT=${M16_LOGS:-$M16/logs}
stage=${1:?usage: run.sh <screen|final> <id regex> [STEPS]}
pattern=${2:?usage: run.sh <screen|final> <id regex> [STEPS]}
case $stage in
  screen) steps=${3:-15} limit=${M16_TIMEOUT:-2700} ;;
  final) steps=${3:-50} limit=${M16_TIMEOUT:-5400} ;;
  *) echo "stage must be screen or final" >&2; exit 2 ;;
esac
cd "$M16/../.."
mkdir -p "$LOGROOT/$stage"
while IFS=$'\t' read -r -u 3 id model framework rstage command; do
  [[ -z "$id" || "$id" == \#* || "$id" == id ]] && continue
  [ "$rstage" = "$stage" ] || continue
  [[ "$id" =~ $pattern ]] || continue
  log=$LOGROOT/$stage/$model/$framework/$id.log
  read -r status _ < <(python3 "$M16/table.py" --status "$log" "$framework" "$stage")
  if [ "$status" = ok ]; then
    echo "skip $id (ok)"
    continue
  fi
  echo "run $id $model $framework"
  [ -n "${DRY:-}" ] && continue
  mkdir -p "$(dirname "$log")"
  rm -f "$log" "$log.node2"
  MODEL=Qwen3.5-$model LOG=$log STEPS=$steps python3 "$M16/limit.py" "$limit" \
    bash -c '. "$1/lib.sh" && eval "$2"' _ "$M16" "$command" > "$log.out" 2>&1 < /dev/null
  rc=$?
  if [ $rc = 124 ] && { [ -n "${PRIV2:-}" ] || [ -f "${RDSP_NODES:-$HOME/rdsp_nodes.sh}" ]; }; then
    bash "$M16/../cluster/both.sh" --cleanup >> "$log.out" 2>&1
  fi
  read -r status seconds < <(python3 "$M16/table.py" --status "$log" "$framework" "$stage")
  echo "$id $status $seconds rc=$rc $(date -u +%FT%TZ)" | tee -a "$LOGROOT/$stage/done.txt"
done 3< "$CONFIGS"
