#!/usr/bin/env bash
# Runs several split arms back to back in one job, so a pair of machines is held across arms
# instead of being released (and taken by other work) between them.
#
#   SPLIT_ARMS   arms separated by ';', each a list of VAR=value assignments applied over the
#                job's environment, e.g. "SPLIT_ARM=dflash SPLIT_DFLASH_CAP=15;SPLIT_ARM=off"
#
# Each arm runs split_run.sh with its own artifact subdirectory. The coordinator starts the next
# arm once the previous one has finished; the joiner, which leaves when its mesh empties,
# rejoins for the next arm with the same invite.
set -uo pipefail
ROOT="$PWD"
ART_ROOT="${JIANYANG_ARTIFACT_DIR:?}"
IFS=';' read -r -a ARMS <<< "${SPLIT_ARMS:?}"
n=0
for arm in "${ARMS[@]}"; do
  n=$((n + 1))
  [ -n "${arm// /}" ] || continue
  name=$(printf '%s\n' $arm | sed -n 's/^SPLIT_ARM_NAME=//p')
  echo "MULTI_ARM $n/${#ARMS[@]} begin: ${name:-arm $n}"
  mkdir -p "$ART_ROOT/arm-$n"
  ( cd "$ROOT" && env JIANYANG_ARTIFACT_DIR="$ART_ROOT/arm-$n" JIANYANG_RESULT_PATH=/dev/null $arm \
      bash mesh-llm/bench/glm-wan/split_run.sh )
  rc=$?
  echo "MULTI_ARM $n/${#ARMS[@]} end rc=$rc: ${name:-arm $n}"
  # A joiner that never found a coordinator for this arm should still try the next one.
  sleep 20
done
echo '{"points": [], "provenance": {"stack_commit": "'"${JIANYANG_COMMIT:-}"'"}}' > "${JIANYANG_RESULT_PATH:-/dev/null}"
