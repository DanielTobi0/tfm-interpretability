#!/usr/bin/env bash
# Run one stage for both environments on a Vast.ai box and sync results after each pass.
#   SYNC_TARGET=user@host:/path/results bash docker/run_queue.sh zeroshot
# Rerunning is safe: finished jobs are skipped, so an interrupted instance just restarts this.
set -euo pipefail
STAGE=${1:?stage: zeroshot | noise | finetuned | posterior}
cd /workspace/tfm-interp

sync() { [ -n "${SYNC_TARGET:-}" ] && rsync -a results/ "$SYNC_TARGET" || true; }
trap sync EXIT

if [ "$STAGE" = "posterior" ]; then
  /opt/venv-main/bin/python scripts/run_experiment.py --stage posterior
else
  /opt/venv-main/bin/python scripts/run_experiment.py --stage "$STAGE" --env main; sync
  /opt/venv-limix/bin/python scripts/run_experiment.py --stage "$STAGE" --env limix
fi
