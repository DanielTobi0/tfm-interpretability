#!/usr/bin/env bash
# After pilot.sh: rerun the jobs fixed since (TabFM with context caching, Kumo imputation
# with batched prediction). Finished jobs are skipped, so only these run.
set -uo pipefail
cd /workspace/tfm-interp
while ! grep -q PILOT_DONE pilot.log; do sleep 20; done
/opt/venv-main/bin/python scripts/run_experiment.py --stage zeroshot --env main --models tabfm kumo-tabular-l --datasets 7 16 --seeds 0 --root results_pilot
echo FOLLOWUP_DONE
