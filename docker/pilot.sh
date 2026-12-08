#!/usr/bin/env bash
# Pilot (Verification 5): two small datasets (airfoil = regression, blood-transfusion =
# classification), seed 0, both games, all study models; then the two cross-checks.
#   nohup bash docker/pilot.sh > pilot.log 2>&1 &
set -uo pipefail
cd /workspace/tfm-interp
DS="7 16"
STUDY="causilo-1.5 kumo-tabular-l seldon tabpfn-3.5 inpriora lattice tabfm"
/opt/venv-main/bin/python scripts/run_experiment.py --stage zeroshot --env main --models $STUDY --datasets $DS --seeds 0 --root results_pilot
/opt/venv-limix/bin/python scripts/run_experiment.py --stage zeroshot --env limix --datasets $DS --seeds 0 --root results_pilot
/opt/venv-main/bin/python -m scripts.verify_pilot --check tabpfn
/opt/venv-main/bin/python -m scripts.verify_pilot --check epicl
echo PILOT_DONE
