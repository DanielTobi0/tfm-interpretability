#!/usr/bin/env bash
# Budget run, in priority order, so that every RQ has results early:
#   1. RQ1 zero-shot, seed 0   2. RQ2 fine-tuning   3. RQ3 EpICL
#   4. RQ1 zero-shot, seed 1   5. RQ1 noise floor (context subsample)
# Rerunning skips finished jobs.   setsid nohup bash docker/run_reduced.sh > reduced.log 2>&1 &
set -uo pipefail
cd /workspace/tfm-interp
C="--config configs/reduced.yaml --root results"
M=/opt/venv-main/bin/python
L=/opt/venv-limix/bin/python
stage() { echo "=== STAGE $* $(date -u +%H:%M:%S)"; }

stage zeroshot-s0; $M scripts/run_experiment.py $C --stage zeroshot --env main --seeds 0; $L scripts/run_experiment.py $C --stage zeroshot --env limix --seeds 0
stage finetuned;   $M scripts/run_experiment.py $C --stage finetuned --env main
stage posterior;   $M scripts/run_experiment.py $C --stage posterior
stage zeroshot-s1; $M scripts/run_experiment.py $C --stage zeroshot --env main --seeds 1; $L scripts/run_experiment.py $C --stage zeroshot --env limix --seeds 1
stage noise;       $M scripts/run_experiment.py $C --stage noise --env main; $L scripts/run_experiment.py $C --stage noise --env limix
echo "=== ALL_DONE $(date -u +%H:%M:%S)"
