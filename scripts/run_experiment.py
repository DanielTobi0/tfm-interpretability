"""Expand configs/study.yaml into jobs and run those whose model lives in --env.

    python scripts/run_experiment.py --stage zeroshot --env main
    python scripts/run_experiment.py --stage posterior            # RQ3, EpICL
    python scripts/run_experiment.py --stage zeroshot --models tabicl-v2 --datasets 0 --dry-run

Finished jobs are skipped (their parquet exists), so a killed instance can just rerun.
Failures are logged to results/failures.jsonl and do not stop the queue.
"""

from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path

import yaml

from tfm_interp.explain.run import Job, run_job
from tfm_interp.models.registry import REGISTRY


def load_config(path: str) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    cfg["datasets"] = yaml.safe_load(Path(cfg["datasets_file"]).read_text())["datasets"]
    return cfg


def expand_jobs(cfg: dict, stage: str) -> list[Job]:
    st = cfg["stages"][stage]
    models = list(st["models"])
    seeds = cfg.get("seeds_override") or st.get("seeds", cfg["seeds"])
    jobs = []
    for ds in cfg["datasets"]:
        for model in models:
            for game in cfg["games"]:
                for fold in cfg["folds"]:
                    for seed in seeds:
                        jobs.append(Job(
                            model=model, task_id=ds["task_id"], game=game, stage=stage,
                            fold=fold, seed=seed, n_explain=cfg["n_explain"],
                            n_background=cfg["n_background"], max_train=cfg["max_train"],
                            context_frac=st.get("context_frac", 1.0),
                            exact_max_players=cfg["exact_max_players"], budget=cfg["budget"],
                            finetune_kwargs=st.get("finetune_kwargs", {})))
        if stage == "finetuned":
            for model in st.get("zeroshot_also", []):
                for game in cfg["games"]:
                    for fold in cfg["folds"]:
                        for seed in seeds:
                            jobs.append(Job(model=model, task_id=ds["task_id"], game=game,
                                            stage="zeroshot", fold=fold, seed=seed,
                                            n_explain=cfg["n_explain"],
                                            n_background=cfg["n_background"],
                                            max_train=cfg["max_train"],
                                            exact_max_players=cfg["exact_max_players"],
                                            budget=cfg["budget"]))
    return jobs


def run_posterior(cfg: dict, root: Path, dry_run: bool) -> None:
    from tfm_interp.bayes.posterior_shapley import PosteriorJob, run_posterior_job

    p = cfg["posterior"]
    for ds in cfg["datasets"]:
        if ds["task"] != "regression":
            continue
        for fold in cfg["folds"]:
            for seed in cfg.get("seeds_override") or p.get("seeds", cfg["seeds"]):
                job = PosteriorJob(task_id=ds["task_id"], fold=fold, seed=seed,
                                   n_explain=cfg["n_explain"], n_background=p["n_background"],
                                   n_draws=p["n_draws"], exact_max_players=p["exact_max_players"],
                                   budget=p["budget"], max_joint_rows=p["max_joint_rows"],
                                   max_train=cfg["max_train"])
                print(job)
                if not dry_run:
                    _guarded(lambda: run_posterior_job(job, root), job, root)


def _guarded(fn, job, root: Path) -> None:
    try:
        print("done:", fn())
    except Exception:  # noqa: BLE001 - log and keep the queue going
        root.mkdir(parents=True, exist_ok=True)
        with open(root / "failures.jsonl", "a") as fh:
            fh.write(json.dumps({"job": repr(job), "error": traceback.format_exc()}) + "\n")
        print("FAILED:", job)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/study.yaml")
    ap.add_argument("--stage", required=True, choices=["zeroshot", "noise", "finetuned", "posterior"])
    ap.add_argument("--env", default=None, help="only models whose adapter.env matches")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--datasets", nargs="*", type=int, default=None, help="indices into the dataset list")
    ap.add_argument("--seeds", nargs="*", type=int, default=None, help="override config seeds")
    ap.add_argument("--root", default="results")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.datasets is not None:
        cfg["datasets"] = [cfg["datasets"][i] for i in args.datasets]
    if args.seeds is not None:
        cfg["seeds_override"] = args.seeds
    root = Path(args.root)
    if args.stage == "posterior":
        run_posterior(cfg, root, args.dry_run)
        return

    jobs = expand_jobs(cfg, args.stage)
    if args.env:
        jobs = [j for j in jobs if REGISTRY[j.model].env == args.env]
    if args.models:
        jobs = [j for j in jobs if j.model in args.models]
    todo = [j for j in jobs if not j.out_path(root).exists()]
    print(f"{len(jobs)} jobs, {len(todo)} to run")
    for job in todo:
        print(job)
        if not args.dry_run:
            _guarded(lambda: run_job(job, root), job, root)


if __name__ == "__main__":
    main()
