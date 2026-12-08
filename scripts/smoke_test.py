"""Local CPU smoke test (Verification 1): one real TFM, tiny synthetic data (d=5), both games,
classification and regression, through the full job runner.

    python scripts/smoke_test.py --model tabicl-v2
"""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from tfm_interp.data.tabarena import Split
from tfm_interp.explain.run import Job, run_job


def synthetic(task: str, n: int = 400, d: int = 5, seed: int = 0) -> Split:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    f = 2 * X[:, 0] - X[:, 1] + 0.5 * X[:, 2] * X[:, 3]
    y = (f > 0).astype(int) if task == "classification" else f + 0.1 * rng.normal(size=n)
    return Split(f"synthetic-{task}", task, [f"x{i}" for i in range(d)], [],
                 X[:300], y[:300], X[300:], y[300:])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="tabicl-v2")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    root = Path("results_smoke")
    shutil.rmtree(root, ignore_errors=True)
    for task in ("regression", "classification"):
        split = synthetic(task)
        for game in ("imputation", "recontext"):
            t0 = time.time()
            job = Job(model=args.model, task_id=-1 if task == "regression" else -2, game=game,
                      n_explain=8, n_background=16, device=args.device,
                      model_kwargs={"n_estimators": 2})
            df = pd.read_parquet(run_job(job, root, split=split))
            glob = df.groupby("feature").sv.apply(lambda s: s.abs().mean()).round(3)
            print(f"{task:14s} {game:10s} {time.time() - t0:6.1f}s  mean|SV| {glob.to_dict()}")


if __name__ == "__main__":
    main()
