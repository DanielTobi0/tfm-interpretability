"""Pick ~16-20 TabArena datasets that span different data distributions (Phase 2).

Loads every task of the TabArena OpenML suite, computes distribution descriptors, keeps
tasks with <= --max-features features, and picks an even classification/regression mix
spread over the descriptor space (farthest-point sampling on standardized descriptors).
Writes configs/datasets.yaml and docs/datasets.csv.

    python scripts/select_datasets.py --suite tabarena-v0.1 --n 18
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from tfm_interp.data.tabarena import dataset_properties, load_openml_split

SHARED = ["n_train", "n_features", "cat_fraction", "missing_fraction", "mean_abs_corr"]
TASK_SPECIFIC = {"regression": ["target_skew", "target_kurtosis"],
                 "classification": ["n_classes", "imbalance_ratio"]}


def suite_task_ids(suite: str) -> list[int]:
    import openml
    return list(openml.study.get_suite(suite).tasks)


def farthest_points(features: np.ndarray, k: int, seed: int = 0) -> list[int]:
    z = (features - features.mean(0)) / (features.std(0) + 1e-9)
    picked = [int(np.argmin(np.linalg.norm(z - np.median(z, 0), axis=1)))]  # most typical first
    dist = np.linalg.norm(z - z[picked[0]], axis=1)
    while len(picked) < min(k, len(z)):
        nxt = int(np.argmax(dist))
        picked.append(nxt)
        dist = np.minimum(dist, np.linalg.norm(z - z[nxt], axis=1))
    return picked


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="tabarena-v0.1")
    ap.add_argument("--n", type=int, default=18)
    ap.add_argument("--max-features", type=int, default=30)
    args = ap.parse_args()

    rows = []
    for tid in suite_task_ids(args.suite):
        try:
            split = load_openml_split(tid, fold=0)
        except Exception as err:  # noqa: BLE001 - a broken task should not stop the scan
            print(f"skip task {tid}: {err}")
            continue
        rows.append({"task_id": tid, **dataset_properties(split)})
        print(rows[-1])
    props = pd.DataFrame(rows)
    Path("docs").mkdir(exist_ok=True)
    props.to_csv("docs/datasets_all.csv", index=False)

    chosen = []
    for task, extra in TASK_SPECIFIC.items():
        pool = props[(props.task == task) & (props.n_features <= args.max_features)].reset_index(drop=True)
        cols = SHARED + extra
        feats = pool[cols].fillna(0).to_numpy(float)
        feats[:, 0] = np.log10(feats[:, 0])
        chosen.append(pool.iloc[farthest_points(feats, args.n // 2)])
    chosen = pd.concat(chosen, ignore_index=True)
    chosen.to_csv("docs/datasets.csv", index=False)
    spec = {"datasets": [{"task_id": int(r.task_id), "name": r.dataset, "task": r.task,
                          "n_features": int(r.n_features)} for r in chosen.itertuples()]}
    Path("configs/datasets.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
    print(chosen[["task_id", "dataset", "task", "n_train", "n_features"]])


if __name__ == "__main__":
    main()
