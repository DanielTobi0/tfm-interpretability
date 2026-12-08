"""Load TabArena (OpenML) tasks with their fixed splits, and pick the instances to explain.

The explained instances and background rows depend only on (dataset, fold, seed),
never on the model, so every TFM is explained on exactly the same rows (paired design).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

CACHE_DIR = Path("data_cache")


@dataclass
class Split:
    name: str
    task: str  # "classification" | "regression"
    feature_names: list[str]
    cat_idx: list[int]
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    classes: list = field(default_factory=list)

    @property
    def n_features(self) -> int:
        return self.X_train.shape[1]


def _encode_frame(X: pd.DataFrame) -> tuple[np.ndarray, list[int]]:
    """Ordinal-encode categoricals (NaN kept as NaN) and return a float matrix."""
    cat_idx, cols = [], []
    for j, col in enumerate(X.columns):
        s = X[col]
        if not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
            codes = s.astype("category").cat.codes.astype(float)
            codes[codes < 0] = np.nan
            cols.append(codes.to_numpy())
            cat_idx.append(j)
        else:
            cols.append(s.to_numpy(dtype=float))
    return np.column_stack(cols), cat_idx


def load_openml_split(task_id: int, fold: int = 0, repeat: int = 0, max_train: int | None = None,
                      seed: int = 0) -> Split:
    """Load one OpenML task split (TabArena uses OpenML tasks with fixed CV splits)."""
    import openml

    openml.config.set_root_cache_directory(str(CACHE_DIR.resolve()))
    task = openml.tasks.get_task(task_id, download_splits=True)
    dataset = task.get_dataset()
    X, y, _, _ = dataset.get_data(target=task.target_name, dataset_format="dataframe")
    all_names = list(X.columns)
    X, cat_idx = _encode_frame(X)
    keep = ~np.all(np.isnan(X), axis=0) & (np.nan_to_num(np.nanstd(X, axis=0)) > 0)
    X = X[:, keep]
    names = [n for n, k in zip(all_names, keep) if k]
    cat_idx = [int(np.sum(keep[:j])) for j in cat_idx if keep[j]]

    is_cls = task.task_type_id == openml.tasks.TaskType.SUPERVISED_CLASSIFICATION
    classes = []
    if is_cls:
        y_cat = pd.Series(y).astype("category")
        classes = list(y_cat.cat.categories)
        y = y_cat.cat.codes.to_numpy()
    else:
        y = pd.Series(y).to_numpy(dtype=float)

    train_idx, test_idx = task.get_train_test_split_indices(fold=fold, repeat=repeat)
    if max_train is not None and len(train_idx) > max_train:
        train_idx = np.random.default_rng(seed).choice(train_idx, max_train, replace=False)
    return Split(
        name=dataset.name,
        task="classification" if is_cls else "regression",
        feature_names=names,
        cat_idx=cat_idx,
        X_train=X[train_idx], y_train=y[train_idx],
        X_test=X[test_idx], y_test=y[test_idx],
        classes=classes,
    )


def _rng(dataset: str, fold: int, seed: int) -> np.random.Generator:
    key = sum(ord(c) for c in dataset) * 1_000_003 + fold * 1_009 + seed
    return np.random.default_rng(key)


def explain_indices(split: Split, n_explain: int, fold: int, seed: int) -> np.ndarray:
    """Test rows to explain; stratified by class for classification. Model-independent."""
    rng = _rng(split.name, fold, seed)
    n = len(split.y_test)
    if n <= n_explain:
        return np.arange(n)
    if split.task == "regression":
        return np.sort(rng.choice(n, n_explain, replace=False))
    picked = []
    classes, counts = np.unique(split.y_test, return_counts=True)
    quota = np.maximum(1, np.round(counts / counts.sum() * n_explain).astype(int))
    for c, q in zip(classes, quota):
        idx = np.flatnonzero(split.y_test == c)
        picked.extend(rng.choice(idx, min(q, len(idx)), replace=False))
    return np.sort(np.array(picked[:n_explain]))


def background_rows(split: Split, n_background: int, fold: int, seed: int) -> np.ndarray:
    """Background sample from the training set for the interventional imputation game."""
    rng = _rng(split.name + "/bg", fold, seed)
    n = len(split.y_train)
    idx = rng.choice(n, min(n, n_background), replace=False)
    return split.X_train[idx]


def context_subsample(split: Split, frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Random training-context subsample, used for the within-model noise floor."""
    if frac >= 1.0:
        return split.X_train, split.y_train
    rng = np.random.default_rng(10_000 + seed)
    n = len(split.y_train)
    idx = rng.choice(n, int(round(frac * n)), replace=False)
    return split.X_train[idx], split.y_train[idx]


def dataset_properties(split: Split) -> dict:
    """Distribution descriptors used to relate agreement to the data (RQ1)."""
    X = split.X_train
    num = [j for j in range(X.shape[1]) if j not in split.cat_idx]
    props = {
        "dataset": split.name,
        "task": split.task,
        "n_train": X.shape[0],
        "n_features": X.shape[1],
        "cat_fraction": len(split.cat_idx) / X.shape[1],
        "missing_fraction": float(np.isnan(X).mean()),
    }
    if len(num) > 1:
        corr = pd.DataFrame(X[:, num]).corr(method="spearman").to_numpy()
        off = corr[~np.eye(len(num), dtype=bool)]
        props["mean_abs_corr"] = float(np.nanmean(np.abs(off)))
    else:
        props["mean_abs_corr"] = 0.0
    if split.task == "regression":
        from scipy.stats import kurtosis, skew
        props["target_skew"] = float(skew(split.y_train))
        props["target_kurtosis"] = float(kurtosis(split.y_train))
    else:
        _, counts = np.unique(split.y_train, return_counts=True)
        props["n_classes"] = len(counts)
        props["imbalance_ratio"] = float(counts.max() / counts.min())
    return props
