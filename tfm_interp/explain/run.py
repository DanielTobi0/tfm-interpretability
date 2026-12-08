"""One experiment job: (model, dataset, fold, seed, game, stage) -> long-format SV parquet.

Stages:
- "zeroshot"  (RQ1): in-context only.
- "noise"     (RQ1 noise floor): zero-shot on a random training-context subsample.
- "finetuned" (RQ2): fine-tune on 80% of train (20% validation), then explain in-context
  with the fine-tuned weights on the full training set.

Jobs are idempotent: an existing output file means the job is done.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.tabarena import (Split, background_rows, context_subsample, explain_indices,
                             load_openml_split)
from ..models.registry import get_model
from .games import ImputationGame, RecontextGame
from .output import OutputTransform, choose_target_class
from .shapley import ShapleyConfig, coalition_set, efficiency_gap, empty_and_full, shapley_values

EFFICIENCY_TOL = 1e-4


@dataclass
class Job:
    model: str
    task_id: int
    game: str  # "imputation" | "recontext"
    stage: str = "zeroshot"  # "zeroshot" | "noise" | "finetuned"
    fold: int = 0
    seed: int = 0
    n_explain: int = 100
    n_background: int = 50
    context_frac: float = 1.0
    max_train: int | None = 10_000
    exact_max_players: int = 12
    budget: int = 2048
    device: str = "auto"
    model_kwargs: dict = field(default_factory=dict)
    finetune_kwargs: dict = field(default_factory=dict)

    def out_path(self, root: Path) -> Path:
        tag = f"{self.game}_f{self.fold}_s{self.seed}"
        if self.stage == "noise":
            tag += f"_cf{self.context_frac:g}"
        return root / self.stage / self.model / str(self.task_id) / f"{tag}.parquet"


def _fit_model(job: Job, split: Split, X_ctx: np.ndarray, y_ctx: np.ndarray):
    model = get_model(job.model, split.task, seed=job.seed, device=job.device, **job.model_kwargs)
    if job.stage == "finetuned":
        rng = np.random.default_rng(job.seed)
        idx = rng.permutation(len(y_ctx))
        n_val = max(1, len(idx) // 5)
        val, tr = idx[:n_val], idx[n_val:]
        model = model.finetune(X_ctx[tr], y_ctx[tr], X_ctx[val], y_ctx[val], split.cat_idx,
                               **job.finetune_kwargs)
    return model.fit(X_ctx, y_ctx, split.cat_idx)


def run_job(job: Job, root: Path = Path("results"), split: Split | None = None) -> Path:
    out = job.out_path(root)
    if out.exists():
        return out
    t0 = time.time()
    split = split or load_openml_split(job.task_id, job.fold, max_train=job.max_train, seed=0)
    idx = explain_indices(split, job.n_explain, job.fold, seed=0)  # same rows for every job
    X_exp = split.X_test[idx]
    X_ctx, y_ctx = context_subsample(split, job.context_frac, job.seed)

    model = _fit_model(job, split, X_ctx, y_ctx)
    full_raw = model.predict_raw(X_exp)
    if split.task == "classification":
        target = choose_target_class(full_raw, model.n_classes_)
        transform = OutputTransform("classification", target_class=target)
    else:
        target = np.full(len(idx), -1)
        transform = OutputTransform("regression", y_std=float(np.std(split.y_train)))

    if job.game == "imputation":
        bg = background_rows(split, job.n_background, job.fold, seed=0)
        game = ImputationGame(model, X_exp, bg, transform)
    elif job.game == "recontext":
        game = RecontextGame(model, X_ctx, y_ctx, X_exp, transform, split.cat_idx)
    else:
        raise ValueError(job.game)

    cfg = ShapleyConfig(job.exact_max_players, job.budget, job.seed)
    coalitions = coalition_set(split.n_features, cfg)
    values = game(coalitions)  # (m, n_explain)
    sv = shapley_values(coalitions, values, cfg)  # (n_explain, d)
    v_empty, v_full = empty_and_full(coalitions, values)
    gap = efficiency_gap(sv, v_empty, v_full)
    if gap.max() > EFFICIENCY_TOL * max(1.0, np.abs(v_full - v_empty).max()):
        raise AssertionError(f"efficiency violated: max gap {gap.max():.3g}")

    df = pd.DataFrame({
        "instance_id": np.repeat(idx, split.n_features),
        "feature": np.tile(split.feature_names, len(idx)),
        "feature_idx": np.tile(np.arange(split.n_features), len(idx)),
        "sv": sv.reshape(-1),
        "v_empty": np.repeat(v_empty, split.n_features),
        "v_full": np.repeat(v_full, split.n_features),
        "target_class": np.repeat(target, split.n_features),
    })
    for k, v in asdict(job).items():
        if k not in ("model_kwargs", "finetune_kwargs"):
            df[k] = v
    df["dataset"] = split.name
    df["task"] = split.task
    df["exact"] = cfg.is_exact(split.n_features)
    df["n_coalitions"] = len(coalitions)

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(out)
    meta = {**asdict(job), "seconds": time.time() - t0, "dataset": split.name,
            "n_features": split.n_features, "n_train": len(y_ctx),
            "max_efficiency_gap": float(gap.max())}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    return out
