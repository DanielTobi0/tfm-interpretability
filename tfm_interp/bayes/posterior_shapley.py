"""RQ3: Shapley values on EpICL posterior function draws (regression, imputation game).

For one explained instance, every coalition-evaluation row (coalition x background row) is
built first, and `EpICLRegressor.sample_joint(rows, n_samples=S, noise=False)` is called
ONCE. Each draw s is then one coherent function f_s over all those rows, which gives one
game v_s and one SV vector per draw. Recontextualization refits per coalition, so draws
cannot be shared across coalitions; RQ3 therefore uses the imputation game only.

Joint sampling over m rows costs O(m^2) memory, so rows per instance are capped
(`max_joint_rows`): small background, and coalition sampling for larger d.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.tabarena import background_rows, explain_indices, load_openml_split
from ..explain.games import ImputationGame
from ..explain.output import OutputTransform
from ..explain.shapley import ShapleyConfig, coalition_set, shapley_values

CI_LEVEL = 0.90


@dataclass
class PosteriorJob:
    task_id: int
    fold: int = 0
    seed: int = 0
    n_explain: int = 100
    n_background: int = 16
    n_draws: int = 500
    exact_max_players: int = 8
    budget: int = 400
    max_joint_rows: int = 8192
    max_train: int = 10_000
    size: str = "large"
    latent: bool = False

    def out_path(self, root: Path) -> Path:
        return root / "posterior" / "epicl" / str(self.task_id) / f"imputation_f{self.fold}_s{self.seed}.parquet"


class _MeanModel:
    """Wraps EpICL's posterior-mean prediction so the ImputationGame can build rows."""

    task = "regression"

    def __init__(self, epicl):
        self.epicl = epicl

    def predict_raw(self, X):
        return np.asarray(self.epicl.predict(X), dtype=float)


def posterior_sv_for_instance(epicl, x: np.ndarray, background: np.ndarray,
                              coalitions: np.ndarray, cfg: ShapleyConfig, n_draws: int,
                              y_std: float) -> tuple[np.ndarray, np.ndarray]:
    """Returns (draw SVs (S, d), posterior-mean-function SVs (d,))."""
    transform = OutputTransform("regression", y_std=y_std)
    game = ImputationGame(_MeanModel(epicl), x[None, :], background, transform)
    rows = game.rows_for(coalitions)  # (m * n_bg, d)
    draws = np.asarray(epicl.sample_joint(rows, n_samples=n_draws, noise=False), float) / y_std
    v_draws = draws.reshape(n_draws, len(coalitions), len(background)).mean(axis=2)  # (S, m)
    sv_draws = shapley_values(coalitions, v_draws.T, cfg)  # (S, d)
    sv_mean_fn = shapley_values(coalitions, game(coalitions)[:, 0], cfg)[0]
    return sv_draws, sv_mean_fn


def summarize_draws(sv_draws: np.ndarray, level: float = CI_LEVEL) -> dict[str, np.ndarray]:
    lo, hi = np.quantile(sv_draws, [(1 - level) / 2, (1 + level) / 2], axis=0)
    ranks = np.argsort(np.argsort(-np.abs(sv_draws), axis=1), axis=1)  # 0 = most important
    return {
        "sv_post_mean": sv_draws.mean(axis=0),
        "sv_ci_lo": lo,
        "sv_ci_hi": hi,
        "sv_ci_width": hi - lo,
        "p_positive": (sv_draws > 0).mean(axis=0),
        "rank_post_mean": ranks.mean(axis=0),
        "p_top1": (ranks == 0).mean(axis=0),
    }


def run_posterior_job(job: PosteriorJob, root: Path = Path("results")) -> Path:
    from epicl import EpICLRegressor

    out = job.out_path(root)
    if out.exists():
        return out
    t0 = time.time()
    split = load_openml_split(job.task_id, job.fold, max_train=job.max_train, seed=0)
    if split.task != "regression":
        raise ValueError("EpICL is regression-only")
    idx = explain_indices(split, job.n_explain, job.fold, seed=0)  # same rows as RQ1
    bg = background_rows(split, job.n_background, job.fold, seed=0)
    y_std = float(np.std(split.y_train))

    cfg = ShapleyConfig(job.exact_max_players, job.budget, job.seed)
    coalitions = coalition_set(split.n_features, cfg)
    n_rows = len(coalitions) * len(bg)
    if n_rows > job.max_joint_rows:
        raise ValueError(f"{n_rows} joint rows > max_joint_rows={job.max_joint_rows}; "
                         "lower n_background or budget")

    epicl = EpICLRegressor(size=job.size, latent=job.latent, random_state=job.seed)
    epicl.fit(split.X_train, split.y_train)

    frames = []
    for inst in idx:
        sv_draws, sv_mean_fn = posterior_sv_for_instance(
            epicl, split.X_test[inst], bg, coalitions, cfg, job.n_draws, y_std)
        stats = summarize_draws(sv_draws)
        frames.append(pd.DataFrame({
            "instance_id": inst,
            "feature": split.feature_names,
            "feature_idx": np.arange(split.n_features),
            "sv_mean_function": sv_mean_fn,
            **stats,
        }))
    df = pd.concat(frames, ignore_index=True)
    for k, v in asdict(job).items():
        df[k] = v
    df["dataset"] = split.name
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    out.with_suffix(".json").write_text(json.dumps(
        {**asdict(job), "seconds": time.time() - t0, "n_joint_rows": n_rows}, indent=2))
    return out


def coverage_of_other_models(posterior: pd.DataFrame, rq1: pd.DataFrame) -> pd.DataFrame:
    """Share of other TFMs' SVs (RQ1, imputation game, same instances) inside EpICL's CI.

    posterior: output of run_posterior_job; rq1: long zero-shot SV table.
    Returns one row per (dataset, model) with the share inside the band.
    """
    keys = ["dataset", "fold", "instance_id", "feature"]
    rq1 = rq1[(rq1.stage == "zeroshot") & (rq1.game == "imputation")]
    merged = rq1.merge(posterior[keys + ["sv_ci_lo", "sv_ci_hi", "seed"]],
                       on=keys, suffixes=("", "_post"))
    merged["inside"] = (merged.sv >= merged.sv_ci_lo) & (merged.sv <= merged.sv_ci_hi)
    return (merged.groupby(["dataset", "model"])["inside"].mean()
            .rename("share_inside_ci").reset_index())
