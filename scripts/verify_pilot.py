"""Pilot checks run on the GPU box before the full grid (Verification 3 and 4).

3. RecontextGame on TabPFN matches shapiq's own TabPFNExplainer (remove-and-recontextualize).
4. EpICL: mean of the per-draw SVs ~= SVs of the posterior-mean function (`predict`).

    python scripts/verify_pilot.py --check tabpfn
    python scripts/verify_pilot.py --check epicl
"""

from __future__ import annotations

import argparse

import numpy as np

from scripts.smoke_test import synthetic
from tfm_interp.explain.games import RecontextGame
from tfm_interp.explain.output import OutputTransform
from tfm_interp.explain.shapley import ShapleyConfig, coalition_set, shapley_values


def check_tabpfn(n_explain: int = 5) -> None:
    import shapiq
    from tfm_interp.models.registry import get_model

    split = synthetic("regression")
    model = get_model("tabpfn-3.5", "regression")
    y_std = float(np.std(split.y_train))
    X = split.X_test[:n_explain]
    game = RecontextGame(model, split.X_train, split.y_train, X, OutputTransform("regression", y_std))
    cfg = ShapleyConfig()
    C = coalition_set(split.n_features, cfg)
    ours = shapley_values(C, game(C), cfg)

    reference = get_model("tabpfn-3.5", "regression").fit(split.X_train, split.y_train).est_
    explainer = shapiq.TabPFNExplainer(model=reference, data=split.X_train, labels=split.y_train,
                                       index="SV", max_order=1,
                                       empty_prediction=float(split.y_train.mean()))
    theirs = np.array([[explainer.explain(x, budget=2 ** split.n_features)[(j,)]
                        for j in range(split.n_features)] for x in X]) / y_std
    corr = np.corrcoef(ours.ravel(), theirs.ravel())[0, 1]
    print("max abs diff", np.abs(ours - theirs).max(), "correlation", corr)
    assert corr > 0.99, "RecontextGame disagrees with shapiq TabPFNExplainer"


def check_epicl(n_explain: int = 5, n_draws: int = 400) -> None:
    from epicl import EpICLRegressor
    from tfm_interp.bayes.posterior_shapley import posterior_sv_for_instance

    split = synthetic("regression")
    model = EpICLRegressor(size="small").fit(split.X_train, split.y_train)
    cfg = ShapleyConfig(exact_max_players=8)
    C = coalition_set(split.n_features, cfg)
    y_std = float(np.std(split.y_train))
    for x in split.X_test[:n_explain]:
        draws, mean_fn = posterior_sv_for_instance(model, x, split.X_train[:16], C, cfg, n_draws, y_std)
        se = draws.std(0) / np.sqrt(n_draws)
        print("mean draw SV", draws.mean(0).round(3), "mean-function SV", mean_fn.round(3))
        assert np.all(np.abs(draws.mean(0) - mean_fn) < 4 * se + 1e-3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", choices=["tabpfn", "epicl"], required=True)
    args = ap.parse_args()
    {"tabpfn": check_tabpfn, "epicl": check_epicl}[args.check]()


if __name__ == "__main__":
    main()
