"""Pilot check run on the GPU box before the full grid: RecontextGame on TabPFN matches
shapiq's own TabPFNExplainer (remove-and-recontextualize).

    python -m scripts.verify_pilot
"""

from __future__ import annotations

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


if __name__ == "__main__":
    check_tabpfn()
