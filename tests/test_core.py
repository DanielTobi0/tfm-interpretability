"""Fast checks of the Shapley machinery with a known model (no TFM needed)."""

import numpy as np
import pytest

from tfm_interp.analysis.agreement import pair_metrics, rank_biased_overlap
from tfm_interp.data.tabarena import Split
from tfm_interp.explain.games import ImputationGame, RecontextGame
from tfm_interp.explain.output import OutputTransform
from tfm_interp.explain.run import Job, run_job
from tfm_interp.explain.shapley import (ShapleyConfig, coalition_set, efficiency_gap,
                                        empty_and_full, shapley_values)
from tfm_interp.models.base import TFMAdapter

W = np.array([1.0, -2.0, 0.5, 0.0, 3.0])


class LinearModel(TFMAdapter):
    """f(x) = x @ w on whichever columns it was fit on (w chosen by least squares)."""

    name = "linear"

    def _fit(self, X, y, cat_idx):
        A = np.column_stack([X, np.ones(len(X))])
        self.coef_ = np.linalg.lstsq(A, y, rcond=None)[0]

    def _predict(self, X):
        return np.column_stack([X, np.ones(len(X))]) @ self.coef_


def _data(n=400, d=5, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    return X, X @ W


def test_imputation_exact_matches_linear_closed_form():
    X, y = _data()
    model = LinearModel("regression").fit(X, y)
    bg, x = X[:50], X[300:310]
    game = ImputationGame(model, x, bg, OutputTransform("regression"))
    cfg = ShapleyConfig(exact_max_players=12)
    C = coalition_set(5, cfg)
    sv = shapley_values(C, game(C), cfg)
    expected = (x - bg.mean(0)) * W  # interventional SV of a linear model
    np.testing.assert_allclose(sv, expected, atol=1e-8)


def test_approximator_replay_is_deterministic_and_efficient():
    X, y = _data(d=5)
    model = LinearModel("regression").fit(X, y)
    game = ImputationGame(model, X[300:305], X[:30], OutputTransform("regression"))
    cfg = ShapleyConfig(exact_max_players=2, budget=24, seed=3)  # force KernelSHAP
    C = coalition_set(5, cfg)
    V = game(C)
    sv = shapley_values(C, V, cfg)  # raises if the replay asks for an unseen coalition
    v0, v1 = empty_and_full(C, V)
    assert efficiency_gap(sv, v0, v1).max() < 1e-6


def test_recontext_linear_independent_features():
    X, y = _data(n=2000)
    model = LinearModel("regression")
    x = X[:4]
    game = RecontextGame(model, X, y, x, OutputTransform("regression"))
    cfg = ShapleyConfig()
    C = coalition_set(5, cfg)
    sv = shapley_values(C, game(C), cfg)
    # independent features: dropping a column refits to the remaining true weights
    np.testing.assert_allclose(sv, (x - X.mean(0)) * W, atol=0.15)


def test_run_job_end_to_end_with_fake_model(tmp_path, monkeypatch):
    X, y = _data()
    split = Split("toy", "regression", [f"x{i}" for i in range(5)], [],
                  X[:300], y[:300], X[300:], y[300:])
    import tfm_interp.explain.run as run_mod
    monkeypatch.setattr(run_mod, "get_model", lambda name, task, **kw: LinearModel(task))
    for game in ("imputation", "recontext"):
        out = run_job(Job(model="linear", task_id=0, game=game, n_explain=10, n_background=20),
                      tmp_path, split=split)
        import pandas as pd
        df = pd.read_parquet(out)
        assert len(df) == 10 * 5 and df.sv.notna().all()


def test_agreement_identical_and_reversed():
    a = np.array([3.0, -2.0, 1.0, 0.5])
    m = pair_metrics(a, a)
    assert m["spearman"] == pytest.approx(1) and m["rbo"] == pytest.approx(1)
    assert m["top3_jaccard"] == 1 and m["l1_distance"] == 0
    assert rank_biased_overlap(a, a[::-1] * [1, 1, 1, 1]) < 1
