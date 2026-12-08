"""Batched cooperative games over features.

Each game maps a coalition matrix C (m, d) of booleans to a value matrix V (m, n_explain):
the explained output of every explained instance when only the features in each
coalition are "present". All instances are handled in one batch, so a TFM is called once
per coalition (recontext) or once per chunk of rows (imputation), not once per instance.

- ImputationGame: interventional imputation. Absent features are replaced by background
  rows and the output is averaged over the background. The context is the full train set.
- RecontextGame: remove-and-recontextualize (Rundel et al.). Absent features are dropped
  from both the context and the query rows and the model is refit in-context on the rest.
  The empty coalition is the training-label mean (regression) or class prior (classification).
"""

from __future__ import annotations

import numpy as np

from .output import OutputTransform, logit


class ImputationGame:
    def __init__(self, model, X_explain: np.ndarray, background: np.ndarray,
                 transform: OutputTransform, max_rows: int = 200_000):
        self.model = model
        self.X = X_explain
        self.bg = background
        self.transform = transform
        self.max_rows = max_rows

    def rows_for(self, coalitions: np.ndarray) -> np.ndarray:
        """All query rows for these coalitions: shape (m * n_explain * n_bg, d)."""
        mask = coalitions[:, None, None, :]
        rows = np.where(mask, self.X[None, :, None, :], self.bg[None, None, :, :])
        return rows.reshape(-1, self.X.shape[1])

    def __call__(self, coalitions: np.ndarray) -> np.ndarray:
        coalitions = np.asarray(coalitions, dtype=bool)
        n_exp, n_bg = len(self.X), len(self.bg)
        per_coalition = n_exp * n_bg
        chunk = max(1, self.max_rows // per_coalition)
        values = np.empty((len(coalitions), n_exp))
        instance = np.repeat(np.arange(n_exp), n_bg)
        for start in range(0, len(coalitions), chunk):
            block = coalitions[start:start + chunk]
            raw = self.model.predict_raw(self.rows_for(block))
            out = self.transform(raw, np.tile(instance, len(block)))
            values[start:start + len(block)] = out.reshape(len(block), n_exp, n_bg).mean(axis=2)
        return values


class RecontextGame:
    def __init__(self, model, X_train: np.ndarray, y_train: np.ndarray, X_explain: np.ndarray,
                 transform: OutputTransform, cat_idx: list[int] | None = None):
        self.model = model
        self.X_train, self.y_train = X_train, y_train
        self.X = X_explain
        self.transform = transform
        self.cat_idx = set(cat_idx or [])

    def empty_value(self) -> np.ndarray:
        n = len(self.X)
        if self.transform.task == "regression":
            return np.full(n, self.y_train.mean() / self.transform.y_std)
        n_classes = int(self.transform.target_class.max() + 1)
        n_classes = max(n_classes, int(self.y_train.max()) + 1)
        prior = np.bincount(self.y_train.astype(int), minlength=n_classes) / len(self.y_train)
        return logit(prior[self.transform.target_class])

    def __call__(self, coalitions: np.ndarray) -> np.ndarray:
        coalitions = np.asarray(coalitions, dtype=bool)
        values = np.empty((len(coalitions), len(self.X)))
        instance = np.arange(len(self.X))
        for i, mask in enumerate(coalitions):
            if not mask.any():
                values[i] = self.empty_value()
                continue
            cols = np.flatnonzero(mask)
            sub_cat = [k for k, j in enumerate(cols) if j in self.cat_idx]
            self.model.fit(self.X_train[:, cols], self.y_train, sub_cat)
            values[i] = self.transform(self.model.predict_raw(self.X[:, cols]), instance)
        return values
