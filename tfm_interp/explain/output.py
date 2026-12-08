"""The scalar model output that is explained, per instance.

- Regression: prediction / std(y_train).
- Classification: logit of P(target class), log p - log(1 - p). For binary tasks the
  target class is the positive class (1); for multiclass it is the class this model
  predicts on the full feature set (recorded in the results).
"""

from __future__ import annotations

import numpy as np

EPS = 1e-6


class OutputTransform:
    def __init__(self, task: str, y_std: float = 1.0, target_class: np.ndarray | None = None):
        self.task = task
        self.y_std = y_std if y_std > 0 else 1.0
        self.target_class = target_class

    def __call__(self, raw: np.ndarray, instance: np.ndarray) -> np.ndarray:
        """raw: model output rows; instance: which explained instance each row belongs to."""
        if self.task == "regression":
            return np.asarray(raw, dtype=float).reshape(-1) / self.y_std
        p = raw[np.arange(len(raw)), self.target_class[instance]]
        return logit(p)

    def baseline_classification(self, class_prior: np.ndarray) -> np.ndarray:
        return logit(class_prior[self.target_class])


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p) - np.log1p(-p)


def choose_target_class(proba_full: np.ndarray, n_classes: int) -> np.ndarray:
    if n_classes == 2:
        return np.ones(len(proba_full), dtype=int)
    return np.argmax(proba_full, axis=1)
