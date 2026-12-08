"""Common interface every TFM adapter implements.

`fit` is in-context (store the context, no gradient steps). `finetune` (RQ2) updates the
weights and returns an adapter whose later `fit` calls are again in-context, so the
recontextualization game works the same way on zero-shot and fine-tuned models.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class TFMAdapter(ABC):
    name: str = "base"
    env: str = "main"
    finetunable: bool = False
    predict_batch_rows: int = 16_384

    def __init__(self, task: str, seed: int = 0, device: str = "auto", **kwargs):
        if task not in ("classification", "regression"):
            raise ValueError(f"unknown task {task!r}")
        self.task = task
        self.seed = seed
        self.device = _resolve_device(device)
        self.kwargs = kwargs
        self.n_classes_: int | None = None

    def fit(self, X: np.ndarray, y: np.ndarray, cat_idx: list[int] | None = None) -> "TFMAdapter":
        if self.task == "classification":
            self.n_classes_ = int(np.max(y)) + 1
        self._fit(X, y, cat_idx or [])
        return self

    def predict_raw(self, X: np.ndarray) -> np.ndarray:
        """Regression: (n,) predictions. Classification: (n, n_classes) probabilities.

        Query rows go to the model in batches of `predict_batch_rows`; the imputation game
        can ask for 100k+ rows at once, which runs some TFMs out of GPU memory.
        """
        step = self.predict_batch_rows
        parts = [np.asarray(self._predict(X[i:i + step]), dtype=float) for i in range(0, len(X), step)]
        out = np.concatenate(parts, axis=0)
        if self.task == "classification":
            out = _pad_proba(out, self.n_classes_)
        return out

    def finetune(self, X: np.ndarray, y: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
                 cat_idx: list[int] | None = None, **ft_kwargs) -> "TFMAdapter":
        raise NotImplementedError(f"{self.name} has no official fine-tuning API")

    @abstractmethod
    def _fit(self, X: np.ndarray, y: np.ndarray, cat_idx: list[int]) -> None: ...

    @abstractmethod
    def _predict(self, X: np.ndarray) -> np.ndarray: ...


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def _pad_proba(proba: np.ndarray, n_classes: int | None) -> np.ndarray:
    """Some models drop classes absent from a context subsample; keep a fixed width."""
    if n_classes is None or proba.shape[1] == n_classes:
        return proba
    padded = np.zeros((proba.shape[0], n_classes))
    padded[:, : proba.shape[1]] = proba
    return padded


class SklearnStyleAdapter(TFMAdapter):
    """Adapter for models with sklearn-style Classifier/Regressor classes."""

    def _build(self):
        raise NotImplementedError

    def _fit(self, X, y, cat_idx):
        self.est_ = self._build()
        self.est_.fit(X, y)

    def _predict(self, X):
        if self.task == "regression":
            return self.est_.predict(X)
        proba = np.asarray(self.est_.predict_proba(X))
        classes = getattr(self.est_, "classes_", None)
        if classes is None or proba.shape[1] == self.n_classes_:
            return proba
        full = np.zeros((proba.shape[0], self.n_classes_))
        full[:, np.asarray(classes, dtype=int)] = proba
        return full
