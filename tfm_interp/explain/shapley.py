"""Shapley values from a batched game, computed with shapiq.

The game is evaluated once on a coalition set shared by all explained instances (and all
EpICL posterior draws). shapiq then computes each instance's SVs from those stored values:

- d <= exact_max_players: shapiq.ExactComputer on all 2^d coalitions.
- otherwise: shapiq.KernelSHAP with a fixed budget and seed. Its coalition sample is
  recorded once with a dry run, the batched game is evaluated on it, and the same
  approximator (same seed, so same sample) is replayed per instance on the stored values.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
import shapiq


@dataclass
class ShapleyConfig:
    exact_max_players: int = 12
    budget: int = 2048
    seed: int = 0

    def is_exact(self, d: int) -> bool:
        return d <= self.exact_max_players


def _key(row: np.ndarray) -> bytes:
    return np.packbits(np.asarray(row, dtype=bool)).tobytes()


class _Recorder:
    """A game that records the coalitions it is asked about and returns zeros."""

    def __init__(self):
        self.seen: dict[bytes, np.ndarray] = {}

    def __call__(self, coalitions: np.ndarray) -> np.ndarray:
        for row in np.asarray(coalitions, dtype=bool):
            self.seen.setdefault(_key(row), row.copy())
        return np.zeros(len(coalitions))


class _Lookup:
    def __init__(self, table: dict[bytes, float]):
        self.table = table

    def __call__(self, coalitions: np.ndarray) -> np.ndarray:
        try:
            return np.array([self.table[_key(r)] for r in np.asarray(coalitions, dtype=bool)])
        except KeyError as err:
            raise RuntimeError("approximator asked for a coalition outside the recorded "
                               "sample; its sampling is not deterministic") from err


def _approximator(d: int, cfg: ShapleyConfig):
    return shapiq.KernelSHAP(n=d, random_state=cfg.seed)


def _run(d: int, cfg: ShapleyConfig, game) -> "shapiq.InteractionValues":
    if cfg.is_exact(d):
        return shapiq.ExactComputer(n_players=d, game=game)(index="SV", order=1)
    return _approximator(d, cfg).approximate(budget=cfg.budget, game=game)


def coalition_set(d: int, cfg: ShapleyConfig) -> np.ndarray:
    """The coalitions the game must be evaluated on (shared by every instance)."""
    if cfg.is_exact(d):
        return np.array(list(product([False, True], repeat=d)), dtype=bool)
    recorder = _Recorder()
    _run(d, cfg, recorder)
    rows = list(recorder.seen.values())
    for extra in (np.zeros(d, bool), np.ones(d, bool)):
        if _key(extra) not in recorder.seen:
            rows.append(extra)
    return np.array(rows, dtype=bool)


def shapley_values(coalitions: np.ndarray, values: np.ndarray, cfg: ShapleyConfig) -> np.ndarray:
    """values: (m,) or (m, k) game values on `coalitions`. Returns SVs of shape (k, d)."""
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    d = coalitions.shape[1]
    keys = [_key(r) for r in coalitions]
    out = np.empty((values.shape[1], d))
    for col in range(values.shape[1]):
        iv = _run(d, cfg, _Lookup(dict(zip(keys, values[:, col]))))
        out[col] = [iv[(j,)] for j in range(d)]
    return out


def empty_and_full(coalitions: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    empty = np.flatnonzero(~coalitions.any(axis=1))[0]
    full = np.flatnonzero(coalitions.all(axis=1))[0]
    return values[empty], values[full]


def efficiency_gap(sv: np.ndarray, v_empty: np.ndarray, v_full: np.ndarray) -> np.ndarray:
    """|sum_j SV_j - (v(N) - v(empty))| per instance; ~0 for exact SV and KernelSHAP."""
    return np.abs(sv.sum(axis=1) - (np.asarray(v_full) - np.asarray(v_empty)))
