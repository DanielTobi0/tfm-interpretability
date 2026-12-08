"""Agreement between two Shapley-value vectors (same instance, same features).

Used for RQ1 (model vs model, zero-shot), the noise floor (same model, different seed /
context subsample), and RQ2 (pre vs post fine-tuning; model vs model after fine-tuning).
Rankings are by |SV| (importance); sign agreement uses the signed values.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

TOP_K = (3, 5)
RBO_P = 0.9


def importance_rank(sv: np.ndarray) -> np.ndarray:
    """Feature indices ordered from most to least important (|SV|)."""
    return np.argsort(-np.abs(sv), kind="stable")


def topk_jaccard(a: np.ndarray, b: np.ndarray, k: int) -> float:
    k = min(k, len(a))
    sa, sb = set(importance_rank(a)[:k]), set(importance_rank(b)[:k])
    return len(sa & sb) / len(sa | sb)


def rank_biased_overlap(a: np.ndarray, b: np.ndarray, p: float = RBO_P) -> float:
    """Extrapolated RBO (Webber et al., 2010) for two full rankings of the same items."""
    ra, rb = importance_rank(a), importance_rank(b)
    d = len(ra)
    seen_a, seen_b, overlap, total = set(), set(), 0, 0.0
    for depth in range(1, d + 1):
        x, y = ra[depth - 1], rb[depth - 1]
        if x == y:
            overlap += 1
        else:
            overlap += (x in seen_b) + (y in seen_a)
        seen_a.add(x)
        seen_b.add(y)
        total += (overlap / depth) * p ** depth
    return float((overlap / d) * p ** d + (1 - p) / p * total)


def normalized(sv: np.ndarray) -> np.ndarray:
    norm = np.abs(sv).sum()
    return sv / norm if norm > 0 else sv


def pair_metrics(a: np.ndarray, b: np.ndarray) -> dict:
    a, b = np.asarray(a, float), np.asarray(b, float)
    abs_a, abs_b = np.abs(a), np.abs(b)
    out = {
        "spearman": stats.spearmanr(abs_a, abs_b).statistic,
        "kendall": stats.kendalltau(abs_a, abs_b).statistic,
        "rbo": rank_biased_overlap(a, b),
        "sign_agreement": float(np.mean(np.sign(a) == np.sign(b))),
        "l1_distance": float(np.abs(normalized(a) - normalized(b)).sum()),
    }
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    out["cosine"] = float(a @ b / (na * nb)) if na > 0 and nb > 0 else np.nan
    for k in TOP_K:
        out[f"top{k}_jaccard"] = topk_jaccard(a, b, k)
    return out


METRICS = ["spearman", "kendall", "rbo", "sign_agreement", "l1_distance", "cosine",
           *[f"top{k}_jaccard" for k in TOP_K]]


def sv_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Long SV table -> wide (rows: key + instance_id, columns: features)."""
    return df.pivot_table(index=["unit", "instance_id"], columns="feature", values="sv")


def pairwise_agreement(df: pd.DataFrame, unit_col: str) -> pd.DataFrame:
    """Agreement between every pair of units (e.g. models) on shared instances.

    df: long table with columns [unit_col, instance_id, feature, sv] for ONE
    (dataset, fold, seed, game) cell. Returns local metrics per instance and pair,
    plus one 'global' row per pair computed on mean |SV|.
    """
    df = df.rename(columns={unit_col: "unit"})
    wide = sv_matrix(df)
    units = sorted(df["unit"].unique())
    rows = []
    for u, v in combinations(units, 2):
        A, B = wide.loc[u], wide.loc[v]
        shared = A.index.intersection(B.index)
        for inst in shared:
            rows.append({"unit_a": u, "unit_b": v, "instance_id": inst, "level": "local",
                         **pair_metrics(A.loc[inst].to_numpy(), B.loc[inst].to_numpy())})
        if len(shared):
            ga = A.loc[shared].abs().mean().to_numpy()
            gb = B.loc[shared].abs().mean().to_numpy()
            rows.append({"unit_a": u, "unit_b": v, "instance_id": -1, "level": "global",
                         **pair_metrics(ga, gb)})
    return pd.DataFrame(rows)


def summarize(pairs: pd.DataFrame) -> pd.DataFrame:
    """Mean local metrics per pair, next to the global metrics."""
    local = pairs[pairs.level == "local"].groupby(["unit_a", "unit_b"])[METRICS].mean()
    glob = pairs[pairs.level == "global"].set_index(["unit_a", "unit_b"])[METRICS]
    return local.add_suffix("_local").join(glob.add_suffix("_global"))


def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, alpha: float = 0.05,
                 seed: int = 0) -> tuple[float, float, float]:
    values = np.asarray(values, float)
    values = values[~np.isnan(values)]
    rng = np.random.default_rng(seed)
    means = rng.choice(values, (n_boot, len(values)), replace=True).mean(axis=1)
    return float(values.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def friedman_nemenyi(scores: pd.DataFrame) -> dict:
    """scores: rows = blocks (datasets), columns = groups (e.g. models or model pairs).

    Returns Friedman statistic/p-value, mean ranks, and the Nemenyi critical difference.
    """
    scores = scores.dropna()
    k, n = scores.shape[1], scores.shape[0]
    stat, p = stats.friedmanchisquare(*[scores[c] for c in scores.columns])
    ranks = scores.rank(axis=1, ascending=False).mean()
    q_alpha = stats.studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2)
    cd = q_alpha * np.sqrt(k * (k + 1) / (6 * n))
    return {"friedman_stat": stat, "p_value": p, "mean_ranks": ranks.to_dict(),
            "nemenyi_cd": cd, "n_blocks": n}


def mixed_effects(df: pd.DataFrame, metric: str, fixed: list[str]):
    """metric ~ fixed effects + (1 | dataset). df has one row per (dataset, pair, ...)."""
    import statsmodels.formula.api as smf

    formula = f"{metric} ~ " + " + ".join(fixed)
    return smf.mixedlm(formula, df, groups=df["dataset"]).fit()
