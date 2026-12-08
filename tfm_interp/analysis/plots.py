"""Paper figures (static, print-ready PDF). Colors follow the dataviz reference palette:
categorical slots in fixed order per model, a single blue ramp for magnitude.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

MODEL_ORDER = ["causilo-1.5", "limix-2", "kumo-tabular-l", "seldon", "tabpfn-3.5",
               "inpriora", "lattice", "tabfm"]
MODEL_LABEL = {"causilo-1.5": "Causilo 1.5", "limix-2": "LimiX-2", "kumo-tabular-l": "Kumo-Tab.",
               "seldon": "Seldon", "tabpfn-3.5": "TabPFN-3.5", "inpriora": "Inpriora",
               "lattice": "Lattice", "tabfm": "TabFM", "tabicl-v2": "TabICLv2"}
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MODEL_COLOR = dict(zip(MODEL_ORDER, SERIES))
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0f4a96", "#0e3d7e"])
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
GAME_LABEL = {"imputation": "Interventional imputation", "recontext": "Remove-and-recontextualize"}

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
    "axes.spines.right": False, "pdf.fonttype": 42, "savefig.bbox": "tight",
})


def short(name: str) -> str:
    return MODEL_LABEL.get(name, name)


def pair_matrix(pairs: pd.DataFrame, metric: str, models: list[str]) -> pd.DataFrame:
    local = pairs[pairs.level == "local"]
    m = local.groupby(["unit_a", "unit_b"])[metric].mean()
    mat = pd.DataFrame(np.nan, index=models, columns=models)
    for (a, b), v in m.items():
        if a in models and b in models:
            mat.loc[a, b] = mat.loc[b, a] = v
    return mat


def fig_pair_heatmaps(pairs: pd.DataFrame, path, metric: str = "spearman") -> None:
    """RQ1: mean local agreement for every model pair, one panel per value function."""
    models = [m for m in MODEL_ORDER if m in set(pairs.unit_a) | set(pairs.unit_b)]
    games = [g for g in ("imputation", "recontext") if g in set(pairs.game)]
    fig, axes = plt.subplots(1, len(games), figsize=(3.3 * len(games), 3.0), squeeze=False)
    mats = {g: pair_matrix(pairs[pairs.game == g], metric, models) for g in games}
    lo = min(float(np.nanmin(m.values)) for m in mats.values())
    vmin = max(0.0, np.floor(lo * 10) / 10 - 0.1)
    for ax, game in zip(axes[0], games):
        mat = mats[game]
        im = ax.imshow(mat.values, cmap=BLUES, vmin=vmin, vmax=1)
        for i in range(len(models)):
            for j in range(len(models)):
                v = mat.values[i, j]
                if i != j and not np.isnan(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.5,
                            color="white" if v > vmin + 0.3 * (1 - vmin) else TEXT)
        ax.set_xticks(range(len(models)), [short(m) for m in models], rotation=45, ha="right")
        ax.set_yticks(range(len(models)), [short(m) for m in models] if ax is axes[0][0] else [])
        ax.set_title(GAME_LABEL[game], color=TEXT)
        for s in ax.spines.values():
            s.set_visible(False)
    cbar = fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, pad=0.02)
    cbar.set_label(f"Mean local {metric.capitalize()} ($|\\phi|$ ranking)")
    fig.savefig(path)
    plt.close(fig)


def fig_agreement_vs_floor(pairs: pd.DataFrame, floor: pd.DataFrame, path,
                           metric: str = "spearman") -> None:
    """RQ1: per dataset, cross-model agreement vs within-model noise floor (seed pairs)."""
    games = [g for g in ("imputation", "recontext") if g in set(pairs.game)]
    datasets = sorted(pairs.dataset.unique())
    fig, axes = plt.subplots(1, len(games), figsize=(3.4 * len(games), 0.32 * len(datasets) + 1.0),
                             sharey=True, squeeze=False)
    for ax, game in zip(axes[0], games):
        y = np.arange(len(datasets))
        cross = pairs[(pairs.game == game) & (pairs.level == "local")].groupby("dataset")[metric]
        ax.hlines(y, 0, 1, color=GRID, lw=0.6, zorder=0)
        cm = cross.mean().reindex(datasets)
        cs = cross.std().reindex(datasets)
        q1 = cm - cs
        ax.errorbar(cm, y, xerr=[cs, np.minimum(cs, 1 - cm)], fmt="o", ms=4, color=SERIES[0], ecolor=SERIES[0], elinewidth=1,
                    capsize=0, label="Across models (mean $\pm$ sd)", zorder=3)
        if floor is not None and not floor.empty:
            for k, (src, lab, mk) in enumerate([("seed", "Same model, other seed", "D"),
                                                ("context_subsample", "Same model, 80% context", "s")]):
                f = floor[(floor.game == game) & (floor.level == "local") & (floor.source == src)]
                fm = f.groupby("dataset")[metric].mean().reindex(datasets)
                ax.plot(fm, y + (k + 1) * 0.18, mk, ms=4, color=SERIES[k + 1], label=lab, zorder=3,
                        markeredgecolor="white", markeredgewidth=0.6)
        ax.set_yticks(y, datasets)
        ax.set_xlim(max(0.0, float(np.nanmin(q1)) - 0.05), 1.01)
        ax.set_xlabel(f"Local {metric.capitalize()} ($|\\phi|$ ranking)")
        ax.set_title(GAME_LABEL[game], color=TEXT)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.06))
    fig.savefig(path)
    plt.close(fig)


def fig_global_profiles(sv: pd.DataFrame, path) -> None:
    """RQ1: global importance (mean |SV|, normalized to sum 1) per feature, one marker per model."""
    sv = sv[(sv.stage == "zeroshot") & (sv.game == "imputation")]
    datasets = sorted(sv.dataset.unique())
    ncol = 3
    nrow = int(np.ceil(len(datasets) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.0, 2.1 * nrow), squeeze=False)
    for ax, ds in zip(axes.flat, datasets):
        d = sv[sv.dataset == ds]
        imp = d.groupby(["model", "feature"]).sv.apply(lambda s: s.abs().mean()).unstack()
        imp = imp.div(imp.sum(axis=1), axis=0)
        feats = imp.mean().sort_values(ascending=False).index.tolist()
        models = [m for m in MODEL_ORDER if m in imp.index]
        width = 0.8 / max(1, len(models))
        x = np.arange(len(feats))
        for k, m in enumerate(models):
            ax.plot(x + (k - len(models) / 2) * width + width / 2, imp.loc[m, feats], "o", ms=3,
                    color=MODEL_COLOR[m], label=short(m), markeredgecolor="white",
                    markeredgewidth=0.4)
        ax.set_xticks(x, [f[:12] for f in feats], rotation=45, ha="right")
        ax.set_title(ds, color=TEXT)
        ax.set_ylabel("Share of mean $|\\phi|$")
        ax.grid(axis="y", color=GRID, lw=0.5)
    for ax in list(axes.flat)[len(datasets):]:
        ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=8, frameon=False,
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path)
    plt.close(fig)


def fig_finetuning(within: pd.DataFrame, cross_zs: pd.DataFrame, cross_ft: pd.DataFrame, path,
                   metric: str = "spearman") -> None:
    """RQ2: (a) zero-shot vs fine-tuned agreement within each model; (b) cross-model agreement
    between the fine-tunable models before and after fine-tuning."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    datasets = sorted(within.dataset.unique())
    y = np.arange(len(datasets))
    ax = axes[0]
    for k, (model, grp) in enumerate(within[within.level == "local"].groupby("model")):
        m = grp.groupby("dataset")[metric].mean().reindex(datasets)
        ax.plot(m, y + (k - 0.5) * 0.25, "o", ms=4, color=SERIES[k], label=short(model))
    ax.set_yticks(y, datasets)
    ax.set_xlabel(f"Local {metric.capitalize()}: zero-shot vs fine-tuned")
    ax.set_title("(a) Change within a model", color=TEXT)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    ax = axes[1]
    for k, (label, df) in enumerate([("Zero-shot", cross_zs), ("Fine-tuned", cross_ft)]):
        m = df[df.level == "local"].groupby("dataset")[metric].mean().reindex(datasets)
        ax.plot(m, y + (k - 0.5) * 0.25, "o", ms=4, color=SERIES[k + 2], label=label)
    ax.set_yticks(y, [])
    ax.set_xlabel(f"Local {metric.capitalize()}: TabPFN-3.5 vs TabICLv2")
    ax.set_title("(b) Agreement between models", color=TEXT)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    for a in axes:
        a.grid(axis="x", color=GRID, lw=0.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_posterior(spread: pd.DataFrame, coverage: pd.DataFrame, path) -> None:
    """RQ3: (a) cross-model spread vs EpICL credible-interval width, per (instance, feature);
    (b) share of each model's SVs inside the EpICL 90% band, per dataset."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    ax = axes[0]
    datasets = sorted(spread.dataset.unique())
    for k, ds in enumerate(datasets):
        d = spread[spread.dataset == ds]
        ax.plot(d.sv_ci_width, d.cross_sd, "o", ms=2.5, alpha=0.5, color=SERIES[k], label=ds,
                markeredgewidth=0)
    lim = float(spread.sv_ci_width.max()) * 1.05
    ax.set_xlim(0, lim)
    ax.set_ylim(0, float(spread.cross_sd.max()) * 1.1)
    ax.set_xlabel("EpICL 90% credible-interval width")
    ax.set_ylabel("sd of $\phi$ across the 8 TFMs")
    ax.set_title("(a) Disagreement grows with uncertainty", color=TEXT)
    ax.legend(frameon=False, fontsize=6, markerscale=2)
    ax.grid(color=GRID, lw=0.5)
    ax = axes[1]
    models = [m for m in MODEL_ORDER if m in set(coverage.model)]
    x = np.arange(len(models))
    w = 0.8 / max(1, len(datasets))
    for k, ds in enumerate(datasets):
        c = coverage[coverage.dataset == ds].set_index("model").share_inside_ci.reindex(models)
        ax.bar(x + (k - len(datasets) / 2) * w + w / 2, c, width=w * 0.9, color=SERIES[k], label=ds)
    ax.axhline(0.9, color=TEXT2, lw=0.8, ls="--")
    ax.set_xticks(x, [short(m) for m in models], rotation=45, ha="right")
    ax.set_ylabel("Share inside EpICL 90% CI")
    ax.set_ylim(0, 1)
    ax.set_title("(b) Other TFMs inside the uncertainty band", color=TEXT)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
