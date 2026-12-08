"""Figures, LaTeX tables and statistics for the paper, from scripts/aggregate.py output.

    python scripts/make_figures.py --analysis analysis_out --paper paper

Writes paper/figures/*.pdf (+ .png previews), paper/tables/*.tex and analysis_out/stats.json.
Any input that does not exist yet (e.g. RQ2 before fine-tuning finishes) is skipped.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tfm_interp.analysis import plots
from tfm_interp.analysis.agreement import bootstrap_ci, friedman_nemenyi, mixed_effects

TOP = plots.MODEL_ORDER
FT_PAIR = ("tabicl-v2", "tabpfn-3.5")


def read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() and path.stat().st_size > 0 else pd.DataFrame()


def save(fig_fn, out: Path, *args, **kw) -> None:
    fig_fn(*args, out.with_suffix(".pdf"), **kw)
    fig_fn(*args, out.with_suffix(".png"), **kw)
    print("figure", out.name)


def top_pairs(pairs: pd.DataFrame) -> pd.DataFrame:
    return pairs[pairs.unit_a.isin(TOP) & pairs.unit_b.isin(TOP)]


def fmt(x: float) -> str:
    return "--" if pd.isna(x) else f"{x:.2f}"


def table_rq1(pairs: pd.DataFrame, floor: pd.DataFrame, path: Path) -> None:
    local = pairs[pairs.level == "local"]
    glob = pairs[pairs.level == "global"]
    fl = floor[floor.level == "local"] if not floor.empty else floor
    rows = []
    for (ds, task), grp in local.groupby(["dataset", "task"]):
        cells = [ds.replace("_", r"\_"), task[:3] + "."]
        for game in ("imputation", "recontext"):
            g = grp[grp.game == game]
            gg = glob[(glob.dataset == ds) & (glob.game == game)]
            cells += [fmt(g.spearman.mean()), fmt(g.top3_jaccard.mean()), fmt(gg.spearman.mean())]
            for src in ("seed", "context_subsample"):
                f = fl[(fl.dataset == ds) & (fl.game == game) & (fl.source == src)] \
                    if not fl.empty else fl
                cells.append(fmt(f.spearman.mean() if not f.empty else np.nan))
        rows.append(" & ".join(cells) + r" \\")
    head = "\n".join([
        r"\begin{tabular}{ll" + "ccccc" * 2 + "}",
        r"\toprule",
        r" & & \multicolumn{5}{c}{Interventional imputation} & "
        r"\multicolumn{5}{c}{Remove-and-recontextualize} \\",
        r"\cmidrule(lr){3-7}\cmidrule(lr){8-12}",
        r" & & \multicolumn{3}{c}{across models} & \multicolumn{2}{c}{floor} & "
        r"\multicolumn{3}{c}{across models} & \multicolumn{2}{c}{floor} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}\cmidrule(lr){8-10}\cmidrule(lr){11-12}",
        r"Dataset & Task & $\rho_{\text{loc}}$ & J@3 & $\rho_{\text{glob}}$ & seed & ctx"
        r" & $\rho_{\text{loc}}$ & J@3 & $\rho_{\text{glob}}$ & seed & ctx \\",
        r"\midrule",
    ])
    foot = "\n".join([r"\bottomrule", r"\end{tabular}", ""])
    path.write_text(head + "\n" + "\n".join(rows) + "\n" + foot)
    print("table", path.name)


def table_rq3(cov: pd.DataFrame, post: pd.DataFrame, path: Path) -> None:
    models = [m for m in TOP if m in set(cov.model)]
    rows = []
    for ds, grp in cov.groupby("dataset"):
        c = grp.set_index("model").share_inside_ci
        width = post[post.dataset == ds].sv_ci_width.mean()
        rows.append(" & ".join([ds.replace("_", r"\_"), fmt(width)]
                               + [fmt(c.get(m, np.nan)) for m in models]) + r" \\")
    head = ("\\begin{tabular}{lc" + "c" * len(models) + "}\n\\toprule\n"
            "Dataset & CI width & " + " & ".join(plots.short(m) for m in models)
            + r" \\" "\n\\midrule\n")
    path.write_text(head + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    print("table", path.name)


def consensus_scores(pairs: pd.DataFrame, metric: str = "spearman") -> pd.DataFrame:
    """Per (dataset, game) block: each model's mean local agreement with all other models."""
    local = pairs[pairs.level == "local"]
    long = pd.concat([local.rename(columns={"unit_a": "m"}), local.rename(columns={"unit_b": "m"})])
    return long.groupby(["dataset", "game", "m"])[metric].mean().unstack("m")


def rq1_stats(pairs: pd.DataFrame, floor: pd.DataFrame) -> dict:
    out: dict = {}
    local = pairs[pairs.level == "local"]
    for name, grp in [("all", local)] + list(local.groupby("game")) + list(local.groupby("task")):
        unit = grp.groupby(["dataset", "game", "unit_a", "unit_b"]).spearman.mean()
        out[f"spearman_local_{name}"] = bootstrap_ci(unit.values)
        out[f"top3_local_{name}"] = bootstrap_ci(
            grp.groupby(["dataset", "game", "unit_a", "unit_b"]).top3_jaccard.mean().values)
    glob = pairs[pairs.level == "global"]
    out["spearman_global_all"] = bootstrap_ci(glob.spearman.values)
    out["share_local_pairs_top3_set_differs"] = float((local.top3_jaccard < 1).mean())
    if not floor.empty and "source" in floor:
        fl = floor[(floor.level == "local")]
        for src, g in fl.groupby("source"):
            out[f"floor_spearman_{src}"] = bootstrap_ci(g.spearman.values)
    scores = consensus_scores(pairs)
    if scores.dropna().shape[0] >= 2 and scores.shape[1] >= 3:
        fn = friedman_nemenyi(scores)
        out["friedman_consensus"] = {k: (v if not isinstance(v, (np.floating, float)) else float(v))
                                     for k, v in fn.items()}
    block = local.groupby(["dataset", "task", "game", "unit_a", "unit_b"]).spearman.mean() \
        .reset_index()
    if block.dataset.nunique() >= 3:
        try:
            fit = mixed_effects(block, "spearman", ["C(task)", "C(game)"])
            out["mixed_effects"] = {"params": fit.params.to_dict(), "pvalues": fit.pvalues.to_dict()}
        except Exception as e:  # noqa: BLE001 - report, don't crash the figure build
            out["mixed_effects_error"] = repr(e)
    q = local.groupby(["dataset", "game"]).spearman.mean()
    if not floor.empty and "source" in floor:
        from scipy.stats import wilcoxon
        fl = floor[floor.level == "local"]
        for src, g in fl.groupby("source"):
            f = g.groupby(["dataset", "game"]).spearman.mean().reindex(q.index)
            res = wilcoxon(q, f)
            out[f"cross_vs_floor_{src}"] = {"blocks_cross_below_floor": int((q < f).sum()),
                                            "n_blocks": int(len(q)), "wilcoxon_p": float(res.pvalue)}
    return out


def rq3_spread(sv: pd.DataFrame, post: pd.DataFrame) -> pd.DataFrame:
    """Cross-model sd of zero-shot imputation SVs per (dataset, instance, feature), joined to
    the EpICL posterior summary of the same instance and feature."""
    z = sv[(sv.stage == "zeroshot") & (sv.game == "imputation") & sv.model.isin(TOP)]
    sd = z.groupby(["dataset", "instance_id", "feature"]).sv.std().rename("cross_sd").reset_index()
    return sd.merge(post, on=["dataset", "instance_id", "feature"])


def rq3_stats(cov: pd.DataFrame, post: pd.DataFrame, spread: pd.DataFrame,
              sv: pd.DataFrame) -> dict:
    from scipy.stats import spearmanr

    out = {"share_inside_all": bootstrap_ci(cov.share_inside_ci.values),
           "share_inside_by_dataset": cov.groupby("dataset").share_inside_ci.mean().to_dict(),
           "ci_width_mean_by_dataset": post.groupby("dataset").sv_ci_width.mean().to_dict(),
           "mean_function_inside_ci": float(((post.sv_mean_function >= post.sv_ci_lo)
                                             & (post.sv_mean_function <= post.sv_ci_hi)).mean()),
           "share_features_sign_certain": float(((post.sv_ci_lo > 0) | (post.sv_ci_hi < 0)).mean())}
    if not spread.empty:
        out["spearman_cross_sd_vs_ci_width"] = float(spearmanr(spread.cross_sd,
                                                              spread.sv_ci_width)[0])
        out["mean_ratio_cross_sd_to_ci_width"] = float((spread.cross_sd / spread.sv_ci_width).mean())
    pmax = post.groupby(["dataset", "instance_id"]).p_top1.max()
    out["share_instances_top1_prob_ge_0.9"] = float(pmax.ge(0.9).mean())
    z = sv[(sv.stage == "zeroshot") & (sv.game == "imputation") & sv.model.isin(TOP) & (sv.seed == 0)]
    z = z.assign(a=z.sv.abs())
    top = z.loc[z.groupby(["dataset", "model", "instance_id"]).a.idxmax()]
    agree = top.groupby(["dataset", "instance_id"]).feature.nunique().eq(1).rename("agree")
    j = pd.concat([agree, pmax.rename("pmax")], axis=1).dropna()
    out["epicl_top1_prob_when_models_agree"] = float(j[j.agree].pmax.mean())
    out["epicl_top1_prob_when_models_disagree"] = float(j[~j.agree.astype(bool)].pmax.mean())
    k = sv[(sv.model == "kumo-tabular-l") & (sv.stage == "zeroshot") & (sv.game == "imputation")
           & (sv.seed == 0)].merge(post, on=["dataset", "instance_id", "feature"])
    out["corr_kumo_sv_vs_epicl_post_mean"] = float(np.corrcoef(k.sv, k.sv_post_mean)[0, 1])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", default="analysis_out")
    ap.add_argument("--paper", default="paper")
    args = ap.parse_args()
    a, paper = Path(args.analysis), Path(args.paper)
    figs, tabs = paper / "figures", paper / "tables"
    figs.mkdir(parents=True, exist_ok=True)
    tabs.mkdir(parents=True, exist_ok=True)
    stats: dict = {}

    pairs_all = read(a / "rq1_pairs.csv")
    floor = read(a / "noise_floor.csv")
    floor = floor[floor.model.isin(TOP)] if not floor.empty else floor
    if not pairs_all.empty:
        pairs = top_pairs(pairs_all)
        save(plots.fig_pair_heatmaps, figs / "rq1_heatmap_spearman", pairs, metric="spearman")
        save(plots.fig_pair_heatmaps, figs / "rq1_heatmap_top3", pairs, metric="top3_jaccard")
        save(plots.fig_agreement_vs_floor, figs / "rq1_vs_floor", pairs, floor)
        table_rq1(pairs, floor, tabs / "rq1_agreement.tex")
        stats["rq1"] = rq1_stats(pairs, floor)

    sv_path = a / "sv_all.parquet"
    if sv_path.exists():
        sv = pd.read_parquet(sv_path)
        sv = sv[sv.model.isin(TOP)]
        save(plots.fig_global_profiles, figs / "rq1_global_profiles", sv)
        zs = sv[(sv.stage == "zeroshot") & (sv.task == "classification")]
        tc = zs.groupby(["dataset", "game", "seed", "instance_id"]).target_class.nunique()
        stats.setdefault("rq1", {})["share_instances_target_class_differs"] = {
            ds: float((g > 1).mean()) for ds, g in tc.groupby(level="dataset")}

    within = read(a / "rq2_within.csv")
    cross_ft = read(a / "rq2_cross.csv")
    if not within.empty and not pairs_all.empty:
        cross_zs = pairs_all[pairs_all.unit_a.isin(FT_PAIR) & pairs_all.unit_b.isin(FT_PAIR)]
        save(plots.fig_finetuning, figs / "rq2_finetuning", within, cross_zs, cross_ft)
        loc = within[within.level == "local"]
        stats["rq2"] = {f"within_spearman_{m}": bootstrap_ci(g.spearman.values)
                        for m, g in loc.groupby("model")}
        stats["rq2"]["cross_zeroshot"] = bootstrap_ci(
            cross_zs[cross_zs.level == "local"].spearman.values)
        stats["rq2"]["cross_finetuned"] = bootstrap_ci(
            cross_ft[cross_ft.level == "local"].spearman.values)
        from scipy.stats import wilcoxon
        zb = cross_zs[(cross_zs.level == "local") & (cross_zs.seed == 0)]             .groupby(["dataset", "game"]).spearman.mean()
        fb = cross_ft[cross_ft.level == "local"].groupby(["dataset", "game"]).spearman.mean()
        stats["rq2"]["cross_zs_vs_ft_wilcoxon_p"] = float(wilcoxon(zb, fb.reindex(zb.index)).pvalue)

    cov = read(a / "rq3_coverage.csv")
    post_path = a / "posterior_all.parquet"
    if not cov.empty and post_path.exists():
        post = pd.read_parquet(post_path)
        cov = cov[cov.model.isin(TOP)]
        spread = rq3_spread(sv, post) if sv_path.exists() else pd.DataFrame()
        save(plots.fig_posterior, figs / "rq3_posterior", spread, cov)
        table_rq3(cov, post, tabs / "rq3_coverage.tex")
        stats["rq3"] = rq3_stats(cov, post, spread, sv)


    (a / "stats.json").write_text(json.dumps(stats, indent=2, default=float))
    print(json.dumps(stats, indent=1, default=float)[:3000])


if __name__ == "__main__":
    main()
