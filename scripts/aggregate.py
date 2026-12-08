"""Collect all job parquets and compute the RQ1/RQ2/RQ3 agreement tables.

    python scripts/aggregate.py --root results --out analysis_out

Outputs (CSV):
- sv_all.parquet                 every SV row from every job
- rq1_pairs.csv                  cross-model agreement (zero-shot), per instance + global
- noise_floor.csv                same-model agreement across seeds / context subsamples
- rq2_within.csv                 pre vs post fine-tuning, same model
- rq2_cross.csv                  cross-model agreement after fine-tuning
- rq3_coverage.csv               share of other TFMs' SVs inside EpICL credible intervals
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from tfm_interp.analysis.agreement import pairwise_agreement

CELL = ["dataset", "task", "fold", "seed", "game"]


def load_all(root: Path, stage: str) -> pd.DataFrame:
    files = sorted((root / stage).rglob("*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True) if files else pd.DataFrame()


def per_cell(df: pd.DataFrame, unit: str, cell: list[str]) -> pd.DataFrame:
    out = []
    for key, grp in df.groupby(cell):
        pairs = pairwise_agreement(grp[[unit, "instance_id", "feature", "sv"]], unit)
        for k, v in zip(cell, key):
            pairs[k] = v
        out.append(pairs)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results")
    ap.add_argument("--out", default="analysis_out")
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    zs, noise, ft = (load_all(root, s) for s in ("zeroshot", "noise", "finetuned"))
    pd.concat([zs, noise, ft], ignore_index=True).to_parquet(out / "sv_all.parquet", index=False)

    if not zs.empty:
        per_cell(zs, "model", CELL).to_csv(out / "rq1_pairs.csv", index=False)
        # Noise floor (a): same model, different seeds, full context.
        floor = per_cell(zs.assign(unit=zs.model + "|s" + zs.seed.astype(str)), "unit",
                         ["dataset", "task", "fold", "game", "model"])
        floor["source"] = "seed"
        # Noise floor (b): same model and seed, full context vs context subsample.
        if not noise.empty:
            both = pd.concat([zs.assign(variant="full"), noise.assign(variant="subsample")])
            sub = per_cell(both, "variant", ["dataset", "task", "fold", "game", "model", "seed"])
            sub["source"] = "context_subsample"
            floor = pd.concat([floor, sub], ignore_index=True)
        floor.to_csv(out / "noise_floor.csv", index=False)

    if not ft.empty:
        models = ft.model.unique()
        base = zs[zs.model.isin(models)]
        both = pd.concat([base.assign(variant="zeroshot"), ft.assign(variant="finetuned")])
        per_cell(both, "variant", CELL + ["model"]).to_csv(out / "rq2_within.csv", index=False)
        per_cell(ft, "model", CELL).to_csv(out / "rq2_cross.csv", index=False)
        # Fine-tuned models vs every zero-shot top-10 model (do they move toward them?).
        mixed = pd.concat([zs[~zs.model.isin(models)], ft.assign(model=ft.model + "+ft")])
        per_cell(mixed, "model", CELL).to_csv(out / "rq2_ft_vs_zeroshot_others.csv", index=False)

    post_files = sorted((root / "posterior").rglob("*.parquet"))
    if post_files and not zs.empty:
        from tfm_interp.bayes.posterior_shapley import coverage_of_other_models

        post = pd.concat([pd.read_parquet(f) for f in post_files], ignore_index=True)
        post.to_parquet(out / "posterior_all.parquet", index=False)
        coverage_of_other_models(post, zs).to_csv(out / "rq3_coverage.csv", index=False)
    print("written to", out)


if __name__ == "__main__":
    main()
