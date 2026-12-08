# Notebooks

| Notebook | What it shows | Needs |
|---|---|---|
| [`01_findings_walkthrough.ipynb`](01_findings_walkthrough.ipynb) | The main findings, recomputed from the released Shapley values: how well each TFM predicts, one prediction with eight different explanations, cross-model agreement against the noise floor (RQ1), the effect of fine-tuning (RQ2), and EpICL credible intervals (RQ3). | CPU only, about a minute. No model downloads. |
| [`02_explain_a_tfm_yourself.ipynb`](02_explain_a_tfm_yourself.ipynb) | Runs a real TFM (TabICLv2) on a TabArena dataset, computes exact Shapley values with `shapiq` under both value functions, checks that they reproduce the study, and compares them with the eight study models. | CPU, 5–10 minutes. Downloads the dataset from OpenML and the TabICLv2 weights. |

Both notebooks are saved with their outputs, so you can read them on GitHub without running anything.

## Data

`data/` holds a compact copy of the study results (about 1.3 MB):

- `sv_all.parquet`: every Shapley value (model, dataset, instance, feature, game, seed, stage).
- `posterior_all.parquet`: EpICL posterior summaries per instance and feature (RQ3).
- `predictions.parquet`: each model's explained output and the true label for every explained instance.
- `stats.json`: the headline statistics of the study.

The full raw results (one file per job) are attached to the [GitHub release](https://github.com/DanielTobi0/tfm-interpretability/releases).

## Running

```bash
pip install -e . tabicl jupyter
jupyter lab notebooks/
```
