# Do Tabular Foundation Models Agree on Feature Importance?

Code for a study that compares **Shapley-value explanations** across the leading open-weight
**tabular foundation models (TFMs)** on [TabArena](https://huggingface.co/spaces/TabArena/leaderboard).
All explanations are computed with [`shapiq`](https://github.com/mmschlk/shapiq).

| RQ | Question |
|---|---|
| **RQ1** | Do different TFMs give the same Shapley values and feature rankings on the same test instances (zero-shot)? |
| **RQ2** | Does fine-tuning change a TFM's attributions, and do fine-tuned TFMs converge? |
| **RQ3** | How wide are credible intervals on Shapley values from [EpICL](https://arxiv.org/abs/2612.04473) posterior draws, and does cross-TFM disagreement fall inside them? |

## Main findings

Eight open-weight TFMs were compared on six TabArena datasets (three classification, three regression), using exact Shapley values and two value functions.

- **RQ1:** global importance mostly agrees.
  - All 8 models name the same top feature on every dataset (mean global Spearman 0.93).
  - Local explanations agree less: mean Spearman 0.89, and the top-3 feature sets differ for 23% of model pairs.
  - That is clearly more than seed noise (0.99), but about the same as re-running one model on 80% of its context (0.91).
- **RQ2:** fine-tuning changes attributions, strongly for TabPFN-3.5 (0.92 vs. zero-shot) and barely for TabICLv2 (0.98). The fine-tuned models do **not** converge: they agree at 0.88 both before and after.
- **RQ3:** EpICL credible intervals on Shapley values are wide.
  - 95% of the other TFMs' attributions fall inside EpICL's 90% interval.
  - Cross-model disagreement tracks posterior uncertainty (rank correlation 0.89).

![Pairwise agreement between TFMs](docs/figures/rq1_heatmap_spearman.png)

## Notebooks

Start here if you want to see the findings rather than read the code:

- [`notebooks/01_findings_walkthrough.ipynb`](notebooks/01_findings_walkthrough.ipynb): all three research questions, recomputed from the released Shapley values, with per-model examples. Runs on a CPU in about a minute.
- [`notebooks/02_explain_a_tfm_yourself.ipynb`](notebooks/02_explain_a_tfm_yourself.ipynb): runs a real TFM (TabICLv2) on your CPU, computes exact Shapley values with `shapiq`, and compares them with the eight study models.

## Models

| Model | Package | Used in |
|---|---|---|
| Causilo 1.5 | `causilo` | RQ1 |
| LimiX-2-1016 | `ldm-limix` (separate env, `torch==2.9.1`) | RQ1 |
| Kumo-Tabular (L) | `structured-data-models` | RQ1 |
| Seldon | `neuralk-oss` (gated on Hugging Face) | RQ1 |
| TabPFN-3.5 | `tabpfn` (Prior Labs license) | RQ1, RQ2 |
| Inpriora | `inpriora` (git) | RQ1 |
| Lattice | `hachure-lattice` | RQ1 |
| TabFM | `tabfm` (git) | RQ1 |
| TabICLv2 | `tabicl[finetune]` | RQ2 |
| EpICL | `epicl` | RQ3 |

Model weights are **not** part of this repository. Each model has its own license, and several
are non-commercial. Check them before use. See [`docs/model_audit.md`](docs/model_audit.md) for
install details, gating, and fine-tuning support.

## Method in brief

- **Explained output:**
  - regression: prediction divided by the training standard deviation
  - binary classification: the logit of P(y=1)
  - multiclass: the logit of the class the model predicts
- **Value functions** (`tfm_interp/explain/games.py`):
  - *interventional imputation*, with a fixed background sample
  - *remove-and-recontextualize*, where the TFM is re-conditioned on the selected columns only. This generalizes `shapiq`'s `TabPFNExplainer` to any TFM.
- **Exact Shapley values** when d ≤ 12, otherwise KernelSHAP. One coalition set is shared, so all comparisons are paired. Every job checks the efficiency property.
- **Agreement metrics** (`tfm_interp/analysis/agreement.py`): Spearman/Kendall on |φ|, top-k Jaccard, rank-biased overlap, sign agreement, cosine and L1. Each is computed locally (per instance) and globally (mean |φ|).
- **Noise floor:** the same model under another seed, and with an 80% context subsample.
- **RQ3** (`tfm_interp/bayes/posterior_shapley.py`): every coalition row is passed to one joint EpICL draw, which gives one Shapley vector per posterior function.

## Layout

```
notebooks/              findings walkthrough + explain-a-TFM-yourself (with a compact data copy)
tfm_interp/models/      one adapter per TFM + registry
tfm_interp/data/        TabArena (OpenML suite 457) loading, paired instance/background selection
tfm_interp/explain/     value functions, exact/KernelSHAP via shapiq, job runner
tfm_interp/bayes/       EpICL posterior Shapley values
tfm_interp/analysis/    agreement metrics, statistics, figures
scripts/                dataset selection, model checks, experiment runner, aggregation, figures
configs/                experiment grids (reduced.yaml = the configuration used in the study)
envs/, docker/          GPU environments (main + limix)
tests/                  unit tests
```

## Quick start (CPU, small model)

```bash
python -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -e ".[dev]" tabicl
.venv/bin/python -m pytest
.venv/bin/python scripts/smoke_test.py --model tabicl-v2
```

## Reproducing the study (GPU)

1. **Accept the gated licenses** in a browser: Seldon on Hugging Face, and TabPFN at Prior Labs. Then set `HF_TOKEN` and `TABPFN_TOKEN` as environment variables. Never commit them.
2. **Build the environments:** `docker build -f docker/Dockerfile -t tfm-interp .`, or run `bash docker/box_setup.sh`. This creates `/opt/venv-main` and `/opt/venv-limix`.
3. **Check that every model loads:** run `python scripts/check_models.py --env main --finetune`, then the same with `--env limix` from the limix venv.
4. **Run the experiment stages** with `bash docker/run_reduced.sh`:
   - zero-shot, two seeds
   - fine-tuning
   - EpICL posterior
   - noise floor

   Finished jobs are skipped, so an interrupted run can simply be restarted.
5. **Analyse:**
   ```bash
   python scripts/aggregate.py --root results --out analysis_out
   python scripts/make_figures.py --analysis analysis_out --paper figures_out
   ```

The configuration used in the study has 6 datasets (d ≤ 9), 8 models, both value functions,
50 explained instances and 2 seeds. It took about 19 GPU-hours on one RTX 4090.

## License

Code: MIT (see [`LICENSE`](LICENSE)). This does not cover the models or datasets used. Those
remain under their own licenses.
