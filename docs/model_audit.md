# Model availability audit (Phase 0)

Snapshot: 2026-12-07. Sources: the TabArena leaderboard CSVs on the HF Space, the TabArena repo (`packages/tabarena/src/tabarena/models/*`), and each model's README, model card and pyproject. Each claim's URL is listed under **Sources** at the end.

**Status:** desk audit only. Nothing has been installed or downloaded on a GPU yet. Every row has to be confirmed in the Vast.ai pilot by `scripts/check_models.py`.

## Study set: TabArena top-10 open-weight TFMs (one primary per family)

| # | Model | Elo (all / cls / reg) | Install | Weights | Gated? | Cls / Reg | API | Fine-tune API (RQ2) | Python / torch | Env |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Causilo 1.5 | 2026 / 1974 / 2537 | `pip install causilo` | HF `nums-ai/causilo-1.5` | No (non-commercial license) | ✓ / ✓ | `CausiloClassifier`, `CausiloRegressor` (sklearn) | not found | 3.10–3.14 / ≥2.13 | main |
| 2 | LimiX-2-1016 | 2004 / 1965 / 2426 | `pip install ldm-limix` | HF `stable-ai/LimiX-2-1016` (`LimiX-2-1016.ckpt`) | No (non-commercial) | ✓ / ✓ | `LimiXPredictor(...).predict(x_train, y_train, x_test, task_type=...)` | not found | ≥3.12 / ==2.9.1 | **limix** |
| 3 | Kumo-Tabular (L; M/S as size ablation) | 1973 / 1928 / 2424 | `pip install structured-data-models` (`sdm`) | HF `nvidia/Kumo-Tabular` (`large/`, `medium/`, `small/`) | No (OpenMDW-1.1) | ✓ / ✓ | `sdm.models.KumoTabular(task=..., size=...)`, `.fit`, `.predict` | not found | ≥3.11 / ≥2.7 | main |
| 4 | Seldon (Mini as size ablation) | 1908 / 1888 / – | `pip install "neuralk-oss>=0.3"` | HF `Neuralk-AI/seldon`, `Neuralk-AI/seldon-mini` | **Yes**: accept the license on HF, then `HF_TOKEN` | ✓ / ✓ | `SeldonClassifier/Regressor.from_pretrained("seldon")` | not found | ≥3.11 / ≥2.7 | main |
| 5 | TabPFN-3.5 | 1868 / 1848 / 2164 | `pip install tabpfn` | HF `Prior-Labs/tabpfn_3_5` | **Yes**: Prior Labs license login, then `TABPFN_TOKEN` | ✓ / ✓ | `TabPFNClassifier/Regressor.create_default_for_version(ModelVersion.V3_5)` | **yes**: `tabpfn.finetuning.FinetunedTabPFNClassifier/Regressor` | ≥3.10 / ≥2.5 | main |
| 6 | Inpriora | 1835 / – / 2225 | `pip install git+https://github.com/ai-for-data/inpriora.git` | HF `ai-for-data/inpriora` | not stated | ✓ / ✓ | `InprioraClassifier`, `InprioraRegressor` | not found | not stated | main |
| 7 | Lattice | 1798 / – / – | `pip install hachure-lattice` (import `lattice`) | HF `hachure-ai/Lattice` (rev `v1.0.1`) | No (CC-BY-NC) | ✓ / ✓ | `LatticeClassifier`, `LatticeRegressor` | unclear ("episodic fine-tuning" listed, no API) | ≥3.10 / ≥2.9 | main |
| 8 | TabFM | 1795 / 1790 / 2010 | `pip install "tabfm[pytorch] @ git+https://github.com/google-research/tabfm.git"` | auto from HF via `tabfm_v1_0_0.load()` | not stated (non-commercial) | ✓ / ✓ | `TabFMClassifier(model=...)`, `TabFMRegressor(model=...)` | not found | ≥3.11 / build that matches CUDA | main |

Kumo-Tabular M/S and Seldon-Mini are the other variants in the top 10. They are kept only as within-family size variants, not counted as extra families.

## Extended set (if time allows / substitutes)

| Model | Elo (all) | Install | Fine-tune API | Notes |
|---|---|---|---|---|
| Mitra-v2 | 1770 | `autogluon.tabular[mitra]>=1.6,<1.7` | not found | no standalone sklearn API; it sits inside the AutoGluon wrapper |
| EXAONE-Tabular | 1744 | git only | not checked | |
| TabAbax | 1674 | not checked | not checked | |
| TabPFN-3 | 1629 | `pip install tabpfn` (`ModelVersion.V3`) | yes (same API) | |
| TabICLv2 | 1567 | `pip install "tabicl[finetune]"` | **yes**: `FinetunedTabICLClassifier/Regressor` | BSD-3, runs on CPU, used for the local smoke test |
| TabDPT-1.3 | 1523 | `pip install tabdpt` | not found | needs faiss-cpu |

## Consequences for the plan

1. **RQ2 (fine-tuning) has few models.**
   - Among the top 10, only **TabPFN-3.5** has an official fine-tuning API.
   - In the extended set, **TabICLv2** and TabPFN-3 also have one.
   - So RQ2 is planned with **TabPFN-3.5 + TabICLv2** (and TabPFN-3 if useful). Cross-TFM convergence after fine-tuning is then measured over these models, and their fine-tuned SVs are also compared with the zero-shot SVs of the other top-10 models.
   - Lattice's "episodic fine-tuning" gets re-checked in the pilot.
2. **Two environments.** LimiX pins `torch==2.9.1`, while Causilo needs torch ≥2.13.
   - `envs/main`: Python 3.12 with current torch. It holds all other models and EpICL.
   - `envs/limix`: Python 3.12 with torch 2.9.1.
3. **Tokens needed on Vast.ai:**
   - `HF_TOKEN`, after accepting the Seldon / Seldon-Mini licenses on HF.
   - `TABPFN_TOKEN`, after accepting the Prior Labs license.

   Both have to be done by you in a browser. They are never stored in the repo.
4. **RQ3 (EpICL)** uses the Kumo-Tabular trunk, which is already in the study set. That pairs EpICL directly with Kumo-Tabular's point SVs.

## Sources
- Leaderboard: https://huggingface.co/spaces/TabArena/leaderboard (CSV files under `data/entrants_models/...`)
- TabArena model wrappers: https://github.com/autogluon/tabarena/tree/main/packages/tabarena/src/tabarena/models
- Causilo: https://github.com/nums-ai/causilo, https://huggingface.co/nums-ai/causilo-1.5
- LimiX: https://github.com/limix-ldm-ai/LimiX, https://huggingface.co/stable-ai/LimiX-2-1016, https://pypi.org/project/ldm-limix/
- Kumo-Tabular: https://github.com/NVIDIA/structured-data-models, https://huggingface.co/nvidia/Kumo-Tabular
- Seldon: https://pypi.org/project/neuralk-oss/, https://huggingface.co/Neuralk-AI/seldon, https://huggingface.co/Neuralk-AI/seldon-mini
- TabPFN: https://github.com/PriorLabs/TabPFN, https://huggingface.co/Prior-Labs/tabpfn_3_5, https://docs.priorlabs.ai/capabilities/fine-tuning.md
- Inpriora: https://github.com/ai-for-data/inpriora
- Lattice: https://github.com/hachure-ai/Lattice
- TabFM: https://github.com/google-research/tabfm
- TabICL: https://github.com/soda-inria/tabicl
- TabDPT: https://github.com/layer6ai-labs/TabDPT-inference
- EpICL: https://github.com/ElSacho/EpICL, https://arxiv.org/abs/2612.04473
