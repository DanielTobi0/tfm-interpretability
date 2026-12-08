"""One adapter per TFM. Imports are lazy so each environment only needs its own packages.

API names come from each model's README / model card (see docs/model_audit.md).
`scripts/check_models.py` checks every adapter end-to-end on the GPU box before any
experiment runs; adapters marked `verified = False` have not passed that check yet.
"""

from __future__ import annotations

import os
import tempfile

import numpy as np

from .base import SklearnStyleAdapter, TFMAdapter


class TabPFNAdapter(SklearnStyleAdapter):
    """TabPFN-3.5 (default) or TabPFN-3. Needs TABPFN_TOKEN (license acceptance)."""

    name = "tabpfn-3.5"
    finetunable = True
    version = "V3_5"
    verified = False

    def _build(self):
        from tabpfn import TabPFNClassifier, TabPFNRegressor
        from tabpfn.constants import ModelVersion

        cls = TabPFNClassifier if self.task == "classification" else TabPFNRegressor
        kw = dict(device=self.device, random_state=self.seed, **self.kwargs)
        if getattr(self, "model_path_", None):
            return cls(model_path=self.model_path_, **kw)
        return cls.create_default_for_version(getattr(ModelVersion, self.version), **kw)

    def finetune(self, X, y, X_val, y_val, cat_idx=None, **ft_kwargs):
        from pathlib import Path

        from tabpfn.constants import ModelVersion
        from tabpfn.finetuning import FinetunedTabPFNClassifier, FinetunedTabPFNRegressor

        cls = FinetunedTabPFNClassifier if self.task == "classification" else FinetunedTabPFNRegressor
        ft = cls(device=self.device, random_state=self.seed,
                 model_version=getattr(ModelVersion, self.version), **ft_kwargs)
        ft.fit(X, y, X_val=X_val, y_val=y_val, output_dir=Path(tempfile.mkdtemp(prefix="tabpfn_ftrun_")))
        out = type(self)(self.task, self.seed, self.device, **self.kwargs)
        out.model_path_ = _save_finetuned_tabpfn(ft)
        return out


def _save_finetuned_tabpfn(ft) -> str:
    """Write the fine-tuned weights to a checkpoint that `model_path=` can load."""
    from tabpfn.model_loading import save_tabpfn_model

    path = os.path.join(tempfile.mkdtemp(prefix="tabpfn_ft_"), "model.ckpt")
    save_tabpfn_model(ft.finetuned_estimator_, path)
    return path


class TabPFN3Adapter(TabPFNAdapter):
    name = "tabpfn-3"
    version = "V3"


class TabICLAdapter(SklearnStyleAdapter):
    """TabICLv2 (Inria, BSD-3). Runs on CPU; used for the local smoke test."""

    name = "tabicl-v2"
    finetunable = True
    verified = False

    def _build(self):
        from tabicl import TabICLClassifier, TabICLRegressor

        cls = TabICLClassifier if self.task == "classification" else TabICLRegressor
        kw = dict(device=self.device, random_state=self.seed, **self.kwargs)
        if getattr(self, "model_path_", None):
            kw["model_path"] = self.model_path_
            kw["allow_auto_download"] = False
        return cls(**kw)

    def finetune(self, X, y, X_val, y_val, cat_idx=None, **ft_kwargs):
        from tabicl import FinetunedTabICLClassifier, FinetunedTabICLRegressor

        cls = FinetunedTabICLClassifier if self.task == "classification" else FinetunedTabICLRegressor
        import torch

        # FinetunedTabICL* has no save(); it splits its own validation set, so we give it
        # train+val. Its fine-tuned module (model_) is written into a copy of the original
        # checkpoint ({'state_dict', 'config'}) so TabICL*(model_path=...) can do plain
        # in-context fits with the fine-tuned weights.
        ft = cls(device=self.device, random_state=self.seed, **ft_kwargs)
        ft.fit(np.vstack([X, X_val]), np.concatenate([y, y_val]))
        ckpt = torch.load(ft.model_path_, map_location="cpu", weights_only=False)
        ckpt["state_dict"] = {k: v.detach().cpu() for k, v in ft.model_.state_dict().items()}
        path = os.path.join(tempfile.mkdtemp(prefix="tabicl_ft_"), "model.ckpt")
        torch.save(ckpt, path)
        out = type(self)(self.task, self.seed, self.device, **self.kwargs)
        out.model_path_ = path
        return out


class CausiloAdapter(SklearnStyleAdapter):
    name = "causilo-1.5"
    verified = False

    def _build(self):
        from causilo import CausiloClassifier, CausiloRegressor

        cls = CausiloClassifier if self.task == "classification" else CausiloRegressor
        return cls(**self.kwargs)


class SeldonAdapter(SklearnStyleAdapter):
    """Gated weights: accept the license on HF and set HF_TOKEN."""

    name = "seldon"
    checkpoint = "seldon"
    verified = False

    def _build(self):
        from neuralk_oss import SeldonClassifier, SeldonRegressor

        cls = SeldonClassifier if self.task == "classification" else SeldonRegressor
        return cls.from_pretrained(self.checkpoint, device=self.device, **self.kwargs)


class SeldonMiniAdapter(SeldonAdapter):
    name = "seldon-mini"
    checkpoint = "seldon-mini"


class InprioraAdapter(SklearnStyleAdapter):
    name = "inpriora"
    verified = False

    def _build(self):
        from inpriora import InprioraClassifier, InprioraRegressor

        cls = InprioraClassifier if self.task == "classification" else InprioraRegressor
        return cls(device=self.device, random_seed=self.seed, **self.kwargs)


class LatticeAdapter(SklearnStyleAdapter):
    name = "lattice"
    verified = False

    def _build(self):
        from lattice import LatticeClassifier, LatticeRegressor

        cls = LatticeClassifier if self.task == "classification" else LatticeRegressor
        return cls(device=self.device, **self.kwargs)


class TabFMAdapter(SklearnStyleAdapter):
    name = "tabfm"
    verified = False

    def _build(self):
        from tabfm import TabFMClassifier, TabFMRegressor
        from tabfm import tabfm_v1_0_0_pytorch as tabfm_v1

        # load() defaults to device="cpu"; use_cache keeps one model per process.
        # cache_context: encode the context once per fit instead of on every predict call
        # (the imputation game calls predict many times per fit). The KV cache is kept in
        # full precision so caching does not change the predictions.
        kw = dict(cache_context=True, maybe_quantize_kv_cache=False, **self.kwargs)
        if self.task == "classification":
            return TabFMClassifier(model=tabfm_v1.load(device=self.device), **kw)
        return TabFMRegressor(model=tabfm_v1.load(model_type="regression", device=self.device), **kw)


class TabDPTAdapter(SklearnStyleAdapter):
    name = "tabdpt-1.3"
    verified = False

    def _build(self):
        from tabdpt import TabDPTClassifier, TabDPTRegressor

        cls = TabDPTClassifier if self.task == "classification" else TabDPTRegressor
        return cls(device=self.device, **self.kwargs)


class KumoTabularAdapter(TFMAdapter):
    """NVIDIA Kumo-Tabular via `structured-data-models` (not sklearn-style)."""

    name = "kumo-tabular-l"
    size = "large"
    verified = False

    def _fit(self, X, y, cat_idx):
        import torch
        from sdm.models import KumoTabular

        self.model_ = KumoTabular(task=self.task, size=self.size, device=self.device)
        torch.manual_seed(self.seed)
        self.model_.eval()
        y_dtype = torch.long if self.task == "classification" else torch.float32
        y_t = torch.as_tensor(y, dtype=y_dtype, device=self.device)[:, None]  # [R, 1]
        self.model_.fit(self._tensor(X), y_t, num_estimators=self.kwargs.get("num_estimators", 8))

    def _tensor(self, X):
        import torch
        return torch.as_tensor(np.asarray(X, dtype=np.float32), device=self.device)

    def _predict(self, X):
        # Output is a TableTensor: classification -> class probabilities [R, C];
        # regression -> 999 quantiles [R, 999], summarized by their mean.
        pred = self.model_.predict(self._tensor(X))
        out = pred.numerical.detach().float().cpu().numpy()
        if self.task != "classification":
            return out.mean(axis=1)
        # Probability columns are labelled by class, but NOT in class order (e.g. ('1','2','0')).
        num_key = next(k for k in pred.columns if str(k).endswith("numerical"))
        labels = [int(c) for c in pred.columns[num_key]]
        full = np.zeros((len(out), max(self.n_classes_, max(labels) + 1)))
        full[:, labels] = out
        return full


class KumoTabularMediumAdapter(KumoTabularAdapter):
    name = "kumo-tabular-m"
    size = "medium"


class KumoTabularSmallAdapter(KumoTabularAdapter):
    name = "kumo-tabular-s"
    size = "small"


class LimiXAdapter(TFMAdapter):
    """LimiX-2-1016: predictor API takes train and test together. Runs in envs/limix."""

    name = "limix-2"
    env = "limix"
    predict_batch_rows = 100_000  # each predict call re-reads the context, so call it rarely
    verified = False

    _predictors: dict = {}  # (task, device) -> predictor; loading the 400M ckpt is slow

    def _fit(self, X, y, cat_idx):
        key = (self.task, self.device)
        if key not in self._predictors:
            import importlib.resources

            from huggingface_hub import hf_hub_download
            from ldm_limix import LimiXPredictor

            path = hf_hub_download("stable-ai/LimiX-2-1016", "LimiX-2-1016.ckpt")
            name = "cls" if self.task == "classification" else "reg"
            config = importlib.resources.files("ldm_limix") / "config" / f"{name}_default_noretrieval_v2.json"
            import torch

            self._predictors[key] = LimiXPredictor(device=torch.device(self.device), model_path=path,
                                                   inference_config=str(config), **self.kwargs)
        self.predictor_ = self._predictors[key]
        self.X_ctx_, self.y_ctx_ = X, y

    def _predict(self, X):
        task_type = "Classification" if self.task == "classification" else "Regression"
        out = self.predictor_.predict(self.X_ctx_, self.y_ctx_, X, task_type=task_type)
        return np.asarray(out)
