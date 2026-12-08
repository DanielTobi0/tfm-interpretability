"""Model name -> adapter class. Top-10 study set first, then the extended set."""

from __future__ import annotations

from . import adapters as a

STUDY_SET = {
    "causilo-1.5": a.CausiloAdapter,
    "limix-2": a.LimiXAdapter,
    "kumo-tabular-l": a.KumoTabularAdapter,
    "seldon": a.SeldonAdapter,
    "tabpfn-3.5": a.TabPFNAdapter,
    "inpriora": a.InprioraAdapter,
    "lattice": a.LatticeAdapter,
    "tabfm": a.TabFMAdapter,
}

SIZE_VARIANTS = {
    "kumo-tabular-m": a.KumoTabularMediumAdapter,
    "kumo-tabular-s": a.KumoTabularSmallAdapter,
    "seldon-mini": a.SeldonMiniAdapter,
}

EXTENDED_SET = {
    "tabpfn-3": a.TabPFN3Adapter,
    "tabicl-v2": a.TabICLAdapter,
    "tabdpt-1.3": a.TabDPTAdapter,
}

REGISTRY = {**STUDY_SET, **SIZE_VARIANTS, **EXTENDED_SET}


def get_model(name: str, task: str, seed: int = 0, device: str = "auto", **kwargs):
    if name not in REGISTRY:
        raise KeyError(f"unknown model {name!r}; known: {sorted(REGISTRY)}")
    return REGISTRY[name](task, seed=seed, device=device, **kwargs)


def finetunable_models() -> list[str]:
    return [n for n, cls in REGISTRY.items() if cls.finetunable]
