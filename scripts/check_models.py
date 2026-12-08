"""Phase 0 check on the GPU box: does each adapter install, load weights, fit, predict,
refit on a feature subset, and (if claimed) fine-tune? Writes docs/model_check.json.

    python scripts/check_models.py --env main
    python scripts/check_models.py --models tabicl-v2 --device cpu
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path

import numpy as np

from tfm_interp.models.registry import REGISTRY, get_model


def toy(task: str, n: int = 300, d: int = 6, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    signal = X[:, 0] + 0.5 * X[:, 1] * X[:, 2]
    y = (signal > 0).astype(int) if task == "classification" else signal + 0.1 * rng.normal(size=n)
    return X[:200], y[:200], X[200:], y[200:]


def check(name: str, task: str, device: str, finetune: bool) -> dict:
    X, y, Xt, _ = toy(task)
    rec = {"model": name, "task": task}
    t0 = time.time()
    model = get_model(name, task, device=device).fit(X, y)
    out = model.predict_raw(Xt)
    rec["fit_predict_s"] = round(time.time() - t0, 2)
    rec["output_shape"] = list(out.shape)
    if task == "classification":
        rec["proba_rows_sum_to_1"] = bool(np.allclose(out.sum(1), 1, atol=1e-3))
    model.fit(X[:, [0, 2]], y)
    rec["subset_refit_shape"] = list(model.predict_raw(Xt[:, [0, 2]]).shape)
    if finetune and REGISTRY[name].finetunable:
        ft = get_model(name, task, device=device).finetune(X[:150], y[:150], X[150:], y[150:])
        rec["finetuned_shape"] = list(ft.fit(X, y).predict_raw(Xt).shape)
    rec["ok"] = True
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default=None)
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--finetune", action="store_true")
    args = ap.parse_args()

    names = args.models or [n for n, c in REGISTRY.items() if args.env in (None, c.env)]
    results = []
    for name in names:
        for task in ("classification", "regression"):
            try:
                rec = check(name, task, args.device, args.finetune)
            except Exception:  # noqa: BLE001 - report every model, not just the first failure
                rec = {"model": name, "task": task, "ok": False, "error": traceback.format_exc()}
            print(json.dumps(rec)[:400])
            results.append(rec)
    out = Path("docs/model_check.json")
    out.parent.mkdir(exist_ok=True)
    old = json.loads(out.read_text()) if out.exists() else []
    keep = [r for r in old if (r["model"], r["task"]) not in {(x["model"], x["task"]) for x in results}]
    out.write_text(json.dumps(keep + results, indent=2))


if __name__ == "__main__":
    main()
