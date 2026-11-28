"""
M2 -> M1 : seuils de probabilité justifiés par les métriques (tâche J4)
=======================================================================
Pour chaque source (ML, DL) et chaque classe d'alerte (High, Critical) on choisit sur la
VALIDATION le plus petit seuil tau tel que précision(prédit=classe & p>=tau) >= CIBLE,
puis on rapporte précision / rappel sur le TEST (jamais utilisé pour choisir tau).
Sortie : reports/thresholds.json   (python -m src.thresholds)
"""
from __future__ import annotations

import json

import numpy as np

from src.m2_config import LABELS, REPORTS_DIR

TARGET_PRECISION = 0.85
GRID = np.round(np.arange(0.50, 0.96, 0.05), 2)


def _stats(proba, y, cls, tau):
    pred = proba.argmax(1)
    sel = (pred == cls) & (proba[:, cls] >= tau)
    tp = int((sel & (y == cls)).sum())
    n_sel, n_pos = int(sel.sum()), int((y == cls).sum())
    return {"tau": float(tau), "precision": tp / n_sel if n_sel else None,
            "recall": tp / n_pos if n_pos else None, "alerts": n_sel}


def choose(val_file: str, test_file: str):
    v, t = np.load(REPORTS_DIR / val_file), np.load(REPORTS_DIR / test_file)
    out = {}
    for name in ("Critical",):          # seule classe qui pilote une décision lourde (R4-R6 : ICU)
        c = LABELS.index(name)
        tau = next((g for g in GRID if (_stats(v["proba"], v["y"], c, g)["precision"] or 0) >= TARGET_PRECISION), GRID[-1])
        out[name] = {"chosen": _stats(t["proba"], t["y"], c, tau),
                     "validation_at_chosen": _stats(v["proba"], v["y"], c, tau),
                     "default_0.80_on_test": _stats(t["proba"], t["y"], c, 0.80)}
    return out


def main():
    res = {"target_precision_on_validation": TARGET_PRECISION,
           "ML": choose("ml_val_proba.npz", "ml_test_proba.npz"),
           "DL": choose("dl_val_proba.npz", "dl_test_proba.npz")}
    (REPORTS_DIR / "thresholds.json").write_text(json.dumps(res, indent=2))
    for src in ("ML", "DL"):
        for cls in ("Critical",):
            c, d = res[src][cls]["chosen"], res[src][cls]["default_0.80_on_test"]
            fmt = lambda x: "n/a" if x is None else f"{x:.2f}"
            print(f"{src:2s} {cls:8s} tau={c['tau']:.2f} -> test precision={fmt(c['precision'])} recall={fmt(c['recall'])} "
                  f"| a 0.80: precision={fmt(d['precision'])} recall={fmt(d['recall'])}")
    return res


if __name__ == "__main__":
    main()
