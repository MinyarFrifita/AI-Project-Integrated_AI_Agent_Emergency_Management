"""
M2 (Bloc 3) - Modèle DL : évolution temporelle des constantes vitales (GRU / LSTM)
=================================================================================
API publique (contrat guide §2.2) :
    predict_dl(history) -> (label, probabilité)      label in Low/Medium/High/Critical

`history` = liste de mesures du contrat JSON, ex. 5 pas de temps :
    [{"t":1,"heart_rate":105,"systolic_bp":110,"spo2":95}, ..., {"t":5,...}]
Moins de 5 mesures -> on répète la première (padding) ; plus de 5 -> on garde les 5 dernières.

Entraînement :  python -m src.dl_model     (écrit models/dl_model.pt + reports/dl_metrics.json)
"""
from __future__ import annotations

import json
import random
from functools import lru_cache
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from src.data_generation import make_dl_dataset
from src.m2_config import LABELS, MODELS_DIR, REPORTS_DIR, SEED, SEQ_LEN, SEQ_VARS
from src.ml_model import evaluate

MODEL_PATH = MODELS_DIR / "dl_model.pt"
METRICS_PATH = REPORTS_DIR / "dl_metrics.json"
torch.set_num_threads(2)


def set_seed(seed: int = SEED) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


class SeqClassifier(nn.Module):
    """Encodeur récurrent (GRU ou LSTM) -> dernier état caché -> tête dense -> 4 classes."""

    def __init__(self, cell: str = "gru", n_in: int = len(SEQ_VARS), hidden: int = 32,
                 n_classes: int = len(LABELS), dropout: float = 0.2):
        super().__init__()
        rnn = {"gru": nn.GRU, "lstm": nn.LSTM}[cell]
        self.cell = cell
        self.rnn = rnn(n_in, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 32), nn.ReLU(),
                                  nn.Linear(32, n_classes))

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1, :])


# ---------------------------------------------------------------------------
# Entraînement
# ---------------------------------------------------------------------------
def _fit(cell, Xtr, ytr, Xva, yva, epochs=80, patience=10, lr=3e-3, bs=128):
    set_seed()
    model = SeqClassifier(cell)
    counts = np.bincount(ytr, minlength=len(LABELS)).astype(np.float32)
    w = torch.tensor(counts.sum() / (len(LABELS) * counts))  # pondération anti-déséquilibre
    loss_fn = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    Xtr_t, ytr_t = torch.tensor(Xtr), torch.tensor(ytr)
    Xva_t = torch.tensor(Xva)
    best, best_state, wait, history = -1.0, None, 0, []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr_t))
        tot = 0.0
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = loss_fn(model(Xtr_t[idx]), ytr_t[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            va_logits = model(Xva_t)
            va_loss = loss_fn(va_logits, torch.tensor(yva)).item()
        va_f1 = f1_score(yva, va_logits.argmax(1).numpy(), average="macro")
        history.append({"epoch": ep + 1, "train_loss": tot / len(Xtr_t), "val_loss": va_loss, "val_macro_f1": float(va_f1)})
        if va_f1 > best:
            best, wait = va_f1, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:   # early stopping (contrôle de l'overfitting)
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, history, float(best)


def _proba(model, X):
    with torch.no_grad():
        return torch.softmax(model(torch.tensor(X)), dim=1).numpy()


def train_and_evaluate(save: bool = True, verbose: bool = True) -> Dict[str, Any]:
    X, y, trend = make_dl_dataset()
    idx = np.arange(len(X))
    tr, tmp = train_test_split(idx, test_size=0.30, stratify=y, random_state=SEED)
    va, te = train_test_split(tmp, test_size=0.50, stratify=y[tmp], random_state=SEED)
    mu = X[tr].reshape(-1, X.shape[2]).mean(0); sd = X[tr].reshape(-1, X.shape[2]).std(0)
    Xn = ((X - mu) / sd).astype(np.float32)

    results, models, hist = {}, {}, {}
    for cell in ("gru", "lstm"):
        m, h, best_val = _fit(cell, Xn[tr], y[tr], Xn[va], y[va])
        pte = _proba(m, Xn[te])
        r = evaluate(y[te], pte.argmax(1))
        r["val_macro_f1"] = best_val; r["epochs_run"] = len(h)
        r["n_params"] = int(sum(p.numel() for p in m.parameters()))
        results[cell], models[cell], hist[cell] = r, m, h
        if verbose:
            print(f"{cell.upper():5s} val macro-F1={best_val:.3f} | test acc={r['accuracy']:.3f} "
                  f"macro-F1={r['macro_f1']:.3f} ({len(h)} époques, {r['n_params']} paramètres)")
    best = max(results, key=lambda c: results[c]["val_macro_f1"])
    model = models[best]

    # --- Ablation : un modèle ML qui ne voit que l'instantané t5 (pas la tendance) ---
    snap = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED)
    snap.fit(Xn[tr][:, -1, :], y[tr])
    snap_pred = snap.predict(Xn[te][:, -1, :])
    baseline = {"accuracy": float(accuracy_score(y[te], snap_pred)),
                "macro_f1": float(f1_score(y[te], snap_pred, average="macro"))}
    # ... et un modèle linéaire qui voit les 15 valeurs mais sans mémoire séquentielle
    flat = LogisticRegression(max_iter=3000, class_weight="balanced", random_state=SEED)
    flat.fit(Xn[tr].reshape(len(tr), -1), y[tr])
    flat_pred = flat.predict(Xn[te].reshape(len(te), -1))
    baseline_flat = {"accuracy": float(accuracy_score(y[te], flat_pred)),
                     "macro_f1": float(f1_score(y[te], flat_pred, average="macro"))}

    pte = _proba(model, Xn[te])
    conf = pte.max(1); ok = pte.argmax(1) == y[te]
    summary = {
        "selected_model": best.upper(),
        "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)),
        "models": results,
        "ablation": {"snapshot_t5_logreg": baseline, "flatten_15_values_logreg": baseline_flat,
                     "gain_macro_f1_vs_snapshot": results[best]["macro_f1"] - baseline["macro_f1"]},
        "uncertainty": {"mean_confidence_when_correct": float(conf[ok].mean()),
                        "mean_confidence_when_wrong": float(conf[~ok].mean())},
        "history": hist[best],
    }
    if verbose:
        print(f"\n>>> Modèle retenu : {best.upper()}")
        print(f"Baseline snapshot (t5 seul)  : acc={baseline['accuracy']:.3f} macro-F1={baseline['macro_f1']:.3f}")
        print(f"Baseline 15 valeurs (LogReg) : acc={baseline_flat['accuracy']:.3f} macro-F1={baseline_flat['macro_f1']:.3f}")

    if save:
        MODELS_DIR.mkdir(exist_ok=True); REPORTS_DIR.mkdir(exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "cell": best, "mu": mu.tolist(), "sd": sd.tolist(),
                    "labels": LABELS}, MODEL_PATH)
        METRICS_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        np.savez(REPORTS_DIR / "dl_test_proba.npz", proba=pte, y=y[te], trend=trend[te])
        np.savez(REPORTS_DIR / "dl_val_proba.npz", proba=_proba(model, Xn[va]), y=y[va])
    return summary


# ---------------------------------------------------------------------------
# Inférence (API publique)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _load():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("models/dl_model.pt introuvable : lancez `python -m src.dl_model` d'abord.")
    ck = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    m = SeqClassifier(ck["cell"]); m.load_state_dict(ck["state_dict"]); m.eval()
    return m, np.array(ck["mu"], dtype=np.float32), np.array(ck["sd"], dtype=np.float32), ck["labels"]


def history_to_array(history: Sequence[Dict[str, Any]]) -> np.ndarray:
    """Liste de mesures (contrat JSON) -> tableau (SEQ_LEN, 3) ordonné dans le temps."""
    if not history:
        raise ValueError("predict_dl : historique vide (au moins une mesure requise).")
    rows = sorted(history, key=lambda r: r.get("t", 0)) if all("t" in r for r in history) else list(history)
    arr = np.array([[r[v] if v in r else r[{"systolic_bp": "blood_pressure_systolic",
                                            "spo2": "oxygen_saturation"}.get(v, v)] for v in SEQ_VARS]
                    for r in rows], dtype=np.float32)
    if len(arr) > SEQ_LEN:
        arr = arr[-SEQ_LEN:]
    elif len(arr) < SEQ_LEN:                      # padding par la 1re mesure
        arr = np.vstack([np.repeat(arr[:1], SEQ_LEN - len(arr), axis=0), arr])
    return arr


def predict_dl_proba(history: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    model, mu, sd, labels = _load()
    x = torch.tensor(((history_to_array(history) - mu) / sd)[None].astype(np.float32))
    with torch.no_grad():
        p = torch.softmax(model(x), dim=1)[0].numpy()
    return {labels[i]: float(p[i]) for i in range(len(labels))}


def predict_dl(history: Sequence[Dict[str, Any]]) -> Tuple[str, float]:
    """(label, probabilité) -> à insérer dans la KB : DL_Risk(P1, label, prob)."""
    probs = predict_dl_proba(history)
    label = max(probs, key=probs.get)
    return label, round(probs[label], 2)


if __name__ == "__main__":
    train_and_evaluate()
