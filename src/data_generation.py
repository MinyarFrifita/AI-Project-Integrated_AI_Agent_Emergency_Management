"""
M2 (Bloc 3) - Génération des jeux de données synthétiques
=========================================================
Aucune donnée médicale réelle n'est utilisée (simulation pédagogique).

Pourquoi un générateur "latent" et non une règle if/else ?
  Le guide met en garde : si l'étiquette est une fonction triviale des variables, on
  obtient ~100 % d'accuracy sans rien apprendre.  Ici l'étiquette est une classe
  *latente* dont les constantes vitales sont des tirages gaussiens qui se chevauchent,
  avec (i) un effet "patient" persistant, (ii) du bruit de mesure, (iii) ~4 % de bruit
  d'étiquette (erreur de triage).  Le plafond d'accuracy est donc < 100 % par construction.

Deux jeux :
  * make_ml_dataset()  -> table (1 à 3 mesures par patient) pour le ML  (data/ml_patients.csv)
  * make_dl_dataset()  -> séquences (N, 5, 3) pour le DL                (data/dl_sequences.npz)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.m2_config import (
    DATA_DIR, LABELS, NUMERIC_FEATURES, SEED, SEQ_LEN, SYMPTOMS,
)

# --- paramètres par classe de gravité (Low, Medium, High, Critical) ---------
CLASS_PRIOR = np.array([0.40, 0.30, 0.20, 0.10])  # déséquilibre volontaire

#                      Low   Medium  High  Critical
_MEAN = {
    "age":          [38.0, 50.0, 61.0, 69.0],
    "heart_rate":   [78.0, 92.0, 108.0, 124.0],
    "systolic_bp":  [125.0, 118.0, 104.0, 88.0],
    "spo2":         [97.0, 95.0, 92.0, 87.0],
    "temperature":  [37.0, 37.8, 38.4, 38.8],
    "resp_rate":    [16.0, 19.0, 23.0, 28.0],
}
_SD = {
    "age":          [17.0, 18.0, 16.0, 14.0],
    "heart_rate":   [12.0, 14.0, 16.0, 18.0],
    "systolic_bp":  [12.0, 16.0, 20.0, 20.0],
    "spo2":         [1.5, 2.5, 3.5, 4.5],
    "temperature":  [0.4, 0.7, 0.9, 1.0],
    "resp_rate":    [3.0, 4.0, 5.0, 6.0],
}
_BOUNDS = {
    "age": (1, 95), "heart_rate": (35, 190), "systolic_bp": (50, 210),
    "spo2": (60, 100), "temperature": (35.0, 41.5), "resp_rate": (8, 45),
}
_SYM_PROB = {
    "ChestPain":            [0.05, 0.12, 0.35, 0.50],
    "ShortnessOfBreath":    [0.05, 0.15, 0.35, 0.60],
    "AbdominalPain":        [0.20, 0.20, 0.15, 0.10],
    "Fever":                [0.10, 0.35, 0.35, 0.30],
    "Cough":                [0.20, 0.25, 0.20, 0.20],
    "Dizziness":            [0.10, 0.15, 0.25, 0.30],
    "AlteredConsciousness": [0.00, 0.01, 0.05, 0.20],
}
LABEL_NOISE = 0.04       # proportion d'étiquettes décalées d'un cran (erreur de triage)
PATIENT_EFFECT = 0.6     # part de l'écart-type attribuée à l'effet patient persistant
RECORD_NOISE = 0.8       # part attribuée au bruit de mesure (0.6² + 0.8² = 1)


def _noisy_label(rng: np.random.Generator, y: np.ndarray) -> np.ndarray:
    """Décale d'un cran ~LABEL_NOISE des étiquettes (erreur de triage plausible)."""
    y = y.copy()
    flip = rng.random(len(y)) < LABEL_NOISE
    step = rng.choice([-1, 1], size=len(y))
    y[flip] = np.clip(y[flip] + step[flip], 0, len(LABELS) - 1)
    return y


# ---------------------------------------------------------------------------
# ML : données tabulaires, plusieurs mesures par patient (=> split par patient)
# ---------------------------------------------------------------------------
def make_ml_dataset(n_patients: int = 2500, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for pid in range(n_patients):
        c = int(rng.choice(len(LABELS), p=CLASS_PRIOR))
        offset = {f: rng.normal(0, PATIENT_EFFECT * _SD[f][c]) for f in NUMERIC_FEATURES}
        sym_base = {s: rng.random() < _SYM_PROB[s][c] for s in SYMPTOMS}
        for _ in range(int(rng.integers(1, 4))):  # 1 à 3 mesures
            row = {"patient_id": f"S{pid:05d}"}
            for f in NUMERIC_FEATURES:
                v = _MEAN[f][c] + offset[f] + rng.normal(0, RECORD_NOISE * _SD[f][c])
                lo, hi = _BOUNDS[f]
                v = float(np.clip(v, lo, hi))
                row[f] = int(round(v)) if f in ("age", "heart_rate", "systolic_bp", "resp_rate") else round(v, 1)
            for s in SYMPTOMS:
                # le symptôme persiste le plus souvent, mais peut apparaître/disparaître
                keep = rng.random() < 0.85
                row[f"sym_{s}"] = int(sym_base[s] if keep else rng.random() < _SYM_PROB[s][c])
            row["risk_id"] = c
            rows.append(row)
    df = pd.DataFrame(rows)
    df["risk_id"] = _noisy_label(rng, df["risk_id"].to_numpy())
    df["risk"] = df["risk_id"].map(dict(enumerate(LABELS)))
    return df


# ---------------------------------------------------------------------------
# DL : séquences t1..t5 de (FC, PA systolique, SpO2)
# ---------------------------------------------------------------------------
def make_dl_dataset(n_sequences: int = 6000, seed: int = SEED + 1):
    """Séquences où la *tendance* compte autant que le niveau.

    Niveau L (classe latente) -> valeurs finales (t5) ; tendance T in {-1,0,+1}
    (amélioration / stable / dégradation) -> pente.  Étiquette = L décalée d'un cran
    vers le haut si dégradation (p=0.7) ou vers le bas si amélioration (p=0.7).
    Un modèle qui ne voit que t5 (snapshot) ne peut donc pas retrouver l'étiquette.
    """
    rng = np.random.default_rng(seed)
    X = np.zeros((n_sequences, SEQ_LEN, 3), dtype=np.float32)
    y = np.zeros(n_sequences, dtype=np.int64)
    trend = np.zeros(n_sequences, dtype=np.int64)
    for i in range(n_sequences):
        L = int(rng.choice(len(LABELS), p=CLASS_PRIOR))
        T = int(rng.choice([-1, 0, 1], p=[0.25, 0.45, 0.30]))
        hr5 = rng.normal(_MEAN["heart_rate"][L], 0.8 * _SD["heart_rate"][L])
        bp5 = rng.normal(_MEAN["systolic_bp"][L], 0.8 * _SD["systolic_bp"][L])
        sp5 = rng.normal(_MEAN["spo2"][L], 0.8 * _SD["spo2"][L])
        # amplitude totale de la dérive entre t1 et t5 (signe = tendance)
        d_hr, d_bp, d_sp = (rng.uniform(10, 30), rng.uniform(10, 30), rng.uniform(2, 6))
        if T == 0:
            d_hr, d_bp, d_sp = rng.normal(0, 3), rng.normal(0, 4), rng.normal(0, 0.7)
        # dégradation : FC monte, PA et SpO2 baissent  => valeurs de départ inverses
        start = np.array([hr5 - T * d_hr, bp5 + T * d_bp, sp5 + T * d_sp])
        end = np.array([hr5, bp5, sp5])
        for t in range(SEQ_LEN):
            a = t / (SEQ_LEN - 1)
            base = (1 - a) * start + a * end
            noise = rng.normal(0, [2.5, 3.0, 0.5])
            X[i, t] = base + noise
        shift = 0
        if T == 1 and rng.random() < 0.7:
            shift = 1
        elif T == -1 and rng.random() < 0.7:
            shift = -1
        y[i] = int(np.clip(L + shift, 0, len(LABELS) - 1))
        trend[i] = T
    X[:, :, 0] = np.clip(X[:, :, 0], *_BOUNDS["heart_rate"])
    X[:, :, 1] = np.clip(X[:, :, 1], *_BOUNDS["systolic_bp"])
    X[:, :, 2] = np.clip(X[:, :, 2], *_BOUNDS["spo2"])
    y = _noisy_label(rng, y)
    return X, y, trend


def save_datasets() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    df = make_ml_dataset()
    df.to_csv(DATA_DIR / "ml_patients.csv", index=False)
    X, y, trend = make_dl_dataset()
    np.savez_compressed(DATA_DIR / "dl_sequences.npz", X=X, y=y, trend=trend)
    print(f"ML  : {len(df)} lignes / {df.patient_id.nunique()} patients -> data/ml_patients.csv")
    print("      distribution :", df["risk"].value_counts(normalize=True).round(3).to_dict())
    print(f"DL  : {X.shape} séquences -> data/dl_sequences.npz")
    print("      distribution :", {l: round(float(v), 3) for l, v in zip(LABELS, np.bincount(y, minlength=4) / len(y))})


if __name__ == "__main__":
    save_datasets()
