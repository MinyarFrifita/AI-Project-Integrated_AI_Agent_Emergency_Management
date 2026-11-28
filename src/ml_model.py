"""
M2 (Bloc 3) - Modèle ML : risque courant à partir de caractéristiques structurées
=================================================================================
API publique (contrat guide §2.2) :
    predict_ml(features) -> (label, probabilité)      label in Low/Medium/High/Critical
    predict_ml_proba(features) -> {label: proba, ...}

`features` accepte soit le JSON patient du contrat
    {"age":72, "vitals":{"heart_rate":125,"systolic_bp":85,"spo2":88,"temperature":39.0,
     "resp_rate":26}, "symptoms":["ChestPain","ShortnessOfBreath"]}
soit un dict plat {"age":..., "heart_rate":..., ..., "symptoms":[...]}.

Entraînement :  python -m src.ml_model     (écrit models/ml_model.joblib + reports/ml_metrics.json)
"""
from __future__ import annotations

import json
import warnings
from functools import lru_cache
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.ml_utils import mi_score
from src.m2_config import (
    DATA_DIR, LABELS, ML_FEATURES, MODELS_DIR, NUMERIC_FEATURES, REPORTS_DIR, SEED,
    SYMPTOMS,
)

MODEL_PATH = MODELS_DIR / "ml_model.joblib"
METRICS_PATH = REPORTS_DIR / "ml_metrics.json"


# ---------------------------------------------------------------------------
# Conversion JSON patient -> vecteur de variables
# ---------------------------------------------------------------------------
def features_to_frame(features: Dict[str, Any]) -> pd.DataFrame:
    """Normalise un patient (JSON du contrat ou dict plat) en DataFrame 1 ligne."""
    vit = features.get("vitals", {}) or {}

    def pick(name: str, *alts: str):
        for key in (name, *alts):
            if key in vit:
                return vit[key]
            if key in features:
                return features[key]
        raise KeyError(f"Variable manquante pour predict_ml : '{name}'")

    row = {
        "age": pick("age"),
        "heart_rate": pick("heart_rate"),
        "systolic_bp": pick("systolic_bp", "blood_pressure_systolic"),
        "spo2": pick("spo2", "oxygen_saturation"),
        "temperature": pick("temperature"),
        "resp_rate": pick("resp_rate", "respiratory_rate"),
    }
    present = set(features.get("symptoms", []) or [])
    for s in SYMPTOMS:
        row[f"sym_{s}"] = int(s in present)
    return pd.DataFrame([row], columns=ML_FEATURES)


# ---------------------------------------------------------------------------
# Entraînement
# ---------------------------------------------------------------------------
def _build_pipeline(estimator) -> Pipeline:
    pre = ColumnTransformer(
        [("num", StandardScaler(), NUMERIC_FEATURES)], remainder="passthrough"
    )
    sel = SelectKBest(mi_score, k="all")
    return Pipeline([("pre", pre), ("select", sel), ("clf", estimator)])


def candidate_models():
    """3 modèles justifiés (guide : Decision Tree, Random Forest, Logistic Regression...)."""
    return {
        # base interprétable, probabilités bien calibrées
        "LogisticRegression": (
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED),
            {"select__k": [8, 10, "all"], "clf__C": [0.1, 1.0, 10.0]},
        ),
        # règles lisibles par un médecin mais instable (variance élevée)
        "DecisionTree": (
            DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
            {"select__k": [8, 10, "all"], "clf__max_depth": [4, 6, 8], "clf__min_samples_leaf": [10, 30]},
        ),
        # ensemble : réduit la variance de l'arbre, capture les interactions
        "RandomForest": (
            RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample",
                                   n_jobs=-1, random_state=SEED),
            {"select__k": [8, 10, "all"], "clf__max_depth": [6, 10], "clf__min_samples_leaf": [5, 15]},
        ),
    }


def split_by_patient(df: pd.DataFrame, test_size: float = 0.2):
    """Séparation train/test PAR PATIENT : aucun patient n'apparaît des deux côtés."""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=SEED)
    tr, te = next(gss.split(df, df["risk_id"], groups=df["patient_id"]))
    assert set(df.iloc[tr]["patient_id"]).isdisjoint(df.iloc[te]["patient_id"])
    return df.iloc[tr].reset_index(drop=True), df.iloc[te].reset_index(drop=True)


def evaluate(y_true, y_pred) -> Dict[str, Any]:
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=range(len(LABELS)), zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "per_class": {
            LABELS[i]: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i])}
            for i in range(len(LABELS))
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=range(len(LABELS))).tolist(),
    }


def train_and_evaluate(save: bool = True, verbose: bool = True) -> Dict[str, Any]:
    df = pd.read_csv(DATA_DIR / "ml_patients.csv")
    train, test = split_by_patient(df)
    Xtr, ytr, gtr = train[ML_FEATURES], train["risk_id"].to_numpy(), train["patient_id"]
    Xte, yte = test[ML_FEATURES], test["risk_id"].to_numpy()

    cv = GroupKFold(n_splits=5)
    results, fitted = {}, {}
    for name, (est, grid) in candidate_models().items():
        gs = GridSearchCV(_build_pipeline(est), grid, cv=cv, scoring="f1_macro", n_jobs=-1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gs.fit(Xtr, ytr, groups=gtr)
        pred = gs.predict(Xte)
        m = evaluate(yte, pred)
        m["cv_macro_f1"] = float(gs.best_score_)
        m["best_params"] = {k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in gs.best_params_.items()}
        results[name], fitted[name] = m, gs.best_estimator_
        if verbose:
            print(f"{name:20s} CV macro-F1={m['cv_macro_f1']:.3f} | test acc={m['accuracy']:.3f} "
                  f"macro-F1={m['macro_f1']:.3f}  {m['best_params']}")

    # sélection : meilleur macro-F1 en validation croisée (jamais sur le test)
    best = max(results, key=lambda n: results[n]["cv_macro_f1"])
    model = fitted[best]

    # Variables retenues par la sélection + importance
    mask = model.named_steps["select"].get_support()
    feat_names = NUMERIC_FEATURES + [f for f in ML_FEATURES if f not in NUMERIC_FEATURES]
    kept = [f for f, k in zip(feat_names, mask) if k]
    mi = dict(zip(feat_names, model.named_steps["select"].scores_.round(4).tolist()))

    proba_te = model.predict_proba(Xte)
    conf = proba_te.max(axis=1)
    correct = proba_te.argmax(axis=1) == yte
    summary = {
        "selected_model": best,
        "n_train_rows": int(len(train)), "n_test_rows": int(len(test)),
        "n_train_patients": int(train.patient_id.nunique()), "n_test_patients": int(test.patient_id.nunique()),
        "kept_features": kept, "mutual_information": mi,
        "models": results,
        "uncertainty": {
            "mean_confidence_when_correct": float(conf[correct].mean()),
            "mean_confidence_when_wrong": float(conf[~correct].mean()),
        },
    }
    if verbose:
        print(f"\n>>> Modèle retenu : {best}")
        print("Variables conservées :", kept)
        print(classification_report(yte, proba_te.argmax(axis=1), target_names=LABELS, zero_division=0))

    if save:
        MODELS_DIR.mkdir(exist_ok=True); REPORTS_DIR.mkdir(exist_ok=True)
        joblib.dump({"pipeline": model, "labels": LABELS, "features": ML_FEATURES, "name": best}, MODEL_PATH)
        METRICS_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        # probabilités du jeu de test, réutilisées pour choisir les seuils (src/thresholds.py)
        np.savez(REPORTS_DIR / "ml_test_proba.npz", proba=proba_te, y=yte)
        # prédictions hors-pli (train, GroupKFold) -> choix de seuil SANS toucher au test
        oof = cross_val_predict(model, Xtr, ytr, groups=gtr, cv=cv, method="predict_proba", n_jobs=-1)
        np.savez(REPORTS_DIR / "ml_val_proba.npz", proba=oof, y=ytr)
    return summary


# ---------------------------------------------------------------------------
# Inférence (API publique)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _load():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "models/ml_model.joblib introuvable : lancez `python -m src.ml_model` d'abord."
        )
    return joblib.load(MODEL_PATH)


def predict_ml_proba(features: Dict[str, Any]) -> Dict[str, float]:
    bundle = _load()
    p = bundle["pipeline"].predict_proba(features_to_frame(features))[0]
    return {bundle["labels"][int(c)]: float(pr) for c, pr in zip(bundle["pipeline"].classes_, p)}


def predict_ml(features: Dict[str, Any]) -> Tuple[str, float]:
    """(label, probabilité) -> à insérer dans la KB : ML_Risk(P1, label, prob)."""
    probs = predict_ml_proba(features)
    label = max(probs, key=probs.get)
    return label, round(probs[label], 2)


if __name__ == "__main__":
    train_and_evaluate()
