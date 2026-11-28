"""
M2 (Bloc 3) - Configuration partagée ML / DL
=============================================
Contrat de données figé pour M1, M3 et M4.  Les noms de variables ci-dessous sont
ceux du contrat JSON (section 2.1 du guide) : age, vitals{heart_rate, systolic_bp,
spo2, temperature, resp_rate}, symptoms[], history[{t, heart_rate, systolic_bp, spo2}].
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

SEED = 42

# Ordre = gravité croissante (l'indice entier sert d'étiquette)
LABELS = ["Low", "Medium", "High", "Critical"]
LABEL_TO_ID = {l: i for i, l in enumerate(LABELS)}

# --- ML : variables structurées courantes ---------------------------------
NUMERIC_FEATURES = ["age", "heart_rate", "systolic_bp", "spo2", "temperature", "resp_rate"]
SYMPTOMS = [
    "ChestPain", "ShortnessOfBreath", "AbdominalPain", "Fever",
    "Cough", "Dizziness", "AlteredConsciousness",
]
SYMPTOM_FEATURES = [f"sym_{s}" for s in SYMPTOMS]
ML_FEATURES = NUMERIC_FEATURES + SYMPTOM_FEATURES

# --- DL : séquence t1..t5 de (FC, PA systolique, SpO2) ----------------------
SEQ_LEN = 5
SEQ_VARS = ["heart_rate", "systolic_bp", "spo2"]

# Seuil par défaut de l'énoncé (règle R4 : GE(p, 0.80)).  Les seuils justifiés par
# les métriques sont écrits dans reports/thresholds.json par le script d'entraînement.
DEFAULT_THRESHOLD = 0.80
