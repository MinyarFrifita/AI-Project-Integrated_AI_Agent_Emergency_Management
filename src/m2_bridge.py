"""
M2 -> M1/M4 : pont entre les prédictions ML/DL et la base de connaissances (KB)
==============================================================================
    predict_patient(patient_json)      -> {"ML": (label, p), "DL": (label, p) | None}
    inject_predictions(kb, patient)    -> insère ML_Risk(pid,label,p) [source 'ML'] et
                                          DL_Risk(pid,label,p) [source 'DL'] dans la KB

Règle de cohérence (guide §2.3) : chaque fait porte sa source, et quand une nouvelle
mesure arrive on retire les anciennes prédictions du patient ET les conclusions déjà
dérivées (source 'rule') avant de relancer le chaînage avant.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from src.dl_model import predict_dl
from src.knowledge_base import Fact, KnowledgeBase
from src.ml_model import predict_ml


def predict_patient(patient: Dict[str, Any]) -> Dict[str, Optional[Tuple[str, float]]]:
    """ML sur les constantes courantes ; DL sur l'historique (s'il existe)."""
    out: Dict[str, Optional[Tuple[str, float]]] = {"ML": predict_ml(patient), "DL": None}
    if patient.get("history"):
        out["DL"] = predict_dl(patient["history"])
    return out


def inject_predictions(kb: KnowledgeBase, patient: Dict[str, Any],
                       retract_rules: bool = True) -> List[Fact]:
    pid = patient.get("patient_id", patient.get("id"))
    if pid is None:
        raise ValueError("inject_predictions : le patient n'a pas d'identifiant ('id').")
    preds = predict_patient(patient)
    kb.retract("ML_Risk", arg0=pid)          # une seule prédiction courante par patient
    kb.retract("DL_Risk", arg0=pid)
    if retract_rules:
        kb.retract_by_source("rule")         # conclusions périmées -> recalcul par forward_chain
    facts: List[Fact] = []
    for key, src in (("ML", "ML"), ("DL", "DL")):
        if preds[key] is not None:
            label, prob = preds[key]
            f = Fact(f"{key}_Risk", pid, label, prob)
            kb.add_fact(f, source=src)
            facts.append(f)
    return facts
