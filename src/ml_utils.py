"""Fonctions picklables partagées par le pipeline ML (ne pas les déplacer dans __main__)."""
from sklearn.feature_selection import mutual_info_classif

from src.m2_config import SEED


def mi_score(X, y):
    """Score d'information mutuelle (sélection de variables, graine fixée)."""
    return mutual_info_classif(X, y, random_state=SEED)
