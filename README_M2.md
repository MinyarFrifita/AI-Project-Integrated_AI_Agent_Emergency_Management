# M2 - Bloc 3 : Machine Learning et Deep Learning

Deux sources de preuves pour la KB de M1 : le **ML** estime le risque *courant* a partir de variables
structurees ; le **DL** (LSTM) lit l'*evolution* t1..t5 de (FC, PA, SpO2). Simulation pedagogique : donnees
synthetiques, aucun diagnostic reel, pas de LLM.

## Contrat public (guide 2.2)
| Fonction | Entree -> sortie |
|---|---|
| `src.ml_model.predict_ml(patient)` | JSON patient (`age`, `vitals{...}`, `symptoms[]`) ou dict plat -> `(label, prob)` |
| `src.dl_model.predict_dl(history)` | `[{t, heart_rate, systolic_bp, spo2} x5]` -> `(label, prob)` |
| `src.m2_bridge.inject_predictions(kb, patient)` | ajoute `ML_Risk(pid,label,prob)` [source `ML`] et `DL_Risk(...)` [source `DL`], remplace les anciens faits du patient et retire les conclusions `rule` perimees |

`label` in `Low / Medium / High / Critical`. Moins de 5 mesures : padding par la 1re ; plus : les 5 dernieres.
**Pour M4** : `load_environment` (M1) ignore `history` ; garder le JSON patient et appeler `inject_predictions(kb, patient_json)`
a chaque `NEW_PATIENT` / `VITALS_UPDATE`, puis `forward_chain(kb)`.

## Reproduire
```bash
pip install -r requirements.txt
python -m src.data_generation     # data/ml_patients.csv, data/dl_sequences.npz
python -m src.ml_model            # models/ml_model.joblib + reports/ml_metrics.json
python -m src.dl_model            # models/dl_model.pt     + reports/dl_metrics.json
python -m src.thresholds          # reports/thresholds.json (seuils pour M1)
python -m src.make_figures        # reports/figures/*.png
python tests_m2.py                # 16 tests (2 echecs attendus = points a corriger chez M1)
python demo_m2.py                 # P1 -> ML -> DL -> KB -> raisonnement M1
```
Graine fixe (42) : les resultats sont reproductibles. Notebooks executes : `notebooks/B3_ML.ipynb`, `notebooks/B3_DL.ipynb`.

## Donnees (pas de fonction triviale)
Etiquette = classe latente ; constantes gaussiennes qui se chevauchent + effet patient + bruit de mesure + 4 % de bruit d'etiquette.
ML : 2500 patients / 5019 mesures (split **par patient**, GroupShuffleSplit 80/20). DL : 6000 sequences (70/15/15), la tendance decale l'etiquette.

## Resultats attendus (test)
| Modele | Accuracy | Macro-F1 |
|---|---|---|
| ML LogisticRegression (retenu, CV macro-F1 0.774) | 0.803 | 0.784 |
| ML RandomForest / DecisionTree | 0.816 / 0.748 | 0.799 / 0.717 |
| DL LSTM (retenu) / GRU | 0.692 / 0.680 | 0.684 / 0.670 |
| Baseline instantane t5 (LogReg) | 0.568 | 0.550 |

Scenario du guide : P1 -> `ML_Risk(P1,Critical,0.9)`, `DL_Risk(P1,Critical,0.94)` ; P2 Medium ; P3 Low.
Seuils proposes (precision >= 0.85 en validation) : ML Critical 0.75, DL Critical 0.80 (defaut R4).

## Points a traiter avec M1 (regles `reasoning_engine.py`)
1. `R11b_DL_CriticalRisk_Direct` (et `R10b`) ignorent la probabilite : `DL_Risk(x,Critical,0.55)` donne `RequiresICU(x)`. La regle R4 impose `GE(p, 0.80)`.
2. Aucune regle pour `ML_Risk(x,Critical,p)` : le ML ne declenche rien alors que le guide demande « idem pour ML_Risk ».
3. `R10/R11/R12` utilisent `ProbAboveThreshold`, fait jamais cree -> utiliser `GE`.
Les 2 tests `expectedFailure` de `tests_m2.py` passent au rouge des que M1 corrige : retirer alors le decorateur.
