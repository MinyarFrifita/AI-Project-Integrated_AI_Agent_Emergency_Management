"""
Tests unitaires M2 (Bloc 3) - ML / DL / pont vers la KB de M1
Lancer :  python tests_m2.py   (après  python -m src.data_generation && python -m src.ml_model && python -m src.dl_model)
"""
import copy
import json
import sys
import unittest
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.dl_model import history_to_array, predict_dl, predict_dl_proba
from src.knowledge_base import Fact, load_environment
from src.m2_bridge import inject_predictions
from src.m2_config import LABELS, REPORTS_DIR
from src.ml_model import predict_ml, predict_ml_proba, split_by_patient
from src.reasoning_engine import forward_chain, resolve

SCENARIO = json.loads((ROOT / "data" / "m2_demo_scenario.json").read_text())
P1, P2, P3 = SCENARIO["patients"]


class TestData(unittest.TestCase):
    def test_split_is_by_patient(self):
        df = pd.read_csv(ROOT / "data" / "ml_patients.csv")
        tr, te = split_by_patient(df)
        self.assertTrue(set(tr.patient_id).isdisjoint(set(te.patient_id)))

    def test_metrics_are_not_suspiciously_perfect(self):
        ml = json.loads((REPORTS_DIR / "ml_metrics.json").read_text())
        dl = json.loads((REPORTS_DIR / "dl_metrics.json").read_text())
        for m in ml["models"].values():
            self.assertLess(m["accuracy"], 0.97)      # guide : ~100 % = étiquette triviale
        self.assertLess(dl["models"][dl["selected_model"].lower()]["accuracy"], 0.97)

    def test_dl_beats_snapshot_baseline(self):
        dl = json.loads((REPORTS_DIR / "dl_metrics.json").read_text())
        self.assertGreater(dl["ablation"]["gain_macro_f1_vs_snapshot"], 0.05)


class TestMLContract(unittest.TestCase):
    def test_output_format(self):
        label, prob = predict_ml(P1)
        self.assertIn(label, LABELS)
        self.assertTrue(0.0 <= prob <= 1.0)
        self.assertAlmostEqual(sum(predict_ml_proba(P1).values()), 1.0, places=5)

    def test_flat_and_nested_inputs_agree(self):
        flat = {"age": 72, "heart_rate": 125, "systolic_bp": 85, "spo2": 88,
                "temperature": 39.0, "resp_rate": 26, "symptoms": ["ChestPain", "ShortnessOfBreath"]}
        self.assertEqual(predict_ml(flat), predict_ml(P1))

    def test_scenario_ordering(self):
        self.assertEqual(predict_ml(P1)[0], "Critical")
        self.assertEqual(predict_ml(P3)[0], "Low")
        self.assertIn(predict_ml(P2)[0], ("Low", "Medium"))

    def test_missing_variable_raises(self):
        with self.assertRaises(KeyError):
            predict_ml({"age": 50})


class TestDLContract(unittest.TestCase):
    def test_p1_is_critical(self):
        label, prob = predict_dl(P1["history"])
        self.assertEqual(label, "Critical")
        self.assertGreaterEqual(prob, 0.80)           # franchit le seuil R4

    def test_temporal_order_matters(self):
        rev = [dict(h, t=6 - h["t"]) for h in P1["history"]]   # même valeurs, temps inversé (amélioration)
        self.assertGreater(predict_dl_proba(P1["history"])["Critical"], predict_dl_proba(rev)["Critical"] + 0.3)

    def test_short_and_long_histories(self):
        self.assertEqual(history_to_array(P1["history"][:3]).shape, (5, 3))
        self.assertEqual(history_to_array(P1["history"] * 2).shape, (5, 3))
        with self.assertRaises(ValueError):
            predict_dl([])

    def test_stable_patient_is_low(self):
        self.assertEqual(predict_dl(P3["history"])[0], "Low")


class TestBridgeToKB(unittest.TestCase):
    def setUp(self):
        self.env, self.kb = load_environment(copy.deepcopy(SCENARIO))

    def test_facts_have_provenance(self):
        inject_predictions(self.kb, P1)
        ml = self.kb.query("ML_Risk", arg0="P1"); dl = self.kb.query("DL_Risk", arg0="P1")
        self.assertEqual(len(ml), 1); self.assertEqual(len(dl), 1)
        self.assertEqual(self.kb.get_source(next(iter(ml))), "ML")
        self.assertEqual(self.kb.get_source(next(iter(dl))), "DL")

    def test_new_measure_replaces_old_prediction_and_stale_conclusions(self):
        inject_predictions(self.kb, P1); forward_chain(self.kb)
        self.assertTrue(self.kb.has_fact(Fact("RequiresICU", "P1")))
        recovered = copy.deepcopy(P1)
        recovered["vitals"].update(heart_rate=80, systolic_bp=125, spo2=98, temperature=37.0, resp_rate=15)
        recovered["symptoms"] = []
        recovered["history"] = [dict(h, t=6 - h["t"]) for h in P1["history"]]
        inject_predictions(self.kb, recovered)
        self.assertEqual(len(self.kb.query("ML_Risk", arg0="P1")), 1)    # une seule prédiction courante
        self.assertEqual(len(self.kb.query("DL_Risk", arg0="P1")), 1)
        self.assertEqual(len(self.kb.query("RequiresICU")), 0)           # conclusion périmée retirée

    def test_end_to_end_resolution_of_requires_icu(self):
        for p in (P1, P2, P3):
            inject_predictions(self.kb, p)
        forward_chain(self.kb)
        self.assertTrue(resolve(self.kb, "RequiresICU(P1)").proved)
        self.assertFalse(self.kb.has_fact(Fact("RequiresICU", "P3")))


class TestKnownGapsInM1Rules(unittest.TestCase):
    """Tests de contrat (spec R4) qui échouent tant que M1 n'a pas corrigé ses règles.
    Retirer @expectedFailure une fois corrigé."""

    def _facts_from(self, fact, source):
        base = {"patients": [{"id": "P9", "age": 60, "symptoms": [],
                              "vitals": {"heart_rate": 90, "systolic_bp": 120, "spo2": 97, "temperature": 37, "resp_rate": 16}}]}
        _, kb = load_environment(base); kb.add_fact(fact, source=source); forward_chain(kb)
        return kb

    @unittest.expectedFailure
    def test_low_confidence_dl_critical_must_not_trigger_icu(self):
        kb = self._facts_from(Fact("DL_Risk", "P9", "Critical", 0.55), "DL")
        self.assertFalse(kb.has_fact(Fact("RequiresICU", "P9")))

    @unittest.expectedFailure
    def test_confident_ml_critical_must_trigger_critical_risk(self):
        kb = self._facts_from(Fact("ML_Risk", "P9", "Critical", 0.95), "ML")
        self.assertTrue(kb.has_fact(Fact("CriticalRisk", "P9")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
