"""
Unit Tests — Member M1 (Blocks 1 & 2)
====================================
Verifies:
  - Block 1: Knowledge representation, entities, KnowledgeBase (with provenance),
             EnvironmentState, load_environment(json), AGENT_OBJECTIVES.
  - Block 2: Robinson unification, forward chaining, backward chaining, resolution
             refutation, built-in GE/LT comparisons, get_requirements(kb).
"""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.knowledge_base import (
    AGENT_OBJECTIVES,
    Bed,
    BedType,
    Doctor,
    EnvironmentState,
    Fact,
    KnowledgeBase,
    Patient,
    Severity,
    create_sample_scenario,
    load_environment,
)
from src.reasoning_engine import (
    InferenceEngine,
    const,
    forward_chain,
    get_requirements,
    load_medical_rules,
    pred,
    resolve,
    unify,
    var,
)


class TestBlock1KnowledgeBase(unittest.TestCase):
    def test_fact_and_kb_with_provenance(self):
        kb = KnowledgeBase()
        f1 = Fact("RequiresICU", ("P1",))
        f2 = Fact("DoctorAvailable", "D1", "Cardiology")
        f_dl = Fact("DL_Risk", "P1", "Critical", 0.91)

        kb.add_fact(f1, source="rule")
        kb.add_fact(f2, source="user")
        kb.add_fact(f_dl, source="DL")

        self.assertTrue(kb.contains(f1))
        self.assertTrue(kb.has_fact(f2))
        self.assertEqual(kb.get_source(f1), "rule")
        self.assertEqual(kb.get_source(f_dl), "DL")
        self.assertEqual(len(kb.query("RequiresICU")), 1)

        removed = kb.retract_by_source("rule")
        self.assertEqual(removed, 1)
        self.assertFalse(kb.has_fact(f1))
        self.assertTrue(kb.has_fact(f_dl))

    def test_environment_state_and_objectives(self):
        self.assertGreaterEqual(len(AGENT_OBJECTIVES), 5)

        env = EnvironmentState()
        p = Patient(
            patient_id="P1", name="Alice", age=65, severity=Severity.CRITICAL,
            heart_rate=120, blood_pressure=(80, 50), oxygen_saturation=88.0,
            respiratory_rate=28, temperature=38.5, symptoms=["ChestPain"],
        )
        env.add_patient(p)
        env.add_doctor(Doctor(doctor_id="D1", name="Dr. Bob", specialty="Cardiology"))
        env.add_bed(Bed(bed_id="B1", bed_type=BedType.ICU))

        cloned = env.clone()
        self.assertEqual(len(cloned.patients), 1)
        self.assertTrue(cloned.beds["B1"].is_icu)
        cloned.mark_unavailable("B1", "bed")
        self.assertFalse(cloned.beds["B1"].is_available)
        self.assertTrue(env.beds["B1"].is_available)

    def test_load_environment_json_contract(self):
        payload = json.dumps({
            "patients": [{
                "id": "P1", "age": 72,
                "vitals": {"heart_rate": 125, "systolic_bp": 85, "spo2": 88, "temperature": 39.0, "resp_rate": 26},
                "symptoms": ["ChestPain", "ShortnessOfBreath"],
            }],
            "doctors": [{"id": "D1", "specialty": "Cardiology"}],
            "beds": [{"id": "ICU1", "type": "ICU"}],
        })
        env, kb = load_environment(payload)
        self.assertIn("P1", env.patients)
        self.assertTrue(kb.has_fact(Fact("SystolicBP", "P1", 85)))
        self.assertTrue(kb.has_fact(Fact("LowBloodPressure", "P1")))
        self.assertTrue(kb.has_fact(Fact("PatientWaiting", "P1")))


class TestBlock2ReasoningEngine(unittest.TestCase):
    def test_unification(self):
        t1 = pred("RequiresSpecialist", var("x"), const("Cardiology"))
        t2 = pred("RequiresSpecialist", const("P1"), const("Cardiology"))
        sub = unify(t1, t2)
        self.assertIsNotNone(sub)
        self.assertEqual(sub["?x"].name, "P1")

        # Conflicting bindings -> None
        t3 = pred("Risk", var("x"), var("x"))
        t4 = pred("Risk", const("P1"), const("P2"))
        self.assertIsNone(unify(t3, t4))

    def test_forward_chain_and_ge_lt(self):
        env, kb = load_environment({
            "patients": [{
                "id": "P1", "age": 72,
                "vitals": {"heart_rate": 125, "systolic_bp": 85, "spo2": 88, "temperature": 39.0, "resp_rate": 26},
                "symptoms": ["ChestPain", "ShortnessOfBreath"],
            }],
            "doctors": [{"id": "D1", "specialty": "Cardiology"}],
            "beds": [{"id": "ICU1", "type": "ICU"}],
        })
        kb.add_fact(Fact("DL_Risk", "P1", "Critical", 0.91), source="DL")
        all_facts, trace = forward_chain(kb)

        self.assertGreater(len(trace), 0)
        self.assertTrue(kb.has_fact(Fact("CriticalRisk", "P1")))
        self.assertTrue(kb.has_fact(Fact("RequiresICU", "P1")))
        self.assertEqual(kb.get_source(Fact("RequiresICU", "P1")), "rule")

        reqs = get_requirements(kb)
        self.assertTrue(reqs["P1"]["icu"])
        self.assertEqual(reqs["P1"]["specialist"], "Cardiology")
        self.assertEqual(reqs["P1"]["priority"], 1)

    def test_resolution_refutation(self):
        engine = InferenceEngine()
        load_medical_rules(engine)
        facts = {
            pred("Patient", const("P1")),
            pred("Age", const("P1"), const("72")),
            pred("HasSymptom", const("P1"), const("ChestPain")),
            pred("LowBloodPressure", const("P1")),
        }
        query = pred("RequiresUrgentEvaluation", const("P1"))
        res = engine.resolution(facts, query)
        self.assertTrue(res.proved)
        self.assertGreater(len(res.trace), 0)

        # Using the public contract resolve(kb, "RequiresICU(P1)")
        _, kb = create_sample_scenario()
        kb.add_fact(Fact("DL_Risk", "P1", "Critical", 0.91), source="DL")
        res2 = resolve(kb, "RequiresICU(P1)")
        self.assertTrue(res2.proved)


if __name__ == "__main__":
    unittest.main(verbosity=2)
