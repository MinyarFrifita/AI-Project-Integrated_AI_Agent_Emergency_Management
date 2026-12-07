"""
M4 integration tests: planner (Task 0), scenarios (Task 1), mocks (Task 2),
Agent.perceive (Task 3) and Agent.decide (Task 4).

    python tests_agent.py            (real ML/DL tests are skipped without torch)
"""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from intelligent_agent import Agent  # noqa: E402
from mocks import MockPredictor, mock_plan, mock_search  # noqa: E402
from planning.planner import (  # noqa: E402
    build_initial_state, reserve_icu_bed, transfer_to_icu,
)
from planning.plan_validator import validate_plan  # noqa: E402
from search.search_engine import search  # noqa: E402

SCENARIOS = ROOT / "data" / "scenarios"


def load(name):
    return json.loads((SCENARIOS / f"{name}.json").read_text(encoding="utf-8"))


def mock_agent(name, **kwargs):
    return Agent(load(name), predictor=MockPredictor(), **kwargs)


try:
    import torch  # noqa: F401
    import sklearn  # noqa: F401
    HAS_MODELS = True
except ImportError:
    HAS_MODELS = False


class TestScenarioFiles(unittest.TestCase):
    """Task 1"""

    def test_all_scenarios_load(self):
        for name in ("scenario1_full", "scenario2_icu_unavailable", "scenario3_deterioration"):
            agent = mock_agent(name)
            self.assertEqual(set(agent.env.patients), {"P1", "P2", "P3"})
            self.assertIn("R1", agent.env.rooms)
            self.assertTrue(agent.kb.query("Room", arg0="R1"))


class TestPerceive(unittest.TestCase):
    """Task 3"""

    def setUp(self):
        self.agent = mock_agent("scenario2_icu_unavailable")

    def test_new_patient(self):
        event = load("scenario2_icu_unavailable")["events"][0]
        self.agent.perceive(event)
        self.assertIn("P4", self.agent.env.patients)
        self.assertTrue(self.agent.kb.query("Patient", arg0="P4"))
        self.assertIn("P4", self.agent.stale_patients)

    def test_resource_unavailable(self):
        self.agent.perceive({"tick": 1, "type": "RESOURCE_UNAVAILABLE", "resource_id": "ICU1"})
        self.assertFalse(self.agent.env.beds["ICU1"].available)
        self.assertFalse(self.agent.kb.query("Available", arg0="ICU1"))
        self.assertTrue(self.agent.kb.query("Unavailable", arg0="ICU1"))
        self.agent.perceive({"tick": 2, "type": "RESOURCE_AVAILABLE", "resource_id": "ICU1"})
        self.assertTrue(self.agent.kb.query("Available", arg0="ICU1"))

    def test_unavailable_resource_is_withdrawn(self):
        self.agent.env.assign_bed_to_patient("P1", "ICU1")
        changes = self.agent.perceive(
            {"tick": 1, "type": "RESOURCE_UNAVAILABLE", "resource_id": "ICU1"})
        self.assertNotIn("P1", self.agent.env.patient_bed_assignments)
        self.assertTrue(any("withdrawn from P1" in c for c in changes))

    def test_vitals_update(self):
        self.agent.decide()
        self.agent.perceive({"tick": 1, "type": "VITALS_UPDATE", "patient_id": "P3",
                             "vitals": {"systolic_bp": 80, "spo2": 86}})
        self.assertEqual(self.agent.env.patients["P3"].blood_pressure_systolic, 80)
        self.assertTrue(self.agent.kb.query("LowBloodPressure", arg0="P3"))
        self.assertFalse(self.agent.kb.query("SystolicBP", arg0="P3", arg1=120))
        self.assertEqual(len(self.agent.raw_patients["P3"]["history"]), 5)
        self.assertEqual(self.agent.stale_patients, {"P3"})

    def test_unknown_event(self):
        with self.assertRaises(ValueError):
            self.agent.perceive({"type": "EARTHQUAKE"})


class TestDecideWithMocks(unittest.TestCase):
    """Tasks 2 + 4: the loop works with fake ML/DL, real reasoning/search/planning."""

    def test_scenario1(self):
        d = mock_agent("scenario1_full").decide()
        self.assertEqual(d.status, "OK")
        self.assertEqual(d.allocation["P1"], {"doctor": "D1", "bed": "ICU1"})
        self.assertIn("RequiresICU(P1)", d.conclusions["P1"])
        self.assertTrue(d.proofs["RequiresICU(P1)"]["proved"])
        self.assertTrue(d.plan_valid)

    def test_fully_mocked_loop(self):
        agent = Agent(load("scenario1_full"), predictor=MockPredictor(),
                      searcher=mock_search, planner=mock_plan, compare_algorithms=False)
        d = agent.decide()
        self.assertEqual(d.status, "OK")
        self.assertEqual(d.allocation["P1"]["bed"], "ICU1")

    def test_versions_and_trace(self):
        agent = mock_agent("scenario3_deterioration")
        agent.decide()
        for event in load("scenario3_deterioration")["events"]:
            agent.perceive(event)
        d2 = agent.decide()
        self.assertEqual(d2.version, 2)
        self.assertTrue(d2.trigger[0].startswith("VITALS_UPDATE P2"))
        components = {e["component"] for e in agent.trace}
        self.assertTrue({"Interface", "ML/DL", "Reasoning", "Search", "Planning", "Agent"}
                        <= components)
        json.dumps(d2.to_dict())          # serialisable for the interface


class TestPlannerAndSearch(unittest.TestCase):
    """Task 0"""

    def setUp(self):
        self.agent = mock_agent("scenario1_full")
        self.decision = self.agent.decide()

    def test_p1_plan_order(self):
        plan = self.decision.plan
        p1 = [a for a in plan if "P1" in a]
        self.assertEqual(p1, [
            "AssignDoctor(P1, D1)", "ReserveICUBed(P1, ICU1)", "UrgentEvaluation(P1, D1)",
            "TransferToICU(P1, ICU1)", "StartMonitoring(P1)", "ReEvaluate(P1, D1)"])

    def test_rejects_transfer_before_reservation(self):
        reqs = self.decision.requirements
        bad = [transfer_to_icu("P1", "ICU1"), reserve_icu_bed("P1", "ICU1")]
        check = validate_plan(self.agent.env, bad, requirements=reqs)
        self.assertFalse(check["valid"])
        self.assertIn("Missing preconditions", check["error"])

    def test_icu_reservation_needs_critical_risk(self):
        state = build_initial_state(self.agent.env, {})   # no CriticalRisk(P1)
        self.assertFalse(reserve_icu_bed("P1", "ICU1").is_applicable(state))

    def test_ucs_and_astar_agree(self):
        stats = self.decision.search_stats
        self.assertEqual(stats["ucs"]["cost"], stats["astar"]["cost"])
        self.assertLessEqual(stats["astar"]["explored_states"],
                             stats["ucs"]["explored_states"])

    def test_strict_search_fails_without_icu(self):
        env = self.agent.env.clone()
        env.beds["ICU1"].available = False
        reqs = self.decision.requirements
        self.assertFalse(search(reqs, env, "astar", allow_fallback=False).success)
        relaxed = search(reqs, env, "astar", allow_fallback=True)
        self.assertTrue(relaxed.success)
        self.assertNotEqual(relaxed.assignments()["P1"]["bed"], "ICU1")


@unittest.skipUnless(HAS_MODELS, "torch / scikit-learn not installed")
class TestScenariosWithRealModels(unittest.TestCase):
    """Guide section 4 with the trained M2 models."""

    def run_scenario(self, name):
        agent = Agent(load(name))
        v1 = agent.decide()
        for event in load(name)["events"]:
            agent.perceive(event)
        v2 = agent.decide() if load(name)["events"] else None
        return v1, v2

    def test_scenario1_full(self):
        v1, _ = self.run_scenario("scenario1_full")
        self.assertEqual(v1.predictions["P1"]["DL"][0], "Critical")
        self.assertEqual(v1.allocation["P1"], {"doctor": "D1", "bed": "ICU1"})
        self.assertEqual(v1.allocation["P2"], {"doctor": "D2", "bed": "EB1"})
        self.assertEqual(v1.allocation["P3"], {"room": "R1"})
        self.assertTrue(v1.plan_valid)

    def test_dynamic_icu_unavailable(self):
        v1, v2 = self.run_scenario("scenario2_icu_unavailable")
        self.assertIn("ReserveICUBed(P1, ICU1)", v1.plan)
        self.assertNotIn("ReserveICUBed(P1, ICU1)", v2.plan)
        self.assertEqual(v2.requirements["P4"]["risk_level"], "Critical")
        for pid in ("P1", "P4"):
            self.assertIn(v2.allocation[pid]["bed"], ("EB1", "EB2"))
            self.assertIn(f"StartMonitoring({pid})", v2.plan)
        self.assertTrue(v2.plan_valid)

    def test_dynamic_deterioration(self):
        v1, v2 = self.run_scenario("scenario3_deterioration")
        self.assertNotIn("CriticalRisk(P2)", v1.conclusions.get("P2", []))
        self.assertEqual(v2.predictions["P2"]["DL"][0], "Critical")
        self.assertIn("CriticalRisk(P2)", v2.conclusions["P2"])
        self.assertIn("RequiresICU(P2)", v2.conclusions["P2"])
        # higher Critical probability keeps the single ICU bed
        winner = max(("P1", "P2"), key=lambda p: max(
            pr for lab, pr in filter(None, v2.predictions[p].values()) if lab == "Critical"))
        loser = "P2" if winner == "P1" else "P1"
        self.assertEqual(v2.allocation[winner]["bed"], "ICU1")
        self.assertNotEqual(v2.allocation[loser]["bed"], "ICU1")
        self.assertTrue(v2.plan_valid)


if __name__ == "__main__":
    unittest.main(verbosity=2)
