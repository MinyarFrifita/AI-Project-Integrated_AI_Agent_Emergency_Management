
import unittest

from knowledge_base import Doctor, create_sample_scenario

from search.search_engine import uniform_cost_search
from search.search_problem import ResourceAllocationProblem

from planning.planner import plan
from planning.planning_action import PlanningAction
from planning.plan_validator import validate_plan


class TestPlanValidator(unittest.TestCase):

    def setUp(self):
        self.env, self.kb = create_sample_scenario()

        self.env.add_doctor(
            Doctor(
                doctor_id="D3",
                name="Dr. Test Surgery",
                specialty="Surgery",
                available=True
            )
        )

        problem = ResourceAllocationProblem(self.env, self.kb)
        self.allocation = uniform_cost_search(problem)

        self.generated_plan = plan(self.env, self.allocation)

    def test_valid_plan(self):
        result = validate_plan(
            self.env,
            self.generated_plan,
            self.allocation
        )

        self.assertTrue(result["valid"])
        self.assertIsNone(result["error"])
        self.assertEqual(
            len(result["trace"]),
            len(self.generated_plan)
        )

    def test_empty_plan(self):
        result = validate_plan(
            self.env,
            [],
            self.allocation
        )

        self.assertFalse(result["valid"])
        self.assertIsNotNone(result["error"])

    
    def test_invalid_action_order(self):
        invalid_action = PlanningAction(
            name="TransferToICU",
            parameters=("P1", "B1"),

            preconditions=frozenset({
                "PatientUnderTreatment(P1)",
                "BedReserved(P1,B1)"
            }),

            add_effects=frozenset({
                "PatientInICU(P1)"
            }),

            delete_effects=frozenset()
        )

        result = validate_plan(
            self.env,
            [invalid_action]
        )

        self.assertFalse(result["valid"])
        self.assertIn(
            "Missing preconditions",
            result["error"]
        )

    def test_plan_does_not_match_allocation(self):
        result = validate_plan(
            self.env,
            [],
            self.allocation
        )

        self.assertFalse(result["valid"])
        self.assertIn("does not match", result["error"])


if __name__ == "__main__":
    unittest.main()
