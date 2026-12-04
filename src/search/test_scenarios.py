
import unittest

from knowledge_base import Doctor, create_sample_scenario
from src.search.search_problem import ResourceAllocationProblem
from src.search.search_engine import uniform_cost_search, a_star_search


class TestSearchScenarios(unittest.TestCase):

    def setUp(self):
        self.env, self.kb = create_sample_scenario()

        # Ajouter un médecin spécialisé en chirurgie
        # nécessaire pour prendre en charge le patient P3
        self.env.add_doctor(
            Doctor(
                doctor_id="D3",
                name="Dr. Test Surgery",
                specialty="Surgery",
                available=True
            )
        )

    def test_normal_scenario(self):
        problem = ResourceAllocationProblem(self.env, self.kb)
        result = uniform_cost_search(problem)

        self.assertIsNotNone(result)
        self.assertTrue(result.success)
        self.assertIsNotNone(result.final_environment)

    def test_no_doctor_available(self):
        for doctor in self.env.doctors.values():
            doctor.available = False

        problem = ResourceAllocationProblem(self.env, self.kb)
        result = uniform_cost_search(problem)

        self.assertFalse(result.success)
        self.assertEqual(result.actions, [])
        self.assertIsNone(result.final_environment)

    def test_no_icu_bed_available(self):
        for bed in self.env.beds.values():
            if bed.is_icu:
                bed.available = False

        problem = ResourceAllocationProblem(self.env, self.kb)
        result = a_star_search(problem)

        # Dans le scénario actuel, aucun patient ne nécessite de lit ICU.
        self.assertTrue(result.success)
        self.assertIsNotNone(result.final_environment)

    def test_astar_returns_valid_solution(self):
        problem = ResourceAllocationProblem(self.env, self.kb)
        result = a_star_search(problem)

        self.assertIsNotNone(result)
        self.assertTrue(result.success)
        self.assertIsNotNone(result.final_environment)


if __name__ == "__main__":
    unittest.main()
