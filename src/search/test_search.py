
import unittest

from knowledge_base import create_sample_scenario
from src.search.search_problem import ResourceAllocationProblem
from src.search.search_engine import uniform_cost_search, a_star_search


class TestResourceAllocation(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.environment, cls.kb = create_sample_scenario()

    def test_problem_initialization(self):
        problem = ResourceAllocationProblem(
            self.environment,
            self.kb
        )

        self.assertGreater(len(problem.patient_ids), 0)

    def test_action_generation(self):
        problem = ResourceAllocationProblem(
            self.environment,
            self.kb
        )

        actions = problem.get_actions(
            problem.initial_environment
        )

        self.assertIsInstance(actions, list)

    def test_transition(self):
        problem = ResourceAllocationProblem(
            self.environment,
            self.kb
        )

        actions = problem.get_actions(
            problem.initial_environment
        )

        if actions:
            new_env = problem.result(
                problem.initial_environment,
                actions[0]
            )

            self.assertIsNotNone(new_env)

            # The original state must remain unchanged
            self.assertEqual(
                len(
                    problem.initial_environment
                    .patient_doctor_assignments
                ),
                0
            )

    def test_ucs(self):
        problem = ResourceAllocationProblem(
            self.environment,
            self.kb
        )

        result = uniform_cost_search(problem)

        self.assertGreaterEqual(result.explored_states, 0)

        if result.success:
            self.assertTrue(
                problem.goal_test(result.final_environment)
            )

    def test_astar(self):
        problem = ResourceAllocationProblem(
            self.environment,
            self.kb
        )

        result = a_star_search(problem)

        self.assertGreaterEqual(result.explored_states, 0)

        if result.success:
            self.assertTrue(
                problem.goal_test(result.final_environment)
            )


if __name__ == "__main__":
    unittest.main()
