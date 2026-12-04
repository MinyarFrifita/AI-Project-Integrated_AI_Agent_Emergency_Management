
import unittest

from knowledge_base import create_sample_scenario, Doctor
from search.search_engine import uniform_cost_search
from search.search_problem import ResourceAllocationProblem

from planning.planner import plan


class TestPlanner(unittest.TestCase):

    def setUp(self):
        self.env, self.kb = create_sample_scenario()

        # Add a surgeon because P3 requires Surgery
        self.env.add_doctor(
            Doctor(
                doctor_id="D3",
                name="Dr. Test Surgery",
                specialty="Surgery",
                available=True
            )
        )

    def test_generate_plan(self):
        problem = ResourceAllocationProblem(self.env, self.kb)
        allocation = uniform_cost_search(problem)

        self.assertTrue(allocation.success)

        generated_plan = plan(self.env, allocation)

        self.assertGreater(len(generated_plan), 0)

        print("\nGenerated plan:")
        for index, action in enumerate(generated_plan, start=1):
            print(f"{index}. {action}")

    def test_no_allocation(self):
        for doctor in self.env.doctors.values():
            doctor.available = False

        problem = ResourceAllocationProblem(self.env, self.kb)
        allocation = uniform_cost_search(problem)

        with self.assertRaises(ValueError):
            plan(self.env, allocation)


if __name__ == "__main__":
    unittest.main()
