
import unittest
from unittest.mock import patch

from knowledge_base import Doctor, create_sample_scenario
from search.search_problem import ResourceAllocationProblem
from search.search_engine import uniform_cost_search, a_star_search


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

    def get_icu_requirements(self):
        """
        Simule un patient P1 qui nécessite obligatoirement
        un lit ICU et un médecin spécialisé en cardiologie.
        """
        return {
            "P1": {
                "icu": True,
                "er_bed": False,
                "specialist": "Cardiology",
                "priority": 2,
                "risk": "High"
            }
        }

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

    def test_icu_bed_available(self):
        """
        Un patient nécessitant un lit ICU doit recevoir
        un lit ICU si cette ressource est disponible.
        """
        with patch(
            "search.search_problem.get_requirements",
            return_value=self.get_icu_requirements()
        ):
            problem = ResourceAllocationProblem(self.env, self.kb)

            available_icu_beds = [
                bed for bed in self.env.beds.values()
                if (
                    problem.bed_type_name(bed) == "ICU"
                    and problem.is_available(bed)
                )
            ]

            self.assertTrue(
                available_icu_beds,
                "Le scénario doit contenir au moins un lit ICU disponible."
            )

            result = uniform_cost_search(problem)

            self.assertTrue(result.success)
            self.assertIsNotNone(result.final_environment)

            reserved_icu_beds = [
                action for action in result.actions
                if (
                    action.action_type == "ReserveBed"
                    and problem.bed_type_name(
                        self.env.beds[action.resource_id]
                    ) == "ICU"
                )
            ]

            self.assertTrue(
                reserved_icu_beds,
                "Le patient doit recevoir un lit ICU."
            )

    def test_no_icu_bed_available(self):
        """
        Un patient nécessitant un lit ICU ne doit pas recevoir
        un lit Emergency à la place.
        """
        with patch(
            "search.search_problem.get_requirements",
            return_value=self.get_icu_requirements()
        ):
            # Identifier les lits ICU
            temp_problem = ResourceAllocationProblem(self.env, self.kb)

            # Rendre tous les lits ICU indisponibles
            for bed in self.env.beds.values():
                if temp_problem.bed_type_name(bed) == "ICU":
                    bed.available = False

            # Créer le problème après la modification
            problem = ResourceAllocationProblem(self.env, self.kb)

            # Vérifier l'absence de lits ICU disponibles
            available_icu_beds = [
                bed for bed in problem.initial_environment.beds.values()
                if (
                    problem.bed_type_name(bed) == "ICU"
                    and problem.is_available(bed)
                )
            ]

            self.assertEqual(len(available_icu_beds), 0)

            # Vérifier que les lits Emergency sont encore disponibles
            available_emergency_beds = [
                bed for bed in problem.initial_environment.beds.values()
                if (
                    problem.bed_type_name(bed) in ("ER", "EMERGENCY")
                    and problem.is_available(bed)
                )
            ]

            self.assertTrue(available_emergency_beds)

            # Lancer A*
            result = a_star_search(problem)

            # A* ne doit pas remplacer ICU par Emergency
            self.assertFalse(result.success)
            self.assertIsNone(result.final_environment)

    def test_astar_returns_valid_solution(self):
        problem = ResourceAllocationProblem(self.env, self.kb)
        result = a_star_search(problem)

        self.assertIsNotNone(result)
        self.assertTrue(result.success)
        self.assertIsNotNone(result.final_environment)


if __name__ == "__main__":
    unittest.main()
