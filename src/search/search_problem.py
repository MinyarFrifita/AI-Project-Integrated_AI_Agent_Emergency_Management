
from typing import Any

from knowledge_base import EnvironmentState
from reasoning_engine import get_requirements
from .search_node import AllocationAction


class ResourceAllocationProblem:

    def __init__(
        self,
        environment: EnvironmentState,
        knowledge_base: Any
    ):
        self.initial_environment = environment.clone()
        self.requirements = get_requirements(knowledge_base)
        self.patient_ids = sorted(self.requirements.keys())

    # --------------------------------------------------
    # 1. REQUIREMENTS
    # --------------------------------------------------

    def needs_bed(self, patient_id):
        req = self.requirements[patient_id]
        return req.get("icu", False) or req.get("er_bed", False)

    def required_bed_type(self, patient_id):
        req = self.requirements[patient_id]

        if req.get("icu", False):
            return "ICU"

        if req.get("er_bed", False):
            return "EMERGENCY"

        return None

    # --------------------------------------------------
    # 2. NORMALIZATION HELPERS
    # --------------------------------------------------

    @staticmethod
    def normalize(value):
        if value is None:
            return None

        if hasattr(value, "name"):
            value = value.name
        elif hasattr(value, "value"):
            value = value.value

        return str(value).strip().upper()

    @staticmethod
    def is_available(resource):
        return bool(
            getattr(
                resource,
                "available",
                getattr(resource, "is_available", False)
            )
        )

    def bed_type_name(self, bed):
        return self.normalize(bed.bed_type)

    # --------------------------------------------------
    # 3. EXISTING ASSIGNMENTS
    # --------------------------------------------------

    @staticmethod
    def get_patient_doctor_id(env, patient_id):
        doctor_id = env.patient_doctor_assignments.get(patient_id)

        if doctor_id is not None:
            return doctor_id

        patient = env.patients.get(patient_id)

        if patient is not None:
            return getattr(patient, "assigned_doctor", None)

        return None

    @staticmethod
    def get_patient_bed_id(env, patient_id):
        bed_id = env.patient_bed_assignments.get(patient_id)

        if bed_id is not None:
            return bed_id

        patient = env.patients.get(patient_id)

        if patient is not None:
            return getattr(patient, "assigned_bed", None)

        return None

    def is_doctor_assigned(self, env, patient_id):
        return self.get_patient_doctor_id(env, patient_id) is not None

    def is_bed_assigned(self, env, patient_id):
        return self.get_patient_bed_id(env, patient_id) is not None

    # --------------------------------------------------
    # 4. RESOURCE COMPATIBILITY
    # --------------------------------------------------

    def doctor_matches_requirement(self, doctor, patient_id):
        required_specialty = self.requirements[
            patient_id
        ].get("specialist")

        if not required_specialty:
            return True

        actual_specialty = self.normalize(doctor.specialty)

        return actual_specialty == self.normalize(required_specialty)

    def bed_matches_requirement(self, bed, patient_id):
        required_type = self.required_bed_type(patient_id)
        actual_type = self.bed_type_name(bed)

        if required_type == "ICU":
            return actual_type == "ICU"

        if required_type == "EMERGENCY":
            return actual_type in ("ER", "EMERGENCY")

        return True

    # --------------------------------------------------
    # 5. AVAILABLE RESOURCES
    # --------------------------------------------------

    def get_available_doctors(self, env, patient_id):
        result = []

        for doctor in env.doctors.values():

            if not self.is_available(doctor):
                continue

            if not self.doctor_matches_requirement(
                doctor, patient_id
            ):
                continue

            result.append(doctor)

        return sorted(result, key=lambda d: d.doctor_id)

    def get_available_beds(self, env, patient_id):
        if not self.needs_bed(patient_id):
            return []

        result = []

        for bed in env.beds.values():

            if not self.is_available(bed):
                continue

            if not self.bed_matches_requirement(bed, patient_id):
                continue

            result.append(bed)

        return sorted(result, key=lambda b: b.bed_id)

    # --------------------------------------------------
    # 6. ACTION GENERATION
    # --------------------------------------------------

    def get_actions(self, env):
        actions = []

        for patient_id in self.patient_ids:

            if patient_id not in env.patients:
                continue

            # Assign a doctor if the patient has none
            if not self.is_doctor_assigned(env, patient_id):

                for doctor in self.get_available_doctors(
                    env, patient_id
                ):
                    actions.append(
                        AllocationAction(
                            "AssignDoctor",
                            patient_id,
                            doctor.doctor_id
                        )
                    )

            # Reserve a bed if required and not already assigned
            if (
                self.needs_bed(patient_id)
                and not self.is_bed_assigned(env, patient_id)
            ):

                for bed in self.get_available_beds(
                    env, patient_id
                ):
                    actions.append(
                        AllocationAction(
                            "ReserveBed",
                            patient_id,
                            bed.bed_id
                        )
                    )

        return actions

    # --------------------------------------------------
    # 7. STATE TRANSITION
    # --------------------------------------------------

    def result(self, env, action):
        new_env = env.clone()
        patient_id = action.patient_id

        if patient_id not in new_env.patients:
            return None

        patient = new_env.patients[patient_id]

        if action.action_type == "AssignDoctor":

            if self.is_doctor_assigned(new_env, patient_id):
                return None

            doctor = new_env.doctors.get(action.resource_id)

            if doctor is None or not self.is_available(doctor):
                return None

            if not self.doctor_matches_requirement(
                doctor, patient_id
            ):
                return None

            doctor.available = False
            doctor.assigned_patients.append(patient_id)

            patient.assigned_doctor = doctor.doctor_id

            new_env.patient_doctor_assignments[patient_id] = (
                doctor.doctor_id
            )

        elif action.action_type == "ReserveBed":

            if not self.needs_bed(patient_id):
                return None

            if self.is_bed_assigned(new_env, patient_id):
                return None

            bed = new_env.beds.get(action.resource_id)

            if bed is None or not self.is_available(bed):
                return None

            if not self.bed_matches_requirement(
                bed, patient_id
            ):
                return None

            bed.available = False
            bed.assigned_patient = patient_id

            patient.assigned_bed = bed.bed_id

            new_env.patient_bed_assignments[patient_id] = (
                bed.bed_id
            )

        else:
            return None

        return new_env

    # --------------------------------------------------
    # 8. GOAL TEST
    # --------------------------------------------------

    def goal_test(self, env):

        for patient_id in self.patient_ids:

            if patient_id not in env.patients:
                return False

            # Every patient must have a compatible doctor
            doctor_id = self.get_patient_doctor_id(
                env, patient_id
            )

            if doctor_id is None:
                return False

            doctor = env.doctors.get(doctor_id)

            if doctor is None:
                return False

            if not self.doctor_matches_requirement(
                doctor, patient_id
            ):
                return False

            # A bed is required only for ICU or ER patients
            if self.needs_bed(patient_id):

                bed_id = self.get_patient_bed_id(
                    env, patient_id
                )

                if bed_id is None:
                    return False

                bed = env.beds.get(bed_id)

                if bed is None:
                    return False

                if not self.bed_matches_requirement(
                    bed, patient_id
                ):
                    return False

        return self.check_no_conflicts(env)

    # --------------------------------------------------
    # 9. CONFLICT DETECTION
    # --------------------------------------------------

    def check_no_conflicts(self, env):

        assigned_doctors = []
        assigned_beds = []

        for patient_id in self.patient_ids:

            doctor_id = self.get_patient_doctor_id(
                env, patient_id
            )

            if doctor_id is not None:
                assigned_doctors.append(doctor_id)

            bed_id = self.get_patient_bed_id(
                env, patient_id
            )

            if bed_id is not None:
                assigned_beds.append(bed_id)

        # A doctor or bed cannot be assigned to multiple patients
        if len(assigned_doctors) != len(set(assigned_doctors)):
            return False

        if len(assigned_beds) != len(set(assigned_beds)):
            return False

        return True

    # --------------------------------------------------
    # 10. ACTION COST
    # --------------------------------------------------

    def action_cost(self, action):
        priority = self.requirements[
            action.patient_id
        ].get("priority", 4)

        return float(max(1, min(int(priority), 4)))

    # --------------------------------------------------
    # 11. A* HEURISTIC
    # --------------------------------------------------

    def heuristic(self, env):
        total = 0

        for patient_id in self.patient_ids:

            priority = max(
                1,
                min(
                    int(
                        self.requirements[patient_id].get(
                            "priority", 4
                        )
                    ),
                    4
                )
            )

            if not self.is_doctor_assigned(env, patient_id):
                total += priority

            if (
                self.needs_bed(patient_id)
                and not self.is_bed_assigned(env, patient_id)
            ):
                total += priority

        return float(total)
