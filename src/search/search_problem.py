
from typing import Any, List, Optional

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

    @staticmethod
    def is_available(resource):
        return bool(
            getattr(
                resource,
                "available",
                getattr(resource, "is_available", False)
            )
        )

    @staticmethod
    def bed_type_name(bed):
        value = bed.bed_type

        if hasattr(value, "name"):
            return value.name.upper()

        return str(value).upper()

    def is_doctor_assigned(self, env, patient_id):
        return patient_id in env.patient_doctor_assignments

    def is_bed_assigned(self, env, patient_id):
        return patient_id in env.patient_bed_assignments

    def get_available_doctors(self, env, patient_id):
        specialty = self.requirements[patient_id].get("specialist")
        result = []

        for doctor in env.doctors.values():
            if not self.is_available(doctor):
                continue

            if specialty and str(doctor.specialty).lower() != str(
                specialty
            ).lower():
                continue

            result.append(doctor)

        return sorted(result, key=lambda d: d.doctor_id)

    def get_available_beds(self, env, patient_id):
        required_type = self.required_bed_type(patient_id)

        if required_type is None:
            return []

        result = []

        for bed in env.beds.values():
            if not self.is_available(bed):
                continue

            actual_type = self.bed_type_name(bed)

            if required_type == "ICU":
                matches = actual_type == "ICU"
            else:
                matches = actual_type in ("ER", "EMERGENCY")

            if matches:
                result.append(bed)

        return sorted(result, key=lambda b: b.bed_id)

    def get_actions(self, env):
        actions = []

        for pid in self.patient_ids:

            if not self.is_doctor_assigned(env, pid):
                for doctor in self.get_available_doctors(env, pid):
                    actions.append(
                        AllocationAction(
                            "AssignDoctor", pid, doctor.doctor_id
                        )
                    )

            if (
                self.needs_bed(pid)
                and not self.is_bed_assigned(env, pid)
            ):
                for bed in self.get_available_beds(env, pid):
                    actions.append(
                        AllocationAction(
                            "ReserveBed", pid, bed.bed_id
                        )
                    )

        return actions

    def result(self, env, action):
        new_env = env.clone()
        pid = action.patient_id

        if pid not in new_env.patients:
            return None

        patient = new_env.patients[pid]

        if action.action_type == "AssignDoctor":

            if self.is_doctor_assigned(new_env, pid):
                return None

            doctor = new_env.doctors.get(action.resource_id)

            if doctor is None or not self.is_available(doctor):
                return None

            specialty = self.requirements[pid].get("specialist")

            if specialty and str(doctor.specialty).lower() != str(
                specialty
            ).lower():
                return None

            doctor.available = False
            doctor.assigned_patients.append(pid)
            patient.assigned_doctor = doctor.doctor_id

            new_env.patient_doctor_assignments[pid] = (
                doctor.doctor_id
            )

        elif action.action_type == "ReserveBed":

            if self.is_bed_assigned(new_env, pid):
                return None

            bed = new_env.beds.get(action.resource_id)

            if bed is None or not self.is_available(bed):
                return None

            required_type = self.required_bed_type(pid)
            actual_type = self.bed_type_name(bed)

            if required_type == "ICU" and actual_type != "ICU":
                return None

            if required_type == "EMERGENCY" and actual_type not in (
                "ER", "EMERGENCY"
            ):
                return None

            bed.available = False
            bed.assigned_patient = pid
            patient.assigned_bed = bed.bed_id

            new_env.patient_bed_assignments[pid] = bed.bed_id

        else:
            return None

        return new_env

    def goal_test(self, env):
        for pid in self.patient_ids:

            if not self.is_doctor_assigned(env, pid):
                return False

            if self.needs_bed(pid) and not self.is_bed_assigned(
                env, pid
            ):
                return False

        return self.check_no_conflicts(env)

    def check_no_conflicts(self, env):
        doctors = list(env.patient_doctor_assignments.values())
        beds = list(env.patient_bed_assignments.values())

        return (
            len(doctors) == len(set(doctors))
            and len(beds) == len(set(beds))
        )

    def action_cost(self, action):
        priority = self.requirements[
            action.patient_id
        ].get("priority", 4)

        return float(max(1, min(int(priority), 4)))

    def heuristic(self, env):
        total = 0

        for pid in self.patient_ids:
            priority = max(
                1,
                min(int(self.requirements[pid].get("priority", 4)), 4)
            )

            if not self.is_doctor_assigned(env, pid):
                total += priority

            if (
                self.needs_bed(pid)
                and not self.is_bed_assigned(env, pid)
            ):
                total += priority

        return float(total)
