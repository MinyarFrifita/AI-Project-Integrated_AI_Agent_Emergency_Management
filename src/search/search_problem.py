"""
Block 4: resource-allocation problem (state-space formulation)
==============================================================

State
    The EnvironmentState itself: doctor / bed / room assignments plus the
    set ``deferred_requirements`` of needs the agent has explicitly decided
    to postpone (only allowed when ``allow_fallback=True``).

Requirement slots
    Each patient (from M1's ``get_requirements``) has up to two slots:
      * DOCTOR : a doctor, ideally with the required specialty
      * PLACE  : ICU bed (RequiresICU), ER bed (HighRisk) or exam room
                 (stable patient, only if the hospital models rooms)

Actions (on the first unfilled slot, patients ordered by priority)
    AssignDoctor(p, d) · ReserveBed(p, b) · AssignRoom(p, r) · Defer(p, slot)
    Fixing the slot order removes permutations of the same allocation
    without losing any allocation, so UCS / A* stay optimal.

Goal test
    Every slot is filled or deferred and no resource is used twice.

Cost g(n) (sum of action costs, see ``action_cost``)
    1   for an exact match (right specialty, right bed type, room)
    +2  for a generalist replacing a missing specialist          (fallback)
    1 + 0.25 (prio - 1)  ER bed for a stable patient (sicker -> cheaper)
    4 + 4 * score        monitored ER bed for an ICU patient     (fallback)
                         -> the patient with the HIGHER risk score keeps
                            the ICU bed when two critical patients compete
    WAIT_PENALTY[prio]   deferring a need (waiting weighted by severity)

Heuristic h(n) (A*)
    Sum over unfilled slots of the cheapest option still possible for that
    slot when conflicts between patients are ignored. Resources only get
    scarcer along a path, so this never overestimates: h is admissible.
"""

from typing import Any, Dict, Optional

from knowledge_base import EnvironmentState
from reasoning_engine import get_requirements
from .search_node import AllocationAction


# Waiting penalty per priority (1 = critical ... 4 = low)
WAIT_PENALTY = {1: 50.0, 2: 20.0, 3: 8.0, 4: 5.0}

GENERALIST_SPECIALTIES = {"GENERAL", "GENERALMEDICINE", "EMERGENCY", "INTERNALMEDICINE"}

SLOT_DOCTOR = "DOCTOR"
SLOT_PLACE = "PLACE"


class ResourceAllocationProblem:

    def __init__(
        self,
        environment: EnvironmentState,
        knowledge_base: Any,
        requirements: Optional[Dict[str, Dict[str, Any]]] = None,
        allow_fallback: bool = False,
        patient_scores: Optional[Dict[str, float]] = None,
    ):
        self.initial_environment = environment.clone()
        if not hasattr(self.initial_environment, "deferred_requirements"):
            self.initial_environment.deferred_requirements = frozenset()

        self.requirements = (
            requirements if requirements is not None
            else get_requirements(knowledge_base)
        )
        self.allow_fallback = allow_fallback
        self.patient_scores = dict(patient_scores or {})
        self.uses_rooms = bool(getattr(environment, "rooms", {}))

        active = [
            pid for pid in self.requirements
            if pid in environment.patients
            and self.normalize(environment.patients[pid].status) != "DISCHARGED"
        ]
        # Most urgent first, higher learned score first, then id
        self.patient_ids = sorted(
            active,
            key=lambda pid: (self.priority(pid), -self.score(pid), pid),
        )

    # --------------------------------------------------
    # 1. REQUIREMENTS
    # --------------------------------------------------

    def priority(self, patient_id):
        return max(1, min(int(self.requirements[patient_id].get("priority", 4)), 4))

    def score(self, patient_id):
        """Learned risk score in [0, 1] (ML/DL), default derived from priority."""
        if patient_id in self.patient_scores:
            return float(self.patient_scores[patient_id])
        return (4 - self.priority(patient_id)) / 3.0

    def needs_bed(self, patient_id):
        req = self.requirements[patient_id]
        return req.get("icu", False) or req.get("er_bed", False)

    def needs_room(self, patient_id):
        req = self.requirements[patient_id]
        return (
            self.uses_rooms
            and not self.needs_bed(patient_id)
            and req.get("exam_room", True)
        )

    def required_bed_type(self, patient_id):
        req = self.requirements[patient_id]

        if req.get("icu", False):
            return "ICU"

        if req.get("er_bed", False):
            return "EMERGENCY"

        return None

    def slots(self, patient_id):
        result = []
        if self.needs_bed(patient_id) or self.needs_room(patient_id):
            result.append(SLOT_PLACE)
        result.append(SLOT_DOCTOR)
        return result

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

    def is_er_bed(self, bed):
        return self.bed_type_name(bed) in ("ER", "EMERGENCY")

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

    @staticmethod
    def get_patient_room_id(env, patient_id):
        return getattr(env, "patient_room_assignments", {}).get(patient_id)

    def is_doctor_assigned(self, env, patient_id):
        return self.get_patient_doctor_id(env, patient_id) is not None

    def is_bed_assigned(self, env, patient_id):
        return self.get_patient_bed_id(env, patient_id) is not None

    def is_place_assigned(self, env, patient_id):
        return (
            self.is_bed_assigned(env, patient_id)
            or self.get_patient_room_id(env, patient_id) is not None
        )

    @staticmethod
    def deferred(env):
        return getattr(env, "deferred_requirements", frozenset())

    def slot_filled(self, env, patient_id, slot):
        if (patient_id, slot) in self.deferred(env):
            return True
        if slot == SLOT_DOCTOR:
            return self.is_doctor_assigned(env, patient_id)
        return self.is_place_assigned(env, patient_id)

    def next_open_slot(self, env):
        for patient_id in self.patient_ids:
            for slot in self.slots(patient_id):
                if not self.slot_filled(env, patient_id, slot):
                    return patient_id, slot
        return None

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

    def doctor_is_substitute(self, doctor, patient_id):
        """A generalist may replace a missing specialist (fallback mode)."""
        return (
            self.allow_fallback
            and not self.doctor_matches_requirement(doctor, patient_id)
            and self.normalize(doctor.specialty) in GENERALIST_SPECIALTIES
        )

    def bed_matches_requirement(self, bed, patient_id):
        required_type = self.required_bed_type(patient_id)
        actual_type = self.bed_type_name(bed)

        if required_type == "ICU":
            return actual_type == "ICU"

        if required_type == "EMERGENCY":
            return actual_type in ("ER", "EMERGENCY")

        return True

    def bed_is_acceptable(self, bed, patient_id):
        """Exact match, ER bed for a stable patient, or monitored ER bed (fallback)."""
        if self.needs_bed(patient_id):
            if self.bed_matches_requirement(bed, patient_id):
                return True
            return (
                self.allow_fallback
                and self.required_bed_type(patient_id) == "ICU"
                and self.is_er_bed(bed)
            )
        if self.needs_room(patient_id):
            return self.is_er_bed(bed)
        return False

    # --------------------------------------------------
    # 5. AVAILABLE RESOURCES
    # --------------------------------------------------

    def get_available_doctors(self, env, patient_id):
        result = [
            doctor for doctor in env.doctors.values()
            if self.is_available(doctor)
            and (
                self.doctor_matches_requirement(doctor, patient_id)
                or self.doctor_is_substitute(doctor, patient_id)
            )
        ]
        return sorted(result, key=lambda d: d.doctor_id)

    def get_available_beds(self, env, patient_id):
        if not (self.needs_bed(patient_id) or self.needs_room(patient_id)):
            return []

        result = [
            bed for bed in env.beds.values()
            if self.is_available(bed)
            and self.bed_is_acceptable(bed, patient_id)
        ]
        return sorted(result, key=lambda b: b.bed_id)

    def get_available_rooms(self, env, patient_id):
        if not self.needs_room(patient_id):
            return []
        result = [
            room for room in getattr(env, "rooms", {}).values()
            if self.is_available(room)
        ]
        return sorted(result, key=lambda r: r.room_id)

    # --------------------------------------------------
    # 6. ACTION GENERATION
    # --------------------------------------------------

    def get_actions(self, env):
        open_slot = self.next_open_slot(env)
        if open_slot is None:
            return []

        patient_id, slot = open_slot
        actions = []

        if slot == SLOT_DOCTOR:
            for doctor in self.get_available_doctors(env, patient_id):
                actions.append(
                    AllocationAction("AssignDoctor", patient_id, doctor.doctor_id)
                )
        else:
            for room in self.get_available_rooms(env, patient_id):
                actions.append(
                    AllocationAction("AssignRoom", patient_id, room.room_id)
                )
            for bed in self.get_available_beds(env, patient_id):
                actions.append(
                    AllocationAction("ReserveBed", patient_id, bed.bed_id)
                )

        if self.allow_fallback:
            actions.append(AllocationAction("Defer", patient_id, slot))

        return actions

    # --------------------------------------------------
    # 7. STATE TRANSITION
    # --------------------------------------------------

    def result(self, env, action):
        patient_id = action.patient_id

        if patient_id not in env.patients:
            return None

        new_env = env.clone()
        patient = new_env.patients[patient_id]

        if action.action_type == "AssignDoctor":

            if self.is_doctor_assigned(new_env, patient_id):
                return None

            doctor = new_env.doctors.get(action.resource_id)

            if doctor is None or not self.is_available(doctor):
                return None

            if not (
                self.doctor_matches_requirement(doctor, patient_id)
                or self.doctor_is_substitute(doctor, patient_id)
            ):
                return None

            doctor.available = False
            doctor.assigned_patients.append(patient_id)
            patient.assigned_doctor = doctor.doctor_id
            new_env.patient_doctor_assignments[patient_id] = doctor.doctor_id

        elif action.action_type == "ReserveBed":

            if self.is_place_assigned(new_env, patient_id):
                return None

            bed = new_env.beds.get(action.resource_id)

            if bed is None or not self.is_available(bed):
                return None

            if not self.bed_is_acceptable(bed, patient_id):
                return None

            bed.available = False
            bed.assigned_patient = patient_id
            patient.assigned_bed = bed.bed_id
            new_env.patient_bed_assignments[patient_id] = bed.bed_id

        elif action.action_type == "AssignRoom":

            if not self.needs_room(patient_id):
                return None

            if self.is_place_assigned(new_env, patient_id):
                return None

            room = new_env.rooms.get(action.resource_id)

            if room is None or not self.is_available(room):
                return None

            room.available = False
            room.assigned_patient = patient_id
            new_env.patient_room_assignments[patient_id] = room.room_id

        elif action.action_type == "Defer":

            if not self.allow_fallback:
                return None

            key = (patient_id, action.resource_id)
            if key in self.deferred(new_env):
                return None
            new_env.deferred_requirements = self.deferred(new_env) | {key}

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

            for slot in self.slots(patient_id):
                if not self.slot_filled(env, patient_id, slot):
                    return False

            # Pre-existing assignments must still be compatible
            doctor_id = self.get_patient_doctor_id(env, patient_id)
            if doctor_id is not None:
                doctor = env.doctors.get(doctor_id)
                if doctor is None:
                    return False
                if not (
                    self.doctor_matches_requirement(doctor, patient_id)
                    or self.doctor_is_substitute(doctor, patient_id)
                ):
                    return False

            bed_id = self.get_patient_bed_id(env, patient_id)
            if bed_id is not None:
                bed = env.beds.get(bed_id)
                if bed is None or not self.bed_is_acceptable(bed, patient_id):
                    return False

        return self.check_no_conflicts(env)

    # --------------------------------------------------
    # 9. CONFLICT DETECTION
    # --------------------------------------------------

    def check_no_conflicts(self, env):

        assigned_doctors = []
        assigned_beds = []
        assigned_rooms = []

        for patient_id in self.patient_ids:

            doctor_id = self.get_patient_doctor_id(env, patient_id)
            if doctor_id is not None:
                assigned_doctors.append(doctor_id)

            bed_id = self.get_patient_bed_id(env, patient_id)
            if bed_id is not None:
                assigned_beds.append(bed_id)

            room_id = self.get_patient_room_id(env, patient_id)
            if room_id is not None:
                assigned_rooms.append(room_id)

        # A resource cannot be assigned to multiple patients
        for ids in (assigned_doctors, assigned_beds, assigned_rooms):
            if len(ids) != len(set(ids)):
                return False

        return True

    # --------------------------------------------------
    # 10. ACTION COST
    # --------------------------------------------------

    def action_cost(self, action, env=None):
        patient_id = action.patient_id
        prio = self.priority(patient_id)
        env = env or self.initial_environment

        if action.action_type == "Defer":
            return WAIT_PENALTY[prio]

        if action.action_type == "AssignRoom":
            return 1.0

        if action.action_type == "AssignDoctor":
            doctor = env.doctors.get(action.resource_id)
            if doctor is not None and not self.doctor_matches_requirement(doctor, patient_id):
                return 3.0
            return 1.0

        if action.action_type == "ReserveBed":
            bed = env.beds.get(action.resource_id)
            if bed is None or self.bed_matches_requirement(bed, patient_id) and self.needs_bed(patient_id):
                return 1.0
            if self.required_bed_type(patient_id) == "ICU":
                # monitored ER bed instead of ICU
                return 4.0 + 4.0 * self.score(patient_id)
            # ER bed instead of an exam room
            return 1.0 + 0.25 * (prio - 1)

        return 1.0

    def slot_min_cost(self, env, patient_id, slot):
        """Cheapest way to fill one slot, ignoring other patients."""
        best = WAIT_PENALTY[self.priority(patient_id)] if self.allow_fallback else float("inf")

        if slot == SLOT_DOCTOR:
            for doctor in self.get_available_doctors(env, patient_id):
                best = min(best, self.action_cost(
                    AllocationAction("AssignDoctor", patient_id, doctor.doctor_id), env))
        else:
            if self.get_available_rooms(env, patient_id):
                best = min(best, 1.0)
            for bed in self.get_available_beds(env, patient_id):
                best = min(best, self.action_cost(
                    AllocationAction("ReserveBed", patient_id, bed.bed_id), env))
        return best

    # --------------------------------------------------
    # 11. A* HEURISTIC
    # --------------------------------------------------

    def heuristic(self, env):
        total = 0.0

        for patient_id in self.patient_ids:
            for slot in self.slots(patient_id):
                if not self.slot_filled(env, patient_id, slot):
                    total += self.slot_min_cost(env, patient_id, slot)

        return total
