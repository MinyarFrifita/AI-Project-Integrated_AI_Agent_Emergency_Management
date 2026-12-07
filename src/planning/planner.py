"""
Block 5: STRIPS planning
========================

Search (Block 4) chooses a *configuration* (who gets which doctor / bed /
room). Planning (this module) finds an *ordered sequence of actions* whose
preconditions hold at every step and that reaches, for every patient, the
care goal of that configuration.

Ground STRIPS operators (guide, section M3)
-------------------------------------------
AssignDoctor(p,d)      pre PatientWaiting(p), DoctorAvailable(d)
                       add DoctorAssigned(p,d), PatientUnderTreatment(p)
                       del PatientWaiting(p), DoctorAvailable(d)
ReserveICUBed(p,b)     pre CriticalRisk(p), BedAvailable(b), ICUBed(b)
                       add PatientAssignedToICU(p,b), BedReserved(p,b)
                       del BedAvailable(b)
ReserveERBed(p,b)      pre PatientExists(p), BedAvailable(b), ERBed(b)
                       add BedReserved(p,b)                del BedAvailable(b)
AssignExamRoom(p,r)    pre PatientExists(p), RoomAvailable(r)
                       add RoomAssigned(p,r)               del RoomAvailable(r)
UrgentEvaluation(p,d)  pre DoctorAssigned(p,d)             add UrgentlyEvaluated(p)
TransferToICU(p,b)     pre PatientAssignedToICU(p,b), UrgentlyEvaluated(p)
                       add InICU(p,b), InBed(p,b)
TransferToERBed(p,b)   pre BedReserved(p,b), ERBed(b) [, UrgentlyEvaluated(p)]
                       add InERBed(p,b), InBed(p,b)
StartMonitoring(p)     pre InBed(p,b)                       add Monitored(p)
ReEvaluate(p,d)        pre Monitored(p), DoctorAssigned(p,d) add ReEvaluated(p)
Examine(p,d)           pre DoctorAssigned(p,d), RoomAssigned(p,r) | InERBed(p,b)
                       add Examined(p)

Planner
-------
Forward state-space (progression) planner: from the initial state, at each
step it applies an applicable, not-yet-used action, choosing the action of
the most urgent patient first (then the earliest step of that patient's
care pathway). It stops when every goal fact holds, and fails if no
applicable action is left before that. Every action is checked against the
current state before being applied, so the plan is valid by construction.
"""

from typing import Any, Dict, Iterable, List, Optional, Set

from planning.planning_action import PlanningAction


# Order of an action inside one patient's pathway (tie-break of the planner)
STEP_RANK = {
    "AssignDoctor": 0, "ReserveICUBed": 1, "ReserveERBed": 1, "AssignExamRoom": 1,
    "UrgentEvaluation": 2, "TransferToICU": 3, "TransferToERBed": 3,
    "Examine": 4, "StartMonitoring": 4, "ReEvaluate": 5,
}


def _normalize(value):
    value = getattr(value, "name", value)
    return str(value).strip().upper()


def _bed_kind(environment, bed_id):
    bed = environment.beds.get(bed_id)
    if bed is None:
        return None
    return "ICU" if _normalize(bed.bed_type) == "ICU" else "ER"


# ------------------------------------------------------------------
# 1. Initial state
# ------------------------------------------------------------------

def build_initial_state(environment, requirements: Optional[Dict[str, Dict[str, Any]]] = None):
    """
    Convert EnvironmentState (+ M1 requirements) into a set of STRIPS facts.
    """

    state = set()
    requirements = requirements or {}

    # Patients
    for patient_id, patient in environment.patients.items():

        if _normalize(patient.status) == "DISCHARGED":
            continue

        state.add(f"PatientExists({patient_id})")

        # Check existing doctor assignment
        assigned_doctor = (
            environment.patient_doctor_assignments.get(patient_id)
            or patient.assigned_doctor
        )

        if assigned_doctor:
            state.add(
                f"DoctorAssigned({patient_id},{assigned_doctor})"
            )
            state.add(f"PatientUnderTreatment({patient_id})")
        else:
            state.add(f"PatientWaiting({patient_id})")

        # Check existing bed assignment
        assigned_bed = (
            environment.patient_bed_assignments.get(patient_id)
            or patient.assigned_bed
        )

        if assigned_bed:
            state.add(
                f"BedReserved({patient_id},{assigned_bed})"
            )
            if _bed_kind(environment, assigned_bed) == "ICU":
                state.add(f"PatientAssignedToICU({patient_id},{assigned_bed})")

        assigned_room = getattr(environment, "patient_room_assignments", {}).get(patient_id)
        if assigned_room:
            state.add(f"RoomAssigned({patient_id},{assigned_room})")

        # Facts derived by M1 (never typed by hand)
        req = requirements.get(patient_id, {})
        if req.get("icu") or req.get("risk_level") == "Critical":
            state.add(f"CriticalRisk({patient_id})")
        if req.get("urgent_evaluation"):
            state.add(f"RequiresUrgentEvaluation({patient_id})")

    # Doctors
    for doctor_id, doctor in environment.doctors.items():
        if doctor.available:
            state.add(f"DoctorAvailable({doctor_id})")

    # Beds
    for bed_id, bed in environment.beds.items():
        state.add(f"{_bed_kind(environment, bed_id)}Bed({bed_id})")
        if bed.available:
            state.add(f"BedAvailable({bed_id})")

    # Rooms
    for room_id, room in getattr(environment, "rooms", {}).items():
        if room.available:
            state.add(f"RoomAvailable({room_id})")

    return state


# ------------------------------------------------------------------
# 2. Operators
# ------------------------------------------------------------------

def _act(name, params, pre, add, delete=()):
    return PlanningAction(
        name=name,
        parameters=tuple(params),
        preconditions=frozenset(pre),
        add_effects=frozenset(add),
        delete_effects=frozenset(delete),
    )


def assign_doctor(p, d):
    return _act("AssignDoctor", (p, d),
                {f"PatientWaiting({p})", f"DoctorAvailable({d})"},
                {f"DoctorAssigned({p},{d})", f"PatientUnderTreatment({p})"},
                {f"PatientWaiting({p})", f"DoctorAvailable({d})"})


def reserve_icu_bed(p, b):
    return _act("ReserveICUBed", (p, b),
                {f"CriticalRisk({p})", f"BedAvailable({b})", f"ICUBed({b})"},
                {f"PatientAssignedToICU({p},{b})", f"BedReserved({p},{b})"},
                {f"BedAvailable({b})"})


def reserve_er_bed(p, b):
    return _act("ReserveERBed", (p, b),
                {f"PatientExists({p})", f"BedAvailable({b})", f"ERBed({b})"},
                {f"BedReserved({p},{b})"},
                {f"BedAvailable({b})"})


def assign_exam_room(p, r):
    return _act("AssignExamRoom", (p, r),
                {f"PatientExists({p})", f"RoomAvailable({r})"},
                {f"RoomAssigned({p},{r})"},
                {f"RoomAvailable({r})"})


def urgent_evaluation(p, d):
    return _act("UrgentEvaluation", (p, d),
                {f"DoctorAssigned({p},{d})"},
                {f"UrgentlyEvaluated({p})"})


def transfer_to_icu(p, b):
    return _act("TransferToICU", (p, b),
                {f"PatientAssignedToICU({p},{b})", f"UrgentlyEvaluated({p})"},
                {f"InICU({p},{b})", f"InBed({p},{b})"})


def transfer_to_er_bed(p, b, urgent):
    pre = {f"BedReserved({p},{b})", f"ERBed({b})"}
    if urgent:
        pre.add(f"UrgentlyEvaluated({p})")
    return _act("TransferToERBed", (p, b), pre,
                {f"InERBed({p},{b})", f"InBed({p},{b})"})


def start_monitoring(p, b):
    # Printed as StartMonitoring(p); the bed only appears in the precondition
    action = _act("StartMonitoring", (p,), {f"InBed({p},{b})"}, {f"Monitored({p})"})
    return action


def re_evaluate(p, d):
    return _act("ReEvaluate", (p, d),
                {f"Monitored({p})", f"DoctorAssigned({p},{d})"},
                {f"ReEvaluated({p})"})


def examine(p, d, place_fact):
    return _act("Examine", (p, d),
                {f"DoctorAssigned({p},{d})", place_fact},
                {f"Examined({p})"})


# ------------------------------------------------------------------
# 3. From allocation to ground actions + goals
# ------------------------------------------------------------------

def convert_allocation_action(allocation_action, environment=None):
    """
    Convert one Block 4 AllocationAction into its STRIPS resource action
    (kept for backward compatibility; ``plan`` builds the full pathway).
    """

    action_type = allocation_action.action_type
    action_type = getattr(action_type, "value", action_type)
    action_type = str(action_type).replace("_", "").lower()

    patient_id = allocation_action.patient_id
    resource_id = allocation_action.resource_id

    if action_type == "assigndoctor":
        return assign_doctor(patient_id, resource_id)

    if action_type in ("reservebed", "reserveicu"):
        if environment is not None and _bed_kind(environment, resource_id) == "ICU":
            return reserve_icu_bed(patient_id, resource_id)
        return reserve_er_bed(patient_id, resource_id)

    if action_type in ("assignroom", "assignexamroom"):
        return assign_exam_room(patient_id, resource_id)

    raise ValueError(
        f"Unsupported allocation action: "
        f"{allocation_action.action_type}"
    )


def patient_pathways(environment, allocation, requirements):
    """
    For each patient of the allocation: candidate ground actions and goal facts.

    Uses the allocation actions AND assignments that already exist in the
    environment (replanning after part of a plan was executed).
    """
    assigned: Dict[str, Dict[str, str]] = {}
    for pid, did in environment.patient_doctor_assignments.items():
        assigned.setdefault(pid, {})["doctor"] = did
    for pid, bid in environment.patient_bed_assignments.items():
        assigned.setdefault(pid, {})["bed"] = bid
    for pid, rid in getattr(environment, "patient_room_assignments", {}).items():
        assigned.setdefault(pid, {})["room"] = rid

    new_resources: Dict[str, Set[str]] = {}
    for action in allocation.actions:
        key = {"AssignDoctor": "doctor", "ReserveBed": "bed",
               "AssignRoom": "room"}.get(action.action_type)
        if key is None:
            continue  # Defer: nothing to execute
        assigned.setdefault(action.patient_id, {})[key] = action.resource_id
        new_resources.setdefault(action.patient_id, set()).add(key)

    pathways = {}
    for pid, res in assigned.items():
        if pid not in environment.patients:
            continue
        req = requirements.get(pid, {})
        urgent = bool(req.get("urgent_evaluation") or req.get("icu"))
        doctor, bed, room = res.get("doctor"), res.get("bed"), res.get("room")
        fresh = new_resources.get(pid, set())
        actions, goals = [], set()

        if doctor and "doctor" in fresh:
            actions.append(assign_doctor(pid, doctor))
        if doctor:
            goals.add(f"DoctorAssigned({pid},{doctor})")
            if urgent:
                actions.append(urgent_evaluation(pid, doctor))

        if bed:
            kind = _bed_kind(environment, bed)
            if "bed" in fresh:
                actions.append(reserve_icu_bed(pid, bed) if kind == "ICU"
                               else reserve_er_bed(pid, bed))
            goals.add(f"BedReserved({pid},{bed})")
            if kind == "ICU" and doctor:
                actions += [transfer_to_icu(pid, bed), start_monitoring(pid, bed),
                            re_evaluate(pid, doctor)]
                goals.add(f"ReEvaluated({pid})")
            elif kind == "ER" and (doctor or not urgent):
                actions.append(transfer_to_er_bed(pid, bed, urgent and bool(doctor)))
                if urgent or req.get("icu"):
                    # high-risk patient, or ICU patient in a monitored ER bed
                    actions.append(start_monitoring(pid, bed))
                    if doctor:
                        actions.append(re_evaluate(pid, doctor))
                        goals.add(f"ReEvaluated({pid})")
                    else:
                        goals.add(f"Monitored({pid})")
                elif doctor:
                    actions.append(examine(pid, doctor, f"InERBed({pid},{bed})"))
                    goals.add(f"Examined({pid})")

        if room:
            if "room" in fresh:
                actions.append(assign_exam_room(pid, room))
            goals.add(f"RoomAssigned({pid},{room})")
            if doctor:
                actions.append(examine(pid, doctor, f"RoomAssigned({pid},{room})"))
                goals.add(f"Examined({pid})")

        pathways[pid] = {"actions": actions, "goals": goals,
                         "priority": int(req.get("priority", 4))}
    return pathways


# ------------------------------------------------------------------
# 4. Forward planner
# ------------------------------------------------------------------

def forward_plan(initial_state: Set[str], pathways, max_steps: int = 500):
    """Progression planner; returns (plan, final_state). Raises ValueError on failure."""
    state = set(initial_state)
    candidates = []
    for pid, pw in pathways.items():
        for action in pw["actions"]:
            candidates.append((pw["priority"], pid, STEP_RANK.get(action.name, 9), action))
    candidates.sort(key=lambda c: (c[0], c[1], c[2]))

    goals = set().union(*(pw["goals"] for pw in pathways.values())) if pathways else set()
    used: Set[int] = set()
    generated: List[PlanningAction] = []

    for _ in range(max_steps):
        if goals <= state:
            return generated, state
        chosen = None
        for index, (_, _, _, action) in enumerate(candidates):
            if index in used:
                continue
            if action.add_effects <= state:
                used.add(index)   # already achieved (e.g. done before a replan)
                continue
            if action.is_applicable(state):
                chosen = index
                break
        if chosen is None:
            break
        action = candidates[chosen][3]
        state = action.apply(state)
        used.add(chosen)
        generated.append(action)

    if goals <= state:
        return generated, state

    blocked = [
        f"{a} missing {sorted(a.preconditions - state)}"
        for i, (_, _, _, a) in enumerate(candidates) if i not in used
    ]
    raise ValueError(
        "Cannot generate plan. Unreached goals: "
        f"{sorted(goals - state)}. Blocked actions: {blocked}"
    )


def plan(initial_environment, allocation, requirements=None, progress_facts: Iterable[str] = ()):
    """
    Generate an ordered STRIPS plan from Block 4's SearchResult.

    Args:
        initial_environment: EnvironmentState before allocation.
        allocation: SearchResult returned by UCS or A*.
        requirements: M1 requirements (defaults to allocation.requirements).
        progress_facts: STRIPS facts already achieved by executed actions
            (e.g. UrgentlyEvaluated(P1)), used when replanning.

    Returns:
        List of PlanningAction objects.
    """

    if allocation is None or not allocation.success:
        raise ValueError(
            "Cannot generate a plan: no valid allocation was found."
        )

    if requirements is None:
        requirements = getattr(allocation, "requirements", None) or {}

    state = build_initial_state(initial_environment, requirements) | set(progress_facts)
    pathways = patient_pathways(initial_environment, allocation, requirements)
    generated_plan, _ = forward_plan(state, pathways)
    return generated_plan
