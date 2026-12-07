
import re

from planning.planner import build_initial_state


def normalize_action_type(action_type):
    """Normalize action names for comparison."""
    action_type = getattr(action_type, "value", action_type)
    return str(action_type).replace("_", "").lower()


def get_action_signature(action):
    """Return a comparable representation of a planning action."""
    name = normalize_action_type(action.name)

    if name in ("reserveicu", "reservebed", "reserveicubed", "reserveerbed"):
        name = "reservebed"

    if name in ("assignroom", "assignexamroom"):
        name = "assignroom"

    return name, tuple(action.parameters)


def get_allocation_signature(allocation_action):
    """Convert a Search action into a comparable signature."""
    name = normalize_action_type(allocation_action.action_type)

    if name in ("reserveicu", "reservebed"):
        name = "reservebed"

    if name in ("assignroom", "assignexamroom"):
        name = "assignroom"

    return name, (
        allocation_action.patient_id,
        allocation_action.resource_id
    )


def extract_assignments(state, fact_name):
    """
    Extract patient-resource assignments from STRIPS facts.

    Example:
        DoctorAssigned(P1, D1)
        -> [("P1", "D1")]
    """
    assignments = []

    pattern = re.compile(
        rf"^{fact_name}\(\s*(.*?)\s*,\s*(.*?)\s*\)$"
    )

    for fact in state:
        match = pattern.match(fact)

        if match:
            assignments.append(
                (match.group(1), match.group(2))
            )

    return assignments


def validate_resource_conflicts(state):
    """Check that doctors and beds are not assigned more than once."""

    doctor_assignments = extract_assignments(
        state, "DoctorAssigned"
    )

    bed_assignments = extract_assignments(
        state, "BedReserved"
    )

    doctor_ids = [
        doctor_id for patient_id, doctor_id in doctor_assignments
    ]

    bed_ids = [
        bed_id for patient_id, bed_id in bed_assignments
    ]

    room_ids = [
        room_id for patient_id, room_id in extract_assignments(state, "RoomAssigned")
    ]

    if len(room_ids) != len(set(room_ids)):
        raise ValueError(
            "An examination room has been assigned to multiple patients."
        )

    if len(doctor_ids) != len(set(doctor_ids)):
        raise ValueError(
            "A doctor has been assigned to multiple patients."
        )

    if len(bed_ids) != len(set(bed_ids)):
        raise ValueError(
            "A bed has been reserved for multiple patients."
        )


def validate_goal_state(final_state, allocation):
    """
    Verify that the final STRIPS state contains every
    resource assignment returned by Search.
    """

    if allocation is None:
        return

    doctor_assignments = set(
        extract_assignments(final_state, "DoctorAssigned")
    )

    bed_assignments = set(
        extract_assignments(final_state, "BedReserved")
    )

    room_assignments = set(
        extract_assignments(final_state, "RoomAssigned")
    )

    for action in allocation.actions:

        action_type = normalize_action_type(action.action_type)
        patient_id = action.patient_id
        resource_id = action.resource_id

        if action_type == "assigndoctor":

            expected_assignment = (patient_id, resource_id)

            if expected_assignment not in doctor_assignments:
                raise ValueError(
                    f"Goal not achieved: patient {patient_id} "
                    f"has not been assigned to doctor {resource_id}."
                )

            expected_fact = f"PatientUnderTreatment({patient_id})"

            if expected_fact not in final_state:
                raise ValueError(
                    f"Goal not achieved: {patient_id} "
                    "is not marked as under treatment."
                )

        elif action_type in ("reservebed", "reserveicu"):

            expected_assignment = (patient_id, resource_id)

            if expected_assignment not in bed_assignments:
                raise ValueError(
                    f"Goal not achieved: patient {patient_id} "
                    f"has not received bed {resource_id}."
                )

        elif action_type == "assignroom":

            if (patient_id, resource_id) not in room_assignments:
                raise ValueError(
                    f"Goal not achieved: patient {patient_id} "
                    f"has not received room {resource_id}."
                )

        elif action_type == "defer":
            continue  # a postponed need has nothing to execute

        else:
            raise ValueError(
                f"Unsupported allocation action: {action.action_type}"
            )


def validate_plan(initial_environment, generated_plan, allocation=None,
                  requirements=None, progress_facts=()):
    """
    Validate a STRIPS plan by simulating its actions.

    Args:
        initial_environment: EnvironmentState before execution.
        generated_plan: List of PlanningAction objects.
        allocation: Optional SearchResult from Block 4.

    Returns:
        Dictionary containing validity, execution trace,
        final state and error message.
    """

    if requirements is None and allocation is not None:
        requirements = getattr(allocation, "requirements", None)

    current_state = set(build_initial_state(initial_environment, requirements))
    current_state |= set(progress_facts)
    trace = []

    if generated_plan is None:
        return {
            "valid": False,
            "trace": trace,
            "final_state": current_state,
            "error": "The generated plan is None."
        }

    try:

        # 1. Verify the Search allocation
        if allocation is not None:

            if not allocation.success:
                raise ValueError(
                    "The Search allocation is not successful."
                )

            # Every resource chosen by Search must be taken by exactly
            # one plan action (the plan adds care actions around them).
            expected = sorted(
                get_allocation_signature(action)
                for action in allocation.actions
                if normalize_action_type(action.action_type) != "defer"
            )

            actual = sorted(
                signature
                for signature in map(get_action_signature, generated_plan)
                if signature[0] in ("assigndoctor", "reservebed", "assignroom")
            )

            if expected != actual:
                raise ValueError(
                    "The plan does not match the allocation "
                    "returned by Search."
                )

        # 2. Execute actions one by one
        for index, action in enumerate(generated_plan, start=1):

            if not action.is_applicable(current_state):

                missing = action.preconditions - current_state

                raise ValueError(
                    f"Step {index}: {action} cannot be executed. "
                    f"Missing preconditions: {sorted(missing)}"
                )

            current_state = action.apply(current_state)

            trace.append({
                "step": index,
                "action": str(action),
                "status": "SUCCESS",
                "state": sorted(current_state)
            })

        # 3. Verify resource conflicts
        validate_resource_conflicts(current_state)

        # 4. Verify that the final state reaches the goal
        validate_goal_state(current_state, allocation)

        return {
            "valid": True,
            "trace": trace,
            "final_state": current_state,
            "error": None
        }

    except (ValueError, AttributeError, TypeError) as error:

        return {
            "valid": False,
            "trace": trace,
            "final_state": current_state,
            "error": str(error)
        }
