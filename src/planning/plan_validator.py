
from planning.planner import build_initial_state


def normalize_action_type(action_type):
    """Normalize action names for comparison."""
    action_type = getattr(action_type, "value", action_type)
    return str(action_type).replace("_", "").lower()


def get_action_signature(action):
    """Return a comparable representation of an action."""
    name = normalize_action_type(action.name)

    if name == "reserveicu":
        name = "reservebed"

    return name, tuple(action.parameters)


def get_allocation_signature(allocation_action):
    """Convert a Search allocation action into a comparable signature."""
    name = normalize_action_type(allocation_action.action_type)

    if name in ("reserveicu", "reservebed"):
        name = "reservebed"

    return name, (
        allocation_action.patient_id,
        allocation_action.resource_id
    )


def validate_plan(initial_environment, generated_plan, allocation=None):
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

    current_state = build_initial_state(initial_environment)

    # Keep the initial state unchanged
    current_state = set(current_state)

    trace = []

    if generated_plan is None:
        return {
            "valid": False,
            "trace": trace,
            "final_state": current_state,
            "error": "The generated plan is None."
        }

    try:
        # Verify that the plan contains all Search decisions
        if allocation is not None:

            if not allocation.success:
                raise ValueError(
                    "The Search allocation is not successful."
                )

            expected = [
                get_allocation_signature(action)
                for action in allocation.actions
            ]

            actual = [
                get_action_signature(action)
                for action in generated_plan
            ]

            if expected != actual:
                raise ValueError(
                    "The plan does not match the allocation "
                    "returned by Search."
                )

        # Execute actions one by one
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

        # Check that no doctor is assigned to multiple patients
        doctor_assignments = [
            fact for fact in current_state
            if fact.startswith("DoctorAssigned(")
        ]

        if len(doctor_assignments) != len({
            fact.split(",")[1].rstrip(")")
            for fact in doctor_assignments
        }):
            raise ValueError(
                "A doctor has been assigned to multiple patients."
            )

        # Check that no bed is reserved for multiple patients
        bed_assignments = [
            fact for fact in current_state
            if fact.startswith("BedReserved(")
        ]

        if len(bed_assignments) != len({
            fact.split(",")[1].rstrip(")")
            for fact in bed_assignments
        }):
            raise ValueError(
                "A bed has been reserved for multiple patients."
            )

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
