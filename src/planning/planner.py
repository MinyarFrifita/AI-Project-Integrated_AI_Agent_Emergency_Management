
from planning.planning_action import PlanningAction



def build_initial_state(environment):
    """
    Convert EnvironmentState into a set of STRIPS facts.
    """

    state = set()

    # Patients
    for patient_id, patient in environment.patients.items():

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

    # Doctors
    for doctor_id, doctor in environment.doctors.items():
        if doctor.available:
            state.add(f"DoctorAvailable({doctor_id})")

    # Beds
    for bed_id, bed in environment.beds.items():
        if bed.available:
            state.add(f"BedAvailable({bed_id})")

    return state


def convert_allocation_action(allocation_action):
    """
    Convert a Block 4 AllocationAction into a STRIPS PlanningAction.
    """

    action_type = allocation_action.action_type

    # Support string values and Enum values
    action_type = getattr(action_type, "value", action_type)
    action_type = str(action_type).replace("_", "").lower()

    patient_id = allocation_action.patient_id
    resource_id = allocation_action.resource_id

    if action_type == "assigndoctor":
        return PlanningAction(
            name="AssignDoctor",
            parameters=(patient_id, resource_id),

            preconditions=frozenset({
                f"PatientExists({patient_id})",
                f"PatientWaiting({patient_id})",
                f"DoctorAvailable({resource_id})"
            }),

            add_effects=frozenset({
                f"DoctorAssigned({patient_id},{resource_id})",
                f"PatientUnderTreatment({patient_id})"
            }),

            delete_effects=frozenset({
                f"PatientWaiting({patient_id})",
                f"DoctorAvailable({resource_id})"
            })
        )

    elif action_type in ("reservebed", "reserveicu"):
        return PlanningAction(
            name="ReserveBed",
            parameters=(patient_id, resource_id),

            preconditions=frozenset({
                f"PatientExists({patient_id})",
                f"BedAvailable({resource_id})"
            }),

            add_effects=frozenset({
                f"BedReserved({patient_id},{resource_id})"
            }),

            delete_effects=frozenset({
                f"BedAvailable({resource_id})"
            })
        )

    else:
        raise ValueError(
            f"Unsupported allocation action: "
            f"{allocation_action.action_type}"
        )


def plan(initial_environment, allocation):
    """
    Generate an ordered STRIPS plan from Block 4's SearchResult.

    Args:
        initial_environment: EnvironmentState before allocation.
        allocation: SearchResult returned by UCS or A*.

    Returns:
        List of PlanningAction objects.
    """

    if allocation is None or not allocation.success:
        raise ValueError(
            "Cannot generate a plan: no valid allocation was found."
        )

    current_state = build_initial_state(initial_environment)
    generated_plan = []

    for allocation_action in allocation.actions:

        planning_action = convert_allocation_action(
            allocation_action
        )

        # Check and simulate the action before adding it
        if not planning_action.is_applicable(current_state):
            missing = (
                planning_action.preconditions - current_state
            )

            raise ValueError(
                f"Cannot generate plan. "
                f"Action {planning_action} has missing preconditions: "
                f"{missing}"
            )

        current_state = planning_action.apply(current_state)
        generated_plan.append(planning_action)

    return generated_plan
