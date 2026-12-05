
from planning.planning_action import PlanningAction

state = {
    "PatientWaiting(P1)",
    "DoctorAvailable(D1)"
}

action = PlanningAction(
    name="AssignDoctor",
    parameters=("P1", "D1"),
    preconditions=frozenset({
        "PatientWaiting(P1)",
        "DoctorAvailable(D1)"
    }),
    add_effects=frozenset({
        "DoctorAssigned(P1,D1)",
        "PatientUnderTreatment(P1)"
    }),
    delete_effects=frozenset({
        "PatientWaiting(P1)",
        "DoctorAvailable(D1)"
    })
)

print("Action applicable:", action.is_applicable(state))

new_state = action.apply(state)

print("New state:")
for fact in sorted(new_state):
    print("-", fact)
