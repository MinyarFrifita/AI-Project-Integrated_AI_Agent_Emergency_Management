
from knowledge_base import create_sample_scenario, Doctor
from src.search.search_engine import ResourceAllocationProblem

env, kb = create_sample_scenario()

# Add a surgeon for patient P3
surgeon = Doctor(
    doctor_id="D3",
    name="Dr. Test Surgery",
    specialty="Surgery",
    available=True
)

env.add_doctor(surgeon)

problem = ResourceAllocationProblem(env, kb)

print("\n========== PATIENT REQUIREMENTS ==========")

for pid, req in problem.requirements.items():
    print(f"\nPatient: {pid}")
    print("Requirements:", req)
    print("Available doctors:", [
        d.doctor_id
        for d in problem.get_available_doctors(env, pid)
    ])
    print("Available beds:", [
        b.bed_id
        for b in problem.get_available_beds(env, pid)
    ])

print("\n========== AVAILABLE RESOURCES ==========")

for doctor in env.doctors.values():
    print(doctor.doctor_id, doctor.specialty, doctor.available)

print("\n========== INITIAL ACTIONS ==========")

for action in problem.get_actions(env):
    print(action)

print("\n========== SEARCH RESULTS ==========")

from src.search.search_engine import uniform_cost_search, a_star_search

ucs = uniform_cost_search(problem)
astar = a_star_search(problem)

ucs.display()
astar.display()
