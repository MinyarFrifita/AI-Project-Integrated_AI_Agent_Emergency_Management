
"""
Block 4: Search and Intelligent Resource Allocation
===================================================

Implements:
    - Search state representation
    - Resource allocation actions
    - State transitions
    - Goal test and cost function
    - Uniform Cost Search (UCS)
    - A* Search
    - Search performance comparison

Integration:
    - EnvironmentState from knowledge_base.py
    - get_requirements() from reasoning_engine.py
"""

from __future__ import annotations

import heapq
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


# ============================================================
# 1. IMPORTS
# ============================================================

try:
    from src.knowledge_base import (
        EnvironmentState,
        PatientStatus,
        BedType,
    )
    from src.reasoning_engine import get_requirements
except ImportError:
    from knowledge_base import (
        EnvironmentState,
        PatientStatus,
        BedType,
    )
    from reasoning_engine import get_requirements


# ============================================================
# 2. SEARCH ACTION
# ============================================================

@dataclass(frozen=True)
class AllocationAction:
    """Represents a resource allocation action."""

    action_type: str
    patient_id: str
    resource_id: str

    def __str__(self):
        return (
            f"{self.action_type}("
            f"{self.patient_id}, {self.resource_id})"
        )


# ============================================================
# 3. SEARCH NODE
# ============================================================

@dataclass
class SearchNode:
    """A node in the search tree."""

    environment: EnvironmentState
    parent: Optional["SearchNode"] = None
    action: Optional[AllocationAction] = None
    path_cost: float = 0
    depth: int = 0

    def get_solution_path(self) -> List[AllocationAction]:
        """Reconstruct the sequence of actions from the root."""

        actions = []
        node = self

        while node.parent is not None:
            actions.append(node.action)
            node = node.parent

        return list(reversed(actions))


# ============================================================
# 4. SEARCH PROBLEM
# ============================================================

class ResourceAllocationProblem:
    """
    Defines the resource allocation problem.

    Initial state:
        Current hospital environment.

    Actions:
        AssignDoctor(patient, doctor)
        ReserveBed(patient, bed)

    Goal:
        Every patient receives all required resources,
        without resource conflicts.
    """

    def __init__(
        self,
        environment: EnvironmentState,
        knowledge_base: Any,
    ):
        self.initial_environment = environment.clone()

        # Requirements inferred by Block 2
        self.requirements = get_requirements(knowledge_base)

        self.patients = self.initial_environment.patients

        # Patients requiring allocation
        self.patient_ids = sorted(
            self.requirements.keys()
        )

    # --------------------------------------------------------
    # Resource requirement helpers
    # --------------------------------------------------------

    def needs_bed(self, patient_id: str) -> bool:
        req = self.requirements[patient_id]
        return req.get("icu", False) or req.get("er_bed", False)

    def required_bed_type(self, patient_id: str):
        req = self.requirements[patient_id]

        if req.get("icu", False):
            return "ICU"

        if req.get("er_bed", False):
            return "EMERGENCY"

        return None

    def needs_doctor(self, patient_id: str) -> bool:
        return True

    # --------------------------------------------------------
    # Resource availability
    # --------------------------------------------------------

    @staticmethod
    def _is_available(resource: Any) -> bool:
        return bool(
            getattr(resource, "available",
                    getattr(resource, "is_available", False))
        )

    @staticmethod
    def _bed_type_name(bed: Any) -> str:
        value = getattr(bed, "bed_type", None)

        if hasattr(value, "name"):
            return value.name.upper()

        if hasattr(value, "value"):
            return str(value.value).upper()

        return str(value).upper()

    def get_available_doctors(
        self,
        environment: EnvironmentState,
        patient_id: str,
    ) -> List[Any]:

        required_specialty = self.requirements[
            patient_id
        ].get("specialist")

        doctors = []

        for doctor in environment.doctors.values():

            if not self._is_available(doctor):
                continue

            if required_specialty:
                if str(doctor.specialty).lower() != str(
                    required_specialty
                ).lower():
                    continue

            doctors.append(doctor)

        return sorted(
            doctors,
            key=lambda d: d.doctor_id
        )

    def get_available_beds(
        self,
        environment: EnvironmentState,
        patient_id: str,
    ) -> List[Any]:

        required_type = self.required_bed_type(patient_id)

        if required_type is None:
            return []

        beds = []

        for bed in environment.beds.values():

            if not self._is_available(bed):
                continue

            bed_type = self._bed_type_name(bed)

            # Accept both EMERGENCY and ER naming conventions
            if required_type == "EMERGENCY":
                matches = bed_type in ("EMERGENCY", "ER")
            else:
                matches = bed_type == "ICU"

            if matches:
                beds.append(bed)

        return sorted(
            beds,
            key=lambda b: b.bed_id
        )

    # --------------------------------------------------------
    # Current assignments
    # --------------------------------------------------------

    @staticmethod
    def is_doctor_assigned(
        environment: EnvironmentState,
        patient_id: str,
    ) -> bool:

        return patient_id in (
            environment.patient_doctor_assignments
        )

    @staticmethod
    def is_bed_assigned(
        environment: EnvironmentState,
        patient_id: str,
    ) -> bool:

        return patient_id in (
            environment.patient_bed_assignments
        )

    def patient_is_complete(
        self,
        environment: EnvironmentState,
        patient_id: str,
    ) -> bool:

        doctor_ok = (
            not self.needs_doctor(patient_id)
            or self.is_doctor_assigned(environment, patient_id)
        )

        bed_ok = (
            not self.needs_bed(patient_id)
            or self.is_bed_assigned(environment, patient_id)
        )

        return doctor_ok and bed_ok

    # --------------------------------------------------------
    # Goal test
    # --------------------------------------------------------

    def goal_test(
        self,
        environment: EnvironmentState,
    ) -> bool:

        for patient_id in self.patient_ids:

            if not self.patient_complete(
                environment, patient_id
            ):
                return False

        return self.check_no_conflicts(environment)

    def patient_complete(
        self,
        environment: EnvironmentState,
        patient_id: str,
    ) -> bool:
        return self.patient_is_complete(
            environment, patient_id
        )

    def check_no_conflicts(
        self,
        environment: EnvironmentState,
    ) -> bool:

        # A doctor cannot be assigned to multiple patients
        doctor_ids = list(
            environment.patient_doctor_assignments.values()
        )

        if len(doctor_ids) != len(set(doctor_ids)):
            return False

        # A bed cannot be assigned to multiple patients
        bed_ids = list(
            environment.patient_bed_assignments.values()
        )

        if len(bed_ids) != len(set(bed_ids)):
            return False

        return True

    # --------------------------------------------------------
    # Action generation
    # --------------------------------------------------------

    def get_actions(
        self,
        environment: EnvironmentState,
    ) -> List[AllocationAction]:

        actions = []

        for patient_id in self.patient_ids:

            # Assign a doctor if needed
            if not self.is_doctor_assigned(
                environment, patient_id
            ):

                doctors = self.get_available_doctors(
                    environment, patient_id
                )

                for doctor in doctors:
                    actions.append(
                        AllocationAction(
                            "AssignDoctor",
                            patient_id,
                            doctor.doctor_id,
                        )
                    )

            # Reserve a bed if needed
            if (
                self.needs_bed(patient_id)
                and not self.is_bed_assigned(
                    environment, patient_id
                )
            ):

                beds = self.get_available_beds(
                    environment, patient_id
                )

                for bed in beds:
                    actions.append(
                        AllocationAction(
                            "ReserveBed",
                            patient_id,
                            bed.bed_id,
                        )
                    )

        return actions

    # --------------------------------------------------------
    # Transition model
    # --------------------------------------------------------

    def result(
        self,
        environment: EnvironmentState,
        action: AllocationAction,
    ) -> Optional[EnvironmentState]:
        """
        Apply an action to a cloned environment.

        The original environment is never modified.
        """

        new_environment = environment.clone()

        patient_id = action.patient_id

        if patient_id not in new_environment.patients:
            return None

        patient = new_environment.patients[patient_id]

        if action.action_type == "AssignDoctor":

            if self.is_doctor_assigned(
                new_environment, patient_id
            ):
                return None

            doctor = new_environment.doctors.get(
                action.resource_id
            )

            if doctor is None or not self._is_available(doctor):
                return None

            required_specialty = self.requirements[
                patient_id
            ].get("specialist")

            if required_specialty and str(
                doctor.specialty
            ).lower() != str(required_specialty).lower():
                return None

            doctor.available = False

            if patient_id not in doctor.assigned_patients:
                doctor.assigned_patients.append(patient_id)

            patient.assigned_doctor = doctor.doctor_id

            new_environment.patient_doctor_assignments[
                patient_id
            ] = doctor.doctor_id

        elif action.action_type == "ReserveBed":

            if self.is_bed_assigned(
                new_environment, patient_id
            ):
                return None

            bed = new_environment.beds.get(
                action.resource_id
            )

            if bed is None or not self._is_available(bed):
                return None

            required_type = self.required_bed_type(patient_id)
            actual_type = self._bed_type_name(bed)

            if required_type == "ICU" and actual_type != "ICU":
                return None

            if required_type == "EMERGENCY" and actual_type not in (
                "EMERGENCY", "ER"
            ):
                return None

            bed.available = False
            bed.assigned_patient = patient_id

            patient.assigned_bed = bed.bed_id

            new_environment.patient_bed_assignments[
                patient_id
            ] = bed.bed_id

        else:
            return None

        return new_environment

    # --------------------------------------------------------
    # Cost function
    # --------------------------------------------------------

    def action_cost(
        self,
        action: AllocationAction,
    ) -> float:
        """
        Allocation cost.

        Critical patients receive a lower allocation cost.
        Lower priority number means higher priority.
        """

        priority = self.requirements[
            action.patient_id
        ].get("priority", 4)

        priority = max(1, min(int(priority), 4))

        return float(priority)

    # --------------------------------------------------------
    # Heuristic function for A*
    # --------------------------------------------------------

    def heuristic(
        self,
        environment: EnvironmentState,
    ) -> float:
        """
        Estimate the remaining allocation cost.

        Each missing required resource contributes its
        patient's priority to the heuristic.
        """

        estimated_cost = 0.0

        for patient_id in self.patient_ids:

            priority = self.requirements[
                patient_id
            ].get("priority", 4)

            priority = max(1, min(int(priority), 4))

            if not self.is_doctor_assigned(
                environment, patient_id
            ):
                estimated_cost += priority

            if (
                self.needs_bed(patient_id)
                and not self.is_bed_assigned(
                    environment, patient_id
                )
            ):
                estimated_cost += priority

        return estimated_cost


# ============================================================
# 5. SEARCH RESULT
# ============================================================

@dataclass
class SearchResult:
    algorithm: str
    success: bool
    actions: List[AllocationAction] = field(
        default_factory=list
    )
    final_environment: Optional[EnvironmentState] = None
    total_cost: float = 0.0
    explored_states: int = 0
    execution_time: float = 0.0

    def display(self):

        print("\n" + "=" * 60)
        print(f" {self.algorithm} SEARCH RESULT")
        print("=" * 60)

        print(f"Success: {self.success}")
        print(f"Total cost: {self.total_cost}")
        print(f"Explored states: {self.explored_states}")
        print(f"Execution time: {self.execution_time:.6f} seconds")

        if self.success:
            print("\nAllocation plan:")

            for index, action in enumerate(
                self.actions, start=1
            ):
                print(f"{index}. {action}")

        else:
            print("\nNo valid allocation found.")

        print("=" * 60)


# ============================================================
# 6. UNIFORM COST SEARCH
# ============================================================

def uniform_cost_search(
    problem: ResourceAllocationProblem,
) -> SearchResult:
    """
    Uniform Cost Search.

    Evaluation function:
        f(n) = g(n)

    Always expands the node with the lowest path cost.
    """

    start_time = time.perf_counter()

    initial_node = SearchNode(
        environment=problem.initial_environment.clone()
    )

    frontier = []
    counter = 0

    heapq.heappush(
        frontier,
        (0, counter, initial_node)
    )

    explored = set()
    explored_states = 0

    while frontier:

        current_cost, _, node = heapq.heappop(frontier)

        state_key = get_state_key(node.environment)

        if state_key in explored:
            continue

        explored.add(state_key)
        explored_states += 1

        if problem.goal_test(node.environment):

            elapsed = time.perf_counter() - start_time

            return SearchResult(
                algorithm="Uniform Cost Search",
                success=True,
                actions=node.get_solution_path(),
                final_environment=node.environment,
                total_cost=node.path_cost,
                explored_states=explored_states,
                execution_time=elapsed,
            )

        for action in problem.get_actions(node.environment):

            new_environment = problem.result(
                node.environment,
                action
            )

            if new_environment is None:
                continue

            new_cost = (
                node.path_cost + problem.action_cost(action)
            )

            new_key = get_state_key(new_environment)

            if new_key in explored:
                continue

            child = SearchNode(
                environment=new_environment,
                parent=node,
                action=action,
                path_cost=new_cost,
                depth=node.depth + 1,
            )

            counter += 1

            heapq.heappush(
                frontier,
                (new_cost, counter, child)
            )

    elapsed = time.perf_counter() - start_time

    return SearchResult(
        algorithm="Uniform Cost Search",
        success=False,
        explored_states=explored_states,
        execution_time=elapsed,
    )


# ============================================================
# 7. A* SEARCH
# ============================================================

def a_star_search(
    problem: ResourceAllocationProblem,
) -> SearchResult:
    """
    A* Search.

    Evaluation function:
        f(n) = g(n) + h(n)

    g(n): Cost from initial state to current state.
    h(n): Estimated remaining allocation cost.
    """

    start_time = time.perf_counter()

    initial_node = SearchNode(
        environment=problem.initial_environment.clone()
    )

    initial_h = problem.heuristic(
        initial_node.environment
    )

    frontier = []
    counter = 0

    heapq.heappush(
        frontier,
        (initial_h, counter, initial_node)
    )

    explored = set()
    explored_states = 0

    while frontier:

        _, _, node = heapq.heappop(frontier)

        state_key = get_state_key(node.environment)

        if state_key in explored:
            continue

        explored.add(state_key)
        explored_states += 1

        if problem.goal_test(node.environment):

            elapsed = time.perf_counter() - start_time

            return SearchResult(
                algorithm="A* Search",
                success=True,
                actions=node.get_solution_path(),
                final_environment=node.environment,
                total_cost=node.path_cost,
                explored_states=explored_states,
                execution_time=elapsed,
            )

        for action in problem.get_actions(node.environment):

            new_environment = problem.result(
                node.environment,
                action
            )

            if new_environment is None:
                continue

            new_cost = (
                node.path_cost + problem.action_cost(action)
            )

            new_key = get_state_key(new_environment)

            if new_key in explored:
                continue

            child = SearchNode(
                environment=new_environment,
                parent=node,
                action=action,
                path_cost=new_cost,
                depth=node.depth + 1,
            )

            heuristic_cost = problem.heuristic(
                new_environment
            )

            estimated_total_cost = (
                new_cost + heuristic_cost
            )

            counter += 1

            heapq.heappush(
                frontier,
                (estimated_total_cost, counter, child)
            )

    elapsed = time.perf_counter() - start_time

    return SearchResult(
        algorithm="A* Search",
        success=False,
        explored_states=explored_states,
        execution_time=elapsed,
    )


# ============================================================
# 8. STATE IDENTIFICATION
# ============================================================

def get_state_key(
    environment: EnvironmentState,
) -> Tuple:

    doctor_assignments = tuple(
        sorted(
            environment.patient_doctor_assignments.items()
        )
    )

    bed_assignments = tuple(
        sorted(
            environment.patient_bed_assignments.items()
        )
    )

    return doctor_assignments, bed_assignments


# ============================================================
# 9. COMPARISON
# ============================================================

def compare_search_algorithms(
    problem: ResourceAllocationProblem,
) -> Tuple[SearchResult, SearchResult]:

    print("\nRunning Uniform Cost Search...")

    ucs_result = uniform_cost_search(problem)

    print("Running A* Search...")

    astar_result = a_star_search(problem)

    ucs_result.display()
    astar_result.display()

    print("\n" + "=" * 60)
    print(" ALGORITHM COMPARISON")
    print("=" * 60)

    print(
        f"{'Metric':<25}"
        f"{'UCS':<18}"
        f"{'A*':<18}"
    )

    print("-" * 60)

    print(
        f"{'Execution time (s)':<25}"
        f"{ucs_result.execution_time:<18.6f}"
        f"{astar_result.execution_time:<18.6f}"
    )

    print(
        f"{'Explored states':<25}"
        f"{ucs_result.explored_states:<18}"
        f"{astar_result.explored_states:<18}"
    )

    print(
        f"{'Solution cost':<25}"
        f"{ucs_result.total_cost:<18}"
        f"{astar_result.total_cost:<18}"
    )

    print(
        f"{'Success':<25}"
        f"{str(ucs_result.success):<18}"
        f"{str(astar_result.success):<18}"
    )

    print("=" * 60)

    return ucs_result, astar_result


# ============================================================
# 10. MAIN INTEGRATION FUNCTION
# ============================================================

def allocate_resources(
    environment: EnvironmentState,
    knowledge_base: Any,
    algorithm: str = "astar",
) -> SearchResult:
    """
    Main integration function for Block 4.

    Args:
        environment: Current hospital environment.
        knowledge_base: KnowledgeBase from Block 1.
        algorithm: 'ucs', 'astar', or 'compare'.

    Returns:
        SearchResult containing the allocation solution.
    """

    problem = ResourceAllocationProblem(
        environment,
        knowledge_base,
    )

    algorithm = algorithm.lower()

    if algorithm == "ucs":
        result = uniform_cost_search(problem)

    elif algorithm == "astar":
        result = a_star_search(problem)

    elif algorithm == "compare":
        ucs, astar = compare_search_algorithms(problem)

        # Return A* result by default
        return astar

    else:
        raise ValueError(
            "Unknown algorithm. Choose 'ucs', 'astar', or 'compare'."
        )

    result.display()

    return result


# ============================================================
# 11. DEMONSTRATION
# ============================================================

if __name__ == "__main__":

    try:
        from src.knowledge_base import create_sample_scenario
    except ImportError:
        from knowledge_base import create_sample_scenario

    # Load sample hospital scenario
    environment, kb = create_sample_scenario()

    print("\nInitial hospital scenario loaded.")

    print(f"Patients: {len(environment.patients)}")
    print(f"Doctors: {len(environment.doctors)}")
    print(f"Beds: {len(environment.beds)}")

    # Display inferred requirements
    requirements = get_requirements(kb)

    print("\nInferred patient requirements:")

    for patient_id, req in requirements.items():
        print(f"\n{patient_id}:")
        for key, value in req.items():
            print(f"  {key}: {value}")

    # Compare UCS and A*
    problem = ResourceAllocationProblem(
        environment,
        kb,
    )

    compare_search_algorithms(problem)
