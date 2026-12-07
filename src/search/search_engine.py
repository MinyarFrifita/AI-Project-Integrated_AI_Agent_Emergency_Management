
"""
Block 4: Search and Intelligent Resource Allocation

Implements:
    - Uniform Cost Search (UCS)
    - A* Search
    - Search performance comparison
    - Resource allocation integration

Dependencies:
    - knowledge_base.py
    - reasoning_engine.py
    - search_node.py
    - search_problem.py
"""

from __future__ import annotations

import heapq
import time

from dataclasses import dataclass, field
from statistics import median
from typing import List, Optional, Tuple, Dict, Any


# ============================================================
# 1. IMPORTS
# ============================================================

try:
    from .search_node import SearchNode, AllocationAction
    from .search_problem import ResourceAllocationProblem

    from knowledge_base import (
        EnvironmentState,
        create_sample_scenario,
    )

except ImportError:
    from search.search_node import SearchNode, AllocationAction
    from search.search_problem import ResourceAllocationProblem

    from src.knowledge_base import (
        EnvironmentState,
        create_sample_scenario,
    )


# ============================================================
# 2. SEARCH RESULT
# ============================================================

@dataclass
class SearchResult:
    """Stores the result of a search algorithm."""

    algorithm: str
    success: bool

    actions: List[AllocationAction] = field(
        default_factory=list
    )

    final_environment: Optional[EnvironmentState] = None

    total_cost: float = 0.0
    explored_states: int = 0
    execution_time: float = 0.0

    # Requirements the allocation answers (from M1) and needs left unmet
    requirements: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    deferred: List[Tuple[str, str]] = field(default_factory=list)

    def assignments(self) -> Dict[str, Dict[str, str]]:
        """patient -> {'doctor': D, 'bed': B, 'room': R} chosen by the search."""
        out: Dict[str, Dict[str, str]] = {}
        for action in self.actions:
            key = {"AssignDoctor": "doctor", "ReserveBed": "bed",
                   "AssignRoom": "room"}.get(action.action_type)
            if key:
                out.setdefault(action.patient_id, {})[key] = action.resource_id
        return out

    def display(self):

        print("\n" + "=" * 60)
        print(f" {self.algorithm} SEARCH RESULT")
        print("=" * 60)

        print(f"Success: {self.success}")

        if self.success:
            print(f"Total cost: {self.total_cost}")

            print("\nAllocation plan:")

            for index, action in enumerate(
                self.actions,
                start=1,
            ):
                print(f"{index}. {action}")

        else:
            print("Total cost: N/A")
            print("\nNo valid allocation found.")

        print(f"Explored states: {self.explored_states}")

        print(
            f"Execution time: "
            f"{self.execution_time:.6f} seconds"
        )

        print("=" * 60)


# ============================================================
# 3. STATE IDENTIFICATION
# ============================================================

def get_state_key(environment: EnvironmentState) -> Tuple:
    """
    Returns a unique representation of the allocation state.

    Two states are considered identical if they have
    the same doctor and bed assignments.
    """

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

    room_assignments = tuple(
        sorted(getattr(environment, "patient_room_assignments", {}).items())
    )

    deferred = tuple(
        sorted(getattr(environment, "deferred_requirements", ()))
    )

    return doctor_assignments, bed_assignments, room_assignments, deferred


def _finish(result: SearchResult, problem: ResourceAllocationProblem) -> SearchResult:
    """Attach the requirements and the deferred needs to a result."""
    result.requirements = problem.requirements
    if result.final_environment is not None:
        result.deferred = sorted(
            getattr(result.final_environment, "deferred_requirements", ())
        )
    return result


# ============================================================
# 4. UNIFORM COST SEARCH
# ============================================================

def uniform_cost_search(
    problem: ResourceAllocationProblem,
) -> SearchResult:
    """
    Uniform Cost Search.

    Evaluation function:
        f(n) = g(n)

    Expands the node with the lowest path cost.
    """

    start_time = time.perf_counter()

    initial_environment = (
        problem.initial_environment.clone()
    )

    initial_node = SearchNode(
        environment=initial_environment
    )

    frontier = []
    counter = 0

    heapq.heappush(
        frontier,
        (0.0, counter, initial_node),
    )

    # Best known cost for each state
    best_cost: Dict[Tuple, float] = {
        get_state_key(initial_environment): 0.0
    }

    explored_states = 0

    while frontier:

        current_cost, _, node = heapq.heappop(frontier)

        state_key = get_state_key(node.environment)

        # Ignore outdated entries
        if current_cost > best_cost.get(
            state_key,
            float("inf"),
        ):
            continue

        explored_states += 1

        # Goal test
        if problem.goal_test(node.environment):

            elapsed = time.perf_counter() - start_time

            return _finish(SearchResult(
                algorithm="Uniform Cost Search",
                success=True,
                actions=node.get_solution_path(),
                final_environment=node.environment,
                total_cost=node.path_cost,
                explored_states=explored_states,
                execution_time=elapsed,
            ), problem)

        # Expand current node
        for action in problem.get_actions(node.environment):

            new_environment = problem.result(
                node.environment,
                action,
            )

            if new_environment is None:
                continue

            new_cost = (
                node.path_cost
                + problem.action_cost(action, node.environment)
            )

            new_key = get_state_key(new_environment)

            # Keep only better paths
            if new_cost >= best_cost.get(
                new_key,
                float("inf"),
            ):
                continue

            best_cost[new_key] = new_cost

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
                (new_cost, counter, child),
            )

    elapsed = time.perf_counter() - start_time

    return _finish(SearchResult(
        algorithm="Uniform Cost Search",
        success=False,
        explored_states=explored_states,
        execution_time=elapsed,
    ), problem)


# ============================================================
# 5. A* SEARCH
# ============================================================

def a_star_search(
    problem: ResourceAllocationProblem,
) -> SearchResult:
    """
    A* Search.

    Evaluation function:
        f(n) = g(n) + h(n)

    g(n): Cost from the initial state.
    h(n): Estimated remaining allocation cost.
    """

    start_time = time.perf_counter()

    initial_environment = (
        problem.initial_environment.clone()
    )

    initial_node = SearchNode(
        environment=initial_environment
    )

    initial_h = problem.heuristic(
        initial_environment
    )

    frontier = []
    counter = 0

    heapq.heappush(
        frontier,
        (
            initial_h,
            initial_h,
            counter,
            initial_node,
        ),
    )

    best_cost: Dict[Tuple, float] = {
        get_state_key(initial_environment): 0.0
    }

    explored_states = 0

    while frontier:

        (
            estimated_total_cost,
            heuristic_cost,
            _,
            node,
        ) = heapq.heappop(frontier)

        state_key = get_state_key(node.environment)

        current_cost = node.path_cost

        # Ignore outdated entries
        if current_cost > best_cost.get(
            state_key,
            float("inf"),
        ):
            continue

        explored_states += 1

        # Goal test
        if problem.goal_test(node.environment):

            elapsed = time.perf_counter() - start_time

            return _finish(SearchResult(
                algorithm="A* Search",
                success=True,
                actions=node.get_solution_path(),
                final_environment=node.environment,
                total_cost=node.path_cost,
                explored_states=explored_states,
                execution_time=elapsed,
            ), problem)

        # Expand current node
        for action in problem.get_actions(node.environment):

            new_environment = problem.result(
                node.environment,
                action,
            )

            if new_environment is None:
                continue

            new_cost = (
                node.path_cost
                + problem.action_cost(action, node.environment)
            )

            new_key = get_state_key(new_environment)

            if new_cost >= best_cost.get(
                new_key,
                float("inf"),
            ):
                continue

            best_cost[new_key] = new_cost

            heuristic = problem.heuristic(
                new_environment
            )

            estimated_cost = new_cost + heuristic

            child = SearchNode(
                environment=new_environment,
                parent=node,
                action=action,
                path_cost=new_cost,
                depth=node.depth + 1,
            )

            counter += 1

            # Tie-break using lower heuristic value
            heapq.heappush(
                frontier,
                (
                    estimated_cost,
                    heuristic,
                    counter,
                    child,
                ),
            )

    elapsed = time.perf_counter() - start_time

    return _finish(SearchResult(
        algorithm="A* Search",
        success=False,
        explored_states=explored_states,
        execution_time=elapsed,
    ), problem)


# ============================================================
# 6. ALGORITHM COMPARISON
# ============================================================

def compare_search_algorithms(
    problem: ResourceAllocationProblem,
):
    """Runs UCS and A* once and compares their results."""

    print("\nRunning Uniform Cost Search...")

    ucs_result = uniform_cost_search(problem)

    print("Running A* Search...")

    astar_result = a_star_search(problem)

    ucs_result.display()
    astar_result.display()

    print("\n" + "=" * 65)
    print(" ALGORITHM COMPARISON")
    print("=" * 65)

    print(
        f"{'Metric':<25}"
        f"{'UCS':<20}"
        f"{'A*':<20}"
    )

    print("-" * 65)

    print(
        f"{'Success':<25}"
        f"{str(ucs_result.success):<20}"
        f"{str(astar_result.success):<20}"
    )

    print(
        f"{'Execution time (s)':<25}"
        f"{ucs_result.execution_time:<20.6f}"
        f"{astar_result.execution_time:<20.6f}"
    )

    print(
        f"{'Explored states':<25}"
        f"{ucs_result.explored_states:<20}"
        f"{astar_result.explored_states:<20}"
    )

    ucs_cost = (
        f"{ucs_result.total_cost:.2f}"
        if ucs_result.success else "N/A"
    )

    astar_cost = (
        f"{astar_result.total_cost:.2f}"
        if astar_result.success else "N/A"
    )

    print(
        f"{'Solution cost':<25}"
        f"{ucs_cost:<20}"
        f"{astar_cost:<20}"
    )

    print("=" * 65)

    return ucs_result, astar_result


# ============================================================
# 7. PERFORMANCE BENCHMARK
# ============================================================

def benchmark_search_algorithms(
    problem: ResourceAllocationProblem,
    repetitions: int = 20,
):
    """
    Compares UCS and A* over multiple executions.

    Reports:
        - Success
        - Median execution time
        - Explored states
        - Solution cost
    """

    if repetitions < 1:
        raise ValueError(
            "Repetitions must be at least 1."
        )

    ucs_results = []
    astar_results = []

    for _ in range(repetitions):

        ucs_results.append(
            uniform_cost_search(problem)
        )

        astar_results.append(
            a_star_search(problem)
        )

    ucs_time = median(
        result.execution_time
        for result in ucs_results
    )

    astar_time = median(
        result.execution_time
        for result in astar_results
    )

    ucs = ucs_results[-1]
    astar = astar_results[-1]

    print("\n" + "=" * 75)
    print(" EXPERIMENTAL UCS vs A* COMPARISON")
    print("=" * 75)

    print(f"Number of repetitions: {repetitions}")

    print(
        f"\n{'Metric':<30}"
        f"{'UCS':<20}"
        f"{'A*':<20}"
    )

    print("-" * 70)

    print(
        f"{'Success':<30}"
        f"{str(ucs.success):<20}"
        f"{str(astar.success):<20}"
    )

    print(
        f"{'Median execution time (s)':<30}"
        f"{ucs_time:<20.6f}"
        f"{astar_time:<20.6f}"
    )

    print(
        f"{'Explored states':<30}"
        f"{ucs.explored_states:<20}"
        f"{astar.explored_states:<20}"
    )

    ucs_cost = (
        f"{ucs.total_cost:.2f}"
        if ucs.success else "N/A"
    )

    astar_cost = (
        f"{astar.total_cost:.2f}"
        if astar.success else "N/A"
    )

    print(
        f"{'Solution cost':<30}"
        f"{ucs_cost:<20}"
        f"{astar_cost:<20}"
    )

    print("=" * 75)

    return {
        "UCS": {
            "success": ucs.success,
            "median_time": ucs_time,
            "explored_states": ucs.explored_states,
            "solution_cost": (
                ucs.total_cost if ucs.success else None
            ),
        },
        "A*": {
            "success": astar.success,
            "median_time": astar_time,
            "explored_states": astar.explored_states,
            "solution_cost": (
                astar.total_cost if astar.success else None
            ),
        },
    }


# ============================================================
# 8. MAIN INTEGRATION FUNCTION
# ============================================================

def search(
    requirements: Dict[str, Dict[str, Any]],
    environment: EnvironmentState,
    algo: str = "astar",
    allow_fallback: bool = True,
    patient_scores: Optional[Dict[str, float]] = None,
) -> SearchResult:
    """
    Team contract (guide 2.2): search(requirements, resources, algo).

    *requirements* come from M1's get_requirements(kb); *environment* holds the
    resources and the assignments already made. Returns a SearchResult with the
    allocation, its cost, the explored states and the run time.
    """
    problem = ResourceAllocationProblem(
        environment,
        None,
        requirements=requirements,
        allow_fallback=allow_fallback,
        patient_scores=patient_scores,
    )
    algo = algo.lower()
    if algo == "ucs":
        return uniform_cost_search(problem)
    if algo in ("astar", "a*"):
        return a_star_search(problem)
    raise ValueError("Unknown algorithm. Choose 'ucs' or 'astar'.")


def allocate_resources(
    environment: EnvironmentState,
    knowledge_base: Any,
    algorithm: str = "astar",
    requirements: Optional[Dict[str, Dict[str, Any]]] = None,
    allow_fallback: bool = False,
    patient_scores: Optional[Dict[str, float]] = None,
    verbose: bool = True,
) -> SearchResult:
    """
    Main integration function for Block 4.

    Supported algorithms:
        - ucs
        - astar
        - compare
    """

    problem = ResourceAllocationProblem(
        environment,
        knowledge_base,
        requirements=requirements,
        allow_fallback=allow_fallback,
        patient_scores=patient_scores,
    )

    algorithm = algorithm.lower()

    if algorithm == "ucs":

        result = uniform_cost_search(problem)

    elif algorithm == "astar":

        result = a_star_search(problem)

    elif algorithm == "compare":

        _, result = compare_search_algorithms(problem)

    else:

        raise ValueError(
            "Unknown algorithm. "
            "Choose 'ucs', 'astar', or 'compare'."
        )

    if algorithm != "compare" and verbose:
        result.display()

    return result


# ============================================================
# 9. DEMONSTRATION
# ============================================================

if __name__ == "__main__":

    # Load sample hospital scenario
    environment, kb = create_sample_scenario()

    print("\nInitial hospital scenario loaded.")

    print(f"Patients: {len(environment.patients)}")
    print(f"Doctors: {len(environment.doctors)}")
    print(f"Beds: {len(environment.beds)}")

    # Display doctors
    print("\n========== DOCTORS ==========")

    for doctor in environment.doctors.values():
        print(doctor)

    # Display beds
    print("\n========== BEDS ==========")

    for bed in environment.beds.values():
        print(bed)

    # Display inferred requirements
    try:
        from reasoning_engine import get_requirements
    except ImportError:
        from src.reasoning_engine import get_requirements

    requirements = get_requirements(kb)

    print("\nInferred patient requirements:")

    for patient_id, req in requirements.items():

        print(f"\n{patient_id}:")

        for key, value in req.items():
            print(f"  {key}: {value}")

    # Create search problem
    problem = ResourceAllocationProblem(
        environment,
        kb,
    )

    # Run benchmark
    benchmark_search_algorithms(
        problem,
        repetitions=20,
    )
