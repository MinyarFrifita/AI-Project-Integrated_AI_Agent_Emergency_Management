"""
M4 - Fake modules (mocks) for integration
=========================================
Same signatures as the real modules (guide 2.2), simple deterministic
behaviour. They let the agent loop run and be tested without torch /
scikit-learn and without the full search, and they make unit tests fast.

    MockPredictor.predict_ml(features) -> (label, prob)
    MockPredictor.predict_dl(history)  -> (label, prob)
    mock_search(requirements, environment, algo=...) -> SearchResult (greedy)
    mock_plan(environment, allocation, requirements=None) -> [PlanningAction]

Usage:  Agent(scenario, predictor=MockPredictor(), searcher=mock_search,
              planner=mock_plan)
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from planning.planner import convert_allocation_action
from search.search_engine import SearchResult
from search.search_node import AllocationAction


def _vital(patient: Dict[str, Any], key: str, default: float) -> float:
    vitals = patient.get("vitals", {})
    return float(vitals.get(key, patient.get(key, default)))


class MockPredictor:
    """Threshold-based stand-in for the trained ML / DL models."""

    def predict_ml(self, features: Dict[str, Any]) -> Tuple[str, float]:
        abnormal = sum([
            _vital(features, "spo2", 98) < 90,
            _vital(features, "systolic_bp", 120) < 90,
            _vital(features, "heart_rate", 80) > 120,
            _vital(features, "resp_rate", 16) > 24,
            _vital(features, "temperature", 37) >= 38.0,
        ])
        if abnormal >= 3:
            return "Critical", 0.90
        if abnormal == 2:
            return "High", 0.85
        if abnormal == 1:
            return "Medium", 0.75
        return "Low", 0.90

    def predict_dl(self, history: Sequence[Dict[str, Any]]) -> Optional[Tuple[str, float]]:
        if not history:
            return None
        first, last = history[0], history[-1]
        spo2_drop = float(first.get("spo2", 98)) - float(last.get("spo2", 98))
        bp_drop = float(first.get("systolic_bp", 120)) - float(last.get("systolic_bp", 120))
        hr_rise = float(last.get("heart_rate", 80)) - float(first.get("heart_rate", 80))
        worsening = sum([spo2_drop >= 5, bp_drop >= 20, hr_rise >= 20])
        if worsening >= 2:
            return "Critical", 0.91
        if worsening == 1:
            return "High", 0.80
        return "Low", 0.85


def mock_search(requirements: Dict[str, Dict[str, Any]], environment, algo: str = "greedy",
                allow_fallback: bool = True, patient_scores=None) -> SearchResult:
    """Greedy allocation: most urgent patient first, first free compatible resource."""
    start = time.perf_counter()
    free_doctors = {d.doctor_id: d for d in environment.doctors.values() if d.available}
    free_beds = {b.bed_id: b for b in environment.beds.values() if b.available}
    free_rooms = [r.room_id for r in getattr(environment, "rooms", {}).values() if r.available]
    actions: List[AllocationAction] = []

    for pid in sorted(requirements, key=lambda p: (requirements[p].get("priority", 4), p)):
        if pid not in environment.patients:
            continue
        req = requirements[pid]
        if pid not in environment.patient_doctor_assignments:
            wanted = req.get("specialist")
            match = next((d for d in sorted(free_doctors)
                          if not wanted or free_doctors[d].specialty == wanted), None)
            match = match or next(iter(sorted(free_doctors)), None)
            if match:
                actions.append(AllocationAction("AssignDoctor", pid, match))
                free_doctors.pop(match)
        if pid in environment.patient_bed_assignments:
            continue
        kind = "ICU" if req.get("icu") else "EMERGENCY" if req.get("er_bed") else None
        if kind:
            bed = next((b for b in sorted(free_beds) if free_beds[b].bed_type.name == kind), None)
            bed = bed or next((b for b in sorted(free_beds)
                               if free_beds[b].bed_type.name == "EMERGENCY"), None)
            if bed:
                actions.append(AllocationAction("ReserveBed", pid, bed))
                free_beds.pop(bed)
        elif free_rooms:
            actions.append(AllocationAction("AssignRoom", pid, free_rooms.pop(0)))

    return SearchResult(
        algorithm="Mock greedy", success=True, actions=actions,
        final_environment=environment.clone(), total_cost=float(len(actions)),
        explored_states=len(actions), execution_time=time.perf_counter() - start,
        requirements=requirements,
    )


def mock_plan(environment, allocation, requirements=None, progress_facts=()):
    """One STRIPS resource action per allocation step, in allocation order."""
    return [convert_allocation_action(a, environment) for a in allocation.actions
            if a.action_type != "Defer"]
