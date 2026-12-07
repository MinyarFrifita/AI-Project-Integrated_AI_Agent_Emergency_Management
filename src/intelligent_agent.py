"""
Block 6 (M4): integrated intelligent agent
==========================================
One agent whose AI techniques cooperate; no component decides alone.

    perceive(event)  structured information -> environment + KB facts (Block 1)
    decide()         ML / DL predictions        -> ML_Risk, DL_Risk facts (Block 3)
                     forward chaining + resolution -> needs of each patient (Block 2)
                     UCS and A* on the needs       -> resource allocation (Block 4)
                     STRIPS planner + validation   -> ordered action plan (Block 5)
                     -> versioned Decision + trace of every step

Educational simulation only: no real diagnosis or treatment, no LLM.

Event format (guide 2.1):
    {"tick": 1, "type": "NEW_PATIENT", "patient": {...}}
    {"tick": 1, "type": "RESOURCE_UNAVAILABLE", "resource_id": "ICU1"}
    {"tick": 1, "type": "RESOURCE_AVAILABLE",   "resource_id": "ICU1"}
    {"tick": 1, "type": "VITALS_UPDATE", "patient_id": "P2",
     "vitals": {...}, "history": [...]}      (history optional: else the new
                                               measurement is appended)
"""

from __future__ import annotations

import copy
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

_SRC = Path(__file__).resolve().parent
for _p in (str(_SRC.parent), str(_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src.knowledge_base import (  # noqa: E402
    Fact, KnowledgeBase, EnvironmentState, load_environment,
)
from src.reasoning_engine import forward_chain, get_requirements, resolve  # noqa: E402
from search.search_engine import search as search_allocation  # noqa: E402
from planning.planner import plan as make_plan  # noqa: E402
from planning.plan_validator import validate_plan  # noqa: E402


EVENT_TYPES = ("NEW_PATIENT", "RESOURCE_UNAVAILABLE", "RESOURCE_AVAILABLE", "VITALS_UPDATE")

# Conclusions shown in the decision (all derived, never typed by hand)
CONCLUSION_PREDICATES = (
    "LowBloodPressure", "HighRisk", "ModerateRisk", "CriticalRisk",
    "RequiresUrgentEvaluation", "RequiresICU", "NeedsSpecialty",
)


# ---------------------------------------------------------------------------
# Decision
# ---------------------------------------------------------------------------

@dataclass
class Decision:
    """One versioned output of the agent."""
    version: int
    tick: int
    trigger: List[str]
    predictions: Dict[str, Dict[str, Optional[Tuple[str, float]]]] = field(default_factory=dict)
    learned_facts: List[str] = field(default_factory=list)
    conclusions: Dict[str, List[str]] = field(default_factory=dict)
    proofs: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    requirements: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    allocation: Dict[str, Dict[str, str]] = field(default_factory=dict)
    deferred: List[Tuple[str, str]] = field(default_factory=list)
    compromises: List[str] = field(default_factory=list)
    search_stats: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    plan: List[str] = field(default_factory=list)
    plan_valid: bool = False
    status: str = "OK"
    error: Optional[str] = None

    # objects kept for the execution step (not serialised)
    search_result: Any = None
    plan_actions: List[Any] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        out = {k: v for k, v in self.__dict__.items()
               if k not in ("search_result", "plan_actions")}
        return json.loads(json.dumps(out, default=str))

    def summary(self) -> str:
        lines = [f"Decision v{self.version} (tick {self.tick}) - {self.status}"
                 f" - trigger: {', '.join(self.trigger)}"]
        for pid in sorted(self.requirements):
            res = self.allocation.get(pid, {})
            got = ", ".join(f"{k}={v}" for k, v in sorted(res.items())) or "nothing yet"
            lines.append(f"  {pid} [{self.requirements[pid].get('risk_level')}] -> {got}")
        for item in self.compromises:
            lines.append(f"  ! {item}")
        if self.plan:
            lines.append("  plan: " + " -> ".join(self.plan))
        if self.error:
            lines.append(f"  error: {self.error}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Real predictor (M2), loaded lazily because torch is heavy
# ---------------------------------------------------------------------------

class M2Predictor:
    """Wraps the trained models of M2 (src/ml_model.py, src/dl_model.py)."""

    def __init__(self) -> None:
        import warnings
        warnings.filterwarnings("ignore")
        from src.ml_model import predict_ml
        from src.dl_model import predict_dl
        self._ml, self._dl = predict_ml, predict_dl

    def predict_ml(self, features):
        return self._ml(features)

    def predict_dl(self, history):
        return self._dl(history) if history else None


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class Agent:
    """Integrated emergency-management agent (perceive -> decide)."""

    def __init__(
        self,
        environment: Any,
        predictor: Any = None,
        searcher: Callable = search_allocation,
        planner: Callable = make_plan,
        algo: str = "astar",
        compare_algorithms: bool = True,
        verbose: bool = False,
    ) -> None:
        """
        environment: dict / JSON string / path, either the environment itself
            (patients, doctors, beds, rooms) or a scenario with an
            "environment" key.
        predictor: object with predict_ml / predict_dl (default: trained M2 models).
        """
        data = self._read_json(environment)
        data = data.get("environment", data)

        self.raw_patients: Dict[str, Dict[str, Any]] = {}
        for p in data.get("patients", []):
            self.raw_patients[self._pid(p)] = copy.deepcopy(p)

        self.env, self.kb = load_environment(data)
        self.predictor = predictor if predictor is not None else M2Predictor()
        self.searcher = searcher
        self.planner = planner
        self.algo = algo
        self.compare_algorithms = compare_algorithms
        self.verbose = verbose

        self.tick = 0
        self.version = 0
        self.trace: List[Dict[str, Any]] = []
        self.decisions: List[Decision] = []
        self.predictions: Dict[str, Dict[str, Optional[Tuple[str, float]]]] = {}
        self.stale_patients: Set[str] = set(self.raw_patients)   # need ML/DL
        self.pending_changes: List[str] = ["initial information"]
        # STRIPS facts reached by executed actions (filled by the execution step)
        self.progress_facts: Set[str] = set()

        self._log("Interface", f"environment loaded: {self.env}", {"facts": len(self.kb)})

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _read_json(source: Any) -> Dict[str, Any]:
        if isinstance(source, dict):
            return copy.deepcopy(source)
        if isinstance(source, str) and source.strip().startswith("{"):
            return json.loads(source)
        with open(source, "r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def _pid(patient: Dict[str, Any]) -> str:
        pid = patient.get("id", patient.get("patient_id"))
        if not pid:
            raise ValueError("patient without an 'id'")
        return pid

    def _log(self, component: str, message: str, data: Any = None) -> None:
        entry = {"tick": self.tick, "version": self.version + 1,
                 "component": component, "message": message}
        if data is not None:
            entry["data"] = data
        self.trace.append(entry)
        if self.verbose:
            print(f"[t={self.tick}] {component:<10} {message}")

    @property
    def current_decision(self) -> Optional[Decision]:
        return self.decisions[-1] if self.decisions else None

    # ------------------------------------------------------------------
    # Block 1 / 6: perceive
    # ------------------------------------------------------------------

    def perceive(self, event: Dict[str, Any]) -> List[str]:
        """Apply one event to the environment and the KB; return the changes."""
        etype = str(event.get("type", "")).upper()
        if etype not in EVENT_TYPES:
            raise ValueError(f"unknown event type {etype!r}; expected one of {EVENT_TYPES}")
        self.tick = max(self.tick, int(event.get("tick", self.tick)))

        if etype == "NEW_PATIENT":
            changes = self._new_patient(event["patient"])
        elif etype == "RESOURCE_UNAVAILABLE":
            changes = self._set_availability(event["resource_id"], False, event.get("reason"))
        elif etype == "RESOURCE_AVAILABLE":
            changes = self._set_availability(event["resource_id"], True, event.get("reason"))
        else:
            changes = self._vitals_update(event)

        self.pending_changes.extend(changes)
        for change in changes:
            self._log("Interface", change, {"event": event})
        return changes

    def _new_patient(self, patient: Dict[str, Any]) -> List[str]:
        pid = self._pid(patient)
        if pid in self.env.patients:
            raise ValueError(f"patient {pid} already exists")
        patient = copy.deepcopy(patient)
        patient.setdefault("arrival_time", self.tick)
        self.raw_patients[pid] = patient
        load_environment({"patients": [patient]}, env=self.env, kb=self.kb)
        self.stale_patients.add(pid)
        return [f"NEW_PATIENT {pid} added ({len(self.kb.query(arg0=pid))} facts)"]

    def _set_availability(self, resource_id: str, available: bool,
                          reason: Optional[str]) -> List[str]:
        if not (self.env.mark_available(resource_id) if available
                else self.env.mark_unavailable(resource_id)):
            raise ValueError(f"unknown resource {resource_id}")
        changes = []
        if not available:
            # A resource that disappears is taken back from its patient
            for mapping in (self.env.patient_bed_assignments,
                            self.env.patient_doctor_assignments,
                            self.env.patient_room_assignments):
                for pid, rid in list(mapping.items()):
                    if rid == resource_id:
                        del mapping[pid]
                        patient = self.env.patients[pid]
                        if patient.assigned_bed == rid:
                            patient.assigned_bed = None
                        if patient.assigned_doctor == rid:
                            patient.assigned_doctor = None
                        changes.append(f"{resource_id} withdrawn from {pid}")
        # KB: replace the availability facts of this resource
        self.kb.retract("Available", arg0=resource_id)
        self.kb.retract("Unavailable", arg0=resource_id)
        self.kb.retract("Occupied", arg0=resource_id)
        self.kb.add_fact(Fact("Available" if available else "Unavailable", resource_id),
                         source="user")
        state = "AVAILABLE" if available else "UNAVAILABLE"
        why = f" ({reason})" if reason else ""
        return [f"RESOURCE_{state} {resource_id}{why}"] + changes

    def _vitals_update(self, event: Dict[str, Any]) -> List[str]:
        pid = event["patient_id"]
        if pid not in self.env.patients:
            raise ValueError(f"unknown patient {pid}")
        raw = self.raw_patients.setdefault(pid, {"id": pid})
        vitals = dict(raw.get("vitals", {}))
        vitals.update(event.get("vitals", {}))
        raw["vitals"] = vitals
        if event.get("history"):
            raw["history"] = copy.deepcopy(event["history"])
        else:
            history = list(raw.get("history", []))
            history.append({"t": (history[-1]["t"] + 1) if history else 1,
                            "heart_rate": vitals.get("heart_rate"),
                            "systolic_bp": vitals.get("systolic_bp"),
                            "spo2": vitals.get("spo2")})
            raw["history"] = history[-5:]
        if "symptoms" in event:
            raw["symptoms"] = list(event["symptoms"])

        patient = self.env.patients[pid]
        patient.heart_rate = vitals.get("heart_rate", patient.heart_rate)
        if "systolic_bp" in vitals:
            patient.blood_pressure_systolic = vitals["systolic_bp"]
        patient.oxygen_saturation = vitals.get("spo2", patient.oxygen_saturation)
        patient.temperature = vitals.get("temperature", patient.temperature)
        patient.respiratory_rate = vitals.get("resp_rate", patient.respiratory_rate)
        if "symptoms" in event:
            patient.symptoms = list(event["symptoms"])

        # KB: the user facts of this patient are regenerated from the new values
        for fact, source in self.kb.get_facts_with_sources():
            if source == "user" and fact.args and fact.args[0] == pid:
                self.kb.remove_fact(fact)
        self.kb.add_entity(patient)
        self.stale_patients.add(pid)
        return [f"VITALS_UPDATE {pid}: " +
                ", ".join(f"{k}={v}" for k, v in event.get("vitals", {}).items())]

    # ------------------------------------------------------------------
    # Blocks 3 -> 5: decide
    # ------------------------------------------------------------------

    def decide(self) -> Decision:
        """Run the whole chain on the current state and return a new decision."""
        decision = Decision(version=self.version + 1, tick=self.tick,
                            trigger=list(self.pending_changes) or ["re-evaluation"])

        # ---- Block 3: ML / DL (only patients whose data changed) ---------
        self._predict(decision)

        # ---- Block 2: reasoning -----------------------------------------
        self.kb.retract_by_source("rule")          # recomputed from scratch
        _, steps = forward_chain(self.kb)
        for step in steps:
            self._log("Reasoning", f"{step.rule_name}: {step.derived_fact}")
        for fact, source in self.kb.get_facts_with_sources():
            if source == "rule" and fact.predicate in CONCLUSION_PREDICATES:
                decision.conclusions.setdefault(str(fact.args[0]), []).append(str(fact))
        decision.requirements = get_requirements(self.kb)
        for pid, req in decision.requirements.items():
            if req.get("icu"):
                proof = resolve(self.kb, f"RequiresICU({pid})")
                decision.proofs[f"RequiresICU({pid})"] = {
                    "proved": proof.proved, "steps": len(proof.trace),
                    "trace": [str(s) for s in proof.trace]}
                self._log("Reasoning", f"resolution RequiresICU({pid})? -> {proof.proved}",
                          {"steps": len(proof.trace)})
        self._log("Reasoning", "requirements sent to search", decision.requirements)

        # ---- Block 4: search --------------------------------------------
        scores = self._critical_scores()
        try:
            result = self._search(decision, scores)
        except Exception as exc:  # a broken component must not crash the agent
            return self._fail(decision, "SEARCH_ERROR", repr(exc))
        if not result.success:
            return self._fail(decision, "NO_ALLOCATION", "no valid allocation found")
        decision.search_result = result
        decision.allocation = result.assignments()
        decision.deferred = list(result.deferred)
        decision.compromises = self._compromises(result)
        self._log("Search", f"{result.algorithm}: allocation chosen (cost {result.total_cost:.2f})",
                  {"allocation": decision.allocation, "deferred": decision.deferred})

        # ---- Block 5: planning + validation -----------------------------
        try:
            actions = self.planner(self.env, result, decision.requirements,
                                   progress_facts=self.progress_facts)
        except Exception as exc:
            return self._fail(decision, "PLAN_FAILED", str(exc))
        check = validate_plan(self.env, actions, result, decision.requirements,
                              progress_facts=self.progress_facts)
        decision.plan_actions = actions
        decision.plan = [str(a) for a in actions]
        decision.plan_valid = bool(check["valid"])
        if not decision.plan_valid:
            return self._fail(decision, "PLAN_INVALID", check["error"])
        self._log("Planning", f"valid plan of {len(actions)} actions", decision.plan)

        return self._commit(decision)

    def _predict(self, decision: Decision) -> None:
        for pid in sorted(self.stale_patients):
            if pid not in self.env.patients:
                continue
            raw = self.raw_patients.get(pid, {"id": pid})
            ml = self.predictor.predict_ml(raw)
            dl = self.predictor.predict_dl(raw.get("history") or [])
            self.predictions[pid] = {"ML": tuple(ml) if ml else None,
                                     "DL": tuple(dl) if dl else None}
            self._log("ML/DL", f"{pid}: ML={ml} DL={dl}")
        self.stale_patients.clear()

        # Learned facts (source ML / DL): exactly one current prediction each
        self.kb.retract_by_source("ML")
        self.kb.retract_by_source("DL")
        for pid, pred in sorted(self.predictions.items()):
            for key in ("ML", "DL"):
                if pred.get(key):
                    label, prob = pred[key]
                    fact = Fact(f"{key}_Risk", pid, label, round(float(prob), 2))
                    self.kb.add_fact(fact, source=key)
                    decision.learned_facts.append(f"[{key}] {fact}")
        decision.predictions = copy.deepcopy(self.predictions)

    def _critical_scores(self) -> Dict[str, float]:
        """Tie-break between critical patients: max learned P(Critical)."""
        scores = {}
        for pid, pred in self.predictions.items():
            values = [p for (label, p) in filter(None, pred.values()) if label == "Critical"]
            scores[pid] = max(values) if values else 0.0
        return scores

    def _search(self, decision: Decision, scores: Dict[str, float]):
        algos = ("ucs", "astar") if self.compare_algorithms else (self.algo,)
        results = {}
        for algo in algos:
            results[algo] = self.searcher(decision.requirements, self.env, algo=algo,
                                          allow_fallback=True, patient_scores=scores)
            r = results[algo]
            decision.search_stats[algo] = {
                "success": r.success, "cost": round(r.total_cost, 2),
                "explored_states": r.explored_states,
                "time_ms": round(r.execution_time * 1000, 3)}
            self._log("Search", f"{algo}: cost={r.total_cost:.2f} "
                                f"explored={r.explored_states}", decision.search_stats[algo])
        return results.get(self.algo, next(iter(results.values())))

    def _compromises(self, result) -> List[str]:
        """Human-readable list of soft constraints the allocation had to relax."""
        out = []
        reqs = result.requirements
        for pid, slot in result.deferred:
            what = "a doctor" if slot == "DOCTOR" else "a bed / room"
            out.append(f"{pid} waits for {what} (no compatible resource free)")
        for action in result.actions:
            req = reqs.get(action.patient_id, {})
            if action.action_type == "ReserveBed":
                bed = self.env.beds.get(action.resource_id)
                if req.get("icu") and bed is not None and bed.bed_type.name != "ICU":
                    out.append(f"{action.patient_id} needs ICU: monitored ER bed "
                               f"{action.resource_id} instead")
            if action.action_type == "AssignDoctor" and req.get("specialist"):
                doctor = self.env.doctors.get(action.resource_id)
                if doctor is not None and doctor.specialty != req["specialist"]:
                    out.append(f"{action.patient_id} needs {req['specialist']}: "
                               f"{doctor.specialty} doctor {action.resource_id} instead")
        return out

    def _fail(self, decision: Decision, status: str, error: str) -> Decision:
        decision.status, decision.error = status, error
        self._log("Agent", f"decision v{decision.version} failed: {status}", error)
        return self._commit(decision)

    def _commit(self, decision: Decision) -> Decision:
        self.version = decision.version
        self.decisions.append(decision)
        self.pending_changes = []
        self._log("Agent", f"decision v{decision.version} ({decision.status})")
        return decision


if __name__ == "__main__":
    scenario = sys.argv[1] if len(sys.argv) > 1 else str(
        _SRC.parent / "data" / "scenarios" / "scenario1_full.json")
    agent = Agent(scenario)
    print(agent.decide().summary())
