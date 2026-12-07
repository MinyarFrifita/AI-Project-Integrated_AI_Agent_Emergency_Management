"""
Block 6 (M4): integrated intelligent agent
==========================================
One agent whose AI techniques cooperate; no component decides alone.

    perceive(event)  structured information -> environment + KB facts (Block 1)
                     + change detection: the current plan becomes OBSOLETE
    decide()         ML / DL predictions        -> ML_Risk, DL_Risk facts (Block 3)
                     forward chaining + resolution -> needs of each patient (Block 2)
                     UCS and A* on the needs       -> resource allocation (Block 4)
                     STRIPS planner + validation   -> ordered action plan (Block 5)
                     -> versioned Decision + trace of every step
    execute_step()   next plan action, checked against the CURRENT state first
    run_scenario()   tick loop: events -> detection -> new decision -> execution

Dynamic rules
    * Any event makes the running plan obsolete: it is dropped, never continued,
      and a new decision is computed (a new measurement re-runs ML / DL).
    * Before a new search, bed and room reservations whose patient has not been
      transferred yet are reopened, so that two critical patients can compete
      for the ICU: the higher learned Critical probability wins (guide 4.3).
      Doctors already assigned and patients already transferred are kept.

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
from src.reasoning_engine import (  # noqa: E402
    InferenceEngine, forward_chain, get_requirements, resolve,
)
from search.search_engine import search as search_allocation  # noqa: E402
from planning.planner import build_initial_state, plan as make_plan  # noqa: E402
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
    detected: List[str] = field(default_factory=list)        # why v(n-1) became obsolete
    changes: List[str] = field(default_factory=list)         # what changed vs v(n-1)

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
        for item in self.changes:
            lines.append(f"  ~ {item}")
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
        self.predictor = predictor if predictor is not None else M2Predictor()
        self.searcher = searcher
        self.planner = planner
        self.algo = algo
        self.compare_algorithms = compare_algorithms
        self.verbose = verbose
        self._load(self._read_json(environment))

    def _load(self, scenario: Dict[str, Any]) -> None:
        """(Re)initialise the agent from a scenario or a bare environment."""
        self.scenario = scenario
        data = scenario.get("environment", scenario)

        self.raw_patients: Dict[str, Dict[str, Any]] = {}
        for p in data.get("patients", []):
            self.raw_patients[self._pid(p)] = copy.deepcopy(p)

        self.env, self.kb = load_environment(data)

        self.tick = 0
        self.version = 0
        self.trace: List[Dict[str, Any]] = []
        self.decisions: List[Decision] = []
        self.predictions: Dict[str, Dict[str, Optional[Tuple[str, float]]]] = {}
        self.stale_patients: Set[str] = set(self.raw_patients)   # need ML/DL
        self.pending_changes: List[str] = ["initial information"]
        # Execution state
        self.progress_facts: Set[str] = set()   # STRIPS facts reached by executed actions
        self.plan_queue: List[Any] = []         # remaining actions of the current plan
        self.stale_plan: List[Any] = []         # actions of the last obsolete plan
        self.plan_status = "NONE"               # NONE | ACTIVE | OBSOLETE | DONE | FAILED
        self.obsolete_reasons: List[str] = []
        self.executed: List[Dict[str, Any]] = []
        self.timeline: List[Dict[str, Any]] = []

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
            self._event("event", change)
        self._detect_obsolete_plan(changes)
        return changes

    # ------------------------------------------------------------------
    # Change detection
    # ------------------------------------------------------------------

    def current_state(self) -> Set[str]:
        """STRIPS view of the world now: environment + facts reached by execution."""
        reqs = self.current_decision.requirements if self.current_decision else {}
        return build_initial_state(self.env, reqs) | self.progress_facts

    def _detect_obsolete_plan(self, changes: List[str]) -> None:
        """A plan built on outdated information is never continued."""
        if self.plan_status == "ACTIVE":
            actions = self.plan_queue
        elif self.plan_status == "OBSOLETE":      # several events in the same tick
            actions = self.stale_plan
        else:
            return
        reasons = []
        state = self.current_state()
        for action in actions:                    # first broken precondition, if any
            if action.add_effects <= state:
                continue
            if not action.is_applicable(state):
                missing = ", ".join(sorted(action.preconditions - state))
                reasons.append(f"precondition of {action} is now false ({missing})")
                break
            state = action.apply(state)
        reasons += [f"new information: {c}" for c in changes]
        if self.plan_status == "OBSOLETE":
            self.obsolete_reasons.extend(r for r in reasons if r not in self.obsolete_reasons)
            self._log("Detection", "additional reasons", reasons)
            self._event("obsolete", "; ".join(reasons))
            return
        self._mark_obsolete(reasons)

    def _mark_obsolete(self, reasons: List[str]) -> None:
        version = self.current_decision.version if self.current_decision else 0
        self.plan_status = "OBSOLETE"
        self.obsolete_reasons.extend(reasons)
        dropped = [str(a) for a in self.plan_queue]
        self.stale_plan = list(self.plan_queue)
        self.plan_queue = []
        self._log("Detection", f"plan v{version} obsolete, {len(dropped)} actions dropped",
                  {"reasons": reasons, "dropped": dropped})
        self._event("obsolete", f"plan v{version} obsolete: " + "; ".join(reasons))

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
                            trigger=list(self.pending_changes) or ["re-evaluation"],
                            detected=list(self.obsolete_reasons))
        self.obsolete_reasons = []
        if self.decisions:
            self._reopen_reservations()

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
                proof = self.prove(f"RequiresICU({pid})")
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
        decision.allocation = self._held_resources()
        for pid, res in result.assignments().items():
            decision.allocation.setdefault(pid, {}).update(res)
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

    def _held_resources(self) -> Dict[str, Dict[str, str]]:
        held: Dict[str, Dict[str, str]] = {}
        for key, mapping in (("doctor", self.env.patient_doctor_assignments),
                             ("bed", self.env.patient_bed_assignments),
                             ("room", self.env.patient_room_assignments)):
            for pid, rid in mapping.items():
                held.setdefault(pid, {})[key] = rid
        return held

    def prove(self, query: str):
        """Resolution from observed and learned facts only (derived facts left
        out), so the proof goes through the rules: RequiresICU <- CriticalRisk
        <- DL_Risk / ML_Risk, like the example of the guide."""
        base = [f for f, src in self.kb.get_facts_with_sources() if src != "rule"]
        return resolve(InferenceEngine().facts_from_kb(base), query)

    def _reopen_reservations(self) -> None:
        """Reservations not yet used by a transfer go back to the pool (guide 4.3)."""
        for pid, bed_id in list(self.env.patient_bed_assignments.items()):
            if f"InBed({pid},{bed_id})" in self.progress_facts:
                continue
            bed = self.env.beds[bed_id]
            del self.env.patient_bed_assignments[pid]
            self.env.patients[pid].assigned_bed = None
            bed.available, bed.assigned_patient = True, None
            self.kb.retract("AssignedBed", arg0=pid)
            self.kb.add_fact(Fact("Available", bed_id), source="agent")
            self._log("Agent", f"reservation {bed_id} of {pid} reopened (no transfer yet)")
        for pid, room_id in list(self.env.patient_room_assignments.items()):
            if f"Examined({pid})" in self.progress_facts:
                continue
            room = self.env.rooms[room_id]
            del self.env.patient_room_assignments[pid]
            room.available, room.assigned_patient = True, None
            self.kb.retract("AssignedRoom", arg0=pid)
            self.kb.add_fact(Fact("Available", room_id), source="agent")
            self._log("Agent", f"room {room_id} of {pid} reopened (not examined yet)")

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
        previous = self.current_decision
        if previous is not None:
            decision.changes = self._diff(previous, decision)
        self.version = decision.version
        self.decisions.append(decision)
        self.pending_changes = []
        if decision.status == "OK":
            self.plan_queue = list(decision.plan_actions)
            self.plan_status = "ACTIVE" if self.plan_queue else "DONE"
        else:
            self.plan_queue, self.plan_status = [], "FAILED"
        self._log("Agent", f"decision v{decision.version} ({decision.status})",
                  {"changes": decision.changes})
        self._event("decision", decision.summary(), decision.version)
        return decision

    @staticmethod
    def _diff(old: Decision, new: Decision) -> List[str]:
        out = []
        for pid in sorted(set(old.requirements) | set(new.requirements)):
            a = old.requirements.get(pid, {}).get("risk_level")
            b = new.requirements.get(pid, {}).get("risk_level")
            if a is None:
                out.append(f"{pid} is new ({b})")
            elif a != b:
                out.append(f"{pid} risk {a} -> {b}")
        for pid in sorted(set(old.allocation) | set(new.allocation)):
            a, b = old.allocation.get(pid, {}), new.allocation.get(pid, {})
            if a != b and pid in old.requirements:
                fmt = lambda r: ", ".join(f"{k}={v}" for k, v in sorted(r.items())) or "nothing"
                out.append(f"{pid} allocation {fmt(a)} -> {fmt(b)}")
        return out

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def execute_step(self) -> Optional[Any]:
        """Execute the next plan action if its preconditions hold NOW."""
        if self.plan_status != "ACTIVE" or not self.plan_queue:
            return None
        action = self.plan_queue[0]
        state = self.current_state()
        if action.add_effects <= state:            # already true: nothing to do
            self.plan_queue.pop(0)
            return self.execute_step()
        if not action.is_applicable(state):
            missing = ", ".join(sorted(action.preconditions - state))
            self._mark_obsolete([f"cannot execute {action}: missing {missing}"])
            return None
        self._apply(action)
        self.plan_queue.pop(0)
        version = self.current_decision.version
        self.executed.append({"tick": self.tick, "version": version, "action": str(action)})
        self._log("Execution", f"{action}")
        self._event("execute", str(action), version)
        if not self.plan_queue:
            self.plan_status = "DONE"
            self._log("Execution", f"plan v{version} completed")
        return action

    def _apply(self, action) -> None:
        """Update the environment and the KB with the effects of one action."""
        name, params = action.name, action.parameters
        if name == "AssignDoctor":
            pid, did = params
            self.env.assign_doctor_to_patient(pid, did)
            self.kb.retract("Available", arg0=did)
            self.kb.retract("PatientWaiting", arg0=pid)
            self.kb.retract("Status", arg0=pid)
            self.kb.add_fact(Fact("Status", pid, "UNDER_TREATMENT"), source="agent")
            self.kb.add_fact(Fact("AssignedDoctor", pid, did), source="agent")
        elif name in ("ReserveICUBed", "ReserveERBed"):
            pid, bid = params
            self.env.assign_bed_to_patient(pid, bid)
            self.kb.retract("Available", arg0=bid)
            self.kb.add_fact(Fact("AssignedBed", pid, bid), source="agent")
        elif name == "AssignExamRoom":
            pid, rid = params
            self.env.assign_room_to_patient(pid, rid)
            self.kb.retract("Available", arg0=rid)
            self.kb.add_fact(Fact("AssignedRoom", pid, rid), source="agent")
        else:
            # care actions: their effects are progress facts
            self.progress_facts -= set(action.delete_effects)
            self.progress_facts |= set(action.add_effects)
            for text in action.add_effects:
                pred, args = text[:-1].split("(", 1)
                self.kb.add_fact(Fact(pred, *[a.strip() for a in args.split(",")]),
                                 source="agent")

    # ------------------------------------------------------------------
    # Scenario loop
    # ------------------------------------------------------------------

    def _event(self, kind: str, text: str, version: Optional[int] = None) -> None:
        self.timeline.append({"tick": self.tick, "kind": kind, "text": text,
                              "version": version})

    def run_scenario(self, path: Any = None, actions_per_tick: int = 1,
                     max_ticks: int = 100) -> Dict[str, Any]:
        """
        Replay a scenario tick by tick:
            events of the tick -> perceive (+ detection) -> decide if anything changed
            -> execute `actions_per_tick` actions of the current plan.
        Stops when the plan is finished (or failed) and no event is left.
        """
        if path is not None:
            self._load(self._read_json(path))
        events: Dict[int, List[Dict[str, Any]]] = {}
        for event in self.scenario.get("events", []):
            events.setdefault(int(event.get("tick", 0)), []).append(event)
        last_event = max(events) if events else 0

        for tick in range(0, max_ticks + 1):
            self.tick = tick
            for event in events.get(tick, []):
                self.perceive(event)
            if tick == 0 or events.get(tick):
                self.decide()
            for _ in range(actions_per_tick):
                if self.plan_status == "OBSOLETE":   # broken while executing
                    self.decide()
                if self.execute_step() is None and self.plan_status != "OBSOLETE":
                    break
            if tick >= last_event and self.plan_status in ("DONE", "FAILED", "NONE"):
                break
        return self.report()

    def report(self) -> Dict[str, Any]:
        """Everything the interface / the report needs, JSON-serialisable."""
        return {
            "scenario": self.scenario.get("name", ""),
            "final_tick": self.tick,
            "plan_status": self.plan_status,
            "decisions": [d.to_dict() for d in self.decisions],
            "executed": list(self.executed),
            "timeline": list(self.timeline),
            "final_assignments": {
                "doctors": dict(self.env.patient_doctor_assignments),
                "beds": dict(self.env.patient_bed_assignments),
                "rooms": dict(self.env.patient_room_assignments),
            },
            "progress": sorted(self.progress_facts),
        }


if __name__ == "__main__":
    scenario = sys.argv[1] if len(sys.argv) > 1 else str(
        _SRC.parent / "data" / "scenarios" / "scenario1_full.json")
    result = Agent(scenario).run_scenario()
    for item in result["timeline"]:
        print(f"[t={item['tick']}] {item['kind']:<8} {item['text']}")
