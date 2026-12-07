"""
Block 1: Knowledge Representation & Hospital Environment
========================================================
GL4 Artificial Intelligence Project — Integrated Intelligent Agent for Emergency Management
Member M1: Knowledge Representation & Logical Reasoning

This module provides the foundational knowledge representation layer:
  1. Agent objectives (AGENT_OBJECTIVES) and domain enumerations
  2. Hospital entity dataclasses (Patient, Doctor, Nurse, Bed, Equipment)
  3. First-Order Logic (FOL) predicate Fact system
  4. KnowledgeBase with predicate indexing and fact provenance tracking
  5. Entity-to-Facts conversion (entity_to_facts) with clinical threshold predicates
  6. EnvironmentState tracking real-time entities and resource assignments
  7. Structured input helpers (dict / JSON -> entities -> facts, load_environment)
  8. Reference sample scenario matching the project specification

"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple


# ---------------------------------------------------------------------------
# 1. Agent Objectives & Domain Enumerations
# ---------------------------------------------------------------------------

AGENT_OBJECTIVES: List[Dict[str, Any]] = [
    {
        "id": "OBJ_1_CRITICAL_PRIORITY",
        "name": "Prioritize critical patients",
        "description": "Treat patients with CriticalRisk or HighRisk in absolute priority.",
        "priority": 1,
    },
    {
        "id": "OBJ_2_SATISFY_REQUIREMENTS",
        "name": "Satisfy clinical requirements",
        "description": "Allocate appropriate resources matching derived needs (ICU, ER bed, specialist).",
        "priority": 2,
    },
    {
        "id": "OBJ_3_MINIMIZE_WAIT",
        "name": "Minimize waiting time",
        "description": "Reduce patient waiting time weighted by clinical severity.",
        "priority": 3,
    },
    {
        "id": "OBJ_4_NO_CONFLICT",
        "name": "Avoid resource conflicts",
        "description": "Ensure no doctor or bed is simultaneously assigned to multiple patients.",
        "priority": 4,
    },
    {
        "id": "OBJ_5_EFFICIENT_USAGE",
        "name": "Use resources efficiently",
        "description": "Avoid wasting scarce resources (e.g., reserve ICU beds for critical cases).",
        "priority": 5,
    },
]


class Severity(Enum):
    """Patient triage severity levels (1 = most urgent)."""
    CRITICAL   = 1
    URGENT     = 2
    MODERATE   = 3
    MINOR      = 4
    NON_URGENT = 5


class BedType(Enum):
    """Types of hospital beds."""
    EMERGENCY = auto()
    ICU       = auto()


class EquipmentType(Enum):
    """Types of medical equipment."""
    VENTILATOR    = auto()
    DEFIBRILLATOR = auto()
    MONITOR       = auto()
    OXYGEN_SUPPLY = auto()
    IV_PUMP       = auto()
    XRAY          = auto()
    ULTRASOUND    = auto()


class PatientStatus(Enum):
    """Current status of a patient in the emergency department."""
    WAITING         = auto()
    UNDER_TREATMENT = auto()
    DISCHARGED      = auto()


# ---------------------------------------------------------------------------
# 2. Entity Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class Patient:
    """Represents a patient in the emergency department."""
    patient_id:        str           = ""
    name:              str           = ""
    age:               int           = 0
    heart_rate:        int           = 0
    blood_pressure:    Tuple[int, int] = (0, 0)
    oxygen_saturation: float         = 0.0
    temperature:       float         = 0.0
    respiratory_rate:  int           = 0
    symptoms:          List[str]     = field(default_factory=list)
    severity:          Severity      = Severity.MODERATE
    status:            PatientStatus = PatientStatus.WAITING
    assigned_doctor:   Optional[str] = None
    assigned_bed:      Optional[str] = None
    arrival_time:      int           = 0

    def __init__(
        self,
        patient_id: str = "",
        name: str = "",
        age: int = 0,
        heart_rate: int = 0,
        blood_pressure: Tuple[int, int] = (0, 0),
        oxygen_saturation: float = 0.0,
        temperature: float = 0.0,
        respiratory_rate: int = 0,
        symptoms: Optional[List[str]] = None,
        severity: Severity = Severity.MODERATE,
        status: PatientStatus = PatientStatus.WAITING,
        assigned_doctor: Optional[str] = None,
        assigned_bed: Optional[str] = None,
        arrival_time: int = 0,
        id: Optional[str] = None,
        blood_pressure_systolic: Optional[int] = None,
        blood_pressure_diastolic: Optional[int] = None,
        **kwargs: Any,
    ):
        self.patient_id = id or patient_id
        self.name       = name
        self.age        = age
        self.heart_rate = heart_rate

        if blood_pressure_systolic is not None or blood_pressure_diastolic is not None:
            self.blood_pressure = (
                int(blood_pressure_systolic or 120),
                int(blood_pressure_diastolic or 80),
            )
        else:
            self.blood_pressure = blood_pressure

        self.oxygen_saturation = oxygen_saturation
        self.temperature       = temperature
        self.respiratory_rate  = respiratory_rate
        self.symptoms          = list(symptoms) if symptoms else []
        self.severity          = severity
        self.status            = status
        self.assigned_doctor   = assigned_doctor
        self.assigned_bed      = assigned_bed
        self.arrival_time      = arrival_time

    @property
    def id(self) -> str:
        return self.patient_id

    @property
    def blood_pressure_systolic(self) -> int:
        return self.blood_pressure[0]

    @blood_pressure_systolic.setter
    def blood_pressure_systolic(self, value: int) -> None:
        self.blood_pressure = (int(value), self.blood_pressure[1])

    @property
    def blood_pressure_diastolic(self) -> int:
        return self.blood_pressure[1]

    @blood_pressure_diastolic.setter
    def blood_pressure_diastolic(self, value: int) -> None:
        self.blood_pressure = (self.blood_pressure[0], int(value))

    def __repr__(self) -> str:
        return (
            f"Patient({self.patient_id}, {self.name}, age={self.age}, "
            f"HR={self.heart_rate}, SpO2={self.oxygen_saturation}%, "
            f"severity={self.severity.name})"
        )


@dataclass
class Doctor:
    """Represents a doctor in the emergency department."""
    doctor_id:         str       = ""
    name:              str       = ""
    specialty:         str       = "General"
    available:         bool      = True
    assigned_patients: List[str] = field(default_factory=list)

    def __init__(
        self,
        doctor_id: str = "",
        name: str = "",
        specialty: str = "General",
        available: bool = True,
        assigned_patients: Optional[List[str]] = None,
        id: Optional[str] = None,
        **kwargs: Any,
    ):
        self.doctor_id         = id or doctor_id
        self.name              = name
        self.specialty         = specialty
        self.available         = available
        self.assigned_patients = list(assigned_patients) if assigned_patients else []

    @property
    def id(self) -> str:
        return self.doctor_id

    @property
    def is_available(self) -> bool:
        return self.available

    @is_available.setter
    def is_available(self, value: bool) -> None:
        self.available = bool(value)

    def __repr__(self) -> str:
        return (
            f"Doctor({self.doctor_id}, {self.name}, "
            f"{self.specialty}, available={self.available})"
        )


@dataclass
class Nurse:
    """Represents a nurse in the emergency department."""
    nurse_id:          str       = ""
    name:              str       = ""
    department:        str       = "Emergency"
    available:         bool      = True
    assigned_patients: List[str] = field(default_factory=list)

    def __init__(
        self,
        nurse_id: str = "",
        name: str = "",
        department: str = "Emergency",
        available: bool = True,
        assigned_patients: Optional[List[str]] = None,
        id: Optional[str] = None,
        **kwargs: Any,
    ):
        self.nurse_id          = id or nurse_id
        self.name              = name
        self.department        = department
        self.available         = available
        self.assigned_patients = list(assigned_patients) if assigned_patients else []

    @property
    def id(self) -> str:
        return self.nurse_id

    @property
    def is_available(self) -> bool:
        return self.available

    @is_available.setter
    def is_available(self, value: bool) -> None:
        self.available = bool(value)


@dataclass
class Bed:
    """Represents a hospital bed (Emergency or ICU)."""
    bed_id:           str           = ""
    bed_type:         BedType       = BedType.EMERGENCY
    available:        bool          = True
    assigned_patient: Optional[str] = None

    def __init__(
        self,
        bed_id: str = "",
        bed_type: BedType = BedType.EMERGENCY,
        available: bool = True,
        assigned_patient: Optional[str] = None,
        id: Optional[str] = None,
        is_occupied: Optional[bool] = None,
        **kwargs: Any,
    ):
        self.bed_id           = id or bed_id
        self.bed_type         = bed_type
        self.available        = not is_occupied if is_occupied is not None else available
        self.assigned_patient = assigned_patient

    @property
    def id(self) -> str:
        return self.bed_id

    @property
    def is_icu(self) -> bool:
        return self.bed_type == BedType.ICU

    @property
    def is_available(self) -> bool:
        return self.available

    @is_available.setter
    def is_available(self, value: bool) -> None:
        self.available = bool(value)

    @property
    def is_occupied(self) -> bool:
        return not self.available

    def __repr__(self) -> str:
        return f"Bed({self.bed_id}, {'ICU' if self.is_icu else 'ER'}, available={self.available})"


class ExamRoom:
    """Represents an examination room (used for stable patients, rule R7)."""

    def __init__(
        self,
        room_id: str = "",
        available: bool = True,
        assigned_patient: Optional[str] = None,
        id: Optional[str] = None,
        **kwargs: Any,
    ):
        self.room_id          = id or room_id
        self.available        = available
        self.assigned_patient = assigned_patient

    @property
    def id(self) -> str:
        return self.room_id

    @property
    def is_available(self) -> bool:
        return self.available

    @is_available.setter
    def is_available(self, value: bool) -> None:
        self.available = bool(value)

    def __repr__(self) -> str:
        return f"ExamRoom({self.room_id}, available={self.available})"


@dataclass
class Equipment:
    """Represents a piece of medical equipment."""
    equipment_id:   str           = ""
    equipment_type: EquipmentType = EquipmentType.MONITOR
    available:      bool          = True
    location:       str           = "ER"

    def __repr__(self) -> str:
        return (
            f"Equipment({self.equipment_id}, "
            f"{self.equipment_type.name}, available={self.available})"
        )


# ---------------------------------------------------------------------------
# 3. Predicate / Fact System (First-Order Logic)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Fact:
    """Immutable predicate-logic fact representing an atomic FOL statement.

    Supports both ``Fact('P', ('a', 'b'))`` and ``Fact('P', 'a', 'b')``.
    Hashable and comparable so facts can be stored in sets and sorted.
    """
    predicate: str
    args: Tuple[Any, ...] = ()

    def __init__(self, predicate: str, *args: Any):
        object.__setattr__(self, "predicate", str(predicate))
        if len(args) == 1 and isinstance(args[0], (tuple, list)):
            object.__setattr__(self, "args", tuple(args[0]))
        else:
            object.__setattr__(self, "args", tuple(args))

    def __str__(self) -> str:
        args_str = ", ".join(str(a) for a in self.args)
        return f"{self.predicate}({args_str})"

    def __repr__(self) -> str:
        return self.__str__()

    def __lt__(self, other: Any) -> bool:
        if not isinstance(other, Fact):
            return NotImplemented
        return (
            (self.predicate, tuple(str(a) for a in self.args))
            < (other.predicate, tuple(str(a) for a in other.args))
        )

    def matches(self, predicate: Optional[str] = None, **kwargs: Any) -> bool:
        """Check if this fact matches a predicate and positional constraints (arg0, arg1, ...)."""
        if predicate is not None and self.predicate != predicate:
            return False
        for key, value in kwargs.items():
            if not key.startswith("arg"):
                continue
            idx = int(key[3:])
            if idx >= len(self.args) or self.args[idx] != value:
                return False
        return True


# ---------------------------------------------------------------------------
# 4. KnowledgeBase
# ---------------------------------------------------------------------------

class KnowledgeBase:
    """Central store of predicate-logic facts with provenance tracking.

    Maintains:
      - ``self.facts``: set of Fact objects for O(1) membership checks.
      - ``self._index``: secondary dict ``predicate -> set of Fact`` for fast queries.
      - ``self._sources``: provenance map ``Fact -> source`` ('user', 'ML', 'DL', 'rule', 'system').
    """

    def __init__(self) -> None:
        self.facts: Set[Fact] = set()
        self._index: Dict[str, Set[Fact]] = {}
        self._sources: Dict[Fact, str] = {}

    # -- basic operations ---------------------------------------------------

    def add_fact(self, fact: Fact, source: str = "user") -> None:
        """Add a fact to the KB with its provenance ('user', 'ML', 'DL', 'rule', 'system')."""
        self.facts.add(fact)
        self._index.setdefault(fact.predicate, set()).add(fact)
        self._sources[fact] = source

    def add_facts(self, facts: Iterable, source: str = "user") -> None:
        """Add multiple facts at once with their provenance."""
        for f in facts:
            self.add_fact(f, source=source)

    def remove_fact(self, fact: Fact) -> None:
        """Remove a fact from the KB (no-op if absent)."""
        self.facts.discard(fact)
        self._sources.pop(fact, None)
        bucket = self._index.get(fact.predicate)
        if bucket is not None:
            bucket.discard(fact)

    def has_fact(self, fact: Fact) -> bool:
        """Return True if the fact is present in the KB."""
        return fact in self.facts

    def contains(self, fact: Fact) -> bool:
        """Alias of has_fact()."""
        return fact in self.facts

    def get_source(self, fact: Fact) -> str:
        """Return the provenance source of a fact."""
        return self._sources.get(fact, "unknown")

    def retract_by_source(self, source: str) -> int:
        """Remove all facts originating from a given source (e.g., 'rule', 'ML', 'DL')."""
        to_remove = [f for f, s in self._sources.items() if s == source]
        for f in to_remove:
            self.remove_fact(f)
        return len(to_remove)

    def get_facts_with_sources(self) -> List[Tuple[Fact, str]]:
        """Return all facts paired with their provenance source."""
        return [(f, self._sources.get(f, "unknown")) for f in sorted(self.facts)]

    def query(self, predicate: Optional[str] = None, **kwargs: Any) -> Set[Fact]:
        """Return all facts matching the given predicate and positional filters."""
        if predicate is not None and predicate in self._index:
            candidates = self._index[predicate]
        else:
            candidates = self.facts
        return {f for f in candidates if f.matches(predicate, **kwargs)}

    def query_one(self, predicate: Optional[str] = None, **kwargs: Any) -> Optional[Fact]:
        """Return a single matching fact, or None."""
        results = self.query(predicate, **kwargs)
        return next(iter(results)) if results else None

    def retract(self, predicate: Optional[str] = None, **kwargs: Any) -> int:
        """Remove all facts matching the pattern. Returns count removed."""
        to_remove = self.query(predicate, **kwargs)
        for f in to_remove:
            self.remove_fact(f)
        return len(to_remove)

    def remove_facts_about(self, entity_id: str) -> int:
        """Remove all facts mentioning entity_id in their arguments."""
        to_remove = [f for f in self.facts if entity_id in (str(a) for a in f.args)]
        for f in to_remove:
            self.remove_fact(f)
        return len(to_remove)

    def get_all_facts(self) -> List[Fact]:
        """Return all facts in the KB as a list."""
        return list(self.facts)

    def clear(self) -> None:
        """Remove all facts and provenance metadata."""
        self.facts.clear()
        self._index.clear()
        self._sources.clear()

    # -- entity -> facts conversion -----------------------------------------

    def add_entity(self, entity: Any, source: str = "user") -> List[Fact]:
        """Convert an entity dataclass into predicate facts and add them to the KB."""
        facts = entity_to_facts(entity)
        self.add_facts(facts, source=source)
        return facts

    # -- Python special methods ---------------------------------------------

    def __len__(self) -> int:
        return len(self.facts)

    def __contains__(self, item: Fact) -> bool:
        return item in self.facts

    def __iter__(self):
        return iter(self.facts)

    def __repr__(self) -> str:
        return f"KnowledgeBase({len(self.facts)} facts)"


# ---------------------------------------------------------------------------
# 5. Entity -> FOL Facts Conversion
# ---------------------------------------------------------------------------

def entity_to_facts(entity: Any) -> List[Fact]:
    """Convert an entity dataclass instance into a list of predicate Facts.

    For ``Patient``, also emits clinical threshold predicates:
      - ``LowBloodPressure(id)`` if systolic BP < 90 mmHg
      - ``HighHeartRate(id)`` if heart rate > 100 bpm
      - ``LowOxygen(id)`` if SpO2 < 92%
      - ``HighFever(id)`` if temperature > 38.5 C
      - ``HighRespiratoryRate(id)`` if respiratory rate > 24 /min
    """
    facts: List[Fact] = []

    if isinstance(entity, Patient):
        pid = entity.patient_id

        facts.append(Fact("Patient",          (pid,)))
        if entity.name:
            facts.append(Fact("Name",         (pid, entity.name)))
        facts.append(Fact("Age",              (pid, entity.age)))
        facts.append(Fact("HeartRate",        (pid, entity.heart_rate)))
        facts.append(Fact("BloodPressure",    (pid, entity.blood_pressure[0], entity.blood_pressure[1])))
        facts.append(Fact("SystolicBP",       (pid, entity.blood_pressure[0])))
        facts.append(Fact("OxygenSaturation", (pid, entity.oxygen_saturation)))
        facts.append(Fact("Temperature",      (pid, entity.temperature)))
        facts.append(Fact("RespiratoryRate",  (pid, entity.respiratory_rate)))
        for symptom in entity.symptoms:
            facts.append(Fact("HasSymptom",   (pid, symptom)))
        facts.append(Fact("Severity",         (pid, entity.severity.name)))
        facts.append(Fact("Status",           (pid, entity.status.name)))
        if entity.status == PatientStatus.WAITING:
            facts.append(Fact("PatientWaiting", (pid,)))
        if entity.assigned_doctor:
            facts.append(Fact("AssignedDoctor", (pid, entity.assigned_doctor)))
        if entity.assigned_bed:
            facts.append(Fact("AssignedBed",    (pid, entity.assigned_bed)))
        facts.append(Fact("ArrivalTime",      (pid, entity.arrival_time)))

        # Clinical threshold predicates for Block 2 rules
        if entity.blood_pressure[0] < 90:
            facts.append(Fact("LowBloodPressure",   (pid,)))
        if entity.heart_rate > 100:
            facts.append(Fact("HighHeartRate",       (pid,)))
        if entity.oxygen_saturation < 92.0:
            facts.append(Fact("LowOxygen",           (pid,)))
        if entity.temperature > 38.5:
            facts.append(Fact("HighFever",           (pid,)))
        if entity.respiratory_rate > 24:
            facts.append(Fact("HighRespiratoryRate", (pid,)))

    elif isinstance(entity, Doctor):
        did = entity.doctor_id
        facts.append(Fact("Doctor",    (did,)))
        if entity.name:
            facts.append(Fact("DoctorName", (did, entity.name)))
        facts.append(Fact("Specialty", (did, entity.specialty)))
        if entity.available:
            facts.append(Fact("Available",   (did,)))
        else:
            facts.append(Fact("Unavailable", (did,)))

    elif isinstance(entity, Nurse):
        nid = entity.nurse_id
        facts.append(Fact("Nurse",      (nid,)))
        if entity.name:
            facts.append(Fact("NurseName", (nid, entity.name)))
        facts.append(Fact("Department", (nid, entity.department)))
        if entity.available:
            facts.append(Fact("Available",   (nid,)))
        else:
            facts.append(Fact("Unavailable", (nid,)))

    elif isinstance(entity, Bed):
        bid = entity.bed_id
        facts.append(Fact("Bed",     (bid,)))
        facts.append(Fact("BedType", (bid, entity.bed_type.name)))
        if entity.available:
            facts.append(Fact("Available", (bid,)))
        else:
            facts.append(Fact("Occupied",  (bid, entity.assigned_patient or "unknown")))

    elif isinstance(entity, ExamRoom):
        rid = entity.room_id
        facts.append(Fact("Room", (rid,)))
        if entity.available:
            facts.append(Fact("Available", (rid,)))
        else:
            facts.append(Fact("Occupied",  (rid, entity.assigned_patient or "unknown")))

    elif isinstance(entity, Equipment):
        eid = entity.equipment_id
        facts.append(Fact("Equipment",     (eid,)))
        facts.append(Fact("EquipmentKind", (eid, entity.equipment_type.name)))
        if entity.available:
            facts.append(Fact("Available",   (eid,)))
        else:
            facts.append(Fact("Unavailable", (eid,)))
        facts.append(Fact("Location",      (eid, entity.location)))

    else:
        raise TypeError(f"Unsupported entity type: {type(entity)}")

    return facts


# ---------------------------------------------------------------------------
# 6. EnvironmentState
# ---------------------------------------------------------------------------

class EnvironmentState:
    """Represents the full real-time state of the emergency department.

    Tracks patients, doctors, nurses, beds, equipment, and all assignments.
    Supports deep-copying for state-space search exploration.
    """

    def __init__(self) -> None:
        self.patients:  Dict[str, Patient]   = {}
        self.doctors:   Dict[str, Doctor]    = {}
        self.nurses:    Dict[str, Nurse]     = {}
        self.beds:      Dict[str, Bed]       = {}
        self.equipment: Dict[str, Equipment] = {}
        self.rooms:     Dict[str, ExamRoom]  = {}

        # Active assignments: patient_id -> resource_id
        self.patient_doctor_assignments: Dict[str, str] = {}
        self.patient_bed_assignments:    Dict[str, str] = {}
        self.patient_nurse_assignments:  Dict[str, str] = {}
        self.patient_room_assignments:   Dict[str, str] = {}

    def clone(self) -> "EnvironmentState":
        """Return an independent deep copy of this environment state."""
        return copy.deepcopy(self)

    # -- entity registration ------------------------------------------------

    def add_patient(self, patient: Patient) -> None:
        """Register a patient in the environment."""
        self.patients[patient.patient_id] = patient

    def add_doctor(self, doctor: Doctor) -> None:
        """Register a doctor in the environment."""
        self.doctors[doctor.doctor_id] = doctor

    def add_nurse(self, nurse: Nurse) -> None:
        """Register a nurse in the environment."""
        self.nurses[nurse.nurse_id] = nurse

    def add_bed(self, bed: Bed) -> None:
        """Register a bed in the environment."""
        self.beds[bed.bed_id] = bed

    def add_equipment(self, equip: Equipment) -> None:
        """Register medical equipment in the environment."""
        self.equipment[equip.equipment_id] = equip

    def add_room(self, room: ExamRoom) -> None:
        """Register an examination room in the environment."""
        self.rooms[room.room_id] = room

    def assign_room_to_patient(self, patient_id: str, room_id: str) -> None:
        """Assign an examination room to a patient."""
        room = self.rooms[room_id]
        room.available        = False
        room.assigned_patient = patient_id
        self.patient_room_assignments[patient_id] = room_id

    # -- resource queries ---------------------------------------------------

    def get_patients_by_status(self, status: PatientStatus) -> List[Patient]:
        """Return all patients with the given status."""
        return [p for p in self.patients.values() if p.status == status]

    @property
    def waiting_patients(self) -> List[Patient]:
        """Patients currently waiting to be treated."""
        return self.get_patients_by_status(PatientStatus.WAITING)

    @property
    def under_treatment_patients(self) -> List[Patient]:
        """Patients currently under treatment."""
        return self.get_patients_by_status(PatientStatus.UNDER_TREATMENT)

    @property
    def discharged_patients(self) -> List[Patient]:
        """Patients who have been discharged."""
        return self.get_patients_by_status(PatientStatus.DISCHARGED)

    def get_available_doctors(self) -> List[Doctor]:
        """Return doctors marked as available."""
        return [d for d in self.doctors.values() if d.available]

    def get_available_nurses(self) -> List[Nurse]:
        """Return nurses marked as available."""
        return [n for n in self.nurses.values() if n.available]

    def get_available_beds(self, bed_type: Optional[BedType] = None) -> List[Bed]:
        """Return available beds, optionally filtered by BedType."""
        beds = [b for b in self.beds.values() if b.available]
        if bed_type is not None:
            beds = [b for b in beds if b.bed_type == bed_type]
        return beds

    def get_available_equipment(self, eq_type: Optional[EquipmentType] = None) -> List[Equipment]:
        """Return available equipment, optionally filtered by EquipmentType."""
        eqs = [e for e in self.equipment.values() if e.available]
        if eq_type is not None:
            eqs = [e for e in eqs if e.equipment_type == eq_type]
        return eqs

    def get_available_resources(self) -> Dict[str, Any]:
        """Return a summary dictionary of all available resources."""
        return {
            "doctors":        self.get_available_doctors(),
            "nurses":         self.get_available_nurses(),
            "beds_emergency": self.get_available_beds(BedType.EMERGENCY),
            "beds_icu":       self.get_available_beds(BedType.ICU),
            "equipment":      self.get_available_equipment(),
        }

    # -- assignments --------------------------------------------------------

    def assign_doctor_to_patient(self, patient_id: str, doctor_id: str) -> None:
        """Assign a doctor to a patient and update both entities."""
        patient = self.patients[patient_id]
        doctor  = self.doctors[doctor_id]
        patient.assigned_doctor = doctor_id
        patient.status          = PatientStatus.UNDER_TREATMENT
        doctor.available        = False
        doctor.assigned_patients.append(patient_id)
        self.patient_doctor_assignments[patient_id] = doctor_id

    def assign_bed_to_patient(self, patient_id: str, bed_id: str) -> None:
        """Assign a bed to a patient and update both entities."""
        patient = self.patients[patient_id]
        bed     = self.beds[bed_id]
        patient.assigned_bed = bed_id
        bed.available        = False
        bed.assigned_patient = patient_id
        self.patient_bed_assignments[patient_id] = bed_id

    def assign_nurse_to_patient(self, patient_id: str, nurse_id: str) -> None:
        """Assign a nurse to a patient."""
        nurse = self.nurses[nurse_id]
        nurse.assigned_patients.append(patient_id)
        self.patient_nurse_assignments[patient_id] = nurse_id

    def discharge_patient(self, patient_id: str) -> None:
        """Discharge a patient and release all assigned resources."""
        patient = self.patients[patient_id]
        patient.status = PatientStatus.DISCHARGED

        # Release doctor
        if patient_id in self.patient_doctor_assignments:
            doc_id = self.patient_doctor_assignments.pop(patient_id)
            doctor = self.doctors.get(doc_id)
            if doctor:
                if patient_id in doctor.assigned_patients:
                    doctor.assigned_patients.remove(patient_id)
                if not doctor.assigned_patients:
                    doctor.available = True
            patient.assigned_doctor = None

        # Release bed
        if patient_id in self.patient_bed_assignments:
            bed_id = self.patient_bed_assignments.pop(patient_id)
            bed = self.beds.get(bed_id)
            if bed:
                bed.available        = True
                bed.assigned_patient = None
            patient.assigned_bed = None

        # Release examination room
        if patient_id in self.patient_room_assignments:
            room = self.rooms.get(self.patient_room_assignments.pop(patient_id))
            if room:
                room.available        = True
                room.assigned_patient = None

        # Release nurse
        if patient_id in self.patient_nurse_assignments:
            nurse_id = self.patient_nurse_assignments.pop(patient_id)
            nurse = self.nurses.get(nurse_id)
            if nurse:
                if patient_id in nurse.assigned_patients:
                    nurse.assigned_patients.remove(patient_id)
                if not nurse.assigned_patients:
                    nurse.available = True

    def mark_unavailable(self, resource_id: str, resource_type: Optional[str] = None) -> bool:
        """Mark a doctor, bed, nurse, or equipment as unavailable."""
        for registry in (self.doctors, self.beds, self.nurses, self.equipment, getattr(self, "rooms", {})):
            if resource_id in registry:
                registry[resource_id].available = False
                return True
        return False

    def mark_available(self, resource_id: str, resource_type: Optional[str] = None) -> bool:
        """Mark a doctor, bed, nurse, or equipment as available."""
        for registry in (self.doctors, self.beds, self.nurses, self.equipment, getattr(self, "rooms", {})):
            if resource_id in registry:
                registry[resource_id].available = True
                return True
        return False

    # -- KB synchronization -------------------------------------------------

    def update_state(self, kb: KnowledgeBase) -> KnowledgeBase:
        """Regenerate all KB facts from the current environment state."""
        kb.clear()
        for patient in self.patients.values():  kb.add_entity(patient)
        for doctor  in self.doctors.values():   kb.add_entity(doctor)
        for nurse   in self.nurses.values():    kb.add_entity(nurse)
        for bed     in self.beds.values():      kb.add_entity(bed)
        for equip   in self.equipment.values(): kb.add_entity(equip)
        for room    in getattr(self, "rooms", {}).values(): kb.add_entity(room)
        return kb

    def deep_copy(self) -> "EnvironmentState":
        """Alias of clone() returning an independent deep copy."""
        return copy.deepcopy(self)

    def __repr__(self) -> str:
        return (
            f"EnvironmentState("
            f"patients={len(self.patients)}, "
            f"doctors={len(self.doctors)}, "
            f"nurses={len(self.nurses)}, "
            f"beds={len(self.beds)}, "
            f"equipment={len(self.equipment)}, "
            f"rooms={len(getattr(self, 'rooms', {}))})"
        )


# ---------------------------------------------------------------------------
# 7. Structured Input Interface (dict / JSON -> entities)
# ---------------------------------------------------------------------------

def patient_from_dict(data: Dict[str, Any]) -> Patient:
    """Create a Patient from a plain dictionary."""
    severity = data.get("severity", "MODERATE")
    if isinstance(severity, str):
        severity = Severity[severity.upper()]

    status = data.get("status", "WAITING")
    if isinstance(status, str):
        status = PatientStatus[status.upper()]

    bp = data.get("blood_pressure", (0, 0))
    if isinstance(bp, list):
        bp = tuple(bp)

    return Patient(
        patient_id=data.get("patient_id", data.get("id", "")),
        name=data.get("name", ""),
        age=data.get("age", 0),
        heart_rate=data.get("heart_rate", 0),
        blood_pressure=bp,
        oxygen_saturation=data.get("oxygen_saturation", 0.0),
        temperature=data.get("temperature", 0.0),
        respiratory_rate=data.get("respiratory_rate", 0),
        symptoms=data.get("symptoms", []),
        severity=severity,
        status=status,
        assigned_doctor=data.get("assigned_doctor"),
        assigned_bed=data.get("assigned_bed"),
        arrival_time=data.get("arrival_time", 0),
        blood_pressure_systolic=data.get("blood_pressure_systolic"),
        blood_pressure_diastolic=data.get("blood_pressure_diastolic"),
    )


def doctor_from_dict(data: Dict[str, Any]) -> Doctor:
    """Create a Doctor from a plain dictionary."""
    return Doctor(
        doctor_id=data.get("doctor_id", data.get("id", "")),
        name=data.get("name", ""),
        specialty=data.get("specialty", "General"),
        available=data.get("available", True),
        assigned_patients=data.get("assigned_patients", []),
    )


def nurse_from_dict(data: Dict[str, Any]) -> Nurse:
    """Create a Nurse from a plain dictionary."""
    return Nurse(
        nurse_id=data.get("nurse_id", data.get("id", "")),
        name=data.get("name", ""),
        department=data.get("department", "Emergency"),
        available=data.get("available", True),
        assigned_patients=data.get("assigned_patients", []),
    )


def bed_from_dict(data: Dict[str, Any]) -> Bed:
    """Create a Bed from a plain dictionary."""
    bed_type = data.get("bed_type", "EMERGENCY")
    if isinstance(bed_type, str):
        bed_type = BedType[bed_type.upper()]
    return Bed(
        bed_id=data.get("bed_id", data.get("id", "")),
        bed_type=bed_type,
        available=data.get("available", True),
        assigned_patient=data.get("assigned_patient"),
    )


def equipment_from_dict(data: Dict[str, Any]) -> Equipment:
    """Create an Equipment instance from a plain dictionary."""
    eq_type = data.get("equipment_type", "MONITOR")
    if isinstance(eq_type, str):
        eq_type = EquipmentType[eq_type.upper()]
    return Equipment(
        equipment_id=data.get("equipment_id", data.get("id", "")),
        equipment_type=eq_type,
        available=data.get("available", True),
        location=data.get("location", "ER"),
    )


def room_from_dict(data: Dict[str, Any]) -> ExamRoom:
    """Create an ExamRoom from a plain dictionary."""
    return ExamRoom(
        room_id=data.get("room_id", data.get("id", "")),
        available=data.get("available", True),
        assigned_patient=data.get("assigned_patient"),
    )


def entities_from_json(json_str: str) -> Dict[str, list]:
    """Parse a JSON string describing a scenario into entity lists."""
    data = json.loads(json_str)
    return {
        "patients":  [patient_from_dict(p)   for p in data.get("patients",  [])],
        "doctors":   [doctor_from_dict(d)    for d in data.get("doctors",   [])],
        "nurses":    [nurse_from_dict(n)     for n in data.get("nurses",    [])],
        "beds":      [bed_from_dict(b)       for b in data.get("beds",      [])],
        "equipment": [equipment_from_dict(e) for e in data.get("equipment", [])],
        "rooms":     [room_from_dict(r)      for r in data.get("rooms",     [])],
    }


def load_environment(
    json_input: Any,
    env: Optional[EnvironmentState] = None,
    kb: Optional[KnowledgeBase] = None,
) -> Tuple[EnvironmentState, KnowledgeBase]:
    """M1 public contract: load an environment from JSON (string, file path, or dict).

    Supports both the team-guide nested ``vitals`` / ``type: 'ICU'|'ER'`` format
    and the flat internal dictionary format.
    """
    if isinstance(json_input, dict):
        data = json_input
    elif isinstance(json_input, str):
        stripped = json_input.strip()
        if stripped.startswith("{") or stripped.startswith("["):
            data = json.loads(stripped)
        else:
            with open(json_input, "r", encoding="utf-8") as f:
                data = json.load(f)
    else:
        raise TypeError(f"Unsupported input type for load_environment: {type(json_input)}")

    normalized: Dict[str, list] = {
        "patients": [], "doctors": [], "nurses": [], "beds": [], "equipment": [], "rooms": []
    }
    for p in data.get("patients", []):
        p_copy = dict(p)
        if "vitals" in p_copy and isinstance(p_copy["vitals"], dict):
            v = p_copy.pop("vitals")
            p_copy.setdefault("heart_rate", v.get("heart_rate", 80))
            p_copy.setdefault("blood_pressure_systolic", v.get("systolic_bp", 120))
            p_copy.setdefault("blood_pressure_diastolic", v.get("diastolic_bp", 80))
            p_copy.setdefault("oxygen_saturation", v.get("spo2", 98.0))
            p_copy.setdefault("temperature", v.get("temperature", 37.0))
            p_copy.setdefault("respiratory_rate", v.get("resp_rate", 16))
        normalized["patients"].append(patient_from_dict(p_copy))

    for d in data.get("doctors", []):
        normalized["doctors"].append(doctor_from_dict(d))
    for n in data.get("nurses", []):
        normalized["nurses"].append(nurse_from_dict(n))
    for b in data.get("beds", []):
        b_copy = dict(b)
        if "type" in b_copy and "bed_type" not in b_copy:
            t = str(b_copy.pop("type")).upper()
            b_copy["bed_type"] = "EMERGENCY" if t == "ER" else t
        normalized["beds"].append(bed_from_dict(b_copy))
    for e in data.get("equipment", []):
        normalized["equipment"].append(equipment_from_dict(e))
    for r in data.get("rooms", []):
        normalized["rooms"].append(room_from_dict(r))

    return load_scenario_into_env(normalized, env=env, kb=kb)


def load_scenario_into_env(
    entities: Dict[str, list],
    env: Optional[EnvironmentState] = None,
    kb: Optional[KnowledgeBase] = None,
) -> Tuple[EnvironmentState, KnowledgeBase]:
    """Load parsed entities into an EnvironmentState and KnowledgeBase."""
    if env is None:
        env = EnvironmentState()
    if kb is None:
        kb = KnowledgeBase()

    for p in entities.get("patients", []):
        env.add_patient(p);   kb.add_entity(p)
    for d in entities.get("doctors", []):
        env.add_doctor(d);    kb.add_entity(d)
    for n in entities.get("nurses", []):
        env.add_nurse(n);     kb.add_entity(n)
    for b in entities.get("beds", []):
        env.add_bed(b);       kb.add_entity(b)
    for e in entities.get("equipment", []):
        env.add_equipment(e); kb.add_entity(e)
    for r in entities.get("rooms", []):
        env.add_room(r);      kb.add_entity(r)

    return env, kb


# ---------------------------------------------------------------------------
# 8. Sample Scenario (project specification)
# ---------------------------------------------------------------------------

def create_sample_scenario() -> Tuple[EnvironmentState, KnowledgeBase]:
    """Build the reference emergency scenario from the project specification."""
    p1 = Patient(
        patient_id="P1", name="Patient 1", age=72,
        heart_rate=125, blood_pressure=(160, 95),
        oxygen_saturation=92.0, temperature=37.2,
        respiratory_rate=24, symptoms=["ChestPain"],
        severity=Severity.CRITICAL, status=PatientStatus.WAITING,
        arrival_time=0,
    )
    p2 = Patient(
        patient_id="P2", name="Patient 2", age=45,
        heart_rate=100, blood_pressure=(130, 85),
        oxygen_saturation=96.0, temperature=39.5,
        respiratory_rate=20, symptoms=["HighFever", "Cough"],
        severity=Severity.URGENT, status=PatientStatus.WAITING,
        arrival_time=5,
    )
    p3 = Patient(
        patient_id="P3", name="Patient 3", age=30,
        heart_rate=85, blood_pressure=(120, 80),
        oxygen_saturation=98.0, temperature=37.0,
        respiratory_rate=16, symptoms=["AbdominalPain"],
        severity=Severity.MODERATE, status=PatientStatus.WAITING,
        arrival_time=10,
    )

    d1 = Doctor(
    doctor_id="D1",
    name="Dr. Cardio",
    specialty="Cardiology",
    available=True
    )

    d2 = Doctor(
        doctor_id="D2",
        name="Dr. General",
        specialty="GeneralMedicine",
        available=True
    )

    d3 = Doctor(
        doctor_id="D3",
        name="Dr. Surgeon",
        specialty="Surgery",
        available=True
    )

    n1 = Nurse(nurse_id="N1", name="Nurse A", department="Emergency", available=True)

    b1 = Bed(bed_id="B1", bed_type=BedType.EMERGENCY, available=True)
    b2 = Bed(bed_id="B2", bed_type=BedType.EMERGENCY, available=True)
    b3 = Bed(bed_id="B3", bed_type=BedType.ICU,       available=True)

    eq1 = Equipment(equipment_id="EQ1", equipment_type=EquipmentType.DEFIBRILLATOR, available=True)
    eq2 = Equipment(equipment_id="EQ2", equipment_type=EquipmentType.VENTILATOR,    available=True)

    return load_scenario_into_env({
        "patients":  [p1, p2, p3],
        "doctors":   [d1, d2, d3],
        "nurses":    [n1],
        "beds":      [b1, b2, b3],
        "equipment": [eq1, eq2],
    })


# ---------------------------------------------------------------------------
# 9. Module Self-Test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 65)
    print("  Block 1 — Knowledge Base Self-Test")
    print("=" * 65)

    env, kb = create_sample_scenario()

    print(f"\nEnvironment: {env}")
    print(f"Knowledge Base: {kb}")
    print(f"Total FOL facts: {len(kb)}")

    print("\n--- Registered Patients ---")
    for f in sorted(kb.query(predicate="Patient")):
        print(f"  {f}")

    print("\n--- Ages ---")
    for f in sorted(kb.query(predicate="Age")):
        print(f"  {f}")

    print("\n--- Symptoms ---")
    for f in sorted(kb.query(predicate="HasSymptom")):
        print(f"  {f}")

    print("\n--- Derived Clinical Threshold Facts ---")
    for pred_name in ["LowBloodPressure", "HighHeartRate", "LowOxygen",
                      "HighFever", "HighRespiratoryRate"]:
        for f in sorted(kb.query(predicate=pred_name)):
            print(f"  [OK] {f}")

    print("\n--- Available Resources ---")
    avail = env.get_available_resources()
    print(f"  Doctors:   {[d.doctor_id for d in avail['doctors']]}")
    print(f"  Nurses:    {[n.nurse_id  for n in avail['nurses']]}")
    print(f"  ER Beds:   {[b.bed_id    for b in avail['beds_emergency']]}")
    print(f"  ICU Beds:  {[b.bed_id    for b in avail['beds_icu']]}")
    print(f"  Equipment: {[e.equipment_id for e in avail['equipment']]}")

    print("\n--- Waiting Patients ---")
    for p in env.waiting_patients:
        print(f"  {p.patient_id}: age={p.age}, symptoms={p.symptoms}, severity={p.severity.name}")

    print("\n--- Assigning D1 -> P1, B3 -> P1 ---")
    env.assign_doctor_to_patient("P1", "D1")
    env.assign_bed_to_patient("P1", "B3")
    print(f"  P1 status:    {env.patients['P1'].status.name}")
    print(f"  D1 available: {env.doctors['D1'].available}")
    print(f"  B3 available: {env.beds['B3'].available}")

    kb = env.update_state(kb)
    print(f"  KB AssignedDoctor(P1,...): {kb.query(predicate='AssignedDoctor', arg0='P1')}")

    env_copy = env.deep_copy()
    env_copy.discharge_patient("P1")
    print("\n--- After Discharge in COPY ---")
    print(f"  Copy P1 status:     {env_copy.patients['P1'].status.name}")
    print(f"  Original P1 status: {env.patients['P1'].status.name} (unchanged)")

    print("\n" + "=" * 65)
    print("  All self-tests passed.")
    print("=" * 65)
