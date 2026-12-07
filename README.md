# Integrated Intelligent Agent for Emergency Management

**GL4 Artificial Intelligence Project 2026** · educational simulation and decision-support
prototype: **no real diagnosis or treatment, no LLM**.

One agent whose techniques cooperate, none of them deciding alone:

```
 JSON scenario / console (M4)
   -> perceive(event)        environment + KB facts with provenance      (Block 1, M1)
   -> ML / DL                ML_Risk, DL_Risk facts                       (Block 3, M2)
   -> forward chaining       HighRisk, CriticalRisk, RequiresICU ...      (Block 2, M1)
      + resolution proof
   -> UCS and A*             resource allocation (cost, explored states)  (Block 4, M3)
   -> STRIPS planner         ordered, validated actions                   (Block 5, M3)
   -> execution              action by action, preconditions re-checked   (Block 6, M4)
   -> change detection       event => plan obsolete => new decision v(n+1)
```

## Setup

Python 3.10 to 3.13 (torch has no wheels for newer versions yet).

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
```

The trained models are already in `models/`. Without torch, add `--mock` to every
command: the agent then uses the fake predictor of `src/mocks.py`.

## Running the agent

```powershell
.venv\Scripts\python main.py run data/scenarios/scenario1_full.json
.venv\Scripts\python main.py run data/scenarios/scenario2_icu_unavailable.json --details
.venv\Scripts\python main.py run data/scenarios/scenario3_deterioration.json --json report.json
.venv\Scripts\python main.py query data/scenarios/scenario1_full.json "RequiresICU(P1)"
.venv\Scripts\python main.py interactive data/scenarios/scenario1_full.json
```

| Scenario file | Guide | What happens |
|---|---|---|
| `scenario1_full.json` | 4.1 | P1 -> D1 + ICU1, P2 -> D2 + EB1, P3 -> R1, then the plan is executed |
| `scenario2_icu_unavailable.json` | 4.2 | P4 (critical) arrives and ICU1 fails: plan v1 is obsolete, v2 uses monitored ER beds |
| `scenario3_deterioration.json` | 4.3 | new vitals for P2: DL predicts Critical, P1 and P2 compete for ICU1 |

Interactive commands: `step`, `finish`, `add-patient <file|json>`, `unavailable <id>`,
`available <id>`, `vitals P2 hr=130 sbp=82 spo2=86`, `query RequiresICU(P1)`, `facts P1`,
`trace`, `decision`, `status`, `quit`.

Scenario format: `{"name", "environment": {patients, doctors, beds, rooms}, "events": [...]}`
with events `NEW_PATIENT`, `RESOURCE_UNAVAILABLE`, `RESOURCE_AVAILABLE`, `VITALS_UPDATE`
(see `src/intelligent_agent.py`).

## Decision rules worth knowing

* Any event makes the running plan obsolete; it is dropped, never continued.
* Search relaxes constraints only when it must, at a cost: monitored ER bed instead of ICU,
  General doctor instead of a missing specialist, or waiting (penalty weighted by severity).
  Every relaxation is listed in the decision as a compromise.
* Two critical patients and one ICU bed: the higher learned Critical probability
  (max of ML and DL) gets the bed, as long as the transfer has not been done.

## Tests

```powershell
.venv\Scripts\python tests.py            # M1
.venv\Scripts\python tests_m2.py         # M2
.venv\Scripts\python tests_agent.py      # M4 integration (real-model tests skipped without torch)
cd src; ..\.venv\Scripts\python -m unittest discover -s search -t .; ..\.venv\Scripts\python -m unittest discover -s planning -t .
```

See `DEMO.md` for the demonstration script, `README_M2.md` for Block 3.

---

# Member M1 — Blocks 1 & 2: Knowledge Representation & Logical Reasoning

**GL4 Artificial Intelligence Project:** Integrated Intelligent Agent for Emergency Management *(educational simulation prototype — no real medical diagnosis or treatment)*  
**Responsible:** Member M1 : Minyar Frifita  
**Deliverables:**
- `src/knowledge_base.py` *(Block 1)*
- `src/reasoning_engine.py` *(Block 2)*
- `tests.py` *(M1 Unit Tests)*

---

## 1. Architecture & Role in the System

Module M1 provides the **shared semantic and logical layer** used by all other team members:

```
  JSON / Form Inputs (M4)
          │  load_environment(json)
          ▼
  [Block 1] src/knowledge_base.py
    • Entities: Patient, Doctor, Nurse, Bed, Equipment
    • FOL Facts: Fact(predicate, *args) + provenance (user / ML / DL / rule)
    • EnvironmentState: mutable state, assignments, clone()
    • AGENT_OBJECTIVES: 5 formal agent objectives
          │  facts_from_kb(kb)
          ▼
  [Block 2] src/reasoning_engine.py
    • Robinson Unification: unify(t1, t2) with occurs-check
    • Forward Chaining: forward_chain(kb) with built-in GE / LT comparisons
    • Backward Chaining & Resolution Refutation: resolve(kb, query)
    • 20+ Medical Rules (R1–R20) including ML_Risk / DL_Risk integration
          │  get_requirements(kb)
          ▼
  M3 (UCS/A* Search & STRIPS Planning) · M4 (Agent & Interface)
```

---

## 2. Public Contract M1 (for M2, M3, and M4)

| Function / Symbol | Module | Input → Output |
|---|---|---|
| `KB.add_fact(fact, source)` | `src/knowledge_base.py` | Adds a fact with provenance (`user`, `ML`, `DL`, `rule`, `system`) |
| `KB.retract(...)` / `KB.retract_by_source(src)` | `src/knowledge_base.py` | Retracts facts by pattern or by source |
| `load_environment(json_input)` | `src/knowledge_base.py` | Loads JSON (string, file path, or dict) → `(EnvironmentState, KnowledgeBase)` |
| `AGENT_OBJECTIVES` | `src/knowledge_base.py` | List of the 5 formal agent objectives |
| `unify(x, y)` | `src/reasoning_engine.py` | Robinson unification → MGU substitution dict or `None` |
| `forward_chain(kb)` | `src/reasoning_engine.py` | Forward chaining (with `GE`/`LT`) → `(all_facts, trace)` + inserts `source='rule'` |
| `resolve(kb, query)` | `src/reasoning_engine.py` | Resolution refutation (e.g., `'RequiresICU(P1)'`) → `ProofResult` with trace |
| `get_requirements(kb)` | `src/reasoning_engine.py` | Synthesizes patient requirements for M3 (`icu`, `er_bed`, `exam_room`, `specialist`, `priority`) |

---

## 3. Usage Examples for Team Members

### For M2 (Injecting ML / DL Predictions)
```python
from src.knowledge_base import Fact

# Insert ML/DL predictions into the KB with their provenance
kb.add_fact(Fact("ML_Risk", "P1", "High", 0.87), source="ML")
kb.add_fact(Fact("DL_Risk", "P1", "Critical", 0.91), source="DL")
```

### For M3 (Extracting Requirements & Cloning State)
```python
from src.reasoning_engine import get_requirements

reqs = get_requirements(kb)
# reqs["P1"] -> {'icu': True, 'er_bed': False, 'exam_room': False,
#                'urgent_evaluation': True, 'specialist': 'Cardiology',
#                'priority': 1, 'risk_level': 'Critical'}

env_copy = env.clone()  # isolated deep copy for UCS / A*
```

### For M4 (Loading JSON, Reasoning & Resolution Proof)
```python
from src.knowledge_base import load_environment
from src.reasoning_engine import forward_chain, resolve

env, kb = load_environment(json_data)
all_facts, trace = forward_chain(kb)
proof = resolve(kb, "RequiresICU(P1)")
print(proof)  # PROVED + full resolution trace
```

---

## 4. Running Tests & Self-Checks

```bash
python tests.py
python src/knowledge_base.py
python src/reasoning_engine.py
```
