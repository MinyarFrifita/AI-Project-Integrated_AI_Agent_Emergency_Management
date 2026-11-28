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
