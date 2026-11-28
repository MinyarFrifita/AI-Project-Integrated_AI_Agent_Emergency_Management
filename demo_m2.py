"""Démo M2 (Bloc 3) : saisie de P1 -> ML_Risk -> DL_Risk -> arrivée dans la KB -> raisonnement M1."""
import json
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
from src.knowledge_base import load_environment
from src.m2_bridge import inject_predictions, predict_patient
from src.reasoning_engine import forward_chain, get_requirements, resolve

scenario = json.loads((Path(__file__).parent / "data" / "m2_demo_scenario.json").read_text())
env, kb = load_environment(scenario)            # M1 : JSON -> faits (history ignorée par M1)

print("=== 1. Prédictions M2 ===")
for p in scenario["patients"]:
    r = predict_patient(p)
    print(f"{p['id']}: ML={r['ML']}  DL={r['DL']}")
    inject_predictions(kb, p)                   # faits avec provenance ML / DL

print("\n=== 2. Faits appris dans la KB (avec provenance) ===")
for f, src in kb.get_facts_with_sources():
    if src in ("ML", "DL"):
        print(f"  [{src:2s}] {f}")

print("\n=== 3. Raisonnement symbolique M1 (chaînage avant) ===")
_, trace = forward_chain(kb)
for f, src in kb.get_facts_with_sources():
    if src == "rule" and f.predicate in ("CriticalRisk", "HighRisk", "RequiresICU", "RequiresUrgentEvaluation"):
        print(f"  [rule] {f}")

print("\n=== 4. Résolution RequiresICU(P1)? ===")
proof = resolve(kb, "RequiresICU(P1)")
print("  proved =", proof.proved, "| étapes =", len(proof.trace))

print("\n=== 5. Besoins transmis à M3 ===")
for pid, req in get_requirements(kb).items():
    print(f"  {pid}: {req}")
