"""
Command-line interface of the integrated agent (Block 6, M4)
============================================================
Educational simulation - no real diagnosis or treatment, no LLM.

    python main.py run data/scenarios/scenario1_full.json
    python main.py run data/scenarios/scenario2_icu_unavailable.json --details
    python main.py run data/scenarios/scenario3_deterioration.json --json out.json
    python main.py interactive data/scenarios/scenario1_full.json
    python main.py query data/scenarios/scenario1_full.json "RequiresICU(P1)"

--mock uses the fake ML/DL predictor of src/mocks.py (no torch needed).
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from intelligent_agent import Agent, Decision  # noqa: E402

LINE = "=" * 78


# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------

def show_decision(d: Decision, details: bool = True) -> None:
    print(LINE)
    print(f"DECISION v{d.version}  (tick {d.tick})  status: {d.status}")
    print(LINE)
    print("Trigger      : " + "; ".join(d.trigger))
    if d.detected:
        print("[M4 detection] previous plan dropped because:")
        for reason in d.detected:
            print(f"   - {reason}")

    print("\n[M2 ML/DL] predictions")
    for pid, pred in sorted(d.predictions.items()):
        ml = pred.get("ML")
        dl = pred.get("DL")
        fmt = lambda x: f"{x[0]} ({x[1]:.2f})" if x else "-"
        print(f"   {pid}: ML={fmt(ml):<18} DL={fmt(dl)}")
    if details:
        print("   facts added to the KB: " + ", ".join(d.learned_facts))

    print("\n[M1 reasoning] derived conclusions")
    for pid in sorted(d.conclusions):
        print(f"   {pid}: " + ", ".join(sorted(d.conclusions[pid])))
    for query, proof in d.proofs.items():
        print(f"   resolution {query}? -> {'PROVED' if proof['proved'] else 'not proved'}"
              f" ({proof['steps']} steps)")
        if details:
            for step in proof["trace"][:8]:
                print(f"      {step}")

    print("\n[M1 -> M3] requirements")
    print(f"   {'patient':<8}{'risk':<10}{'prio':<6}{'ICU':<5}{'ER':<5}{'room':<6}specialist")
    for pid, r in sorted(d.requirements.items()):
        print(f"   {pid:<8}{r['risk_level']:<10}{r['priority']:<6}{'x' if r['icu'] else '':<5}"
              f"{'x' if r['er_bed'] else '':<5}{'x' if r['exam_room'] else '':<6}"
              f"{r.get('specialist') or '-'}")

    if d.search_stats:
        print("\n[M3 search] UCS vs A*")
        print(f"   {'algo':<8}{'cost':<10}{'explored':<10}time (ms)")
        for algo, st in d.search_stats.items():
            print(f"   {algo:<8}{st['cost']:<10}{st['explored_states']:<10}{st['time_ms']}")
    print("   allocation:")
    for pid in sorted(d.requirements):
        res = d.allocation.get(pid, {})
        print(f"     {pid} -> " + (", ".join(f"{k}={v}" for k, v in sorted(res.items()))
                                  or "waiting"))
    for item in d.compromises:
        print(f"     ! {item}")

    if d.plan:
        print(f"\n[M3 planning] {'valid' if d.plan_valid else 'INVALID'} plan, "
              f"{len(d.plan)} actions")
        for i, action in enumerate(d.plan, 1):
            print(f"   {i:>2}. {action}")
    if d.changes:
        print("\n[M4] changes compared with the previous decision")
        for change in d.changes:
            print(f"   ~ {change}")
    if d.error:
        print(f"\nerror: {d.error}")
    print()


def show_run(agent: Agent, report: dict, details: bool) -> None:
    print(LINE)
    print(f"SCENARIO: {report['scenario']}")
    if agent.scenario.get("description"):
        print(agent.scenario["description"])
    print(LINE)
    shown = set()
    for item in report["timeline"]:
        if item["kind"] == "decision":
            show_decision(agent.decisions[item["version"] - 1], details)
            shown.add(item["version"])
        elif item["kind"] == "execute":
            print(f"[t={item['tick']}] execute v{item['version']}: {item['text']}")
        elif item["kind"] == "event":
            print(f"\n[t={item['tick']}] EVENT    {item['text']}")
        else:
            print(f"[t={item['tick']}] DETECTED {item['text']}")
    print(LINE)
    print(f"End at tick {report['final_tick']} - plan status {report['plan_status']}")
    print(f"Decisions: {len(report['decisions'])}  executed actions: {len(report['executed'])}")
    fa = report["final_assignments"]
    print(f"Doctors {fa['doctors']}  beds {fa['beds']}  rooms {fa['rooms']}")


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def make_agent(scenario: str, mock: bool) -> Agent:
    predictor = None
    if mock:
        from mocks import MockPredictor
        predictor = MockPredictor()
    return Agent(scenario, predictor=predictor)


def cmd_run(args) -> int:
    agent = make_agent(args.scenario, args.mock)
    report = agent.run_scenario(actions_per_tick=args.per_tick)
    show_run(agent, report, args.details)
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"report written to {args.json}")
    return 0


def cmd_query(args) -> int:
    agent = make_agent(args.scenario, args.mock)
    agent.decide()
    proof = agent.prove(args.query)
    print(f"{args.query}? -> {'PROVED' if proof.proved else 'NOT PROVED'}")
    for step in proof.trace:
        print(f"   {step}")
    return 0 if proof.proved else 1


VITAL_KEYS = {"hr": "heart_rate", "heart_rate": "heart_rate", "sbp": "systolic_bp",
              "bp": "systolic_bp", "systolic_bp": "systolic_bp", "spo2": "spo2",
              "temp": "temperature", "temperature": "temperature",
              "rr": "resp_rate", "resp_rate": "resp_rate"}

HELP = """commands
  status                     current decision and plan status
  step [n]                   execute the next n plan actions (default 1)
  finish                     execute the plan to the end
  add-patient <file|json>    NEW_PATIENT event, e.g. add-patient {"id":"P5","age":60,...}
  unavailable <id> [reason]  RESOURCE_UNAVAILABLE event (doctor, bed or room)
  available <id>             RESOURCE_AVAILABLE event
  vitals <pid> k=v ...       VITALS_UPDATE event, keys: hr sbp spo2 temp rr
  query <Pred(args)>         resolution with trace, e.g. query RequiresICU(P1)
  facts [id]                 KB facts with their source (user, ML, DL, rule, agent)
  trace [n]                  last n trace entries (default 15)
  decision                   full display of the current decision
  quit"""


def interactive(agent: Agent) -> None:
    """Structured console interface: every input becomes an event and facts."""
    show_decision(agent.decide(), details=False)
    print(HELP)
    while True:
        try:
            line = input(f"\n[t={agent.tick} v{agent.version} {agent.plan_status}]> ").strip()
        except EOFError:
            break
        if not line:
            continue
        cmd, _, rest = line.partition(" ")
        try:
            if cmd in ("quit", "exit", "q"):
                break
            elif cmd == "help":
                print(HELP)
            elif cmd == "status":
                print(agent.current_decision.summary())
                print(f"plan status: {agent.plan_status}, remaining: "
                      + " -> ".join(map(str, agent.plan_queue)))
            elif cmd == "decision":
                show_decision(agent.current_decision)
            elif cmd in ("step", "finish"):
                n = 10_000 if cmd == "finish" else int(rest or 1)
                for _ in range(n):
                    agent.tick += 1
                    action = agent.execute_step()
                    if action is None:
                        break
                    print(f"  [t={agent.tick}] executed {action}")
                print(f"plan status: {agent.plan_status}")
            elif cmd in ("add-patient", "unavailable", "available", "vitals"):
                agent.tick += 1
                if cmd == "add-patient":
                    src = rest.strip()
                    patient = json.loads(src) if src.startswith("{") else \
                        json.loads(Path(src).read_text(encoding="utf-8"))
                    event = {"type": "NEW_PATIENT", "patient": patient}
                elif cmd == "vitals":
                    parts = shlex.split(rest)
                    vitals = {VITAL_KEYS[k.lower()]: float(v)
                              for k, v in (p.split("=") for p in parts[1:])}
                    event = {"type": "VITALS_UPDATE", "patient_id": parts[0], "vitals": vitals}
                else:
                    rid, _, reason = rest.partition(" ")
                    event = {"type": "RESOURCE_UNAVAILABLE" if cmd == "unavailable"
                             else "RESOURCE_AVAILABLE", "resource_id": rid,
                             "reason": reason or None}
                event["tick"] = agent.tick
                for change in agent.perceive(event):
                    print(f"  perceived: {change}")
                show_decision(agent.decide(), details=False)
            elif cmd == "query":
                proof = agent.prove(rest.strip())
                print(f"{rest.strip()}? -> {'PROVED' if proof.proved else 'NOT PROVED'}")
                for step in proof.trace:
                    print(f"   {step}")
            elif cmd == "facts":
                for fact, source in agent.kb.get_facts_with_sources():
                    if not rest or rest.strip() in map(str, fact.args):
                        print(f"  [{source:<5}] {fact}")
            elif cmd == "trace":
                for entry in agent.trace[-int(rest or 15):]:
                    print(f"  [t={entry['tick']}] {entry['component']:<10} {entry['message']}")
            else:
                print(f"unknown command {cmd!r}; type help")
        except Exception as exc:   # the console must survive bad input
            print(f"error: {exc}")


def cmd_interactive(args) -> int:
    interactive(make_agent(args.scenario, args.mock))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Integrated AI agent for emergency management (educational simulation).")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run", help="replay a scenario file tick by tick")
    p.add_argument("scenario")
    p.add_argument("--mock", action="store_true", help="fake ML/DL (no torch)")
    p.add_argument("--per-tick", type=int, default=1, help="plan actions executed per tick")
    p.add_argument("--details", action="store_true", help="learned facts and proof traces")
    p.add_argument("--json", help="write the full report (decisions, trace) to this file")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("interactive", help="console: add patients, resources, vitals")
    p.add_argument("scenario")
    p.add_argument("--mock", action="store_true")
    p.set_defaults(func=cmd_interactive)

    p = sub.add_parser("query", help="resolution proof after the first decision")
    p.add_argument("scenario")
    p.add_argument("query")
    p.add_argument("--mock", action="store_true")
    p.set_defaults(func=cmd_query)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
