# Demonstration script (about 15 minutes)

Educational simulation: say it at the start. No real diagnosis or treatment, no LLM.

Before the session: open a terminal in the project folder, run the tests once
(`.venv\Scripts\python tests_agent.py`), and keep this file open.

Fallback if torch fails on the demo machine: add `--mock` to every command. The
output has the same structure, but the ML/DL numbers differ, and in scenario 3
the ICU goes to P2 instead of P1 (the mock gives P2 the higher Critical score).

## 1. Complete scenario (guide 4.1), about 6 min

```powershell
.venv\Scripts\python main.py run data/scenarios/scenario1_full.json --details
```

Walk through decision v1 from top to bottom. Each member comments on their own section:

| Section in the output | Who | What to say |
|---|---|---|
| `[M2 ML/DL] predictions` | M2 | ML reads the current vital signs, DL reads the t1..t5 sequence. P1 is Critical for both (0.93 / 0.89). These become the `ML_Risk` / `DL_Risk` facts. |
| `[M1 reasoning]` + `resolution RequiresICU(P1)?` | M1 | Derived facts, never typed by hand. The proof starts from NOT RequiresICU(P1) and ends with the empty clause, going through rule R8 (CriticalRisk -> RequiresICU). |
| `[M1 -> M3] requirements` | M1 / M3 | The handover between reasoning and search: ICU, ER bed, room, specialist, priority. |
| `[M3 search] UCS vs A*` | M3 | Same optimal cost, A* explores 9 states instead of 42. Explain the admissible heuristic. |
| allocation + `!` compromises | M3 | P1 -> D1 + ICU1, P2 -> D2 + EB1, P3 -> R1. Compromises are explicit: D2 replaces a specialist, P3 waits for a doctor. |
| `[M3 planning]` | M3 | 11 actions, ordered by preconditions: no transfer before the reservation. |
| `execute v1: ...` lines | M4 | Each action is re-checked against the current state before it is executed. |

Optional (M3): show that a plan in the wrong order is rejected:

```powershell
.venv\Scripts\python tests_agent.py TestPlannerAndSearch.test_rejects_transfer_before_reservation -v
```

## 2. Dynamic scenario 1: P4 arrives and ICU1 fails (guide 4.2), about 4 min

```powershell
.venv\Scripts\python main.py run data/scenarios/scenario2_icu_unavailable.json
```

M4 drives this part. Point at, in order:
1. `execute v1: AssignDoctor(P1, D1)`: the plan had started.
2. `EVENT` and `DETECTED` lines: `precondition of ReserveICUBed(P1, ICU1) is now false`. Plan v1 is dropped, not continued.
3. Decision v2: M2 shows that ML/DL run only for the new patient P4; M1 shows `RequiresICU(P4)`; M3 shows that both critical patients get monitored ER beds.
4. The `~` lines list exactly what changed between v1 and v2.

## 3. Dynamic scenario 2: P2 deteriorates (guide 4.3), about 3 min

```powershell
.venv\Scripts\python main.py run data/scenarios/scenario3_deterioration.json
```

- M2: new measurements of P2, and DL now predicts Critical (0.91).
- M1: `CriticalRisk(P2)` and `RequiresICU(P2)` are derived (`~ P2 risk Moderate -> Critical`).
- M3 / M4: P1 and P2 compete for ICU1. Rule: the higher learned Critical probability wins as long as the transfer has not been done. P1 (0.93) keeps it and P2 gets a monitored ER bed.

## 4. Live interaction (if time allows), about 2 min

```powershell
.venv\Scripts\python main.py interactive data/scenarios/scenario1_full.json
```

```
step 2
unavailable ICU1 maintenance
vitals P3 hr=130 sbp=80 spo2=85
facts P3
query RequiresICU(P3)
finish
quit
```

Each command is an event: show the new decision appear immediately, then `facts P3`
with the source of every fact (user, ML, DL, rule, agent).

## Expected questions

- **Why not let ML decide directly?** ML/DL only give evidence. The rules make the decision explainable (with a proof), and search checks that resources are available.
- **What if no ICU bed exists?** In strict mode the search fails. The agent uses relaxed mode, where a monitored ER bed costs more and is reported as a compromise.
- **Is the plan always valid?** The planner applies an action only if its preconditions hold, `validate_plan` replays the plan, and execution re-checks every action against the live state.
