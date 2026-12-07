"""
Block 2: Logical Reasoning, Deduction, Unification & Resolution
================================================================

Reasoning engine for the Integrated Intelligent Agent for Emergency Management.
Implements Robinson's unification algorithm, forward chaining, backward chaining
with resolution, and a comprehensive set of medical triage rules.

This module provides:
    - Term representation for first-order logic (variables, constants, compound terms)
    - Robinson's unification algorithm
    - Rule-based inference (IF-THEN rules with predicate antecedents)
    - Forward chaining with inference traces
    - Backward chaining / resolution with proof traces
    - A medical rules set (15+ rules) for emergency triage
    - Integration interface with the KnowledgeBase from Block 1

Usage:
    from reasoning_engine import InferenceEngine, Term, Rule, get_medical_rules
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple, Union


# ---------------------------------------------------------------------------
# 1. Term representation for first-order logic
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Term:
    """Represents a first-order logic term.

    A term is either:
      - A variable:  Term('?x')           → is_variable == True
      - A constant:  Term('ChestPain')    → is_variable == False, args == ()
      - A compound:  Term('HasSymptom', (Term('?x'), Term('ChestPain')))

    Variables are identified by a '?' prefix.

    Attributes:
        name: The functor / symbol name.
        args: Tuple of sub-terms (empty for atoms / variables).
    """

    name: str
    args: Tuple['Term', ...] = ()

    # --- convenience properties ------------------------------------------

    @property
    def is_variable(self) -> bool:
        """True when the term is a logic variable (name starts with '?')."""
        return self.name.startswith('?') and len(self.args) == 0

    @property
    def is_constant(self) -> bool:
        """True when the term is a ground constant (not a variable, no args)."""
        return not self.name.startswith('?') and len(self.args) == 0

    @property
    def is_compound(self) -> bool:
        """True when the term is a compound functor/predicate."""
        return len(self.args) > 0

    # --- helpers ---------------------------------------------------------

    def __repr__(self) -> str:
        if self.args:
            return f"{self.name}({', '.join(repr(a) for a in self.args)})"
        return self.name

    def __str__(self) -> str:
        if self.args:
            return f"{self.name}({', '.join(str(a) for a in self.args)})"
        return self.name


def var(name: str) -> Term:
    """Shorthand to create a variable term (auto-prefixes '?' if missing)."""
    if not name.startswith('?'):
        name = '?' + name
    return Term(name)


def const(name: str) -> Term:
    """Shorthand to create a constant term."""
    return Term(name)


def pred(name: str, *args: Term) -> Term:
    """Shorthand to create a compound predicate / functor term."""
    return Term(name, tuple(args))


# ---------------------------------------------------------------------------
# Helper: apply a substitution to a term
# ---------------------------------------------------------------------------

Substitution = Dict[str, Term]


def apply_substitution(term: Term, subst: Substitution) -> Term:
    """Recursively apply *subst* to *term*, replacing variables.

    Args:
        term: The term to transform.
        subst: Mapping from variable names to their bound terms.

    Returns:
        A new term with all substitutions applied (transitively).
    """
    if term.is_variable:
        if term.name in subst:
            # Apply transitively – the bound value may itself contain vars.
            return apply_substitution(subst[term.name], subst)
        return term
    if term.is_constant:
        return term
    # Compound: recurse into arguments.
    new_args = tuple(apply_substitution(a, subst) for a in term.args)
    return Term(term.name, new_args)


def _occurs_check(var_name: str, term: Term, subst: Substitution) -> bool:
    """Return True if *var_name* occurs anywhere inside *term* (after applying subst).

    This prevents infinite structures during unification.
    """
    term = apply_substitution(term, subst)
    if term.is_variable:
        return term.name == var_name
    if term.is_constant:
        return False
    return any(_occurs_check(var_name, a, subst) for a in term.args)


# ---------------------------------------------------------------------------
# 2. Robinson's Unification Algorithm
# ---------------------------------------------------------------------------

def unify(term1: Term, term2: Term, subst: Optional[Substitution] = None) -> Optional[Substitution]:
    """Robinson's unification algorithm for first-order logic terms.

    Attempts to find a most-general unifier (MGU) for *term1* and *term2*.

    Args:
        term1: First term.
        term2: Second term.
        subst: An existing substitution to extend (default: empty).

    Returns:
        A substitution dict mapping variable names → Term if unification
        succeeds, or ``None`` if the terms cannot be unified.

    Examples:
        >>> unify(pred('P', var('x')), pred('P', const('A')))
        {'?x': A}
        >>> unify(pred('P', var('x')), pred('Q', const('A')))  # different functors
        # returns None
    """
    if subst is None:
        subst = {}

    # Apply current substitution first.
    t1 = apply_substitution(term1, subst)
    t2 = apply_substitution(term2, subst)

    # Identical after substitution → already unified.
    if t1 == t2:
        return subst

    # Variable cases.
    if t1.is_variable:
        return _unify_variable(t1.name, t2, subst)
    if t2.is_variable:
        return _unify_variable(t2.name, t1, subst)

    # Both are compound – check functor name and arity.
    if t1.name != t2.name:
        return None
    if len(t1.args) != len(t2.args):
        return None

    # Both constants with same name (already handled by t1 == t2).
    if t1.is_constant and t2.is_constant:
        return subst if t1.name == t2.name else None

    # Recurse on arguments.
    for a1, a2 in zip(t1.args, t2.args):
        subst = unify(a1, a2, subst)
        if subst is None:
            return None
    return subst


def _unify_variable(var_name: str, term: Term, subst: Substitution) -> Optional[Substitution]:
    """Bind *var_name* to *term* in *subst*, with occurs-check."""
    if var_name in subst:
        return unify(subst[var_name], term, subst)
    if term.is_variable and term.name in subst:
        return unify(Term(var_name), subst[term.name], subst)
    if _occurs_check(var_name, term, subst):
        return None  # Would create an infinite term.
    new_subst = dict(subst)
    new_subst[var_name] = term
    return new_subst


# ---------------------------------------------------------------------------
# 3. Rule class
# ---------------------------------------------------------------------------

@dataclass
class Rule:
    """An IF-THEN production rule.

    Attributes:
        antecedents: List of predicate terms that must all hold (conjunction).
        consequent:  The predicate term derived when all antecedents match.
        name:        A human-readable label for the rule.

    Example:
        Rule(
            antecedents=[pred('HasSymptom', var('x'), const('ChestPain')),
                         pred('LowBloodPressure', var('x'))],
            consequent=pred('HighRisk', var('x')),
            name='ChestPain+LowBP→HighRisk'
        )
    """

    antecedents: List[Term]
    consequent: Term
    name: str = ""

    def __repr__(self) -> str:
        ant_str = ' ∧ '.join(str(a) for a in self.antecedents)
        return f"Rule({self.name or '?'}: {ant_str} → {self.consequent})"


# ---------------------------------------------------------------------------
# 4. Inference Trace
# ---------------------------------------------------------------------------

@dataclass
class InferenceStep:
    """Records one step of an inference trace.

    Attributes:
        rule_name:    Which rule fired.
        substitution: The variable bindings used.
        derived_fact: The new fact produced.
        method:       'forward' or 'backward'.
    """

    rule_name: str
    substitution: Substitution
    derived_fact: Term
    method: str = "forward"

    def __repr__(self) -> str:
        sub_str = ', '.join(f'{k}={v}' for k, v in self.substitution.items())
        return (f"[{self.method}] {self.rule_name}: "
                f"{{{sub_str}}} ⊢ {self.derived_fact}")


@dataclass
class ProofResult:
    """Result returned by backward chaining / resolution.

    Attributes:
        proved:  Whether the query was proved.
        trace:   List of inference steps forming the proof.
        query:   The original query term.
    """

    proved: bool
    trace: List[InferenceStep]
    query: Term

    def __repr__(self) -> str:
        status = "PROVED" if self.proved else "NOT PROVED"
        lines = [f"Query: {self.query} → {status}"]
        for step in self.trace:
            lines.append(f"  {step}")
        return '\n'.join(lines)


# ---------------------------------------------------------------------------
# 5. InferenceEngine
# ---------------------------------------------------------------------------

class InferenceEngine:
    """Core inference engine supporting forward & backward chaining with resolution.

    The engine maintains a set of rules and can derive new facts from a
    knowledge base (represented as a set of ground ``Term`` objects).

    Example usage::

        engine = InferenceEngine()
        engine.load_medical_rules()

        facts = {
            pred('Patient', const('P1')),
            pred('HasSymptom', const('P1'), const('ChestPain')),
            pred('LowBloodPressure', const('P1')),
        }

        new_facts, trace = engine.forward_chain(facts)
        result = engine.backward_chain(facts, pred('HighRisk', const('P1')))
    """

    def __init__(self, load_defaults: bool = True) -> None:
        self._rules: List[Rule] = []
        self._rule_counter: int = 0
        if load_defaults:
            self.load_medical_rules()

    def load_medical_rules(self) -> None:
        """Load standard medical triage rules."""
        for rule in get_medical_rules():
            self.add_rule(rule)

    # --- Rule management -------------------------------------------------

    def add_rule(self, rule: Rule) -> None:
        """Register a new inference rule.

        Args:
            rule: The ``Rule`` to add.
        """
        if not rule.name:
            self._rule_counter += 1
            rule.name = f"R{self._rule_counter}"
        self._rules.append(rule)

    def get_rules(self) -> List[Rule]:
        """Return a copy of the current rule list."""
        return list(self._rules)

    def clear_rules(self) -> None:
        """Remove all rules."""
        self._rules.clear()
        self._rule_counter = 0

    # --- Forward Chaining ------------------------------------------------

    def forward_chain(
        self,
        facts: Set[Term],
        max_iterations: int = 100,
    ) -> Tuple[Set[Term], List[InferenceStep]]:
        """Derive all possible new facts via forward chaining.

        Starting from *facts*, repeatedly applies all rules whose antecedents
        are satisfied until no new facts can be derived (fixed-point) or
        *max_iterations* is reached.

        Args:
            facts: Initial set of ground fact terms.
            max_iterations: Safety limit to prevent infinite loops.

        Returns:
            Tuple of (all_facts, trace) where *all_facts* is the union of
            original + derived facts, and *trace* records every firing step.
        """
        all_facts: Set[Term] = set(facts)
        trace: List[InferenceStep] = []

        for _ in range(max_iterations):
            new_this_round: Set[Term] = set()

            for rule in self._rules:
                # Find all substitutions that satisfy every antecedent.
                bindings = self._match_antecedents(rule.antecedents, all_facts)

                for subst in bindings:
                    derived = apply_substitution(rule.consequent, subst)
                    if derived not in all_facts:
                        new_this_round.add(derived)
                        clean_subst = {k: apply_substitution(v, subst)
                                       for k, v in subst.items()}
                        trace.append(InferenceStep(
                            rule_name=rule.name,
                            substitution=clean_subst,
                            derived_fact=derived,
                            method="forward",
                        ))

            if not new_this_round:
                break  # Fixed point reached.
            all_facts |= new_this_round

        return all_facts, trace

    # --- Backward Chaining -----------------------------------------------

    def backward_chain(
        self,
        facts: Set[Term],
        query: Term,
        max_depth: int = 50,
    ) -> ProofResult:
        """Prove or disprove *query* via backward chaining.

        Starting from the query, searches for rules whose consequent unifies
        with the query, then recursively tries to prove each antecedent.

        Args:
            facts: Set of known ground facts.
            query: The goal term to prove.
            max_depth: Maximum recursion depth.

        Returns:
            A ``ProofResult`` indicating success/failure with a proof trace.
        """
        trace: List[InferenceStep] = []
        proved = self._backward_prove(query, facts, {}, trace, max_depth, 0)
        return ProofResult(proved=proved, trace=trace, query=query)

    def _backward_prove(
        self,
        goal: Term,
        facts: Set[Term],
        subst: Substitution,
        trace: List[InferenceStep],
        max_depth: int,
        depth: int,
    ) -> bool:
        """Recursively prove *goal* via backward chaining."""
        if depth > max_depth:
            return False

        goal_resolved = apply_substitution(goal, subst)

        # Built-in comparison predicates: GE(a, b), LT(a, b)
        if goal_resolved.name in ("GE", "LT", "ProbAboveThreshold") and len(goal_resolved.args) == 2:
            if self._eval_comparison(goal_resolved):
                trace.append(InferenceStep(
                    rule_name=f"BUILTIN_{goal_resolved.name}",
                    substitution={},
                    derived_fact=goal_resolved,
                    method="backward",
                ))
                return True
            return False

        # Base case: check if goal already in facts.
        for fact in facts:
            s = unify(goal_resolved, fact)
            if s is not None:
                trace.append(InferenceStep(
                    rule_name="FACT",
                    substitution=s,
                    derived_fact=apply_substitution(goal_resolved, s),
                    method="backward",
                ))
                return True

        # Try each rule whose consequent can unify with goal.
        for rule in self._rules:
            # Rename rule variables to avoid capture.
            renamed_rule = self._rename_variables(rule, depth)

            s = unify(goal_resolved, renamed_rule.consequent)
            if s is None:
                continue

            # Try to prove all antecedents with the current substitution.
            merged_subst = dict(subst)
            merged_subst.update(s)

            all_proved = True
            sub_trace: List[InferenceStep] = []

            for antecedent in renamed_rule.antecedents:
                ant_resolved = apply_substitution(antecedent, merged_subst)
                if not self._backward_prove(ant_resolved, facts, merged_subst,
                                            sub_trace, max_depth, depth + 1):
                    all_proved = False
                    break

            if all_proved:
                derived = apply_substitution(goal_resolved, merged_subst)
                clean_subst = {k: apply_substitution(v, merged_subst)
                               for k, v in s.items()
                               if not k.startswith('?_')}
                trace.extend(sub_trace)
                trace.append(InferenceStep(
                    rule_name=renamed_rule.name,
                    substitution=clean_subst,
                    derived_fact=derived,
                    method="backward",
                ))
                return True

        return False

    # --- Resolution Proof ------------------------------------------------

    def resolution(
        self,
        facts: Set[Term],
        query: Term,
        max_depth: int = 50,
    ) -> ProofResult:
        """Formal resolution-based proof for *query*.

        Uses refutation: negates the query and attempts to derive a
        contradiction (empty clause) using resolution with the rules and facts.

        In practice this is implemented via backward chaining + resolution
        steps that record the clausal form and resolution operations.

        Args:
            facts: Set of known ground facts.
            query: The goal term to prove.
            max_depth: Maximum resolution depth.

        Returns:
            A ``ProofResult`` with the resolution trace.
        """
        trace: List[InferenceStep] = []

        # Step 1: Convert rules to clausal form (implicit – each rule
        #         ¬A1 ∨ ¬A2 ∨ ... ∨ C  is stored as Rule already).
        # Step 2: Negate query → we try to show ¬query leads to contradiction.
        negated_query = pred("NOT", query)
        trace.append(InferenceStep(
            rule_name="NEGATE_QUERY",
            substitution={},
            derived_fact=negated_query,
            method="resolution",
        ))

        # Step 3: Attempt to resolve the negated query against rule consequents.
        proved = self._resolve(query, facts, trace, max_depth, 0, set())

        if proved:
            trace.append(InferenceStep(
                rule_name="EMPTY_CLAUSE",
                substitution={},
                derived_fact=pred("□"),
                method="resolution",
            ))

        return ProofResult(proved=proved, trace=trace, query=query)

    def _resolve(
        self,
        goal: Term,
        facts: Set[Term],
        trace: List[InferenceStep],
        max_depth: int,
        depth: int,
        visited: Set[str],
    ) -> bool:
        """Recursive resolution refutation."""
        if depth > max_depth:
            return False

        goal_key = str(goal) + str(depth)
        if goal_key in visited:
            return False
        visited = visited | {goal_key}

        # Built-in comparison predicates: GE(a, b), LT(a, b)
        if goal.name in ("GE", "LT", "ProbAboveThreshold") and len(goal.args) == 2:
            if self._eval_comparison(goal):
                trace.append(InferenceStep(
                    rule_name=f"RESOLVE_{goal.name}",
                    substitution={},
                    derived_fact=goal,
                    method="resolution",
                ))
                return True
            return False

        # Try resolving with facts.
        for fact in facts:
            s = unify(goal, fact)
            if s is not None:
                resolved_fact = apply_substitution(goal, s)
                trace.append(InferenceStep(
                    rule_name="RESOLVE_FACT",
                    substitution=s,
                    derived_fact=resolved_fact,
                    method="resolution",
                ))
                return True

        # Try resolving with rule consequents.
        for rule in self._rules:
            renamed = self._rename_variables(rule, depth)
            s = unify(goal, renamed.consequent)
            if s is None:
                continue

            # Must resolve all antecedents.
            all_resolved = True
            for ant in renamed.antecedents:
                ant_subst = apply_substitution(ant, s)
                clause_repr = pred("RESOLVE", ant_subst, renamed.consequent)
                trace.append(InferenceStep(
                    rule_name=f"RESOLVE_{renamed.name}",
                    substitution=s,
                    derived_fact=clause_repr,
                    method="resolution",
                ))
                if not self._resolve(ant_subst, facts, trace, max_depth,
                                     depth + 1, visited):
                    all_resolved = False
                    break

            if all_resolved:
                return True

        return False

    # --- Helpers ---------------------------------------------------------

    @staticmethod
    def _rename_variables(rule: Rule, depth: int) -> Rule:
        """Rename all variables in *rule* to avoid capture during proof search.

        Appends ``_<depth>`` to each variable name.
        """
        mapping: Dict[str, str] = {}

        def _collect_vars(term: Term) -> None:
            if term.is_variable:
                if term.name not in mapping:
                    mapping[term.name] = f"{term.name}_{depth}"
            for a in term.args:
                _collect_vars(a)

        for ant in rule.antecedents:
            _collect_vars(ant)
        _collect_vars(rule.consequent)

        def _rename(term: Term) -> Term:
            if term.is_variable:
                return Term(mapping.get(term.name, term.name))
            if term.is_constant:
                return term
            return Term(term.name, tuple(_rename(a) for a in term.args))

        new_ants = [_rename(a) for a in rule.antecedents]
        new_cons = _rename(rule.consequent)
        return Rule(antecedents=new_ants, consequent=new_cons, name=rule.name)

    @staticmethod
    def _eval_comparison(term: Term) -> bool:
        """Evaluate built-in comparison predicates GE(a, b) and LT(a, b)."""
        if len(term.args) != 2:
            return False
        a, b = term.args[0], term.args[1]
        if a.is_variable or b.is_variable:
            return False
        try:
            va, vb = float(a.name), float(b.name)
            if term.name in ("GE", "ProbAboveThreshold"):
                return va >= vb
            if term.name == "LT":
                return va < vb
        except ValueError:
            return False
        return False

    def _match_antecedents(
        self,
        antecedents: List[Term],
        facts: Set[Term],
    ) -> List[Substitution]:
        """Find all substitutions that satisfy every antecedent against *facts*.

        Supports built-in numeric comparisons ``GE(?v, threshold)`` and ``LT(?v, threshold)``.
        """
        if not antecedents:
            return [{}]

        results: List[Substitution] = []
        first, rest = antecedents[0], antecedents[1:]

        # Built-in comparison evaluation (GE, LT)
        if first.name in ("GE", "LT", "ProbAboveThreshold") and len(first.args) == 2:
            if self._eval_comparison(first):
                return self._match_antecedents(rest, facts)
            return []

        for fact in facts:
            s = unify(first, fact)
            if s is not None:
                # Apply this substitution to the remaining antecedents.
                remaining = [apply_substitution(a, s) for a in rest]
                sub_results = self._match_antecedents(remaining, facts)
                for sr in sub_results:
                    merged = dict(s)
                    merged.update(sr)
                    results.append(merged)

        return results

    # --- KB integration helpers ------------------------------------------

    def facts_from_kb(self, kb: Any) -> Set[Term]:
        """Extract a set of ``Term`` objects from a KnowledgeBase instance.

        Attempts to import and use the ``knowledge_base`` module's
        KnowledgeBase class. Falls back to treating *kb* as an iterable
        of Fact-like objects with a ``predicate`` and ``args`` attribute.

        Args:
            kb: A KnowledgeBase instance from the knowledge_base module,
                or any iterable of fact-like objects.

        Returns:
            A set of ``Term`` objects ready for inference.
        """
        terms: Set[Term] = set()

        try:
            # kb is a KnowledgeBase object – iterate its facts.
            facts_collection = kb.facts if hasattr(kb, 'facts') else kb
            for fact_obj in facts_collection:
                term = self._convert_fact_to_term(fact_obj)
                if term is not None:
                    terms.add(term)
        except (TypeError, AttributeError):
            pass

        return terms

    @staticmethod
    def _convert_fact_to_term(fact_obj: Any) -> Optional[Term]:
        """Convert a Fact-like object to a Term.

        Supports objects with:
          - .predicate (str) and .args (tuple/list of str)
          - Or simply being a Term already.
        """
        if isinstance(fact_obj, Term):
            return fact_obj
        if hasattr(fact_obj, 'predicate') and hasattr(fact_obj, 'args'):
            args_terms = tuple(
                Term(str(a)) for a in (fact_obj.args if fact_obj.args else ())
            )
            return Term(fact_obj.predicate, args_terms)
        return None

    def add_ml_prediction(self, patient_id: str, risk_level: str,
                          probability: float) -> Term:
        """Create a fact from an ML model prediction.

        Args:
            patient_id: Patient identifier (e.g. 'P1').
            risk_level: Predicted risk level ('Low', 'Medium', 'High', 'Critical').
            probability: Confidence probability (0.0 – 1.0).

        Returns:
            A ``Term`` representing ML_Risk(patient_id, risk_level, probability).
        """
        return pred('ML_Risk', const(patient_id), const(risk_level),
                     const(str(probability)))

    def add_dl_prediction(self, patient_id: str, risk_level: str,
                          probability: float) -> Term:
        """Create a fact from a Deep Learning model prediction.

        Args:
            patient_id: Patient identifier.
            risk_level: Predicted risk level.
            probability: Confidence probability.

        Returns:
            A ``Term`` representing DL_Risk(patient_id, risk_level, probability).
        """
        return pred('DL_Risk', const(patient_id), const(risk_level),
                     const(str(probability)))


# ---------------------------------------------------------------------------
# 6. Medical Rules Set (15+ rules for emergency triage)
# ---------------------------------------------------------------------------

def get_medical_rules() -> List[Rule]:
    """Return a comprehensive set of medical triage rules.

    Returns:
        A list of at least 15 ``Rule`` objects covering:
          - Symptom → risk classification
          - Risk → treatment requirements
          - Doctor specialty matching
          - Bed assignment
          - ML/DL prediction integration
          - Escalation and notification rules
    """
    x = var('x')
    d = var('d')
    b = var('b')
    p = var('p')
    s = var('s')

    rules = [
        # ---- Risk classification from symptoms ----

        # R1_BP: SystolicBP(x, v) ∧ LT(v, 90) → LowBloodPressure(x)
        Rule(
            [pred('SystolicBP', x, var('v')),
             pred('LT', var('v'), const('90'))],
            pred('LowBloodPressure', x),
            name='R1_BP_LT90',
        ),

        # R1: Chest pain + low blood pressure → high risk
        Rule(
            [pred('HasSymptom', x, const('ChestPain')),
             pred('LowBloodPressure', x)],
            pred('HighRisk', x),
            name='R1_ChestPain_LowBP',
        ),

        # R2: Chest pain + high heart rate → high risk
        Rule(
            [pred('HasSymptom', x, const('ChestPain')),
             pred('HighHeartRate', x)],
            pred('HighRisk', x),
            name='R2_ChestPain_HighHR',
        ),

        # R3: Difficulty breathing + low oxygen → critical risk
        Rule(
            [pred('HasSymptom', x, const('DifficultyBreathing')),
             pred('LowOxygen', x)],
            pred('CriticalRisk', x),
            name='R3_Breathing_LowO2',
        ),

        # R3b: Shortness of breath + low oxygen → critical risk
        Rule(
            [pred('HasSymptom', x, const('ShortnessOfBreath')),
             pred('LowOxygen', x)],
            pred('CriticalRisk', x),
            name='R3b_ShortnessOfBreath_LowO2',
        ),

        # R4: High fever + altered consciousness → critical risk
        Rule(
            [pred('HasSymptom', x, const('HighFever')),
             pred('HasSymptom', x, const('AlteredConsciousness'))],
            pred('CriticalRisk', x),
            name='R4_Fever_Consciousness',
        ),

        # R5: Severe bleeding → high risk
        Rule(
            [pred('HasSymptom', x, const('SevereBleeding'))],
            pred('HighRisk', x),
            name='R5_SevereBleeding',
        ),

        # R6: Multiple trauma indicators → critical risk
        Rule(
            [pred('HasSymptom', x, const('SevereBleeding')),
             pred('LowBloodPressure', x)],
            pred('CriticalRisk', x),
            name='R6_Bleeding_LowBP',
        ),

        # ---- Risk → Treatment requirements ----

        # R7: High risk → requires urgent evaluation
        Rule(
            [pred('HighRisk', x)],
            pred('RequiresUrgentEvaluation', x),
            name='R7_HighRisk_UrgentEval',
        ),

        # R8: Critical risk → requires ICU
        Rule(
            [pred('CriticalRisk', x)],
            pred('RequiresICU', x),
            name='R8_Critical_ICU',
        ),

        # R9: Critical risk → requires urgent evaluation (also)
        Rule(
            [pred('CriticalRisk', x)],
            pred('RequiresUrgentEvaluation', x),
            name='R9_Critical_UrgentEval',
        ),

        # ---- ML/DL prediction integration ----

        # R10: ML prediction of High risk with p > 0.7 → high risk
        Rule(
            [pred('ML_Risk', x, const('High'), p),
             pred('ProbAboveThreshold', p, const('0.7'))],
            pred('HighRisk', x),
            name='R10_ML_HighRisk',
        ),

        Rule(
            [pred('ML_Risk', x, const('High'), p)],
            pred('HighRisk', x),
            name='R10b_ML_HighRisk_Direct',
        ),

        # R11: DL prediction of Critical with p > 0.8 → critical risk
        Rule(
            [pred('DL_Risk', x, const('Critical'), p),
             pred('ProbAboveThreshold', p, const('0.8'))],
            pred('CriticalRisk', x),
            name='R11_DL_CriticalRisk',
        ),

        Rule(
            [pred('DL_Risk', x, const('Critical'), p)],
            pred('CriticalRisk', x),
            name='R11b_DL_CriticalRisk_Direct',
        ),

        # R11c: DL prediction of Critical with p >= 0.80 (built-in GE) → critical risk
        Rule(
            [pred('DL_Risk', x, const('Critical'), p),
             pred('GE', p, const('0.80'))],
            pred('CriticalRisk', x),
            name='R11c_DL_CriticalRisk_GE',
        ),

        # R12: ML Medium risk → moderate risk
        Rule(
            [pred('ML_Risk', x, const('Medium'), p),
             pred('ProbAboveThreshold', p, const('0.5'))],
            pred('ModerateRisk', x),
            name='R12_ML_ModerateRisk',
        ),

        # ---- Doctor specialty matching ----

        # R13: Patient has chest pain → needs Cardiology
        Rule(
            [pred('HasSymptom', x, const('ChestPain'))],
            pred('NeedsSpecialty', x, const('Cardiology')),
            name='R13_ChestPain_Cardiology',
        ),

        # R14: Patient has abdominal pain → needs Surgery
        Rule(
            [pred('HasSymptom', x, const('AbdominalPain'))],
            pred('NeedsSpecialty', x, const('Surgery')),
            name='R14_AbdominalPain_Surgery',
        ),

        # R15: Patient has fever → needs InternalMedicine
        Rule(
            [pred('HasSymptom', x, const('Fever'))],
            pred('NeedsSpecialty', x, const('InternalMedicine')),
            name='R15_Fever_InternalMed',
        ),

        # R16: Patient has difficulty breathing → needs Pulmonology
        Rule(
            [pred('HasSymptom', x, const('DifficultyBreathing'))],
            pred('NeedsSpecialty', x, const('Pulmonology')),
            name='R16_Breathing_Pulmonology',
        ),

        # R17: Specialty match → can assign doctor
        Rule(
            [pred('NeedsSpecialty', x, s),
             pred('Specialty', d, s),
             pred('Available', d)],
            pred('CanAssign', d, x),
            name='R17_SpecialtyMatch',
        ),

        # ---- Bed assignment ----

        # R18: Requires ICU + ICU bed available → assign ICU bed
        Rule(
            [pred('RequiresICU', x),
             pred('BedType', b, const('ICU')),
             pred('BedAvailable', b)],
            pred('AssignBed', x, b),
            name='R18_ICU_BedAssign',
        ),

        # R19: Requires urgent eval + ER bed available → assign ER bed
        Rule(
            [pred('RequiresUrgentEvaluation', x),
             pred('BedType', b, const('ER')),
             pred('BedAvailable', b)],
            pred('AssignBed', x, b),
            name='R19_ER_BedAssign',
        ),

        # R20: Patient has head injury → needs Neurology
        Rule(
            [pred('HasSymptom', x, const('HeadInjury'))],
            pred('NeedsSpecialty', x, const('Neurology')),
            name='R20_HeadInjury_Neurology',
        ),
    ]

    return rules


def load_medical_rules(engine: InferenceEngine) -> None:
    """Load all medical rules into an ``InferenceEngine``.

    Args:
        engine: The engine instance to populate.
    """
    for rule in get_medical_rules():
        engine.add_rule(rule)


# ---------------------------------------------------------------------------
# 6b. M1 Public Contract (high-level functions for M3 and M4)
# ---------------------------------------------------------------------------

def forward_chain(
    kb_or_facts: Any,
    engine: Optional[InferenceEngine] = None,
) -> Tuple[Set[Term], List[InferenceStep]]:
    """M1 public contract: run forward chaining on a KB or a set of Terms.

    If *kb_or_facts* is a ``KnowledgeBase``, derived facts are also
    inserted into the KB with ``source='rule'``.
    """
    if engine is None:
        engine = InferenceEngine(load_defaults=True)

    is_kb = hasattr(kb_or_facts, "facts") and hasattr(kb_or_facts, "add_fact")
    facts = engine.facts_from_kb(kb_or_facts) if is_kb else set(kb_or_facts)
    all_facts, trace = engine.forward_chain(facts)

    if is_kb:
        try:
            from src.knowledge_base import Fact
        except ImportError:
            from knowledge_base import Fact
        for step in trace:
            f = Fact(step.derived_fact.name, tuple(a.name for a in step.derived_fact.args))
            if not kb_or_facts.has_fact(f):
                kb_or_facts.add_fact(f, source="rule")

    return all_facts, trace


def resolve(
    kb_or_facts: Any,
    query: Union[Term, str],
    engine: Optional[InferenceEngine] = None,
) -> ProofResult:
    """M1 public contract: formal resolution refutation on a KB or a set of Terms."""
    if engine is None:
        engine = InferenceEngine(load_defaults=True)

    is_kb = hasattr(kb_or_facts, "facts")
    facts = engine.facts_from_kb(kb_or_facts) if is_kb else set(kb_or_facts)

    if isinstance(query, str):
        # Parse simple "Pred(arg1,arg2)" -> Term
        if "(" in query and query.endswith(")"):
            pname, rest = query[:-1].split("(", 1)
            args = tuple(const(a.strip()) for a in rest.split(",") if a.strip())
            query_term = Term(pname.strip(), args)
        else:
            query_term = const(query)
    else:
        query_term = query

    return engine.resolution(facts, query_term)


def get_requirements(kb: Any) -> Dict[str, Dict[str, Any]]:
    """M1 public contract: extract clinical requirements and priorities from the KB (for M3).

    Runs forward chaining and summarizes for each patient:
      - ``icu`` (bool): requires an ICU bed (RequiresICU)
      - ``er_bed`` (bool): requires an emergency bed (RequiresEmergencyBed / HighRisk)
      - ``exam_room`` (bool): requires an examination room (stable patient)
      - ``urgent_evaluation`` (bool): urgent evaluation required
      - ``specialist`` (Optional[str]): required medical specialty (NeedsSpecialty)
      - ``priority`` (int): 1 = Critical, 2 = High/Urgent, 3 = Moderate, 4 = Low
      - ``risk_level`` (str): 'Critical', 'High', 'Moderate', or 'Low'
    """
    engine = InferenceEngine(load_defaults=True)
    facts = engine.facts_from_kb(kb)
    all_facts, _ = engine.forward_chain(facts)

    # Identify all registered patients
    patient_ids: Set[str] = set()
    for t in all_facts:
        if t.name == "Patient" and len(t.args) >= 1:
            patient_ids.add(t.args[0].name)

    requirements: Dict[str, Dict[str, Any]] = {}
    for pid in sorted(patient_ids):
        p_const = const(pid)
        is_crit = pred("CriticalRisk", p_const) in all_facts
        is_high = pred("HighRisk", p_const) in all_facts
        is_mod = pred("ModerateRisk", p_const) in all_facts
        req_icu = pred("RequiresICU", p_const) in all_facts
        req_eval = pred("RequiresUrgentEvaluation", p_const) in all_facts
        req_er = pred("RequiresEmergencyBed", p_const) in all_facts or (is_high and not req_icu)

        specialist: Optional[str] = None
        for t in all_facts:
            if t.name == "NeedsSpecialty" and len(t.args) == 2 and t.args[0].name == pid:
                specialist = t.args[1].name
                break

        if is_crit or req_icu:
            priority, risk_level = 1, "Critical"
        elif is_high or req_eval:
            priority, risk_level = 2, "High"
        elif is_mod:
            priority, risk_level = 3, "Moderate"
        else:
            priority, risk_level = 4, "Low"

        requirements[pid] = {
            "icu": req_icu,
            "er_bed": req_er,
            "exam_room": not req_icu and not req_er,
            "urgent_evaluation": req_eval,
            "specialist": specialist,
            "priority": priority,
            "risk_level": risk_level,
        }

    return requirements


# ---------------------------------------------------------------------------
# 7. Demo / Self-test
# ---------------------------------------------------------------------------

def demo() -> None:
    """Run a comprehensive demonstration of the reasoning engine.

    Demonstrates:
      - Unification of first-order logic terms
      - Forward chaining with inference trace
      - Backward chaining with proof trace
      - Resolution proof
      - ML/DL prediction integration
    """
    print("=" * 70)
    print("  REASONING ENGINE — Demonstration")
    print("=" * 70)

    # --- Unification demo ------------------------------------------------
    print("\n┌─────────────────────────────────────────┐")
    print("│  1. UNIFICATION ALGORITHM               │")
    print("└─────────────────────────────────────────┘")

    t1 = pred('HasSymptom', var('x'), const('ChestPain'))
    t2 = pred('HasSymptom', const('P1'), var('y'))
    result = unify(t1, t2)
    print(f"\n  Unify {t1} with {t2}")
    print(f"  Result: {result}")

    t3 = pred('P', var('x'), pred('f', var('y')))
    t4 = pred('P', const('A'), pred('f', const('B')))
    result2 = unify(t3, t4)
    print(f"\n  Unify {t3} with {t4}")
    print(f"  Result: {result2}")

    t5 = pred('P', var('x'))
    t6 = pred('Q', var('x'))
    result3 = unify(t5, t6)
    print(f"\n  Unify {t5} with {t6}")
    print(f"  Result: {result3}  (None = cannot unify)")

    # Unify variable with itself
    t7 = pred('Risk', var('x'), var('x'))
    t8 = pred('Risk', const('P1'), const('P1'))
    result4 = unify(t7, t8)
    print(f"\n  Unify {t7} with {t8}")
    print(f"  Result: {result4}")

    # Unify with conflict
    t9 = pred('Risk', var('x'), var('x'))
    t10 = pred('Risk', const('P1'), const('P2'))
    result5 = unify(t9, t10)
    print(f"\n  Unify {t9} with {t10}")
    print(f"  Result: {result5}  (None = conflicting bindings)")

    # --- Forward Chaining demo -------------------------------------------
    print("\n┌─────────────────────────────────────────┐")
    print("│  2. FORWARD CHAINING                    │")
    print("└─────────────────────────────────────────┘")

    engine = InferenceEngine()
    load_medical_rules(engine)

    # Scenario: Patient P1, 72yo, chest pain, low blood pressure
    facts: Set[Term] = {
        pred('Patient', const('P1')),
        pred('Age', const('P1'), const('72')),
        pred('HasSymptom', const('P1'), const('ChestPain')),
        pred('LowBloodPressure', const('P1')),
        # P2: difficulty breathing, low oxygen
        pred('Patient', const('P2')),
        pred('HasSymptom', const('P2'), const('DifficultyBreathing')),
        pred('LowOxygen', const('P2')),
        # Available resources
        pred('Doctor', const('D1')),
        pred('Specialty', const('D1'), const('Cardiology')),
        pred('Available', const('D1')),
        pred('Doctor', const('D2')),
        pred('Specialty', const('D2'), const('Pulmonology')),
        pred('Available', const('D2')),
        pred('BedType', const('B1'), const('ER')),
        pred('BedAvailable', const('B1')),
        pred('BedType', const('B2'), const('ER')),
        pred('BedAvailable', const('B2')),
        pred('BedType', const('B3'), const('ICU')),
        pred('BedAvailable', const('B3')),
    }

    print(f"\n  Initial facts: {len(facts)} facts loaded")
    print("  Key patient facts:")
    print("    P1: 72yo, ChestPain, LowBloodPressure")
    print("    P2: DifficultyBreathing, LowOxygen")
    print("  Resources: D1(Cardiology), D2(Pulmonology), B1(ER), B2(ER), B3(ICU)")

    all_facts, trace = engine.forward_chain(facts)
    new_facts = all_facts - facts

    print(f"\n  Derived {len(new_facts)} new facts:")
    for nf in sorted(new_facts, key=str):
        print(f"    ✓ {nf}")

    print(f"\n  Inference Trace ({len(trace)} steps):")
    for i, step in enumerate(trace, 1):
        print(f"    {i}. {step}")

    # --- Backward Chaining demo ------------------------------------------
    print("\n┌─────────────────────────────────────────┐")
    print("│  3. BACKWARD CHAINING                   │")
    print("└─────────────────────────────────────────┘")

    query1 = pred('RequiresICU', const('P2'))
    print(f"\n  Query: {query1}?")
    proof1 = engine.backward_chain(facts, query1)
    print(f"  {proof1}")

    query2 = pred('HighRisk', const('P1'))
    print(f"\n  Query: {query2}?")
    proof2 = engine.backward_chain(facts, query2)
    print(f"  {proof2}")

    query3 = pred('CanAssign', const('D1'), const('P1'))
    print(f"\n  Query: {query3}?")
    proof3 = engine.backward_chain(facts, query3)
    print(f"  {proof3}")

    # --- Resolution demo -------------------------------------------------
    print("\n┌─────────────────────────────────────────┐")
    print("│  4. RESOLUTION PROOF                    │")
    print("└─────────────────────────────────────────┘")

    query4 = pred('RequiresUrgentEvaluation', const('P1'))
    print(f"\n  Resolution query: {query4}?")
    res_proof = engine.resolution(facts, query4)
    print(f"  {res_proof}")

    # --- ML/DL Integration demo ------------------------------------------
    print("\n┌─────────────────────────────────────────┐")
    print("│  5. ML/DL PREDICTION INTEGRATION        │")
    print("└─────────────────────────────────────────┘")

    ml_fact = engine.add_ml_prediction('P3', 'High', 0.85)
    threshold_fact = pred('ProbAboveThreshold', const('0.85'), const('0.7'))
    ml_facts = facts | {
        pred('Patient', const('P3')),
        ml_fact,
        threshold_fact,
    }

    print(f"\n  Added ML prediction: {ml_fact}")
    print(f"  Added threshold check: {threshold_fact}")

    all_ml_facts, ml_trace = engine.forward_chain(ml_facts)
    ml_new = all_ml_facts - ml_facts

    print(f"\n  New derived facts from ML integration:")
    for nf in sorted(ml_new, key=str):
        if 'P3' in str(nf):
            print(f"    ✓ {nf}")

    print("\n" + "=" * 70)
    print("  DEMONSTRATION COMPLETE")
    print("=" * 70)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    demo()
