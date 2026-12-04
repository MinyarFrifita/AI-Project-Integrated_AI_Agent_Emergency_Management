
from dataclasses import dataclass, field
from typing import Set, FrozenSet


@dataclass
class PlanningAction:
    """
    Represents an action in the STRIPS planning model.

    Each action contains:
    - Preconditions: facts that must be true before execution.
    - Add effects: facts that become true after execution.
    - Delete effects: facts that become false after execution.
    """

    name: str
    parameters: tuple = field(default_factory=tuple)
    preconditions: FrozenSet[str] = field(default_factory=frozenset)
    add_effects: FrozenSet[str] = field(default_factory=frozenset)
    delete_effects: FrozenSet[str] = field(default_factory=frozenset)

    def is_applicable(self, state: Set[str]) -> bool:
        """Check whether all preconditions are satisfied."""
        return self.preconditions.issubset(state)

    def apply(self, state: Set[str]) -> Set[str]:
        """Apply the action and return a new state."""
        if not self.is_applicable(state):
            missing = self.preconditions - state
            raise ValueError(
                f"Action {self.name} is not applicable. "
                f"Missing preconditions: {missing}"
            )

        new_state = set(state)

        # Remove facts that become false
        new_state.difference_update(self.delete_effects)

        # Add facts that become true
        new_state.update(self.add_effects)

        return new_state

    def __str__(self):
        params = ", ".join(map(str, self.parameters))
        return f"{self.name}({params})"
