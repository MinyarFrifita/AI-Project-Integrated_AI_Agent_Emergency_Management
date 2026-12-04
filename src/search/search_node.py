
from dataclasses import dataclass
from typing import Optional, List

from knowledge_base import EnvironmentState


@dataclass(frozen=True)
class AllocationAction:
    action_type: str
    patient_id: str
    resource_id: str

    def __str__(self):
        return (
            f"{self.action_type}"
            f"({self.patient_id}, {self.resource_id})"
        )


@dataclass
class SearchNode:
    environment: EnvironmentState
    parent: Optional["SearchNode"] = None
    action: Optional[AllocationAction] = None
    path_cost: float = 0.0
    depth: int = 0

    def get_solution_path(self) -> List[AllocationAction]:
        actions = []
        node = self

        while node.parent is not None:
            actions.append(node.action)
            node = node.parent

        return list(reversed(actions))
