"""Observed work state at a history cutoff; none of these rows authorizes work."""

from dataclasses import dataclass
from enum import Enum


class WorkStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    PAUSED = "paused"
    FINISHED = "finished"


@dataclass(frozen=True)
class ObservedTask:
    task_id: str
    status: WorkStatus
    remaining: float
    resources: tuple[str, ...]
    part_ids: tuple[str, ...]
    assignments: dict[str, str]
    route_revision_id: str | None = None


@dataclass(frozen=True)
class WorkSnapshot:
    at_time: float
    tasks: tuple[ObservedTask, ...]
