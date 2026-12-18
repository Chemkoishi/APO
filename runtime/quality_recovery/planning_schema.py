"""Prospective observation contracts, never actual quality facts."""

from dataclasses import dataclass

from .schema import Event, TaskResultRule
from .scheduling_schema import RouteRevision, SimulationOutcome, WorkEstimate


@dataclass(frozen=True)
class PlanCase:
    case_id: str
    # Explicit possible signed results after nominal work; omissions stay missing.
    outcomes: tuple[SimulationOutcome, ...]
    # Possible future external decisions, at explicitly assumed receipt times.
    notices: tuple[Event, ...]
    notice_work_links: tuple[tuple[str, str], ...] = ()
    work_estimates: tuple[WorkEstimate, ...] = ()
    route_revisions: tuple[RouteRevision, ...] = ()
    task_result_rules: tuple[TaskResultRule, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "outcomes", tuple(self.outcomes))
        object.__setattr__(self, "notices", tuple(self.notices))
        object.__setattr__(
            self, "notice_work_links", tuple(tuple(pair) for pair in self.notice_work_links)
        )
        object.__setattr__(self, "work_estimates", tuple(self.work_estimates))
        object.__setattr__(self, "route_revisions", tuple(self.route_revisions))
        object.__setattr__(self, "task_result_rules", tuple(self.task_result_rules))


@dataclass(frozen=True)
class PlanContract:
    schema_version: str
    observation_sha256: str
    cases: tuple[PlanCase, ...]

    def __post_init__(self):
        object.__setattr__(self, "cases", tuple(self.cases))
