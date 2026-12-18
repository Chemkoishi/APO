"""Independent joint production, inspection and assembly scenario."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
import math

from .engine import EligibilityEngine
from .schema import Catalog, Event, EventKind, time_value


class TaskKind(str, Enum):
    PRODUCTION = "production"
    REWORK = "rework"
    INSPECTION = "inspection"
    ASSEMBLY = "assembly"
    DELIVERY = "delivery"
    REPLACEMENT = "replacement"
    RESTORATION = "restoration"
    STOCK_RETURN = "stock_return"
    QUALITY_REVIEW = "quality_review"


@dataclass(frozen=True)
class Resource:
    resource_id: str
    # Each option on a task is a simultaneous bundle of unit-capacity resources.
    windows: tuple[tuple[float, float], ...] = ((0.0, math.inf),)

    def __post_init__(self):
        object.__setattr__(self, "windows", tuple(tuple(row) for row in self.windows))

    def covers(self, start: float, end: float) -> bool:
        return any(left <= start and end <= right for left, right in self.windows)


@dataclass(frozen=True)
class QualityNeed:
    part_id: str
    assembly_id: str
    slot_id: str


@dataclass(frozen=True)
class WorkEstimate:
    """Controlled remaining-time forecast at a stated work-history basis."""

    estimate_id: str
    task_id: str
    basis_at: float
    remaining_work: float
    known_at: float
    effective_at: float
    approved_by: str
    evidence_id: str
    basis_mode: str = "observed_work"


@dataclass(frozen=True)
class RouteRevision:
    revision_id: str
    task_id: str
    operation_id: str
    resource_options: tuple[tuple[str, ...], ...]
    predecessors: tuple[str, ...]
    authorization_event_id: str | None
    inspection_id: str | None
    evidence_rule_ids: tuple[str, ...]
    work_estimate_id: str
    approved_by: str
    evidence_id: str
    known_at: float
    effective_at: float

    def __post_init__(self):
        for name in ("predecessors", "evidence_rule_ids"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        object.__setattr__(self, "resource_options", tuple(tuple(row) for row in self.resource_options))


@dataclass(frozen=True)
class Task:
    task_id: str
    operation_id: str
    kind: TaskKind
    duration: float
    resource_options: tuple[tuple[str, ...], ...]
    predecessors: tuple[str, ...] = ()
    order_id: str | None = None
    part_id: str | None = None
    assembly_id: str | None = None
    inspection_id: str | None = None
    slot_id: str | None = None
    replacement_part_id: str | None = None
    authorization_event_id: str | None = None
    release_time: float = 0.0
    quality_needs: tuple[QualityNeed, ...] = ()
    required: bool = True
    # Explicit mechanism assumption: immediate pause, release resources, retain
    # physical assignment. Other safe-stop policies need controlled route data.
    interruption_policy: str = "pause_and_retain_parts"
    evidence_rule_ids: tuple[str, ...] = ()
    route_revision_id: str | None = None
    # Signed result capabilities required before and throughout this work.
    # These identify methods/claims, never a particular certificate identity.
    required_result_rule_ids: tuple[str, ...] = ()
    required_result_requirement_ids: tuple[str, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "resource_options", tuple(tuple(row) for row in self.resource_options))
        object.__setattr__(self, "predecessors", tuple(self.predecessors))
        object.__setattr__(self, "quality_needs", tuple(self.quality_needs))
        object.__setattr__(self, "evidence_rule_ids", tuple(self.evidence_rule_ids))
        object.__setattr__(self, "required_result_rule_ids", tuple(self.required_result_rule_ids))
        object.__setattr__(
            self, "required_result_requirement_ids", tuple(self.required_result_requirement_ids)
        )


@dataclass(frozen=True)
class SimulationOutcome:
    """Exogenous simulator results, revealed only after the task completes.

    Templates describe signed facts supplied by the simulator/oracle. Dispatch
    never generates a pass result or a quality approval. Production integration
    must replace these fixtures with actual external confirmations.
    """

    task_id: str
    events: tuple[Event, ...] = ()
    known_delay: float = 0.0
    effective_delay: float = 0.0
    provenance: str = "synthetic outcome oracle"
    route_revision_id: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "events", tuple(self.events))


@dataclass(frozen=True)
class Delivery:
    order_id: str
    terminal_tasks: tuple[str, ...]
    assembly_ids: tuple[str, ...] = ()
    acceptance_event_ids: tuple[str, ...] = ()
    acceptance_requirement_ids: tuple[str, ...] = ()

    def __post_init__(self):
        for name in (
            "terminal_tasks",
            "assembly_ids",
            "acceptance_event_ids",
            "acceptance_requirement_ids",
        ):
            object.__setattr__(self, name, tuple(getattr(self, name)))


@dataclass(frozen=True)
class RecoveryScenario:
    scenario_id: str
    catalog: Catalog
    tasks: tuple[Task, ...]
    resources: tuple[Resource, ...]
    deliveries: tuple[Delivery, ...]
    initial_events: tuple[Event, ...] = ()
    external_events: tuple[Event, ...] = ()
    outcomes: tuple[SimulationOutcome, ...] = ()
    # Parts can be declared before manufacture, but cannot be consumed before
    # their producer has finished. This is separate from quality release.
    part_producers: tuple[tuple[str, str], ...] = ()
    initial_assignments: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = ()
    horizon: float = 1000.0
    provenance: str = "unconfirmed"
    base_instance_id: str | None = None
    # Definitions of possible dispositions are not approved facts. They allow
    # identical public task graphs across different hidden inspection outcomes.
    conditional_events: tuple[Event, ...] = ()
    initial_frozen_assemblies: tuple[str, ...] = ()
    # Public observation commitment, identical for hidden-event variants. Zero
    # keeps the original stop-on-fulfilment behavior. It is not inferred from
    # future simulator events, which would reveal their existence.
    observation_end: float = 0.0
    work_estimates: tuple[WorkEstimate, ...] = ()
    route_revisions: tuple[RouteRevision, ...] = ()

    def __post_init__(self):
        for name in (
            "tasks",
            "resources",
            "deliveries",
            "initial_events",
            "external_events",
            "outcomes",
            "conditional_events",
            "initial_frozen_assemblies",
            "work_estimates",
            "route_revisions",
        ):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        object.__setattr__(self, "part_producers", tuple(tuple(row) for row in self.part_producers))
        object.__setattr__(
            self,
            "initial_assignments",
            tuple((a, tuple(tuple(row) for row in mapping)) for a, mapping in self.initial_assignments),
        )

    def validate(self, *, allow_unobserved_acceptance=False) -> None:
        """Validate simulation definitions, or closed history with pending acceptance requirements."""
        self.catalog.validate()
        from .work_estimates import validate_estimates

        validate_estimates(self)
        from .route_revisions import validate_routes, variants

        validate_routes(self)
        time_value(self.horizon, "horizon")
        time_value(self.observation_end, "observation_end")
        if not self.scenario_id or self.horizon <= 0:
            raise ValueError("Scenario requires an identity and a positive finite horizon.")
        if self.observation_end > self.horizon:
            raise ValueError("The public observation commitment cannot exceed the horizon.")
        for records, name in (
            (self.tasks, "task_id"),
            (self.resources, "resource_id"),
            (self.deliveries, "order_id"),
        ):
            ids = [getattr(row, name) for row in records]
            if any(not item for item in ids) or len(ids) != len(set(ids)):
                raise ValueError(f"Empty or duplicate {name}.")
        task_ids = {t.task_id for t in self.tasks}
        resources = {r.resource_id for r in self.resources}
        parts = {p.part_id for p in self.catalog.parts}
        assemblies = {a.assembly_id for a in self.catalog.assemblies}
        orders = {o.order_id for o in self.catalog.orders}
        if {d.order_id for d in self.deliveries} != orders:
            raise ValueError("Every order must have a delivery definition; no omitted difficult orders.")
        if not set(self.initial_frozen_assemblies) <= {a for a, _ in self.initial_assignments}:
            raise ValueError("Only explicitly assigned assemblies can initially be frozen.")
        for resource in self.resources:
            previous_end = -1.0
            for start, end in resource.windows:
                time_value(start, "window start")
                if math.isnan(end) or end <= start or start < previous_end:
                    raise ValueError("Resource windows must be ordered, disjoint and nonempty.")
                previous_end = end
        graph = {}
        for task in self.tasks:
            time_value(task.duration, "duration")
            time_value(task.release_time, "release_time")
            if not isinstance(task.kind, TaskKind) or not task.resource_options:
                raise ValueError("Tasks require an explicit kind and resource options.")
            if any(
                not bundle or len(set(bundle)) != len(bundle) or not set(bundle) <= resources
                for bundle in task.resource_options
            ):
                raise ValueError("A resource option must be a nonempty bundle of known, distinct units.")
            if not set(task.predecessors) <= task_ids or task.task_id in task.predecessors:
                raise ValueError("Invalid task predecessors.")
            if task.order_id is not None and task.order_id not in orders:
                raise ValueError("Unknown task order.")
            if task.part_id is not None and task.part_id not in parts:
                raise ValueError("Unknown task physical part.")
            if task.assembly_id is not None and task.assembly_id not in assemblies:
                raise ValueError("Unknown task assembly.")
            if task.kind is TaskKind.ASSEMBLY and task.assembly_id is None:
                raise ValueError("Assembly work must identify an assembly.")
            if task.kind in {TaskKind.REWORK, TaskKind.QUALITY_REVIEW} and (
                not task.authorization_event_id or not task.part_id
            ):
                raise ValueError("Rework must identify an authorization and physical part.")
            if task.kind in {TaskKind.REPLACEMENT, TaskKind.STOCK_RETURN}:
                if not task.authorization_event_id or not task.assembly_id or not task.slot_id:
                    raise ValueError(
                        "Physical recovery tasks require authorization and an assembly role."
                    )
            if task.kind is TaskKind.REPLACEMENT and task.replacement_part_id not in parts:
                raise ValueError("Replacement work requires a known new part.")
            if task.interruption_policy != "pause_and_retain_parts":
                raise ValueError("Safe-stop semantics must be implemented explicitly, not guessed.")
            for need in task.quality_needs:
                if need.part_id not in parts or need.assembly_id not in assemblies:
                    raise ValueError("Unknown quality requirement identity.")
                assembly = next(a for a in self.catalog.assemblies if a.assembly_id == need.assembly_id)
                if need.slot_id not in {s.slot_id for s in assembly.slots}:
                    raise ValueError("Unknown quality requirement role.")
            graph[task.task_id] = task.predecessors
        for task in variants(self):
            graph[task.task_id] = tuple(set(graph[task.task_id]) | set(task.predecessors))
        visited, visiting = set(), set()

        def visit(task_id):
            if task_id in visiting:
                raise ValueError("Task precedence graph has a cycle.")
            if task_id in visited:
                return
            visiting.add(task_id)
            for predecessor in graph[task_id]:
                visit(predecessor)
            visiting.remove(task_id)
            visited.add(task_id)

        for task_id in graph:
            visit(task_id)
        if len(dict(self.part_producers)) != len(self.part_producers):
            raise ValueError("A physical unit cannot have multiple producer identities.")
        if any(p not in parts or t not in task_ids for p, t in self.part_producers):
            raise ValueError("Unknown part producer.")
        output_rules = {row.part_id: row for row in self.catalog.assembly_outputs}
        by_part = {row.part_id: row for row in self.catalog.parts}
        by_task = {row.task_id: row for row in self.tasks}
        for part_id, task_id in self.part_producers:
            task = by_task[task_id]
            if task.kind is TaskKind.ASSEMBLY:
                rule = output_rules.get(part_id)
                if (
                    by_part[part_id].structure_kind != "assembly"
                    or rule is None
                    or rule.assembly_id != task.assembly_id
                ):
                    raise ValueError(
                        "Assembly-produced units require a controlled source assembly output rule."
                    )
        for part_id, rule in output_rules.items():
            producer_id = dict(self.part_producers).get(part_id)
            if producer_id is not None:
                task = by_task[producer_id]
                if task.kind is not TaskKind.ASSEMBLY or task.assembly_id != rule.assembly_id:
                    raise ValueError("Assembly output producer differs from its controlled source.")
        for delivery in self.deliveries:
            if (
                not delivery.terminal_tasks
                or not set(delivery.terminal_tasks) <= task_ids
                or not set(delivery.assembly_ids) <= assemblies
            ):
                raise ValueError("Delivery requires known terminal work and assemblies.")
        from .evidence import validate_scenario_evidence

        validate_scenario_evidence(self)
        if len({(outcome.task_id, outcome.route_revision_id) for outcome in self.outcomes}) != len(
            self.outcomes
        ):
            raise ValueError("A task cannot have ambiguous outcome specifications.")
        event_ids = [e.event_id for e in (*self.initial_events, *self.external_events)]
        for outcome in self.outcomes:
            if outcome.task_id not in task_ids:
                raise ValueError("Outcome references an unknown task.")
            time_value(outcome.known_delay, "known_delay")
            time_value(outcome.effective_delay, "effective_delay")
            event_ids.extend(e.event_id for e in outcome.events)
        if len(event_ids) != len(set(event_ids)):
            raise ValueError(
                "Event identities must be unique across initial, external and simulated results."
            )
        if not allow_unobserved_acceptance and any(
            not set(d.acceptance_event_ids) <= set(event_ids) for d in self.deliveries
        ):
            raise ValueError("Unknown acceptance evidence identity.")
        probe = EligibilityEngine(self.catalog, (*self.initial_events, *self.external_events))
        event_specs = {
            e.event_id: e
            for e in (
                *self.initial_events,
                *self.external_events,
                *(e for outcome in self.outcomes for e in outcome.events),
            )
        }
        if len({e.event_id for e in self.conditional_events}) != len(self.conditional_events):
            raise ValueError("Duplicate conditional event definitions.")
        for definition in self.conditional_events:
            if definition.kind not in {
                EventKind.HOLD,
                EventKind.REWORK_APPROVED,
                EventKind.REPLACEMENT_APPROVED,
            }:
                raise ValueError(
                    "Conditional definitions only declare possible holds and disposition permissions."
                )
            existing = event_specs.get(definition.event_id)
            if existing is not None:
                normalized = replace(
                    existing,
                    occurred_at=definition.occurred_at,
                    known_at=definition.known_at,
                    effective_at=definition.effective_at,
                )
                if normalized != definition:
                    raise ValueError("Actual event differs from its conditional definition.")
            else:
                event_specs[definition.event_id] = definition
            if definition.event_id not in {e.event_id for e in probe.events}:
                probe.append(definition)  # Validation only; never added to runtime facts.
        producers = {e.event_id: outcome.task_id for outcome in self.outcomes for e in outcome.events}
        task_by_id = {t.task_id: t for t in self.tasks}
        for task in variants(self):
            if not task.authorization_event_id:
                continue
            approval = event_specs.get(task.authorization_event_id)
            if approval is None:
                raise ValueError("Task references unknown authorization evidence.")
            if task.authorization_event_id in producers:
                graph[task.task_id] = tuple(
                    set(graph[task.task_id]) | {producers[task.authorization_event_id]}
                )
            if task.kind is TaskKind.REWORK:
                if (
                    approval.kind is not EventKind.REWORK_APPROVED
                    or task.operation_id not in approval.approved_route
                    or not probe.physically_matches(approval.scope, probe.parts[task.part_id])
                ):
                    raise ValueError("Rework task is outside its approved route or physical scope.")
            if task.kind is TaskKind.QUALITY_REVIEW:
                if approval.kind is not EventKind.HOLD or not probe.physically_matches(
                    approval.scope, probe.parts[task.part_id]
                ):
                    raise ValueError("Quality review requires a hold on its physical subject.")
            if task.kind is TaskKind.REPLACEMENT:
                if (
                    approval.kind is not EventKind.REPLACEMENT_APPROVED
                    or task.part_id not in probe.parts
                    or task.assembly_id not in approval.scope.assembly_ids
                    or not probe.physically_matches(approval.scope, probe.parts[task.part_id])
                    or task.replacement_part_id != approval.replacement_part_id
                ):
                    raise ValueError("Replacement work differs from its approved physical scope.")
        visited.clear()
        visiting.clear()
        for task_id in graph:
            visit(task_id)

        def ancestors(task_id):
            result, pending = set(), list(graph[task_id])
            while pending:
                identity = pending.pop()
                if identity not in result:
                    result.add(identity)
                    pending.extend(graph[identity])
            return result

        ordered_outcomes = sorted(
            self.outcomes, key=lambda row: (len(ancestors(row.task_id)), row.task_id)
        )
        for outcome in ordered_outcomes:
            task = next(
                (
                    task
                    for task in variants(self)
                    if task.task_id == outcome.task_id
                    and task.route_revision_id == outcome.route_revision_id
                ),
                None,
            )
            if task is None:
                raise ValueError("Outcome references an unknown task route version.")
            for event in outcome.events:
                if event.work_completed_at is not None and event.work_completed_at != event.occurred_at:
                    raise ValueError(
                        "Simulator outcome work basis must refer to its producing task's completion."
                    )
                if event.kind in {
                    EventKind.RELEASE,
                    EventKind.FINAL_ACCEPTANCE,
                    EventKind.ASSEMBLY_RELEASE,
                }:
                    if task.kind is not TaskKind.INSPECTION:
                        raise ValueError(
                            "Production completion cannot stand in for inspection and release."
                        )
                if event.kind is EventKind.INSPECTION_PASSED:
                    if task.kind is not TaskKind.INSPECTION or event.inspection_id != task.inspection_id:
                        raise ValueError(
                            "Inspection result must correspond to the actually performed project."
                        )
                if event.kind is EventKind.REWORK_COMPLETED:
                    approval = event_specs.get(event.related_event_id)
                    if (
                        task.kind is not TaskKind.REWORK
                        or approval is None
                        or event.related_event_id != task.authorization_event_id
                    ):
                        raise ValueError("Rework completion must correspond to an approved rework task.")
                    eligible = ancestors(task.task_id) | {task.task_id}
                    previous, used = None, set()
                    for operation in approval.approved_route:
                        candidates = [
                            t
                            for t in variants(self)
                            if t.task_id in eligible
                            and t.task_id not in used
                            and t.kind is TaskKind.REWORK
                            and t.operation_id == operation
                            and t.part_id == task.part_id
                            and t.authorization_event_id == approval.event_id
                            and (previous is None or previous in ancestors(t.task_id))
                        ]
                        if not candidates:
                            raise ValueError(
                                "Reported rework completion omits or reorders approved route work."
                            )
                        selected = min(candidates, key=lambda t: (len(ancestors(t.task_id)), t.task_id))
                        used.add(selected.task_id)
                        previous = selected.task_id
                if self.catalog.evidence_mode == "controlled":
                    from .evidence import POSITIVE_KINDS, evidence_error

                    if event.kind in POSITIVE_KINDS:
                        if (
                            event.work_task_id not in {None, task.task_id}
                            or event.evidence_rule_id not in task.evidence_rule_ids
                        ):
                            raise ValueError(
                                "Prospective result does not use its task's controlled evidence rule."
                            )
                        rule = next(
                            rule
                            for rule in self.catalog.evidence_rules
                            if rule.rule_id == event.evidence_rule_id
                        )
                        if (
                            task.route_revision_id is not None
                            and task.operation_id not in rule.operation_ids
                        ):
                            raise ValueError(
                                "Revised inspection method needs explicit evidence coverage."
                            )
                        problem = evidence_error(
                            probe,
                            replace(
                                event,
                                work_task_id=task.task_id,
                                work_completed_at=event.occurred_at
                                if event.work_completed_at is None
                                else event.work_completed_at,
                            ),
                            check_work=False,
                            check_time=False,
                        )
                        if problem:
                            raise ValueError(problem)
                stamp = max([0.0] + [max(e.occurred_at, e.effective_at) for e in probe.events]) + 1.0
                if event.event_id not in {e.event_id for e in probe.events}:
                    probe.append(
                        replace(
                            event,
                            occurred_at=stamp,
                            known_at=stamp + outcome.known_delay,
                            effective_at=stamp + outcome.effective_delay,
                            work_completed_at=stamp if event.work_completed_at is not None else None,
                        )
                    )


@dataclass(frozen=True)
class DispatchAction:
    task_id: str | None
    resources: tuple[str, ...] = ()
    assignments: tuple[tuple[str, str], ...] = ()
    release_reservations: tuple[str, ...] = ()

    @classmethod
    def wait(cls):
        return cls(None)

    @property
    def is_wait(self) -> bool:
        return self.task_id is None
