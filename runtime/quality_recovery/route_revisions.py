"""Append-only task route versions; actual intervals keep their executed version."""

from dataclasses import replace

from .engine import _covers
from .schema import Scope, time_value


def activation(row):
    return max(row.known_at, row.effective_at)


def apply_route(task, row):
    return replace(
        task,
        operation_id=row.operation_id,
        resource_options=row.resource_options,
        predecessors=row.predecessors,
        authorization_event_id=row.authorization_event_id,
        inspection_id=row.inspection_id,
        evidence_rule_ids=row.evidence_rule_ids,
        route_revision_id=row.revision_id,
    )


def variants(scenario):
    base = {task.task_id: task for task in scenario.tasks}
    return (
        *scenario.tasks,
        *(
            apply_route(base[row.task_id], row)
            for row in scenario.route_revisions
            if row.task_id in base
        ),
    )


def task_at(scenario, task_id, at, *, revision_id=...):
    base = next(task for task in scenario.tasks if task.task_id == task_id)
    rows = [
        row
        for row in scenario.route_revisions
        if row.task_id == task_id
        and (row.revision_id == revision_id if revision_id is not ... else activation(row) <= at)
    ]
    row = max(rows, key=lambda row: (row.effective_at, row.known_at, row.revision_id), default=None)
    if revision_id is not ... and revision_id is not None and row is None:
        raise ValueError("Unknown recorded task route version.")
    return apply_route(base, row) if row is not None else base


def tasks_at(scenario, at, completed=None):
    if not scenario.route_revisions:
        return {task.task_id: task for task in scenario.tasks}
    return {
        task.task_id: task_at(scenario, task.task_id, (completed or {}).get(task.task_id, at))
        for task in scenario.tasks
    }


def boundaries(scenario, known_at=None):
    return sorted(
        {
            at
            for row in scenario.route_revisions
            if known_at is None or row.known_at <= known_at
            for at in (row.known_at, activation(row))
        }
    )


def validate_routes(scenario):
    tasks = {task.task_id: task for task in scenario.tasks}
    actors = {row.actor_id: row for row in scenario.catalog.authorities}
    assemblies = {row.assembly_id: row for row in scenario.catalog.assemblies}
    orders = {row.order_id: row for row in scenario.catalog.orders}
    resources = {row.resource_id for row in scenario.resources}
    estimates = {row.estimate_id: row for row in scenario.work_estimates}
    graph = {task.task_id: set(task.predecessors) for task in scenario.tasks}
    seen, stamps = set(), set()
    if any(task.route_revision_id is not None for task in scenario.tasks):
        raise ValueError("Base task definitions cannot impersonate a route revision.")
    ordered = sorted(
        scenario.route_revisions, key=lambda row: (row.effective_at, row.known_at, row.revision_id)
    )
    previous = {}
    for row in ordered:
        if (
            not row.revision_id
            or row.revision_id in seen
            or row.task_id not in tasks
            or not row.operation_id
            or not row.evidence_id
        ):
            raise ValueError(
                "Route revision requires a unique identity, existing task, operation and controlled basis."
            )
        seen.add(row.revision_id)
        for name in ("known_at", "effective_at"):
            time_value(getattr(row, name), name)
        key = row.task_id, row.effective_at, row.known_at
        if key in stamps:
            raise ValueError("Ambiguous task route versions at the same version times.")
        stamps.add(key)
        task = previous.get(row.task_id, tasks[row.task_id])
        if (
            not set(task.predecessors) <= set(row.predecessors)
            or not set(row.predecessors) <= tasks.keys()
            or row.task_id in row.predecessors
            or len(row.predecessors) != len(set(row.predecessors))
        ):
            raise ValueError(
                "A route revision cannot remove existing work obligations or introduce unknown/cyclic predecessors."
            )
        if task.authorization_event_id is not None and row.authorization_event_id is None:
            raise ValueError("A revised route cannot silently remove its disposition authorization.")
        if not row.resource_options or any(
            not bundle or len(set(bundle)) != len(bundle) or not set(bundle) <= resources
            for bundle in row.resource_options
        ):
            raise ValueError("Route revision must specify complete known resource bundles.")
        estimate = estimates.get(row.work_estimate_id)
        if (
            estimate is None
            or estimate.task_id != row.task_id
            or estimate.basis_at != activation(row)
            or activation(estimate) != activation(row)
        ):
            raise ValueError(
                "Route change requires an explicit remaining-work estimate at its activation."
            )
        order_id = task.order_id or (
            assemblies[task.assembly_id].order_id if task.assembly_id in assemblies else None
        )
        scope = Scope(
            part_ids={part for part in (task.part_id, task.replacement_part_id) if part},
            assembly_ids={task.assembly_id} if task.assembly_id else (),
            order_ids={order_id} if order_id else (),
            configuration_ids={orders[order_id].configuration_id} if order_id in orders else (),
        )
        actor = actors.get(row.approved_by)
        if (
            actor is None
            or "approve_route_revision" not in actor.permissions
            or not _covers(actor.scope, scope)
        ):
            raise ValueError(
                "Route revision approver does not cover the task's physical and order scope."
            )
        previous[row.task_id] = apply_route(tasks[row.task_id], row)
        graph[row.task_id].update(row.predecessors)
    visiting, visited = set(), set()

    def visit(tid):
        if tid in visiting:
            raise ValueError("Revised route obligations contain a dependency cycle.")
        if tid in visited or tid not in graph:
            return
        visiting.add(tid)
        for predecessor in graph[tid]:
            visit(predecessor)
        visiting.remove(tid)
        visited.add(tid)

    for tid in graph:
        visit(tid)


def outcomes_by_version(outcomes):
    return {(row.task_id, row.route_revision_id): row for row in outcomes}


def audit_rework_routes(scenario, events, completed):
    """Actual method versions must cover the signed completion's entire route."""
    from .schema import EventKind

    tasks = tasks_at(scenario, max(completed.values(), default=0.0), completed)
    facts = {event.event_id: event for event in events}
    producers = {
        event.event_id: outcome.task_id for outcome in scenario.outcomes for event in outcome.events
    }

    def ancestors(tid):
        seen, pending = set(), list(tasks[tid].predecessors)
        while pending:
            item = pending.pop()
            if item not in seen:
                seen.add(item)
                pending.extend(tasks[item].predecessors)
        return seen

    errors = []
    for event in events:
        if event.kind is not EventKind.REWORK_COMPLETED:
            continue
        tid = event.work_task_id or producers.get(event.event_id)
        if tid is None:  # Legacy external synthetic fixtures have no work link.
            continue
        task, approval = tasks.get(tid), facts.get(event.related_event_id)
        basis = event.work_completed_at if event.work_completed_at is not None else event.occurred_at
        if (
            task is None
            or task.kind.value != "rework"
            or completed.get(tid) != basis
            or approval is None
            or task.authorization_event_id != approval.event_id
        ):
            errors.append(
                {"code": "REWORK_COMPLETION_EXCEEDS_EXECUTED_ROUTE", "event_id": event.event_id}
            )
            continue
        eligible, previous, used = ancestors(tid) | {tid}, None, set()
        for operation in approval.approved_route:
            candidates = [
                row
                for key, row in tasks.items()
                if key in eligible
                and key not in used
                and row.kind.value == "rework"
                and row.operation_id == operation
                and row.part_id == task.part_id
                and row.authorization_event_id == approval.event_id
                and completed.get(key, float("inf")) <= basis
                and (previous is None or previous in ancestors(key))
            ]
            if not candidates:
                errors.append({"code": "REWORK_ROUTE_INCOMPLETE", "event_id": event.event_id})
                break
            selected = min(candidates, key=lambda row: (len(ancestors(row.task_id)), row.task_id))
            used.add(selected.task_id)
            previous = selected.task_id
    return errors
