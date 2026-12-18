"""Immediate event impact over the same recorded physical and task state.

The comparison removes one visible fact (or its expiry) without replaying an
imagined production history. It separates qualification, allocation options,
task permission and current delivery validity; none is a delay forecast.
"""

from collections import deque
from dataclasses import dataclass, replace

from .engine import EligibilityEngine
from .schema import EventKind
from .scheduling_schema import TaskKind


@dataclass(frozen=True)
class ImpactSnapshot:
    at_time: float
    events: tuple
    ledger: object
    states: tuple
    busy: tuple
    part_locks: tuple
    log_index: int


def capture(env):
    return ImpactSnapshot(
        env.current_time,
        env.engine.events,
        env.ledger.clone(),
        tuple((key, replace(value)) for key, value in env.state.items()),
        tuple(env.busy.items()),
        tuple(env.part_locks.items()),
        len(env.log),
    )


class _EventView(EligibilityEngine):
    def __init__(self, catalog, events, excluded=()):
        self._excluded = frozenset(excluded)
        super().__init__(catalog, events)

    def snapshot(self, at_time, knowledge_time=None, *, exclude=frozenset()):
        return super().snapshot(at_time, knowledge_time, exclude=exclude | self._excluded)


def _restore(env, snapshot, *, excluded=(), unexpire=None):
    view = env.clone()
    events = tuple(
        replace(e, valid_until=None) if e.event_id == unexpire else e for e in snapshot.events
    )
    view.engine = _EventView(env.scenario.catalog, events, excluded)
    view.ledger = snapshot.ledger.clone(view.engine)
    view.state = {key: replace(value) for key, value in snapshot.states}
    view.busy, view.part_locks = dict(snapshot.busy), dict(snapshot.part_locks)
    view.current_time, view.done, view.terminal_reason = snapshot.at_time, False, None
    view._sync_work_evidence()
    view.log = env.log[: snapshot.log_index]
    view._impact_snapshots = {}
    return view


def _paths(env, roots):
    graph = {}

    def edge(source, target):
        graph.setdefault(source, set()).add(target)

    for dependency in env.scenario.catalog.dependencies:
        edge(dependency.source, dependency.target)
    for assembly in env.scenario.catalog.assemblies:
        edge(f"assembly:{assembly.assembly_id}", f"order:{assembly.order_id}")
    if env.scenario.catalog.assembly_outputs:
        for output in env.scenario.catalog.assembly_outputs:
            if env.engine.output_policy_allowed(output, env.current_time, env.current_time):
                edge(f"assembly:{output.assembly_id}", f"part:{output.part_id}")
        for aid, mapping in env.ledger.assignments_at(env.current_time).items():
            for part in mapping.values():
                edge(f"part:{part}", f"assembly:{aid}")
    for task in env.tasks.values():
        for predecessor in task.predecessors:
            edge(f"task:{predecessor}", f"task:{task.task_id}")
        if task.assembly_id:
            edge(f"assembly:{task.assembly_id}", f"task:{task.task_id}")
            if task.kind in {
                TaskKind.ASSEMBLY,
                TaskKind.REWORK,
                TaskKind.REPLACEMENT,
                TaskKind.RESTORATION,
            }:
                edge(f"task:{task.task_id}", f"assembly:{task.assembly_id}")
        if task.order_id:
            edge(f"task:{task.task_id}", f"order:{task.order_id}")
    paths = {node: [node] for node in sorted(roots)}
    queue = deque(paths)
    while queue:
        source = queue.popleft()
        for target in sorted(graph.get(source, ())):
            if target not in paths:
                paths[target] = paths[source] + [target]
                queue.append(target)
    return paths


def pause_triggers(env, snapshot, task_id, event_ids):
    if len(event_ids) == 1:
        return event_ids
    return [
        identity
        for identity in event_ids
        if _restore(env, snapshot, excluded={identity})._processing_legal(task_id)
    ]


def event_impact(env, event_id, at_time=None, *, transition="effective", combination_limit=None):
    if transition not in {"effective", "expired"}:
        raise ValueError("Impact transition must be effective or expired.")
    event = next((e for e in env.engine.events if e.event_id == event_id), None)
    if event is None:
        raise KeyError(event_id)
    boundary = max(event.occurred_at, event.known_at, event.effective_at)
    if transition == "expired":
        if event.kind is not EventKind.TRANSFER_APPROVED or event.valid_until is None:
            raise ValueError("Only a time-limited transfer approval has this expiry transition.")
        boundary = max(boundary, event.valid_until)
    at = boundary if at_time is None else at_time
    if at > env.current_time or at < boundary:
        raise ValueError("Impact requires an observed, effective transition.")
    recorded = env._impact_snapshots.get((event_id, transition))
    if recorded is not None and recorded.at_time == at:
        snapshot, basis = recorded, "recorded_event_boundary_before_reaction"
    elif at == env.current_time:
        snapshot, basis = capture(env), "current_physical_state"
    else:
        raise ValueError(
            "Historical impact requires a recorded event boundary; use the current time for a current-state query."
        )
    after = _restore(env, snapshot)
    if event_id not in {e.event_id for e in after.engine.snapshot(at)}:
        raise ValueError("The event was not yet present in the recorded journal.")
    before = (
        _restore(env, snapshot, unexpire=event_id)
        if transition == "expired"
        else _restore(env, snapshot, excluded={event_id})
    )
    if combination_limit is not None:
        if combination_limit < 1:
            raise ValueError("Impact combination limit must be positive.")
        before.combination_limit = after.combination_limit = combination_limit
    assignments = {a: row.mapping() for a, row in snapshot.ledger.allocations.items()}
    report = after.engine.impact(event_id, at, assignments=assignments)
    roots, committed, options, gates, permissions, processing, deliveries, diagnostics = (
        set(),
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for aid, mapping in assignments.items():
        old, new = before.ledger.readiness(aid, at), after.ledger.readiness(aid, at)
        if old != new:
            committed.append(
                {
                    "assembly_id": aid,
                    "assignments": mapping,
                    "before": old.to_dict(),
                    "after": new.to_dict(),
                    "status_changed": old.decision != new.decision,
                }
            )
            roots.add(f"assembly:{aid}")
    old_ids = {e.event_id for e in before.engine.snapshot(at)}
    new_ids = {e.event_id for e in after.engine.snapshot(at)}
    for task in after.tasks.values():
        state = after.state[task.task_id].status
        if state == "finished":
            continue
        if state == "processing":
            old, new = before._processing_legal(task.task_id), after._processing_legal(task.task_id)
            if old != new:
                processing.append({"task_id": task.task_id, "before": old, "after": new})
                roots.add(f"task:{task.task_id}")
        if task.authorization_event_id:
            old, new = task.authorization_event_id in old_ids, task.authorization_event_id in new_ids
            if old != new:
                permissions.append(
                    {
                        "task_id": task.task_id,
                        "authorization_event_id": task.authorization_event_id,
                        "before_visible": old,
                        "after_visible": new,
                    }
                )
                roots.add(f"task:{task.task_id}")
        old, new = before._gate(task), after._gate(task)
        if old != new:
            gates.append(
                {"task_id": task.task_id, "state_at_boundary": state, "before": old, "after": new}
            )
            roots.add(f"task:{task.task_id}")
        if task.kind is not TaskKind.ASSEMBLY or state not in {"pending", "paused"}:
            continue
        try:
            old_options = set(before._combinations(task))
            new_options = set(after._combinations(task))
        except RuntimeError as error:
            if "Candidate combination limit exceeded" not in str(error):
                raise
            diagnostics.append(
                {"code": "COMBINATION_ENUMERATION_INCOMPLETE", "assembly_id": task.assembly_id}
            )
            continue
        if old_options != new_options:

            def rows(values):
                return [
                    {"assignments": dict(mapping), "release_reservations": list(donors)}
                    for mapping, donors in sorted(values)
                ]

            options.append(
                {
                    "assembly_id": task.assembly_id,
                    "order_id": task.order_id,
                    "lost": rows(old_options - new_options),
                    "gained": rows(new_options - old_options),
                    "before_count": len(old_options),
                    "after_count": len(new_options),
                }
            )
            roots.add(f"assembly:{task.assembly_id}")
    for delivery in env.scenario.deliveries:
        old, new = before._delivered(delivery), after._delivered(delivery)
        old_evidence = sorted(e.event_id for e in before._acceptance_evidence(delivery))
        new_evidence = sorted(e.event_id for e in after._acceptance_evidence(delivery))
        if old != new or old_evidence != new_evidence:
            deliveries.append(
                {
                    "order_id": delivery.order_id,
                    "before_valid": old,
                    "after_valid": new,
                    "status_changed": old != new,
                    "before_acceptance_ids": old_evidence,
                    "after_acceptance_ids": new_evidence,
                }
            )
            roots.add(f"order:{delivery.order_id}")
            roots.update(f"assembly:{aid}" for aid in delivery.assembly_ids)
    paths = _paths(after, roots)
    related = []
    for task in after.tasks.values():
        if f"task:{task.task_id}" in paths:
            related.append(
                {
                    "task_id": task.task_id,
                    "kind": task.kind.value,
                    "state_at_cutoff": after.state[task.task_id].status,
                    "authorization_related": any(row["task_id"] == task.task_id for row in permissions),
                }
            )
    report.update(
        {
            "transition": transition,
            "event_kind": event.kind.value,
            "snapshot_basis": basis,
            "assignments_before_reaction": assignments,
            "committed_assembly_changes": committed,
            "allocation_option_changes": options,
            "task_gate_changes": gates,
            "task_authorization_changes": permissions,
            "processing_eligibility_changes": processing,
            "delivery_changes": deliveries,
            "affected_paths": paths,
            "affected_node_ids": sorted(paths),
            "affected_order_ids": sorted(
                node.removeprefix("order:") for node in paths if node.startswith("order:")
            ),
            "delivery_validity_changed_orders": sorted(
                row["order_id"] for row in deliveries if row["status_changed"]
            ),
            "related_tasks": related,
            "interrupted_tasks": sorted(
                {
                    row["task_id"]
                    for row in env.log
                    if row["action"] == "pause"
                    and (
                        row.get("trigger_event_id") == event_id
                        or event_id in row.get("trigger_event_ids", [])
                    )
                    and row["at_time"] <= at
                }
            ),
            "analysis_complete": not diagnostics,
            "diagnostics": diagnostics,
            "comparison": "Same recorded physical/task state; exclude one visible fact, or retain one approval beyond its expiry. No history is undone.",
            "task_scope_note": "Affected paths require review. A logged pause trigger is not proof of exclusive causation; evidence changes do not imply invalid delivery or lateness.",
            "allocation_scope_note": "Options include whole legal mappings and donor releases at this physical state. Task release times, resource availability and physical access remain separate dispatch requirements; option sets are not dispatch commands.",
            "evidence_scope_note": "Acceptance IDs satisfy the current recorded physical-change cutoff; work completion, installation and readiness still determine delivery validity.",
        }
    )
    return report
