"""Check execution records independently of dispatch feasibility enumeration."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
import math

from .engine import EligibilityEngine
from .ledger import AllocationLedger
from .schema import EventKind
from .scheduling_schema import TaskKind


def audit_run(scenario, result, *, recorded_work=False, work_context=None):
    errors = []
    tasks = {t.task_id: t for t in scenario.tasks}
    resources = {r.resource_id: r for r in scenario.resources}
    events = result["events"]
    try:
        from .route_revisions import validate_routes

        validate_routes(scenario)
        from .work_estimates import validate_estimates

        validate_estimates(scenario)
        engine = EligibilityEngine(scenario.catalog, events)
        AllocationLedger.from_records(engine, result["ledger"])
    except (ValueError, KeyError) as exc:
        return {"valid": False, "violations": [{"code": "INVALID_EVENT_JOURNAL", "detail": str(exc)}]}
    completed = {
        row["task_id"]: row["at_time"] for row in result["actions"] if row["action"] == "completed"
    }
    from .route_revisions import tasks_at, task_at, boundaries as route_boundaries

    tasks = tasks_at(scenario, result.get("evaluation_time", 0.0), completed)
    engine.bind_work(tasks, completed)
    from .route_revisions import audit_rework_routes

    errors.extend(audit_rework_routes(scenario, events, completed))
    from .evidence import evidence_error

    for event in events:
        problem = evidence_error(engine, event)
        if problem:
            errors.append({"code": problem, "event_id": event.event_id})
    completion_positions = {
        row["task_id"]: i for i, row in enumerate(result["actions"]) if row["action"] == "completed"
    }

    def before_dispatch(predecessor, task_id, at):
        if predecessor not in completed or completed[predecessor] > at:
            return False
        if completed[predecessor] < at:
            return True
        dispatches = [
            i
            for i, row in enumerate(result["actions"])
            if row["action"] == "dispatch" and row["task_id"] == task_id and row["at_time"] == at
        ]
        # The original static L2D decoder exports timed intervals and completion
        # records, without a dispatch journal. It has no physical genealogy.
        if not dispatches and not scenario.catalog.assembly_outputs:
            return True
        return bool(dispatches and completion_positions[predecessor] < min(dispatches))

    evaluation_time = result.get("evaluation_time")
    if evaluation_time is None or not math.isfinite(evaluation_time):
        return {"valid": False, "violations": [{"code": "MISSING_EVALUATION_TIME"}]}
    if any(t not in tasks or at > evaluation_time for t, at in completed.items()):
        errors.append({"code": "INVALID_COMPLETION_RECORD"})
    spans, usage, physical, processed = (
        defaultdict(list),
        defaultdict(list),
        defaultdict(list),
        defaultdict(float),
    )
    producer = dict(scenario.part_producers)
    first = {}
    for segment in result["segments"]:
        task_id = segment["task_id"]
        task = tasks.get(task_id)
        start, end = segment["start"], segment["end"]
        if task is None or not all(math.isfinite(t) for t in (start, end)) or start < 0 or end < start:
            errors.append({"code": "INVALID_SEGMENT", "task_id": task_id})
            continue
        try:
            task = task_at(scenario, task_id, start, revision_id=segment.get("route_revision_id"))
        except ValueError as exc:
            errors.append({"code": "UNKNOWN_WORK_ROUTE_VERSION", "task_id": task_id, "detail": str(exc)})
            continue
        first[task_id] = min(first.get(task_id, start), start)
        dispatches = [
            row for row in result["actions"] if row["action"] == "dispatch" and row["task_id"] == task_id
        ]
        if dispatches or scenario.catalog.assembly_outputs:
            dispatched = any(row["at_time"] == start for row in dispatches)
            continuous = any(
                row is not segment
                and row["task_id"] == task_id
                and row["end"] == start
                and row["start"] < start
                and row["end_reason"] in {"observation_cutoff", "evaluation_budget_cutoff"}
                for row in result["segments"]
            )
            if not dispatched and not continuous:
                errors.append(
                    {"code": "WORK_SEGMENT_WITHOUT_RECORDED_START", "task_id": task_id, "at_time": start}
                )
        processed[task_id] += end - start
        spans[task_id].append((start, end))
        if start < task.release_time or any(
            not before_dispatch(p, task_id, start) for p in task.predecessors
        ):
            errors.append({"code": "PRECEDENCE_OR_RELEASE", "task_id": task_id})
        bundle = tuple(segment["resources"])
        if bundle not in task.resource_options:
            errors.append({"code": "INVALID_RESOURCE_BUNDLE", "task_id": task_id})
        for resource in bundle:
            if resource not in resources or not resources[resource].covers(start, end):
                errors.append({"code": "RESOURCE_CALENDAR", "task_id": task_id, "resource_id": resource})
            usage[resource].append((start, end, task_id))
        for part_id in segment["part_ids"]:
            physical[part_id].append((start, end, task_id))
            if (
                part_id in producer
                and producer[part_id] != task_id
                and (not before_dispatch(producer[part_id], task_id, start))
                and task.kind is not TaskKind.PRODUCTION
            ):
                errors.append(
                    {"code": "UNFINISHED_COMPONENT_CONSUMED", "task_id": task_id, "part_id": part_id}
                )
        roots = {need.part_id for need in task.quality_needs}
        roots.update(p for p in (task.part_id, task.replacement_part_id) if p)
        roots.update(dict(segment["assignments"]).values())
        if task.assembly_id:
            allocation = engine._lineage_ledger.allocations_at(start).get(task.assembly_id)
            if allocation:
                roots.update(p for _, p in allocation.assignments)
        required_units = {p for root in roots for p in engine.physical_units(root, start)}
        if not required_units <= set(segment["part_ids"]):
            errors.append(
                {
                    "code": "PHYSICAL_GENEALOGY_LOCK_OMITTED",
                    "task_id": task_id,
                    "part_ids": sorted(required_units - set(segment["part_ids"])),
                }
            )
        checkpoints = {start} | {
            max(e.occurred_at, e.effective_at, e.known_at)
            for e in events
            if start < max(e.occurred_at, e.effective_at, e.known_at) < end
        }
        checkpoints.update(
            max(rule.known_at, rule.effective_at)
            for _, _, rule in engine.controlled_rules()
            if start < max(rule.known_at, rule.effective_at) < end
        )
        checkpoints.update(
            rule.valid_until
            for _, _, rule in engine.controlled_rules()
            if getattr(rule, "valid_until", None) is not None and start < rule.valid_until < end
        )
        checkpoints.update(at for at in route_boundaries(scenario) if start < at < end)
        if end == start and segment["end_reason"] in {"quality_pause", "resource_pause"}:
            checkpoints.clear()
        for checkpoint in sorted(checkpoints):
            from .evidence import required_results

            if not all(row["allowed"] for row in required_results(engine, task, checkpoint)):
                errors.append(
                    {"code": "REQUIRED_SIGNED_RESULT_MISSING", "task_id": task_id, "at_time": checkpoint}
                )
            if task_at(scenario, task_id, checkpoint).route_revision_id != task.route_revision_id:
                errors.append(
                    {"code": "WORK_ON_SUPERSEDED_ROUTE", "task_id": task_id, "at_time": checkpoint}
                )
            if task.kind is TaskKind.INSPECTION and scenario.catalog.evidence_mode == "controlled":
                from .evidence import rule_valid

                for rule_id in task.evidence_rule_ids:
                    rule = engine.evidence_rules[rule_id]
                    if not rule_valid(engine, rule, checkpoint, checkpoint):
                        errors.append(
                            {
                                "code": "INSPECTION_CAPABILITY_NOT_EFFECTIVE",
                                "task_id": task_id,
                                "at_time": checkpoint,
                            }
                        )
                    if (
                        rule.operation_ids or task.route_revision_id is not None
                    ) and task.operation_id not in rule.operation_ids:
                        errors.append({"code": "INSPECTION_METHOD_NOT_COVERED", "task_id": task_id})
            if (
                task.assembly_id
                and task.authorization_event_id
                and task.kind in {TaskKind.REWORK, TaskKind.REPLACEMENT, TaskKind.INSPECTION}
            ):
                outputs = {
                    row.part_id
                    for row in scenario.catalog.assembly_outputs
                    if row.assembly_id == task.assembly_id
                }
                for aid, allocation in engine._lineage_ledger.allocations_at(checkpoint).items():
                    if aid != task.assembly_id and (allocation.frozen or allocation.state != "reserved"):
                        if any(
                            outputs & engine.physical_units(root, checkpoint)
                            for _, root in allocation.assignments
                        ):
                            errors.append(
                                {
                                    "code": "NESTED_RECOVERY_ACCESS_UNCONFIRMED",
                                    "task_id": task_id,
                                    "enclosing_assembly_id": aid,
                                    "at_time": checkpoint,
                                }
                            )
            for need in task.quality_needs:
                if not engine.qualify(need.part_id, need.assembly_id, need.slot_id, checkpoint).allowed:
                    errors.append(
                        {"code": "QUALITY_REQUIREMENT", "task_id": task_id, "at_time": checkpoint}
                    )
            if (
                task.kind is TaskKind.ASSEMBLY
                and not engine.check_combination(
                    task.assembly_id, segment["assignments"], checkpoint
                ).allowed
            ):
                errors.append({"code": "ILLEGAL_COMBINATION", "task_id": task_id, "at_time": checkpoint})
            if task.kind is TaskKind.REWORK:
                approval = next(
                    (
                        e
                        for e in engine.snapshot(checkpoint)
                        if e.event_id == task.authorization_event_id
                    ),
                    None,
                )
                if (
                    approval is None
                    or approval.kind is not EventKind.REWORK_APPROVED
                    or task.operation_id not in approval.approved_route
                ):
                    errors.append(
                        {"code": "UNAPPROVED_REWORK", "task_id": task_id, "at_time": checkpoint}
                    )
            if task.kind is TaskKind.QUALITY_REVIEW:
                hold = next(
                    (
                        e
                        for e in engine.snapshot(checkpoint)
                        if e.event_id == task.authorization_event_id
                    ),
                    None,
                )
                if (
                    hold is None
                    or hold.kind is not EventKind.HOLD
                    or not task.part_id
                    or not engine.physically_matches(hold.scope, engine.parts[task.part_id])
                ):
                    errors.append(
                        {"code": "REVIEW_WITHOUT_ACTUAL_HOLD", "task_id": task_id, "at_time": checkpoint}
                    )
            if task.kind is TaskKind.PRODUCTION and task.part_id:
                part = engine.parts[task.part_id]
                contexts = [
                    (a, s)
                    for a in scenario.catalog.assemblies
                    if task.order_id is None or a.order_id == task.order_id
                    for s in a.slots
                    if part.item_id in engine.use_rules[s.use_rule_id].item_ids
                ]

                def applicable(event):
                    if task.order_id is None and (event.scope.order_ids or event.scope.assembly_ids):
                        return False
                    if contexts:
                        return any(
                            event.scope.matches(part, a, s, engine.orders[a.order_id])
                            for a, s in contexts
                        )
                    return (
                        not (
                            event.scope.order_ids
                            or event.scope.assembly_ids
                            or event.scope.requirement_ids
                            or event.scope.configuration_ids
                        )
                        and (not event.scope.part_ids or task.part_id in event.scope.part_ids)
                        and (not event.scope.batch_ids or part.batch_id in event.scope.batch_ids)
                    )

                facts = tuple(e for e in engine.snapshot(checkpoint) if applicable(e))
                restored = {e.related_event_id for e in facts if e.kind is EventKind.RESTORE}
                if any(e.kind is EventKind.HOLD and e.event_id not in restored for e in facts):
                    errors.append(
                        {
                            "code": "PRODUCTION_UNDER_ACTIVE_HOLD",
                            "task_id": task_id,
                            "at_time": checkpoint,
                        }
                    )
    for category, groups in (
        ("RESOURCE_OVERLAP", usage),
        ("PHYSICAL_PART_OVERLAP", physical),
        ("TASK_SELF_OVERLAP", spans),
    ):
        for identity, intervals in groups.items():
            normalized = sorted(
                (row[0], row[1], row[2] if len(row) > 2 else identity) for row in intervals
            )
            for previous, current in zip(normalized, normalized[1:]):
                if previous[1] > current[0] + 1e-8:
                    errors.append(
                        {"code": category, "identity": identity, "tasks": [previous[2], current[2]]}
                    )
    for task_id, task in tasks.items():
        if task_id in completed and not spans[task_id] and task.duration > 0:
            errors.append({"code": "COMPLETION_WITHOUT_RECORDED_WORK", "task_id": task_id})
        if task_id in completed and any(end > completed[task_id] for _, end in spans[task_id]):
            errors.append({"code": "WORK_AFTER_RECORDED_COMPLETION", "task_id": task_id})
        if (
            task_id in completed
            and spans[task_id]
            and not math.isclose(max(end for _, end in spans[task_id]), completed[task_id], abs_tol=1e-7)
        ):
            errors.append({"code": "COMPLETION_TIME_NOT_WORK_END", "task_id": task_id})
    from .work_estimates import audit_work

    errors.extend(audit_work(scenario, result, recorded=recorded_work, context=work_context))
    previous, bindings = (
        {},
        {p.part_id: p.owner_order_id for p in scenario.catalog.parts if p.owner_order_id is not None},
    )
    inferred_plan_changes = 0
    previous_time, previous_knowledge = -1.0, -1.0

    def check_actor(record, permission, assembly_id, mapping):
        assembly = engine.assemblies.get(assembly_id)
        if assembly is None:
            errors.append({"code": "UNKNOWN_LEDGER_ASSEMBLY", "assembly_id": assembly_id})
            return
        for slot_id, part_id in mapping:
            if (
                part_id not in engine.parts
                or slot_id not in {s.slot_id for s in assembly.slots}
                or not engine.actor_allowed(
                    record.actor_id,
                    permission,
                    engine.parts[part_id],
                    assembly,
                    engine.context(assembly_id, slot_id)[1],
                )
            ):
                errors.append(
                    {
                        "code": "LEDGER_ACTOR_OUTSIDE_PERMISSION_OR_SCOPE",
                        "action": record.action,
                        "actor_id": record.actor_id,
                        "assembly_id": assembly_id,
                        "part_id": part_id,
                    }
                )

    for index, record in enumerate(result["ledger"]):
        if (
            record.sequence != index
            or record.at_time < previous_time
            or record.at_time > evaluation_time
            or record.knowledge_time < previous_knowledge
            or record.knowledge_time > record.at_time
        ):
            errors.append({"code": "INVALID_LEDGER_CHRONOLOGY"})
        previous_time, previous_knowledge = record.at_time, record.knowledge_time
        parts = [p for allocation in record.allocations for _, p in allocation.assignments]
        if len(parts) != len(set(parts)):
            errors.append({"code": "DUPLICATE_PHYSICAL_ALLOCATION", "at_time": record.at_time})
        current = {a.assembly_id: a for a in record.allocations}
        if record.action not in {
            "allocate",
            "release_reservation",
            "install",
            "replace_installed",
            "confirm_restoration",
            "return_removed_part",
        }:
            errors.append({"code": "UNKNOWN_LEDGER_ACTION", "action": record.action})
        for aid in previous.keys() - current.keys():
            check_actor(record, "reallocate", aid, previous[aid].assignments)
        for aid, row in current.items():
            old = previous.get(aid)
            if old == row:
                continue
            if record.action == "allocate":
                if (
                    row.state != "reserved"
                    or row.installed_at is not None
                    or row.replaced_at is not None
                    or row.replacement_event_id is not None
                    or old
                    and (old.frozen or old.state != "reserved")
                ):
                    errors.append(
                        {"code": "ALLOCATION_IMPERSONATES_PHYSICAL_INSTALLATION", "assembly_id": aid}
                    )
                check_actor(record, "reallocate" if old else "allocate", aid, row.assignments)
                if old:
                    check_actor(record, "reallocate", aid, old.assignments)
                if not engine.check_combination(
                    aid, row.mapping(), record.at_time, record.knowledge_time
                ).allowed:
                    errors.append({"code": "ILLEGAL_RECORDED_ALLOCATION", "assembly_id": aid})
            elif record.action in {"install", "confirm_restoration"}:
                check_actor(record, record.action, aid, row.assignments)
                kind = TaskKind.ASSEMBLY if record.action == "install" else TaskKind.RESTORATION
                expected_row = (
                    None
                    if old is None
                    else replace(
                        old,
                        state="installed",
                        **({"installed_at": record.at_time} if record.action == "install" else {}),
                    )
                )
                if row != expected_row:
                    errors.append({"code": "INVALID_INSTALLATION_TRANSITION", "assembly_id": aid})
                if not any(
                    t.kind is kind
                    and t.assembly_id == aid
                    and completed.get(t.task_id) == record.at_time
                    for t in tasks.values()
                ):
                    errors.append(
                        {
                            "code": "INSTALLATION_WITHOUT_RECORDED_WORK"
                            if kind is TaskKind.ASSEMBLY
                            else "RESTORATION_WITHOUT_RECORDED_WORK",
                            "assembly_id": aid,
                        }
                    )
            elif record.action == "replace_installed" and old:
                changed_slots = {s for s, p in row.assignments if old.mapping().get(s) != p}
                check_actor(
                    record,
                    "replace_installed",
                    aid,
                    [(s, p) for s, p in (*old.assignments, *row.assignments) if s in changed_slots],
                )
        if record.action == "return_removed_part":
            stock_tasks = [
                t
                for t in tasks.values()
                if t.kind is TaskKind.STOCK_RETURN and completed.get(t.task_id) == record.at_time
            ]
            if not stock_tasks:
                errors.append({"code": "STOCK_RETURN_WITHOUT_RECORDED_WORK"})
            for task in stock_tasks:
                check_actor(
                    record, "return_removed_part", task.assembly_id, ((task.slot_id, task.part_id),)
                )
        if record.action == "allocate":
            inferred_plan_changes += sum(
                aid not in current or old.assignments != current[aid].assignments
                for aid, old in previous.items()
            )
        for assembly_id, allocation in previous.items():
            if allocation.frozen or allocation.state != "reserved":
                changed = (
                    assembly_id not in current
                    or allocation.assignments != current[assembly_id].assignments
                )
                if changed and record.action != "replace_installed":
                    errors.append({"code": "ILLEGAL_UNBINDING", "assembly_id": assembly_id})
                if changed and record.action == "replace_installed":
                    replacements = [
                        t
                        for t in tasks.values()
                        if t.kind is TaskKind.REPLACEMENT
                        and t.assembly_id == assembly_id
                        and completed.get(t.task_id) == record.at_time
                    ]
                    legal = False
                    for task in replacements:
                        permit = next(
                            (
                                e
                                for e in engine.snapshot(record.at_time)
                                if e.event_id == task.authorization_event_id
                            ),
                            None,
                        )
                        expected_parts = allocation.mapping()
                        old_part_id = expected_parts.get(task.slot_id)
                        expected_parts[task.slot_id] = task.replacement_part_id
                        assembly, slot = engine.context(assembly_id, task.slot_id)
                        legal |= bool(
                            permit
                            and permit.kind is EventKind.REPLACEMENT_APPROVED
                            and old_part_id in engine.parts
                            and permit.scope.matches(
                                engine.parts[old_part_id],
                                assembly,
                                slot,
                                engine.orders[assembly.order_id],
                            )
                            and permit.replacement_part_id == task.replacement_part_id
                            and assembly_id in current
                            and current[assembly_id].mapping() == expected_parts
                            and current[assembly_id].state == "awaiting_release"
                            and current[assembly_id].replacement_event_id == permit.event_id
                            and current[assembly_id].replaced_at == record.at_time
                            and current[assembly_id].installed_at == allocation.installed_at
                            and current[assembly_id].frozen == allocation.frozen
                            and old_part_id in record.quarantined_parts
                        )
                    if not legal:
                        errors.append(
                            {"code": "UNAPPROVED_PHYSICAL_REPLACEMENT", "assembly_id": assembly_id}
                        )
        new_bindings = dict(record.part_order_bindings)
        for part_id, order_id in new_bindings.items():
            source = bindings.get(part_id)
            if (
                source
                and source != order_id
                and not all(engine.orders[o].allow_reallocation for o in (source, order_id))
            ):
                errors.append({"code": "UNAUTHORIZED_ORDER_TRANSFER", "part_id": part_id})
            if source and source != order_id:
                destination = [
                    (a, slot_id)
                    for a in current.values()
                    for slot_id, pid in a.assignments
                    if pid == part_id
                ]
                approved = False
                for allocation, slot_id in destination:
                    assembly, slot = engine.context(allocation.assembly_id, slot_id)
                    facts = engine.unrevoked(
                        engine.matching(
                            engine.snapshot(record.at_time), engine.parts[part_id], assembly, slot
                        )
                    )
                    approved |= any(
                        e.kind is EventKind.TRANSFER_APPROVED
                        and e.source_order_id == source
                        and e.destination_order_id == order_id
                        and e.rule_id == slot.use_rule_id
                        and engine.parts[part_id].version in e.permitted_versions
                        and (e.valid_until is None or record.at_time < e.valid_until)
                        for e in facts
                    )
                if not approved:
                    errors.append(
                        {
                            "code": "TRANSFER_APPROVAL_MISSING",
                            "part_id": part_id,
                            "at_time": record.at_time,
                        }
                    )
            if source is None and not engine.parts[part_id].shared_pool:
                errors.append({"code": "UNCONFIRMED_STOCK_OWNERSHIP", "part_id": part_id})
        bindings = new_bindings
        previous = current
    expected = {e.event_id: e for e in (*scenario.initial_events, *scenario.external_events)}
    for outcome in scenario.outcomes:
        if outcome.task_id not in completed:
            continue
        if outcome.route_revision_id != tasks[outcome.task_id].route_revision_id:
            continue
        end = completed[outcome.task_id]
        expected.update(
            {
                e.event_id: replace(
                    e,
                    occurred_at=end,
                    known_at=end + outcome.known_delay,
                    effective_at=end + outcome.effective_delay,
                    work_completed_at=end
                    if e.work_completed_at is not None
                    or scenario.catalog.evidence_mode == "controlled"
                    and e.kind
                    in {
                        EventKind.REWORK_COMPLETED,
                        EventKind.INSPECTION_PASSED,
                        EventKind.RELEASE,
                        EventKind.ASSEMBLY_RELEASE,
                        EventKind.FINAL_ACCEPTANCE,
                        EventKind.RETURN_TO_STOCK,
                    }
                    else None,
                    work_task_id=outcome.task_id
                    if scenario.catalog.evidence_mode == "controlled"
                    and e.kind
                    in {
                        EventKind.REWORK_COMPLETED,
                        EventKind.INSPECTION_PASSED,
                        EventKind.RELEASE,
                        EventKind.ASSEMBLY_RELEASE,
                        EventKind.FINAL_ACCEPTANCE,
                        EventKind.RETURN_TO_STOCK,
                    }
                    else e.work_task_id,
                )
                for e in outcome.events
            }
        )
    if {e.event_id: e for e in events} != expected:
        errors.append({"code": "FACTS_DIFFER_FROM_EXTERNAL_ORACLE"})
    # Reconstruct fulfilment from the journal, completed work and material
    # history. Do not trust the executor's order-valid flags or completion times.
    milestones = sorted(
        {0.0, evaluation_time}
        | {at for at in completed.values() if at <= evaluation_time}
        | {r.at_time for r in result["ledger"] if r.at_time <= evaluation_time}
        | {
            max(e.occurred_at, e.known_at, e.effective_at)
            for e in events
            if max(e.occurred_at, e.known_at, e.effective_at) <= evaluation_time
        }
        | {
            max(rule.known_at, rule.effective_at)
            for _, _, rule in engine.controlled_rules()
            if max(rule.known_at, rule.effective_at) <= evaluation_time
        }
        | {
            rule.valid_until
            for _, _, rule in engine.controlled_rules()
            if getattr(rule, "valid_until", None) is not None
            and rule.known_at <= evaluation_time
            and rule.valid_until <= evaluation_time
        }
        | {at for at in route_boundaries(scenario) if at <= evaluation_time}
    )
    current_completion, first_completion = {}, {}
    for at in milestones:
        snapshots = [r for r in result["ledger"] if r.at_time <= at]
        allocations = {a.assembly_id: a for a in snapshots[-1].allocations} if snapshots else {}
        for delivery in scenario.deliveries:
            valid = all(t in completed and completed[t] <= at for t in delivery.terminal_tasks)
            matched, changed_at = [], 0.0
            for assembly_id in delivery.assembly_ids:
                allocation = allocations.get(assembly_id)
                if allocation is None or allocation.state != "installed":
                    valid = False
                    continue
                if not engine.check_combination(assembly_id, allocation.mapping(), at).allowed:
                    valid = False
                changed_at = max(
                    changed_at, allocation.installed_at or 0.0, allocation.replaced_at or 0.0
                )
                changed_at = max(
                    [changed_at]
                    + [
                        e.effective_at
                        for _, p in allocation.assignments
                        for e in engine.physical_rework_events(p, at)
                    ]
                )
                changed_at = max(
                    [changed_at]
                    + [engine.physical_change_time(p, at) or 0.0 for _, p in allocation.assignments]
                )
                assembly = engine.assemblies[assembly_id]
                contextual = tuple(
                    dict.fromkeys(
                        e
                        for slot_id, part_id in allocation.assignments
                        for e in engine.matching(
                            engine.snapshot(at),
                            engine.parts[part_id],
                            assembly,
                            engine.context(assembly_id, slot_id)[1],
                        )
                    )
                )
                matched.extend(contextual)
                if allocation.replacement_event_id:
                    permit = next(
                        (e for e in events if e.event_id == allocation.replacement_event_id), None
                    )
                    evidence = engine.unrevoked(contextual)
                    inspected_at = allocation.replaced_at or 0.0
                    if permit is None:
                        valid = False
                    else:
                        for project in permit.required_inspections:
                            passed = [
                                e
                                for e in evidence
                                if e.kind is EventKind.INSPECTION_PASSED
                                and e.related_event_id == permit.event_id
                                and e.inspection_id == project
                                and assembly_id in e.scope.assembly_ids
                                and engine.evidence_time(e) >= (allocation.replaced_at or 0.0)
                            ]
                            if not passed:
                                valid = False
                            else:
                                inspected_at = max(
                                    inspected_at, min(max(e.occurred_at, e.effective_at) for e in passed)
                                )
                        if not any(
                            e.kind is EventKind.ASSEMBLY_RELEASE
                            and e.related_event_id == permit.event_id
                            and e.occurred_at >= inspected_at
                            and engine.evidence_time(e) >= (allocation.replaced_at or 0.0)
                            for e in evidence
                        ):
                            valid = False
            if delivery.acceptance_requirement_ids:
                from .evidence import acceptance_report

                if not acceptance_report(engine, delivery, at)["allowed"]:
                    valid = False
            elif delivery.acceptance_event_ids:
                if not delivery.assembly_ids:
                    order = engine.orders[delivery.order_id]
                    matched = [
                        e
                        for e in engine.snapshot(at)
                        if delivery.order_id in e.scope.order_ids
                        and not (
                            e.scope.part_ids
                            or e.scope.batch_ids
                            or e.scope.assembly_ids
                            or e.scope.requirement_ids
                        )
                        and (
                            not e.scope.configuration_ids
                            or order.configuration_id in e.scope.configuration_ids
                        )
                    ]
                ancestors, pending = set(delivery.terminal_tasks), list(delivery.terminal_tasks)
                while pending:
                    for predecessor in tasks[pending.pop()].predecessors:
                        if predecessor not in ancestors:
                            ancestors.add(predecessor)
                            pending.append(predecessor)
                changed_at = max(
                    [changed_at]
                    + [
                        completed.get(t, 0.0)
                        for t in ancestors
                        if tasks[t].kind
                        not in {TaskKind.DELIVERY, TaskKind.RESTORATION, TaskKind.STOCK_RETURN}
                    ]
                    + [e.effective_at for e in matched if e.kind is EventKind.REWORK_COMPLETED]
                )
                if not any(
                    e.event_id in delivery.acceptance_event_ids
                    and e.kind is EventKind.FINAL_ACCEPTANCE
                    and engine.evidence_time(e) >= changed_at
                    for e in engine.unrevoked(tuple(dict.fromkeys(matched)))
                ):
                    valid = False
            if valid:
                current_completion.setdefault(delivery.order_id, at)
                first_completion.setdefault(delivery.order_id, at)
            else:
                current_completion.pop(delivery.order_id, None)
    reported = result["metrics"]
    inferred_valid = {d.order_id: d.order_id in current_completion for d in scenario.deliveries}
    inferred_completion = {d.order_id: current_completion.get(d.order_id) for d in scenario.deliveries}
    if (
        reported["order_valid"] != inferred_valid
        or reported["order_completion"] != inferred_completion
        or reported["unfulfilled_orders"] != sum(not value for value in inferred_valid.values())
    ):
        errors.append({"code": "DELIVERY_REPORT_NOT_SUPPORTED_BY_EVIDENCE"})
    inferred_unfinished = sum(t.required and t.task_id not in completed for t in scenario.tasks)
    if reported["unfinished_required_tasks"] != inferred_unfinished:
        errors.append({"code": "REQUIRED_WORK_OMITTED_FROM_REPORT"})
    if reported.get("order_first_completion") != first_completion:
        errors.append({"code": "FIRST_DELIVERY_REPORT_NOT_SUPPORTED_BY_EVIDENCE"})
    inferred_tardiness = sum(
        order.priority
        * max(0.0, current_completion.get(order.order_id, scenario.horizon) - order.due_time)
        for order in scenario.catalog.orders
        if order.due_time is not None
    )
    inferred_makespan = max([0.0] + list(completed.values()))
    if not all(inferred_valid.values()) or inferred_unfinished:
        inferred_makespan = max(inferred_makespan, scenario.horizon)
    for field, inferred, code in (
        ("weighted_tardiness", inferred_tardiness, "TARDINESS_REPORT_NOT_SUPPORTED_BY_EVIDENCE"),
        ("makespan", inferred_makespan, "MAKESPAN_REPORT_NOT_SUPPORTED_BY_EVIDENCE"),
    ):
        value = reported.get(field)
        if not isinstance(value, (int, float)) or not math.isclose(
            value, inferred, rel_tol=1e-9, abs_tol=1e-7
        ):
            errors.append({"code": code})
    if reported.get("plan_changes") != inferred_plan_changes:
        errors.append({"code": "PLAN_CHANGE_REPORT_NOT_SUPPORTED_BY_LEDGER"})
    inferred_pauses = sum(segment.get("end_reason") == "quality_pause" for segment in result["segments"])
    if reported.get("quality_pauses") != inferred_pauses:
        errors.append({"code": "PAUSE_REPORT_NOT_SUPPORTED_BY_SEGMENTS"})
    # Audit reports legal execution separately from fulfilment; an honest
    # infeasible order may be unfulfilled without an illegal dispatch.
    return {
        "valid": not errors,
        "violations": errors,
        "segments_checked": len(result["segments"]),
        "completed_tasks_checked": len(completed),
        "events_checked": len(events),
        "scope": "execution legality and external fact provenance; no claim of optimality",
    }
