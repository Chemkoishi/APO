"""Remaining-work forecasts, separate from immutable physical work records."""

from .engine import _covers
from .schema import Scope, time_value


def activation(row):
    return max(row.known_at, row.effective_at)


def validate_estimates(scenario):
    tasks = {row.task_id: row for row in scenario.tasks}
    actors = {row.actor_id: row for row in scenario.catalog.authorities}
    assemblies = {row.assembly_id: row for row in scenario.catalog.assemblies}
    orders = {row.order_id: row for row in scenario.catalog.orders}
    seen, versions = set(), {}
    for row in scenario.work_estimates:
        if (
            not row.estimate_id
            or row.estimate_id in seen
            or row.task_id not in tasks
            or not row.evidence_id
        ):
            raise ValueError(
                "Work estimate requires a unique identity, existing task and controlled basis."
            )
        seen.add(row.estimate_id)
        for name in ("basis_at", "remaining_work", "known_at", "effective_at"):
            time_value(getattr(row, name), name)
        if row.basis_mode not in {"observed_work", "route_activation"}:
            raise ValueError("Unknown work-estimate basis mode.")
        if row.basis_mode == "observed_work" and row.basis_at > min(row.known_at, row.effective_at):
            raise ValueError("Remaining-work basis cannot follow its knowledge or effectivity.")
        if row.basis_mode == "route_activation" and (
            row.basis_at != activation(row)
            or not any(
                route.work_estimate_id == row.estimate_id
                and route.task_id == row.task_id
                and max(route.known_at, route.effective_at) == row.basis_at
                for route in scenario.route_revisions
            )
        ):
            raise ValueError(
                "A future route-start budget must refer to the matching controlled route activation."
            )
        task, actor = tasks[row.task_id], actors.get(row.approved_by)
        order_id = task.order_id or (
            assemblies[task.assembly_id].order_id if task.assembly_id in assemblies else None
        )
        scope = Scope(
            part_ids={part for part in (task.part_id, task.replacement_part_id) if part},
            assembly_ids={task.assembly_id} if task.assembly_id else (),
            order_ids={order_id} if order_id else (),
            configuration_ids={orders[order_id].configuration_id} if order_id in orders else (),
            requirement_ids={
                slot.requirement_id
                for need in task.quality_needs
                if need.assembly_id in assemblies
                for slot in assemblies[need.assembly_id].slots
                if slot.slot_id == need.slot_id
            },
        )
        if (
            not actor
            or "approve_work_estimate" not in actor.permissions
            or not _covers(actor.scope, scope)
        ):
            raise ValueError(
                "Work estimate approver does not cover the task's physical and order scope."
            )
        key = row.task_id, row.effective_at, row.known_at
        semantics = row.basis_at, row.remaining_work
        if key in versions and versions[key] != semantics:
            raise ValueError("Conflicting work estimates have the same task and version times.")
        versions[key] = semantics


def selected(scenario, task_id, at):
    rows = [row for row in scenario.work_estimates if row.task_id == task_id and activation(row) <= at]
    return max(rows, key=lambda row: (row.effective_at, row.known_at, row.estimate_id), default=None)


def worked(segments, task_id, start=0.0, end=float("inf")):
    return sum(
        max(0.0, min(row["end"], end) - max(row["start"], start))
        for row in segments
        if row["task_id"] == task_id
    )


def remaining(scenario, task_id, at, segments, *, context=None):
    row = selected(scenario, task_id, at)
    if row is not None:
        return max(0.0, row.remaining_work - worked(segments, task_id, row.basis_at, at))
    if context is not None:
        return max(
            0.0, context["remaining"][task_id] - worked(segments, task_id, context["at_time"], at)
        )
    task = next(task for task in scenario.tasks if task.task_id == task_id)
    return max(0.0, task.duration - worked(segments, task_id, 0.0, at))


def live_segments(env):
    rows = list(env.segments)
    rows.extend(
        {"task_id": tid, "start": runtime.segment_start, "end": env.current_time}
        for tid, runtime in env.state.items()
        if runtime.status == "processing" and runtime.segment_start is not None
    )
    return rows


def boundaries(scenario, known_at=None):
    return sorted(
        {
            at
            for row in scenario.work_estimates
            if known_at is None or row.known_at <= known_at
            for at in (row.known_at, activation(row))
        }
    )


def audit_work(scenario, result, *, recorded=False, context=None):
    """Check forecast work only; authentic completion records own actual timing."""
    errors, segments = [], result["segments"]
    completed = {
        row["task_id"]: row["at_time"] for row in result["actions"] if row["action"] == "completed"
    }
    for index, action in enumerate(result["actions"]):
        if action["action"] != "work_estimate_applied":
            continue
        tid, at = action.get("task_id"), action["at_time"]
        rule = selected(scenario, tid, at)
        if (
            rule is None
            or rule.estimate_id != action.get("estimate_id")
            or activation(rule) != at
            or abs(action["remaining"] - remaining(scenario, tid, at, segments, context=context)) > 1e-7
        ):
            errors.append({"code": "WORK_ESTIMATE_LOG_NOT_SUPPORTED", "task_id": tid})
        if any(
            previous["action"] == "completed" and previous["task_id"] == tid
            for previous in result["actions"][:index]
        ):
            errors.append({"code": "WORK_ESTIMATE_REOPENS_COMPLETED_TASK", "task_id": tid})
    if recorded:
        return errors
    cutoff = context["at_time"] if context is not None else 0.0
    for task in scenario.tasks:
        tid = task.task_id
        end = completed.get(tid)
        if context is not None and end is not None and end <= cutoff:
            continue
        if end is not None and remaining(scenario, tid, end, segments, context=context) > 1e-7:
            errors.append({"code": "COMPLETION_WITHOUT_REQUIRED_WORK", "task_id": tid})
        for span in (row for row in segments if row["task_id"] == tid):
            left, right = max(cutoff, span["start"]), span["end"]
            if right <= left:
                continue
            points = sorted({left, right} | {at for at in boundaries(scenario) if left < at < right})
            for a, b in zip(points, points[1:]):
                if b - a > remaining(scenario, tid, a, segments, context=context) + 1e-7:
                    errors.append({"code": "EXCESS_TASK_WORK", "task_id": tid, "at_time": a})
                    break
    return errors
