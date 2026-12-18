"""Small public action contexts; preserve the frozen relational backbone graph."""

from dataclasses import dataclass
from functools import lru_cache

import torch

from quality_recovery.engine import _covers
from quality_recovery.evidence import required_results
from quality_recovery.future_graph import encode_future_state
from quality_recovery.graph_policy import DecisionGraph
from quality_recovery.scheduling_schema import TaskKind

VERSION = "announced-result-window-context-v4-1"
VIEWS = ("full", "no_result_times", "no_lineage")


@dataclass
class WindowGraph(DecisionGraph):
    action_context: torch.Tensor
    correction_active: bool


def action_context(env, actions, *, include_active=False):
    now = env.current_time
    scale = max(1.0, sum(task.duration for task in env.tasks.values()) / max(1, len(env.tasks)))

    def norm(value):
        return max(-20.0, min(20.0, float(value) / scale))

    children = {tid: set() for tid in env.tasks}
    for tid, task in env.tasks.items():
        for predecessor in task.predecessors:
            children[predecessor].add(tid)

    @lru_cache(None)
    def descendants(tid):
        return frozenset({tid}.union(*(descendants(child) for child in children[tid])))

    def remaining(tid):
        runtime = env.state[tid]
        if runtime.status == "finished":
            return 0.0
        return max(
            0.0,
            runtime.remaining
            - (now - runtime.segment_start if runtime.segment_start is not None else 0.0),
        )

    @lru_cache(None)
    def path(tid, target):
        if tid == target:
            return remaining(tid)
        return remaining(tid) + max(
            (path(child, target) for child in children[tid] if target in descendants(child)), default=0.0
        )

    def approved(policy):
        actor = env.engine.authorities.get(policy.approved_by)
        return bool(
            actor
            and "approve_task_result_rule" in actor.permissions
            and _covers(actor.scope, policy.scope)
        )

    gates, windows, producers = {}, [], set()
    for tid, task in env.tasks.items():
        if env.state[tid].status == "finished":
            continue
        gates[tid] = len(task.required_result_rule_ids) + len(task.required_result_requirement_ids)
        for family in task.required_result_requirement_ids:
            known = [
                policy
                for policy in env.scenario.catalog.task_result_rules
                if policy.task_id == tid and policy.requirement_id == family and policy.known_at <= now
            ]
            effective = [policy for policy in known if policy.effective_at <= now]
            if not effective:
                continue
            stamp = max((policy.effective_at, policy.known_at) for policy in effective)
            current = [policy for policy in effective if (policy.effective_at, policy.known_at) == stamp]
            if (
                not all(approved(policy) for policy in current)
                or len({(policy.evidence_rule_ids, policy.valid_until) for policy in current}) != 1
            ):
                continue
            policy = current[0]
            producers.update(env.engine.evidence_rules[key].task_id for key in policy.evidence_rule_ids)
            if policy.valid_until is None:
                continue
            returning = []
            for at in sorted(
                {row.effective_at for row in known if row.effective_at > max(now, policy.valid_until)}
            ):
                candidates = [row for row in known if row.effective_at <= at]
                boundary_stamp = max((row.effective_at, row.known_at) for row in candidates)
                boundary = [
                    row for row in candidates if (row.effective_at, row.known_at) == boundary_stamp
                ]
                if (
                    all(
                        approved(row) and (row.valid_until is None or at < row.valid_until)
                        for row in boundary
                    )
                    and len({(row.evidence_rule_ids, row.valid_until) for row in boundary}) == 1
                ):
                    returning.append(at)
            windows.append((tid, policy.valid_until, min(returning) if returning else None))
    values = []
    for action in actions:
        row = [0.0] * 16
        if action.is_wait:
            row[15] = 1
            values.append(row)
            continue
        tid, task = action.task_id, env.tasks[action.task_id]
        targets = descendants(tid)
        candidates = [
            (target, expires, returns) for target, expires, returns in windows if target in targets
        ]
        if candidates:
            target, expires, returns = min(
                candidates, key=lambda item: (item[1] - now - path(tid, item[0]), item[0])
            )
            order = env.engine.orders.get(env.tasks[target].order_id)
            row[:8] = [
                1,
                norm(expires - now),
                norm(returns - now) if returns is not None else 0,
                norm(path(tid, target)),
                norm(expires - now - path(tid, target)),
                expires <= now,
                norm(returns - expires) if returns is not None else 0,
                norm(order.due_time - now) if order and order.due_time is not None else 0,
            ]
        checks = required_results(env.engine, task, now)
        row[8] = sum(check["allowed"] for check in checks) / max(1, len(checks)) if checks else 1
        row[9] = sum(gates.get(target, 0) for target in targets) / 4
        row[10] = len(task.evidence_rule_ids) / 4
        roots = {part for _, part in action.assignments} | ({task.part_id} if task.part_id else set())
        physical = {part for root in roots for part in env.engine.physical_units(root, now)}
        row[11] = max(0, len(physical) - len(roots)) / 4
        changes = [
            at for part in physical if (at := env.engine.physical_change_time(part, now)) is not None
        ]
        row[12] = norm(now - max(changes)) if changes else 0
        row[13] = bool(
            task.assembly_id
            and (allocation := env.ledger.allocations.get(task.assembly_id))
            and allocation.frozen
        )
        row[14] = task.kind is TaskKind.INSPECTION and tid in producers
        values.append(row)
    tensor = torch.tensor(values, dtype=torch.float32).reshape(-1, 16)
    return (tensor, bool(windows)) if include_active else tensor


def encode_state(env, *, view="full"):
    if view not in VIEWS:
        raise ValueError("Unknown result-window view.")
    graph = encode_future_state(env)
    context, active = action_context(env, graph.actions, include_active=True)
    if view == "no_result_times":
        context[:, :8] = 0
    elif view == "no_lineage":
        context[:, 11:14] = 0
    # All views retain the same global presence flag; the timing ablation
    # removes which task/window and its dates, not this architecture switch.
    return WindowGraph(**vars(graph), action_context=context, correction_active=active)
