"""Describe notice overlap with actual current uses; do not forecast legality."""

from dataclasses import dataclass
import math
import torch
from quality_recovery.conditional_planning import _public
from quality_recovery.schema import EventKind
from .graph import ConditionGraph, encode as core_encode

VERSION = "explicit-current-action-and-declared-scope-exposure-v50-1"
FEATURE_DIM = 40
VIEWS = ("full", "without_scope_exposure", "without_conditions")


@dataclass
class ExposureGraph(ConditionGraph):
    case_action_features: torch.Tensor


def current_contexts(public, action):
    """Only selected physical roles or explicit current quality needs.

    A declared assembly-output type does not supply descendants. No unspecified
    future assignment, return-to-stock, ownership or quality result is inferred.
    """
    task = public.tasks.get(action.task_id)
    if task is None:
        return ()
    roles = []
    if action.assignments:
        assembly = public.engine.assemblies[task.assembly_id]
        for slot_id, part_id in action.assignments:
            slot = next(s for s in assembly.slots if s.slot_id == slot_id)
            roles.append((part_id, assembly, slot))
    for need in task.quality_needs:
        assembly = public.engine.assemblies[need.assembly_id]
        slot = next(s for s in assembly.slots if s.slot_id == need.slot_id)
        if (need.part_id, assembly, slot) not in roles:
            roles.append((need.part_id, assembly, slot))
    return tuple(
        (
            public.engine.parts[p],
            a,
            slot,
            public.engine.orders[a.order_id],
            tuple(
                public.engine.parts[unit]
                for unit in sorted(
                    public.engine.physical_units(p, public.current_time, public.current_time)
                )
            ),
        )
        for p, a, slot in roles
    )


def overlap(event, context):
    root, assembly, slot, order, physical = context
    if event.kind is EventKind.VERSION_EFFECTIVE:
        return (event.rule_id is None or event.rule_id == slot.use_rule_id) and event.scope.matches(
            root, assembly, slot, order
        )
    return any(event.scope.matches(part, assembly, slot, order) for part in physical)


@torch.no_grad()
def encode(public_env, contract, frozen, *, view="full"):
    if view not in VIEWS:
        raise ValueError("Unknown action-scope representation view.")
    graph = core_encode(
        public_env,
        contract,
        frozen,
        view="without_conditions" if view == "without_conditions" else "full",
    )
    public = _public(public_env, public_env.scenario.observation_end)
    now = public.current_time
    scale = max(1.0, sum(t.duration for t in public.tasks.values()) / max(1, len(public.tasks)))

    def norm(value):
        return max(-20.0, min(20.0, float(value) / scale))

    cases = (None,) if view == "without_conditions" else contract.cases
    all_features = []
    kinds = (EventKind.HOLD, EventKind.RESTORE, EventKind.VERSION_EFFECTIVE)
    for action in graph.actions:
        task = public.tasks.get(action.task_id)
        contexts = current_contexts(public, action)
        rows = []
        for case in cases:
            values = [0.0] * FEATURE_DIM
            order = public.engine.orders.get(task.order_id) if task else None
            values[:8] = [
                action.is_wait,
                bool(action.assignments),
                len(action.assignments) / 4,
                bool(task and task.required),
                bool(task and task.assembly_id),
                order.priority if order else 0,
                norm(public.state[task.task_id].remaining) if task else 0,
                len(action.resources) / 4,
            ]
            values[34] = len(task.quality_needs) / 4 if task else 0
            values[37] = math.log1p(max((len(c[4]) for c in contexts), default=0)) / 4
            values[38] = bool(order and order.allow_reallocation)
            values[39] = len(contexts) / 4
            if case is not None:
                for index, kind in enumerate(kinds):
                    events = [e for e in case.notices if e.kind is kind]
                    matched = [(e, c) for e in events for c in contexts if overlap(e, c)]
                    values[8 + index] = len(events) / 4
                    values[11 + index] = norm(min((e.known_at for e in events), default=now) - now)
                    values[14 + index] = norm(max((e.known_at for e in events), default=now) - now)
                    values[17 + index] = len(matched) / max(1, len(contexts))
                    values[20 + index] = norm(min((e.known_at for e, _ in matched), default=now) - now)
                    values[23 + index] = norm(max((e.known_at for e, _ in matched), default=now) - now)
                    if kind is EventKind.VERSION_EFFECTIVE and matched:
                        earliest = min(e.known_at for e, _ in matched)
                        latest = max(e.known_at for e, _ in matched)
                        for field, at in ((26, earliest), (27, latest)):
                            rows_at = [(e, c) for e, c in matched if e.known_at == at]
                            values[field] = sum(
                                e.permitted_versions is not None
                                and c[0].version not in e.permitted_versions
                                for e, c in rows_at
                            ) / len(rows_at)
                expiring = [
                    e
                    for e in case.notices
                    if e.valid_until is not None and any(overlap(e, c) for c in contexts)
                ]
                values[28] = len(expiring) / 4
                values[29] = norm(min((e.valid_until for e in expiring), default=now) - now)
                values[30] = not case.notices
                values[31] = len(case.outcomes) / 100
                own = [o for o in case.outcomes if task and o.task_id == task.task_id]
                values[32] = bool(own)
                values[33] = norm(max((o.known_delay for o in own), default=0))
                values[35] = sum(bool(o.events) for o in own) / 4
                values[36] = sum(any(overlap(e, c) for c in contexts) for e in case.notices) / 4
            if view == "without_scope_exposure":
                values[17:30] = [0.0] * 13
                values[36] = 0.0
            rows.append(values)
        all_features.append(rows)
    tensor = torch.tensor(all_features, dtype=torch.float32)
    if not torch.isfinite(tensor).all():
        raise ValueError("Nonfinite current-action scope features.")
    return ExposureGraph(
        graph.features,
        graph.types,
        graph.edges,
        graph.relations,
        graph.edge_features,
        graph.action_nodes,
        graph.actions,
        graph.base_logits,
        {
            **graph.metadata,
            "encoder_version": VERSION,
            "view": view,
            "scope_exposure_is_qualification_verdict": False,
            "actual_genealogy_only": True,
        },
        tensor,
    )
