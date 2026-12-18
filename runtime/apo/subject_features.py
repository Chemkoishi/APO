"""Direct work-subject descriptors, separate from all eligibility decisions."""

from dataclasses import replace
import torch
from quality_recovery.conditional_planning import _public
from quality_recovery.schema import EventKind
from apo.order_features import encode as prior_encode

VERSION = "explicit-current-work-subject-and-declared-signatures-v64-1"
VIEWS = ("full", "without_work_subject_conditions", "without_conditions")
FEATURE_DIM = 64
KINDS = (
    EventKind.REWORK_APPROVED,
    EventKind.REWORK_COMPLETED,
    EventKind.INSPECTION_PASSED,
    EventKind.RELEASE,
    EventKind.RESTORE,
    EventKind.REPLACEMENT_APPROVED,
    EventKind.TRANSFER_APPROVED,
    EventKind.EVIDENCE_REVOKED,
    EventKind.HOLD,
)


def subjects(public, action):
    """Explicit master-data work subject and actual selected units only."""
    task = public.tasks.get(action.task_id)
    result = set()
    if task:
        if task.part_id:
            result.add(task.part_id)
        result.update(n.part_id for n in task.quality_needs)
    for _, pid in action.assignments:
        result.add(pid)
        result.update(public.engine.physical_units(pid, public.current_time, public.current_time))
    return result


@torch.no_grad()
def augment(graph, env, contract, *, view="full"):
    if view not in VIEWS:
        raise ValueError("Unsupported direct work-subject representation.")
    if graph.case_action_features.shape[-1] != 44:
        raise ValueError("Direct work-subject descriptors may be appended exactly once.")
    public = _public(env, env.scenario.observation_end)
    scale = max(1.0, sum(t.duration for t in public.tasks.values()) / max(1, len(public.tasks)))
    extra = torch.zeros((*graph.case_action_features.shape[:2], 20), dtype=torch.float32)
    for ai, action in enumerate(graph.actions):
        pids = subjects(public, action)
        extra[ai, :, 0] = len(pids) / 4
        extra[ai, :, 19] = (
            sum(e.kind is EventKind.HOLD and bool(e.scope.part_ids & pids) for e in public.engine.events)
            / 4
        )
        if view != "full" or not pids:
            continue
        for ci, case in enumerate(contract.cases):
            related = [
                o
                for o in case.outcomes
                if public.tasks[o.task_id].part_id in pids
                or any(e.scope.part_ids & pids for e in o.events)
            ]
            events = [e for o in related for e in o.events]
            extra[ai, ci, 1] = len(related) / 8
            for offset, kind in enumerate(KINDS):
                extra[ai, ci, 2 + offset] = sum(e.kind is kind for e in events) / 4
            extra[ai, ci, 11] = sum(len(e.approved_route) for e in events) / 8
            extra[ai, ci, 12] = sum(len(e.required_inspections) for e in events) / 8
            extra[ai, ci, 13] = sum(not o.events for o in related) / 4
            delays = [max(-20.0, min(20.0, o.known_delay / scale)) for o in related]
            extra[ai, ci, 14] = sum(delays) / max(1, len(delays))
            extra[ai, ci, 15] = max(delays, default=0)
            own = [o for o in case.outcomes if o.task_id == action.task_id]
            extra[ai, ci, 16] = len(own) / 4
            extra[ai, ci, 17] = sum(len(o.events) for o in own) / 8
            extra[ai, ci, 18] = sum(bool(e.scope.part_ids & pids) for e in case.notices) / 4
    return replace(
        graph,
        case_action_features=torch.cat((graph.case_action_features, extra), -1),
        metadata={
            **graph.metadata,
            "encoder_version": VERSION,
            "view": view,
            "work_subject_counts_are_eligibility_verdicts": False,
            "future_assembly_descendants_inferred": False,
            "other_scope_selectors_adjudicated_by_these_counts": False,
        },
    )


@torch.no_grad()
def encode(env, contract, base, *, view="full"):
    if view not in VIEWS:
        raise ValueError("Unsupported work-subject model view.")
    graph = prior_encode(
        env, contract, base, view="without_conditions" if view == "without_conditions" else "full"
    )
    return augment(graph, env, contract, view=view)
