"""Add order-scope relations without inventing a current physical impact."""

from dataclasses import replace
import torch
from quality_recovery.conditional_planning import _public
from quality_recovery.schema import EventKind
from .exposure_base import encode as previous_encode

VERSION = "disposition-graph-with-preserved-order-action-relations-v57-1"
FEATURE_DIM = 44
VIEWS = ("full", "without_order_relations", "without_scope_exposure", "without_conditions")


@torch.no_grad()
def encode(env, contract, frozen, *, view="full"):
    if view not in VIEWS:
        raise ValueError("Unknown order-obligation representation view.")
    previous_view = "full" if view == "without_order_relations" else view
    graph = previous_encode(env, contract, frozen, view=previous_view)
    additional = torch.zeros((*graph.case_action_features.shape[:2], 4), dtype=torch.float32)
    public = _public(env, env.scenario.observation_end)
    if view == "full":
        for index, action in enumerate(graph.actions):
            task = public.tasks.get(action.task_id)
            if task is None:
                continue
            orders = {task.order_id} - {None}
            orders.update(public.engine.assemblies[n.assembly_id].order_id for n in task.quality_needs)
            for case_index, case in enumerate(contract.cases):
                for offset, kind in enumerate(
                    (EventKind.HOLD, EventKind.RESTORE, EventKind.VERSION_EFFECTIVE)
                ):
                    additional[index, case_index, offset] = (
                        sum(e.kind is kind and bool(e.scope.order_ids & orders) for e in case.notices)
                        / 4
                    )
                additional[index, case_index, 3] = (
                    sum(bool(e.scope.order_ids & orders) for e in case.notices) / 4
                )
    # These four channels explicitly mean a declared destination obligation.
    # A notice may cover the destination while its part selector is absent
    # from the currently selected module. Physical-exposure channels remain
    # zero in that case; no present impact or future descendant is asserted.
    return replace(
        graph,
        case_action_features=torch.cat((graph.case_action_features, additional), -1),
        metadata={
            **graph.metadata,
            "encoder_version": VERSION,
            "view": view,
            "order_relation_is_current_part_impact": False,
        },
    )
