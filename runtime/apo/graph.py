"""A public current graph and a separate, permutation invariant condition graph.

Scoped dispositions and work-linked future evidence are explicit conditions.
Future route, work-estimate and result-policy revisions remain unsupported.
Unsupported contracts fail before scoring. IDs connect entities only.
"""

from dataclasses import dataclass
import math
import torch
from quality_recovery.conditional_planning import _public, _scenario, VERSION as PLAN_VERSION
from quality_recovery.graph_policy import (
    DecisionGraph,
    encode_state as current_graph,
    NODE_TYPES as CURRENT_TYPES,
)
from quality_recovery.schema import EventKind
from apo.kit_graph import NODE_TYPES as KIT_TYPES

VERSION = "explicit-disposition-and-work-evidence-graph-v57-1"
FEATURE_DIM = 128
NODE_TYPES = (
    *CURRENT_TYPES,
    "current_kit",
    "conditional_kit",
    "conditions",
    "case",
    "prospective_outcome",
    "prospective_event",
    "prospective_use",
    "declared_route_step",
    "declared_required_inspection",
)
RELATION_COUNT = 96
NOTICE_KINDS = {EventKind.HOLD, EventKind.RESTORE, EventKind.VERSION_EFFECTIVE}
RESULT_KINDS = {
    EventKind.RELEASE,
    EventKind.INSPECTION_PASSED,
    EventKind.ASSEMBLY_RELEASE,
    EventKind.FINAL_ACCEPTANCE,
}


@dataclass
class ConditionGraph(DecisionGraph):
    base_logits: torch.Tensor
    metadata: dict


def supported(contract):
    if contract.schema_version != PLAN_VERSION or not 0 < len(contract.cases) <= 16:
        raise ValueError("Unsupported explicit condition schema or case count.")
    if len({c.case_id for c in contract.cases}) != len(contract.cases):
        raise ValueError("Condition cases must have unique identities.")
    for case in contract.cases:
        if case.work_estimates or case.route_revisions or case.task_result_rules:
            raise ValueError("Future work/route/result-policy revisions require a later encoder.")
        if any(outcome.route_revision_id is not None for outcome in case.outcomes):
            raise ValueError("Future route-specific outcomes require a later encoder.")
        if any(
            e.kind not in set(EventKind)
            for e in (*case.notices, *(e for o in case.outcomes for e in o.events))
        ):
            raise ValueError("Unsupported explicit disposition event kind.")


def bind(session, contract):
    supported(contract)
    if contract.observation_sha256 != session.input_hash:
        raise ValueError("Declared conditions must bind the original verified observation.")
    for case in contract.cases:
        _scenario(session, case)
    return contract


@torch.no_grad()
def encode(env, contract, frozen, *, view="full"):
    if view not in {"full", "without_conditions"}:
        raise ValueError("Unknown condition graph view.")
    supported(contract)
    public = _public(env, env.scenario.observation_end)
    actual = current_graph(public)
    kit = frozen.encode(public)
    if actual.actions != kit.actions:
        raise ValueError("The current and kit encoders must preserve whole action identity.")
    base_logits = frozen([kit])[0].detach().clone()
    rows = [row.tolist() + [0.0] * (FEATURE_DIM - row.numel()) for row in actual.features]
    types = actual.types.tolist()
    edges = actual.edges.T.tolist()
    relations = actual.relations.tolist()
    attrs = actual.edge_features.tolist()
    entities = {}
    cursor = 0
    known = tuple(
        e
        for e in public.engine.events
        if e.known_at <= public.current_time and e.occurred_at <= public.current_time
    )
    for kind, keys in (
        ("task", public.tasks),
        ("resource", public.resources),
        ("part", public.engine.parts),
        ("assembly", public.engine.assemblies),
        ("order", public.engine.orders),
        ("event", [e.event_id for e in known]),
        ("action", range(len(actual.actions))),
    ):
        for key in keys:
            entities[kind, key] = cursor
            cursor += 1
    if cursor != len(rows):
        raise ValueError("Current graph entity order changed; refuse ambiguous links.")

    def add(kind, values=None):
        index = len(rows)
        row = [0.0] * FEATURE_DIM
        if values:
            for key, value in values.items():
                row[key] = float(value)
        rows.append(row)
        types.append(NODE_TYPES.index(kind))
        return index

    def link(left, right, relation, values=(0, 0, 0, 0)):
        if left is None or right is None:
            return
        edges.extend(((left, right), (right, left)))
        relations.extend((relation, relation + 1))
        attrs.extend((values, values))

    # Merge old whole-kit nodes and links without inferring physical descendants
    # from a type BOM. Current graph task/part/action nodes remain the anchors.
    queues = {
        "part": iter(public.engine.parts),
        "assembly_task": iter(
            k
            for k, t in public.tasks.items()
            if t.kind.value == "assembly" and public.state[k].status in {"pending", "paused"}
        ),
        "action": iter(range(len(actual.actions))),
    }
    remap = {}
    for index, type_id in enumerate(kit.types.tolist()):
        kind = KIT_TYPES[type_id]
        if kind in queues:
            target_kind = "task" if kind == "assembly_task" else kind
            destination = entities[target_kind, next(queues[kind])]
            rows[destination][:80] = kit.features[index].tolist()
        else:
            destination = add(kind)
            rows[destination][:80] = kit.features[index].tolist()
        remap[index] = destination
    for pair, relation, values in zip(
        kit.edges.T.tolist(), kit.relations.tolist(), kit.edge_features.tolist()
    ):
        edges.append((remap[pair[0]], remap[pair[1]]))
        relations.append(32 + relation)
        attrs.append(values)
    now = public.current_time
    scale = max(1.0, sum(t.duration for t in public.tasks.values()) / max(1, len(public.tasks)))

    def norm(value):
        if not math.isfinite(float(value)):
            raise ValueError("Condition timing must be finite.")
        return max(-20.0, min(20.0, float(value) / scale))

    root = add("conditions", {80: 1, 81: math.log1p(len(contract.cases))})
    # This link supplies C even for WAIT and nonassembly decisions. C never
    # changes the authoritative current action set or qualification queries.
    for index in actual.action_nodes.tolist():
        link(root, index, 48)
    future_count = use_count = 0
    if view == "full":
        for case in contract.cases:
            case_node = add(
                "case", {80: 1, 81: math.log1p(len(case.notices)), 82: math.log1p(len(case.outcomes))}
            )
            link(root, case_node, 50)
            event_nodes = {}
            event_rows = []
            work_links = dict(case.notice_work_links)
            for event in case.notices:
                event_rows.append((event, case_node, None))
            for outcome in case.outcomes:
                outcome_node = add(
                    "prospective_outcome",
                    {
                        80: 1,
                        81: norm(outcome.known_delay),
                        82: norm(outcome.effective_delay),
                        83: math.log1p(len(outcome.events)),
                    },
                )
                link(case_node, outcome_node, 52)
                link(outcome_node, entities.get(("task", outcome.task_id)), 54)
                for event in outcome.events:
                    event_rows.append((event, outcome_node, outcome))
            for event, parent, outcome in event_rows:
                values = {
                    80 + list(EventKind).index(event.kind): 1,
                    93: norm(event.known_at - now),
                    94: norm(event.effective_at - now),
                    95: norm(event.occurred_at - now),
                    96: event.valid_until is not None,
                    97: norm(event.valid_until - now) if event.valid_until is not None else 0,
                    98: outcome is not None,
                    99: event.part_version is not None,
                    100: event.permitted_versions is not None,
                    101: event.rule_id is not None,
                    102: event.related_event_id is not None,
                    103: event.evidence_rule_id is not None,
                    104: event.work_task_id is not None,
                    105: event.inspection_id is not None,
                }
                for field_index, name in enumerate(
                    (
                        "part_ids",
                        "batch_ids",
                        "order_ids",
                        "assembly_ids",
                        "requirement_ids",
                        "configuration_ids",
                    )
                ):
                    values[106 + field_index] = bool(getattr(event.scope, name))
                values.update(
                    {
                        112: len(event.approved_route) / 8,
                        113: len(event.required_inspections) / 8,
                        114: event.replacement_part_id is not None,
                        115: event.source_order_id is not None,
                        116: event.destination_order_id is not None,
                        117: event.event_id in work_links,
                    }
                )
                event_node = add("prospective_event", values)
                event_nodes[event.event_id] = event_node
                # These are declared relationships, never present authorizations.
                previous_step = None
                for position, operation in enumerate(event.approved_route):
                    matching = [
                        tid
                        for tid, task in public.tasks.items()
                        if task.operation_id == operation
                        and task.authorization_event_id == event.event_id
                    ]
                    step = add(
                        "declared_route_step",
                        {
                            112: 1,
                            113: (position + 1) / len(event.approved_route),
                            114: len(event.approved_route) / 8,
                            115: len(matching) / 4,
                            116: not matching,
                        },
                    )
                    link(event_node, step, 72)
                    for tid in matching:
                        link(step, entities["task", tid], 74)
                    if previous_step is not None:
                        link(previous_step, step, 84)
                    previous_step = step
                for inspection in event.required_inspections:
                    matching = [
                        tid
                        for tid, task in public.tasks.items()
                        if task.inspection_id == inspection
                        and task.authorization_event_id == event.event_id
                    ]
                    node = add(
                        "declared_required_inspection",
                        {112: 1, 113: len(matching) / 4, 114: not matching},
                    )
                    link(event_node, node, 86)
                    for tid in matching:
                        link(node, entities["task", tid], 88)
                link(event_node, entities.get(("part", event.replacement_part_id)), 76)
                link(event_node, entities.get(("order", event.source_order_id)), 80)
                link(event_node, entities.get(("order", event.destination_order_id)), 82)
                link(event_node, entities.get(("task", work_links.get(event.event_id))), 90)
                link(parent, event_node, 56)
                future_count += 1
                link(event_node, entities.get(("task", event.work_task_id)), 58)
                for tid, task in public.tasks.items():
                    if event.inspection_id is not None and task.inspection_id == event.inspection_id:
                        link(event_node, entities["task", tid], 60)
                # Reify conjunctive use scopes. Separate raw part/order selector
                # links would incorrectly turn an intersection into a union.
                for aid, assembly in public.engine.assemblies.items():
                    order = public.engine.orders[assembly.order_id]
                    for slot_position, slot in enumerate(assembly.slots):
                        for part in public.engine.parts.values():
                            if not event.scope.matches(part, assembly, slot, order):
                                continue
                            if event.rule_id is not None and event.rule_id != slot.use_rule_id:
                                continue
                            use = add(
                                "prospective_use",
                                {
                                    80: 1,
                                    81: event.part_version is None or event.part_version == part.version,
                                    82: event.permitted_versions is None
                                    or part.version in event.permitted_versions,
                                    83: (slot_position + 1) / len(assembly.slots),
                                },
                            )
                            link(event_node, use, 62)
                            link(use, entities["part", part.part_id], 64)
                            link(use, entities["assembly", aid], 66)
                            link(use, entities["order", assembly.order_id], 68)
                            use_count += 1
            for event, _, _ in event_rows:
                related = event_nodes.get(
                    event.related_event_id, entities.get(("event", event.related_event_id))
                )
                link(event_nodes[event.event_id], related, 70)
    else:
        # The ablation removes all condition counts as well as their contents.
        rows[root] = [0.0] * FEATURE_DIM
    graph = ConditionGraph(
        torch.tensor(rows, dtype=torch.float32),
        torch.tensor(types, dtype=torch.long),
        torch.tensor(edges, dtype=torch.long).reshape(-1, 2).T.contiguous(),
        torch.tensor(relations, dtype=torch.long),
        torch.tensor(attrs, dtype=torch.float32).reshape(-1, 4),
        actual.action_nodes.clone(),
        actual.actions,
        base_logits,
        {
            "encoder_version": VERSION,
            "view": view,
            "case_count": len(contract.cases) if view == "full" else 0,
            "future_events": future_count,
            "prospective_use_nodes": use_count,
            "actual_qualification_modified": False,
            "case_identity_features": False,
            "disposition_relations_are_authorizations": False,
            "extended_relation_counts": {
                str(r): relations.count(r) for r in (72, 74, 76, 80, 82, 84, 86, 88, 90)
            },
        },
    )
    if not torch.isfinite(graph.features).all():
        raise ValueError("Nonfinite condition graph.")
    return graph
