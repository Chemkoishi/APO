"""Typed relational actor/critic for complete legal joint dispatch actions.

The encoder reads current public master data, runtime and known signed facts.
It never reads the simulator's outcome table, event queue or conditional facts.
IDs connect nodes only; no ID/hash embedding is used. Action nodes represent
whole legal combinations and simultaneous bundles, rather than independent
part choices whose combination might be illegal.
"""

from dataclasses import dataclass

import torch
from torch import nn

from .schema import Decision, EventKind
from .scheduling_schema import TaskKind


ENCODER_VERSION = "joint-relational-v1"
FEATURE_DIM = 48
EDGE_DIM = 4
NODE_TYPES = ("task", "resource", "part", "assembly", "order", "event", "action")
RELATION_COUNT = 32


@dataclass
class DecisionGraph:
    features: torch.Tensor
    types: torch.Tensor
    edges: torch.Tensor
    relations: torch.Tensor
    edge_features: torch.Tensor
    action_nodes: torch.Tensor
    actions: tuple


def encode_state(env, actions=None):
    actions = tuple(env.actions() if actions is None else actions)
    if not actions:
        raise ValueError("No decision graph exists after termination.")
    now = env.current_time
    scale = max(1.0, sum(t.duration for t in env.scenario.tasks) / max(1, len(env.tasks)))
    features, types, indices, edges, relations, attrs = [], [], {}, [], [], []

    def norm(value):
        return max(-20.0, min(20.0, float(value) / scale))

    def add(kind, key, values):
        row = [0.0] * FEATURE_DIM
        row[:4] = [
            norm(now),
            norm(env.scenario.horizon - now),
            len(env.order_completion) / max(1, len(env.engine.orders)),
            sum(s.status == "processing" for s in env.state.values()) / max(1, len(env.resources)),
        ]
        for index, value in values.items():
            row[index] = float(value)
        indices[kind, key] = len(features)
        features.append(row)
        types.append(NODE_TYPES.index(kind))

    def link(a, b, relation, values=(0, 0, 0, 0)):
        if a not in indices or b not in indices:
            return
        i, j = indices[a], indices[b]
        edges.extend(((i, j), (j, i)))
        relations.extend((relation, relation + 1))
        attrs.extend((values, values))

    known = tuple(e for e in env.engine.events if e.known_at <= now and e.occurred_at <= now)
    known_ids = {e.event_id for e in known}
    active_ids = {e.event_id for e in env.engine.snapshot(now)}
    task_kinds, event_kinds = list(TaskKind), list(EventKind)
    for tid, task in env.tasks.items():
        state = env.state[tid]
        remaining = max(
            0, state.remaining - (now - state.segment_start if state.segment_start is not None else 0)
        )
        order = env.engine.orders.get(task.order_id)
        due = order.due_time if order else None
        values = {
            4 + task_kinds.index(task.kind): 1,
            14 + ("pending", "processing", "paused", "finished").index(state.status): 1,
            18: norm(task.duration),
            19: norm(remaining),
            20: norm(task.release_time - now),
            21: sum(env.state[p].status == "finished" for p in task.predecessors)
            / max(1, len(task.predecessors)),
            22: task.required,
            23: bool(task.authorization_event_id),
            24: task.authorization_event_id in active_ids,
            25: norm(due - now) if due is not None else 0,
            26: due is not None,
            27: order.priority if order else 0,
            28: env._gate(task),
            29: len(task.resource_options) / 4,
            30: len(task.predecessors) / 4,
        }
        add("task", tid, values)
    for rid, resource in env.resources.items():
        busy = env.busy.get(rid)
        remaining = (
            0
            if busy is None
            else max(0, env.state[busy].remaining - (now - env.state[busy].segment_start))
        )
        windows = [(left, right) for left, right in resource.windows if right >= now]
        next_start = min((max(now, left) for left, _ in windows), default=env.scenario.horizon)
        add(
            "resource",
            rid,
            {
                4: busy is None,
                5: norm(remaining),
                6: norm(next_start - now),
                7: any(left <= now < right for left, right in windows),
            },
        )
    qualification = {}
    for part in env.scenario.catalog.parts:
        pid = part.part_id
        counts = {decision: 0 for decision in Decision}
        contexts = []
        for assembly, slot in env._contexts(pid):
            decision = env.engine.qualify(pid, assembly.assembly_id, slot.slot_id, now).decision
            qualification[pid, assembly.assembly_id, slot.slot_id] = decision
            counts[decision] += 1
            contexts.append((assembly, slot))
        add(
            "part",
            pid,
            {
                4: env._part_present(pid),
                5: norm(part.available_from - now),
                6: pid in env.ledger.quarantined_parts,
                7: pid in env.part_locks,
                8: pid in env.ledger.order_bindings,
                9: part.shared_pool,
                10: counts[Decision.ALLOWED] / max(1, len(contexts)),
                11: counts[Decision.DENIED] / max(1, len(contexts)),
                12: counts[Decision.UNKNOWN] / max(1, len(contexts)),
            },
        )
    for aid, assembly in env.engine.assemblies.items():
        allocation = env.ledger.allocations.get(aid)
        order = env.engine.orders[assembly.order_id]
        add(
            "assembly",
            aid,
            {
                4: allocation is not None,
                5: allocation.frozen if allocation else 0,
                6: allocation is not None and allocation.state == "installed",
                7: allocation is not None and allocation.state == "awaiting_release",
                8: env.ledger.readiness(aid, now).allowed,
                9: len(assembly.slots) / 4,
                10: norm(order.due_time - now) if order.due_time is not None else 0,
                11: order.priority,
            },
        )
    for oid, order in env.engine.orders.items():
        add(
            "order",
            oid,
            {
                4: order.due_time is not None,
                5: norm(order.due_time - now) if order.due_time is not None else 0,
                6: order.priority,
                7: order.allow_reallocation,
                8: oid in env.order_completion,
                9: oid in env.order_first_completion,
            },
        )
    for event in known:
        add(
            "event",
            event.event_id,
            {
                4 + event_kinds.index(event.kind): 1,
                19: norm(event.effective_at - now),
                20: norm(now - event.known_at),
                21: event.event_id in active_ids,
                22: event.valid_until is not None,
                23: norm(event.valid_until - now) if event.valid_until is not None else 0,
            },
        )
    action_nodes = []
    for i, action in enumerate(actions):
        values = {
            4: action.is_wait,
            5: len(action.resources) / 4,
            6: len(action.assignments) / 4,
            7: len(action.release_reservations) / 4,
        }
        if not action.is_wait:
            task = env.tasks[action.task_id]
            order = env.engine.orders.get(task.order_id)
            prior = env.ledger.allocations.get(task.assembly_id)
            values.update(
                {
                    8: norm(env.state[action.task_id].remaining),
                    9: norm(order.due_time - now) if order and order.due_time is not None else 0,
                    10: bool(order and order.due_time is not None),
                    11: bool(
                        prior and action.assignments and prior.mapping() != dict(action.assignments)
                    ),
                    12: task.required,
                    13: task.kind in {TaskKind.REWORK, TaskKind.REPLACEMENT, TaskKind.RESTORATION},
                    14 + task_kinds.index(task.kind): 1,
                }
            )
        add("action", i, values)
        action_nodes.append(indices["action", i])
    for tid, task in env.tasks.items():
        for predecessor in task.predecessors:
            link(("task", predecessor), ("task", tid), 0)
        for bundle in task.resource_options:
            for rid in bundle:
                link(("task", tid), ("resource", rid), 2, (len(bundle) / 4, 0, 0, 0))
        for pid in {task.part_id, task.replacement_part_id} - {None}:
            link(("task", tid), ("part", pid), 4)
        link(("task", tid), ("assembly", task.assembly_id), 6)
        link(("task", tid), ("order", task.order_id), 8)
        if task.authorization_event_id in known_ids:
            link(("event", task.authorization_event_id), ("task", tid), 26)
    for pid, producer in env.producers.items():
        link(("task", producer), ("part", pid), 4, (1, 0, 0, 0))
    for aid, assembly in env.engine.assemblies.items():
        link(("assembly", aid), ("order", assembly.order_id), 10)
        for role, slot in enumerate(assembly.slots):
            for part in env.scenario.catalog.parts:
                decision = qualification.get((part.part_id, aid, slot.slot_id))
                if decision is not None:
                    link(
                        ("part", part.part_id),
                        ("assembly", aid),
                        12,
                        (
                            decision is Decision.ALLOWED,
                            decision is Decision.DENIED,
                            decision is Decision.UNKNOWN,
                            (role + 1) / len(assembly.slots),
                        ),
                    )
        allocation = env.ledger.allocations.get(aid)
        if allocation:
            for role, pid in allocation.assignments:
                link(("part", pid), ("assembly", aid), 28)
    for part in env.scenario.catalog.parts:
        link(("part", part.part_id), ("order", env.ledger.order_bindings.get(part.part_id)), 14)
    parts = env.scenario.catalog.parts
    for i, first in enumerate(parts):
        for second in parts[i + 1 :]:
            link(
                ("part", first.part_id),
                ("part", second.part_id),
                30,
                (
                    first.version == second.version,
                    first.item_id == second.item_id,
                    bool(first.batch_id and first.batch_id == second.batch_id),
                    0,
                ),
            )
    for event in known:
        for part in parts:
            if env._targets(event, part.part_id, None):
                link(("event", event.event_id), ("part", part.part_id), 24)
        for aid, assembly in env.engine.assemblies.items():
            if (
                (not event.scope.assembly_ids or aid in event.scope.assembly_ids)
                and (not event.scope.order_ids or assembly.order_id in event.scope.order_ids)
                and (event.scope.assembly_ids or event.scope.order_ids)
            ):
                link(("event", event.event_id), ("assembly", aid), 24)
    for i, action in enumerate(actions):
        link(("action", i), ("task", action.task_id), 16)
        for rid in action.resources:
            link(("action", i), ("resource", rid), 18)
        task = env.tasks.get(action.task_id)
        for role, pid in action.assignments:
            assembly = env.engine.assemblies[task.assembly_id]
            position = next(j for j, slot in enumerate(assembly.slots) if slot.slot_id == role)
            link(("action", i), ("part", pid), 20, ((position + 1) / len(assembly.slots), 0, 0, 0))
        for aid in action.release_reservations:
            link(("action", i), ("assembly", aid), 22)
    return DecisionGraph(
        torch.tensor(features, dtype=torch.float32),
        torch.tensor(types, dtype=torch.long),
        torch.tensor(edges, dtype=torch.long).reshape(-1, 2).T.contiguous(),
        torch.tensor(relations, dtype=torch.long),
        torch.tensor(attrs, dtype=torch.float32).reshape(-1, EDGE_DIM),
        torch.tensor(action_nodes, dtype=torch.long),
        actions,
    )


def collate(graphs):
    features, types, edges, relations, attrs, action_nodes, membership, action_membership, counts = (
        [] for _ in range(9)
    )
    offset = 0
    for i, graph in enumerate(graphs):
        features.append(graph.features)
        types.append(graph.types)
        edges.append(graph.edges + offset)
        relations.append(graph.relations)
        attrs.append(graph.edge_features)
        action_nodes.append(graph.action_nodes + offset)
        membership.append(torch.full((len(graph.types),), i, dtype=torch.long))
        action_membership.append(torch.full((len(graph.actions),), i, dtype=torch.long))
        counts.append(len(graph.actions))
        offset += len(graph.types)
    return (
        torch.cat(features),
        torch.cat(types),
        torch.cat(edges, 1),
        torch.cat(relations),
        torch.cat(attrs),
        torch.cat(action_nodes),
        torch.cat(membership),
        torch.cat(action_membership),
        counts,
    )


class RelationalLayer(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.message = nn.Linear(hidden, hidden)
        self.relation_gate = nn.Embedding(RELATION_COUNT, hidden)
        self.edge_projection = nn.Linear(EDGE_DIM, hidden, bias=False)
        self.update = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.normalization = nn.LayerNorm(hidden)

    def forward(self, hidden, edges, relations, edge_features):
        source, target = edges
        message = self.message(hidden[source]) * torch.sigmoid(self.relation_gate(relations))
        message = message + self.edge_projection(edge_features)
        aggregate = torch.zeros_like(hidden).index_add_(0, target, message)
        degree = torch.zeros(len(hidden), device=hidden.device).index_add_(
            0, target, torch.ones_like(target, dtype=hidden.dtype)
        )
        aggregate = aggregate / degree.clamp_min(1).unsqueeze(1)
        return self.normalization(hidden + self.update(torch.cat((hidden, aggregate), 1)))
