"""Small public kit/part/task graph without exact packing or future outcomes."""

from dataclasses import dataclass, replace
import math

import torch

from quality_recovery.graph_policy import DecisionGraph
from quality_recovery.scheduling_schema import TaskKind
from apo.requirements import preassembly_requirements
from apo.options import conditional_exposure, conditional_pools
from apo.kits import candidate_pools

VERSION = "public-current-and-conditional-kit-graph-v7-1"
FEATURE_DIM = 80
NODE_TYPES = ("part", "assembly_task", "current_kit", "conditional_kit", "action")
RELATION_COUNT = 16
VIEWS = ("full", "no_extra_kit_structure")


@dataclass
class KitGraph(DecisionGraph):
    base_logits: torch.Tensor
    correction_active: bool
    pool_status: dict


def graph_view(graph, view):
    if view not in VIEWS:
        raise ValueError("Unknown learned kit view.")
    if view == "full":
        return graph
    keep = (graph.types != NODE_TYPES.index("current_kit")) & (
        graph.types != NODE_TYPES.index("conditional_kit")
    )
    remap = keep.long().cumsum(0) - 1
    edge_keep = keep[graph.edges[0]] & keep[graph.edges[1]]
    features = graph.features[keep].clone()
    features[:, 70:76] = 0
    return replace(
        graph,
        features=features,
        types=graph.types[keep],
        edges=remap[graph.edges[:, edge_keep]],
        relations=graph.relations[edge_keep],
        edge_features=graph.edge_features[edge_keep],
        action_nodes=remap[graph.action_nodes],
    )


@torch.no_grad()
def encode_state(env, base, *, view="full", max_options=512):
    if view not in VIEWS:
        raise ValueError("Unknown learned kit view.")
    original = base.encode(env)
    base_logits = base([original])[0][0].detach().clone()
    actions = original.actions
    active = len(actions) > 1 and any(action.assignments for action in actions)
    now = env.current_time
    scale = max(1.0, sum(task.duration for task in env.tasks.values()) / max(1, len(env.tasks)))
    norm = lambda value: max(-20.0, min(20.0, float(value) / scale))
    # The initial base encoder's documented node order supplies already-public
    # physical/task features. No identifier becomes a numerical embedding.
    task_indices = {key: index for index, key in enumerate(env.tasks)}
    offset = len(env.tasks) + len(env.resources)
    part_indices = {key: offset + index for index, key in enumerate(env.engine.parts)}
    if active:
        current = candidate_pools(env, max_options=max_options)
        conditional = conditional_pools(env, max_options=max_options)
        gaps = preassembly_requirements(env)
    else:
        current = {"complete": True, "pools": {}, "reason": "inactive"}
        conditional = {"complete": True, "pools": {}, "reason": "inactive"}
        gaps = {}
    pool_status = {
        "current_complete": current["complete"],
        "conditional_complete": conditional["complete"],
        "current_reason": current["reason"],
        "conditional_reason": conditional["reason"],
        "scope": "Enumerated public compatibility only; no exact capacity, future signature or transfer approval inferred.",
    }
    current_sets = {
        key: tuple(frozenset(part for _, part in kit.assignments) for kit in kits)
        for key, kits in current["pools"].items()
    }
    potential = conditional["pools"]
    rows, types, edges, relations, attrs, indices = [], [], [], [], [], {}
    processing = any(runtime.status == "processing" for runtime in env.state.values())
    nonwait = [action for action in actions if not action.is_wait]
    minimum = min((len(gaps.get(action.task_id, ())) for action in nonwait), default=0)

    def add(kind, key, source=None, task_id=None, context=None):
        values = [0.0] * FEATURE_DIM
        if source is not None:
            values[:48] = source[:48].tolist()
        if context is not None:
            values[48:64] = context.tolist()
        values[64:70] = [
            len(gaps.get(task_id, ())) / 4,
            minimum / 4,
            processing,
            kind == "action" and task_id is not None and bool(env.tasks[task_id].assembly_id),
            current["complete"],
            conditional["complete"],
        ]
        values[70:72] = [
            math.log1p(len(current_sets.get(task_id, ()))) / 4,
            math.log1p(len(potential.get(task_id, ()))) / 4,
        ]
        if task_id is not None:
            values[76] = norm(max(0, env.tasks[task_id].release_time - now))
        indices[kind, key] = len(rows)
        rows.append(values)
        types.append(NODE_TYPES.index(kind))
        return len(rows) - 1

    def link(left, right, relation, values=(0.0, 0.0, 0.0, 0.0)):
        if left not in indices or right not in indices:
            return
        a, b = indices[left], indices[right]
        edges.extend(((a, b), (b, a)))
        relations.extend((relation, relation + 1))
        attrs.extend((values, values))

    if active:
        for key in env.engine.parts:
            add("part", key, original.features[part_indices[key]])
        for key, task in env.tasks.items():
            if task.kind is TaskKind.ASSEMBLY and env.state[key].status in {"pending", "paused"}:
                add("assembly_task", key, original.features[task_indices[key]], key)
        if view == "full":
            for kind, pools, task_relation, part_relation in (
                ("current_kit", current_sets, 0, 2),
                ("conditional_kit", potential, 4, 6),
            ):
                for task_id, kits in pools.items():
                    for position, parts in enumerate(kits):
                        key = task_id, position
                        add(kind, key, task_id=task_id)
                        link((kind, key), ("assembly_task", task_id), task_relation)
                        physical = {
                            unit for part in parts for unit in env.engine.physical_units(part, now)
                        }
                        for part in sorted(physical):
                            link(
                                (kind, key),
                                ("part", part),
                                part_relation,
                                (1 / max(1, len(physical)), part not in parts, 0.0, 0.0),
                            )
    action_nodes = []
    for index, action in enumerate(actions):
        task_id = None if action.is_wait else action.task_id
        node = add(
            "action",
            index,
            original.features[original.action_nodes[index]],
            task_id,
            original.action_context[index],
        )
        action_nodes.append(node)
        if active and not action.is_wait:
            link(("action", index), ("assembly_task", task_id), 8)
            roots = {part for _, part in action.assignments}
            task = env.tasks[task_id]
            roots.update(part for part in (task.part_id, task.replacement_part_id) if part)
            roots.update(row.part_id for row in task.quality_needs)
            for part in sorted(
                {unit for root in roots for unit in env.engine.physical_units(root, now)}
            ):
                link(("action", index), ("part", part), 10)
            if action.assignments:
                count_current, fraction_current = conditional_exposure(action, current_sets)
                count_future, fraction_future = conditional_exposure(action, potential)
                rows[node][72:76] = [
                    count_current / max(1, len(current_sets)),
                    fraction_current / max(1, len(current_sets)),
                    count_future / max(1, len(potential)),
                    fraction_future / max(1, len(potential)),
                ]
                rows[node][77] = not bool(original.features[original.action_nodes[index], 31])
                rows[node][78] = len(action.release_reservations) / 4
                chosen = frozenset(part for _, part in action.assignments)
                for kind, pools, relation in (
                    ("current_kit", current_sets, 12),
                    ("conditional_kit", potential, 14),
                ):
                    for position, parts in enumerate(pools.get(task_id, ())):
                        if parts == chosen:
                            link(("action", index), (kind, (task_id, position)), relation)
    if view == "no_extra_kit_structure":
        for row in rows:
            row[70:76] = [0.0] * 6
        # Base action scarcity and actual selected-part links remain in both
        # views; this removes only newly supplied whole-kit pools/proxies.
    result = KitGraph(
        features=torch.tensor(rows, dtype=torch.float32),
        types=torch.tensor(types, dtype=torch.long),
        edges=torch.tensor(edges, dtype=torch.long).reshape(-1, 2).T.contiguous(),
        relations=torch.tensor(relations, dtype=torch.long),
        edge_features=torch.tensor(attrs, dtype=torch.float32).reshape(-1, 4),
        action_nodes=torch.tensor(action_nodes, dtype=torch.long),
        actions=actions,
        base_logits=base_logits,
        correction_active=active,
        pool_status=pool_status,
    )
    if not torch.isfinite(result.features).all():
        raise ValueError("Nonfinite public whole-kit graph.")
    return result
