"""Versioned graph revision for announced effectivity and complete-kit scarcity.

Only facts already known at the decision time enter the interval test. Current
whole-combination opportunity costs are distinct from future compatibility.
Neither feature can override the original independent legal action set.
"""

from dataclasses import replace

from .graph_policy import NODE_TYPES, encode_state
from .public_planning import known_interval_legal
from .schema import EventKind
from .scheduling_schema import TaskKind


ENCODER_V2 = "joint-relational-v2"


def encode_future_state(env, actions=None):
    graph = encode_state(env, actions)
    x, attributes = graph.features.clone(), graph.edge_features.clone()
    now = env.current_time
    scale = max(1.0, sum(t.duration for t in env.scenario.tasks) / len(env.tasks))
    x[:, 47] = max(-20.0, min(20.0, (env.scenario.observation_end - now) / scale))
    pools = {}
    for task in env.scenario.tasks:
        if task.kind is TaskKind.ASSEMBLY and env.state[task.task_id].status in {"pending", "paused"}:
            pools[task.assembly_id] = [
                frozenset(p for _, p in mapping) for mapping, _ in env._combinations(task)
            ]
    known = tuple(e for e in env.engine.events if e.known_at <= now and e.occurred_at <= now)
    for index, action in zip(graph.action_nodes.tolist(), graph.actions):
        x[index, 31] = 1  # WAIT and non-assembly actions have no selected kit interval.
        if action.is_wait:
            continue
        task = env.tasks[action.task_id]
        if task.kind is not TaskKind.ASSEMBLY:
            continue
        end = now + env.state[action.task_id].remaining
        x[index, 31] = known_interval_legal(env, task.assembly_id, dict(action.assignments), now, end)
        notices = [
            e
            for e in known
            if now < e.effective_at <= end
            and e.kind in {EventKind.VERSION_EFFECTIVE, EventKind.HOLD, EventKind.RESTORE}
            and any(env._targets(e, pid, task) for _, pid in action.assignments)
        ]
        x[index, 32] = len(notices) / 4
        x[index, 33] = min((e.effective_at - now for e in notices), default=0.0) / scale
        chosen, blocked, regret, opportunities = {p for _, p in action.assignments}, 0, 0.0, 0
        for aid, candidates in pools.items():
            if aid == task.assembly_id or not candidates:
                continue
            survivors = sum(not (chosen & parts) for parts in candidates)
            blocked += survivors == 0
            regret += (len(candidates) - survivors) / len(candidates)
            opportunities += 1
        x[index, 34] = blocked / max(1, opportunities)
        x[index, 35] = regret / max(1, opportunities)
        x[index, 36] = opportunities / max(1, len(env.engine.assemblies))
    events = dict(zip((graph.types == NODE_TYPES.index("event")).nonzero().flatten().tolist(), known))
    parts = dict(
        zip(
            (graph.types == NODE_TYPES.index("part")).nonzero().flatten().tolist(),
            env.scenario.catalog.parts,
        )
    )
    for i, (source, target) in enumerate(graph.edges.T.tolist()):
        event, part = events.get(source), parts.get(target)
        if event is None or part is None or event.kind is not EventKind.VERSION_EFFECTIVE:
            continue
        if int(graph.relations[i]) != 24:
            continue
        values = [
            float(part.version in event.permitted_versions),
            float(part.version not in event.permitted_versions),
            max(-20, min(20, (event.effective_at - now) / scale)),
            1.0,
        ]
        attributes[i] = attributes.new_tensor(values)
        # The base encoder creates each reverse edge immediately afterwards.
        attributes[i + 1] = attributes.new_tensor(values)
    return replace(graph, features=x, edge_features=attributes)
