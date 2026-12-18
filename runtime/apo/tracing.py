"""Observe symbolic graph identity and busy work without altering neural scores."""

from quality_recovery.conditional_planning import public_state
from quality_recovery.operational import _hash
from .evidence import canonical_graph_snapshot


class TracingModel:
    def __init__(self, model, end):
        self.model = model
        self.config = model.config
        self.end = end
        self.rows = {}
        self.calls = 0

    def encode(self, env, contract):
        state = public_state(env, self.end)
        key = _hash(state)
        graph = self.model.encode(env, contract)
        row = {
            "public_state_sha256": key,
            "graph_sha256": _hash(canonical_graph_snapshot(graph)),
            "graph_fields": sorted(vars(graph)),
            "graph_nodes": len(graph.features),
            "legal_work_count": sum(not action.is_wait for action in graph.actions),
            "active_tasks": sorted(
                task for task, value in state["tasks"].items() if value["status"] == "processing"
            ),
        }
        if key in self.rows and self.rows[key] != row:
            raise ValueError("The same public history changed its exact symbolic graph or work state.")
        self.rows[key] = row
        self.calls += 1
        return graph

    def __call__(self, graphs):
        return self.model(graphs)
