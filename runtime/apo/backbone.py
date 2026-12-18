"""Balance factual and declared node types, retaining explicit quantity inputs."""

import torch
from torch import nn
from quality_recovery.graph_policy import RelationalLayer, collate
from apo.graph import FEATURE_DIM, NODE_TYPES, RELATION_COUNT
from apo.encoding import encode as symbolic_encode

VERSION = "partitioned-type-pooling-independent-actor-v82-1"
MODES = ("partitioned_type_mean", "flat_matched")
VIEWS = ("full", "without_conditions")
DECLARED_NAMES = frozenset(
    (
        "conditions",
        "case",
        "prospective_outcome",
        "prospective_event",
        "prospective_use",
        "declared_route_step",
        "declared_required_inspection",
    )
)
DECLARED_TYPES = tuple(i for i, name in enumerate(NODE_TYPES) if name in DECLARED_NAMES)
FACTUAL_TYPES = tuple(i for i, name in enumerate(NODE_TYPES) if name not in DECLARED_NAMES)


def pooled_context(hidden, types, membership, batch_count, mode):
    if mode not in MODES:
        raise ValueError("Unknown preregistered pooling mode.")
    number = len(NODE_TYPES)
    index = membership * number + types
    totals = (
        hidden.new_zeros((batch_count * number, hidden.shape[1]))
        .index_add_(0, index, hidden)
        .reshape(batch_count, number, -1)
    )
    counts = (
        hidden.new_zeros(batch_count * number)
        .index_add_(0, index, hidden.new_ones(len(hidden)))
        .reshape(batch_count, number)
    )
    means = totals / counts.clamp_min(1).unsqueeze(-1)
    present = (counts > 0).to(hidden.dtype)
    if mode == "flat_matched":
        factual = totals.sum(1) / counts.sum(1).clamp_min(1).unsqueeze(-1)
        declared = torch.zeros_like(factual)
    else:

        def balanced(selected):
            return (means[:, selected, :] * present[:, selected].unsqueeze(-1)).sum(1) / present[
                :, selected
            ].sum(1).clamp_min(1).unsqueeze(-1)

        factual = balanced(FACTUAL_TYPES)
        declared = balanced(DECLARED_TYPES)
    return factual, declared, torch.log1p(counts) / 8


class PartitionedConditionModel(nn.Module):
    def __init__(
        self,
        *,
        view="full",
        pool_mode="partitioned_type_mean",
        hidden=32,
        layers=4,
        model_version=VERSION,
    ):
        super().__init__()
        if (
            view not in VIEWS
            or pool_mode not in MODES
            or hidden != 32
            or layers != 4
            or model_version != VERSION
        ):
            raise ValueError("Unsupported partitioned condition actor configuration.")
        self.config = {
            "view": view,
            "pool_mode": pool_mode,
            "hidden": hidden,
            "layers": layers,
            "model_version": model_version,
        }
        self.input = nn.Linear(FEATURE_DIM, hidden)
        self.types = nn.Embedding(len(NODE_TYPES), hidden)
        self.layers = nn.ModuleList(RelationalLayer(hidden) for _ in range(layers))
        for layer in self.layers:
            layer.relation_gate = nn.Embedding(RELATION_COUNT, hidden)
        self.case_encoder = nn.Sequential(
            nn.Linear(64, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU()
        )
        self.actor = nn.Sequential(
            nn.Linear(hidden * 6 + len(NODE_TYPES), hidden), nn.GELU(), nn.Linear(hidden, 1)
        )

    def encode(self, env, c):
        return symbolic_encode(env, c, view=self.config["view"])

    def forward(self, graphs):
        x, types, edges, relations, attrs, actions, membership, action_membership, counts = collate(
            graphs
        )
        hidden = torch.nn.functional.gelu(self.input(x) + self.types(types))
        for layer in self.layers:
            hidden = layer(hidden, edges, relations, attrs)
        factual, declared, quantity = pooled_context(
            hidden, types, membership, len(graphs), self.config["pool_mode"]
        )
        common = torch.cat(
            (
                hidden[actions],
                factual[action_membership],
                declared[action_membership],
                quantity[action_membership],
            ),
            1,
        ).split(counts)
        result = []
        for graph, current in zip(graphs, common):
            cases = self.case_encoder(graph.case_action_features)
            conditions = torch.cat((cases.mean(1), cases.amax(1), cases.amin(1)), 1)
            result.append(self.actor(torch.cat((current, conditions), 1)).squeeze(1))
        return result
