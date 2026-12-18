"""Isolate per-type weighting while keeping both partition channels active."""

import torch
from quality_recovery.graph_policy import collate
from apo.graph import NODE_TYPES
from apo.backbone import PartitionedConditionModel, FACTUAL_TYPES, DECLARED_TYPES

VERSION = "active-partition-node-or-type-mean-actor-v85-1"
MODES = ("partitioned_type_mean", "partitioned_node_mean")


def pooled_context(hidden, types, membership, batch_count, mode):
    if mode not in MODES:
        raise ValueError("Unknown registered active-partition mode.")
    number = len(NODE_TYPES)
    index = membership * number + types
    sums = (
        hidden.new_zeros((batch_count * number, hidden.shape[1]))
        .index_add_(0, index, hidden)
        .reshape(batch_count, number, -1)
    )
    counts = (
        hidden.new_zeros(batch_count * number)
        .index_add_(0, index, hidden.new_ones(len(hidden)))
        .reshape(batch_count, number)
    )

    def partition(selected):
        if mode == "partitioned_node_mean":
            return sums[:, selected, :].sum(1) / counts[:, selected].sum(1).clamp_min(1).unsqueeze(-1)
        present = (counts[:, selected] > 0).to(hidden.dtype)
        means = sums[:, selected, :] / counts[:, selected].clamp_min(1).unsqueeze(-1)
        return means.sum(1) / present.sum(1).clamp_min(1).unsqueeze(-1)

    return partition(FACTUAL_TYPES), partition(DECLARED_TYPES), torch.log1p(counts) / 8


class ActivePartitionModel(PartitionedConditionModel):
    def __init__(
        self,
        *,
        view="full",
        pool_mode="partitioned_type_mean",
        hidden=32,
        layers=4,
        model_version=VERSION,
    ):
        if pool_mode not in MODES or model_version != VERSION:
            raise ValueError("Unsupported active-partition actor configuration.")
        # Reuse the verified parameter layout, never any learned parameters.
        super().__init__(view=view, pool_mode="partitioned_type_mean", hidden=hidden, layers=layers)
        self.config = {**self.config, "pool_mode": pool_mode, "model_version": VERSION}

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


def load(path):
    value = torch.load(path, map_location="cpu", weights_only=True)
    model = ActivePartitionModel(**value["model_config"])
    model.load_state_dict(value["state_dict"], strict=True)
    model.eval()
    return model, value
