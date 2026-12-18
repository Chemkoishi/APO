"""Retain public symbolic features; remove every old network and score addend."""

from dataclasses import replace
import torch
from apo.windows import encode_state as window_features
from apo.kit_graph import encode_state as kit_features
from apo.subject_features import encode as condition_features

VERSION = "standalone-public-condition-actor-v74-1"


class SymbolicWindow:
    def encode(self, env):
        return window_features(env, view="full")

    def __call__(self, graphs):
        return [torch.zeros(len(g.actions)) for g in graphs], torch.zeros(len(graphs))


class SymbolicKit:
    def encode(self, env):
        return kit_features(env, SymbolicWindow(), view="full")

    def __call__(self, graphs):
        return [torch.zeros(len(g.actions)) for g in graphs]


def encode(env, c, *, view="full"):
    graph = condition_features(env, c, SymbolicKit(), view=view)
    if bool(graph.base_logits.any()):
        raise ValueError("Standalone symbolic encoder must not produce old network scores.")
    return replace(
        graph,
        metadata={
            **graph.metadata,
            "encoder_version": VERSION,
            "old_model_weights_required": False,
            "old_scores_used": False,
        },
    )
