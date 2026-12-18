"""Bounded, request-local reuse of weight-independent public symbolic graphs.

Keys cover the complete public history, full declared contract and encoder
configuration. Each hit restores fresh tensors; scores are always recomputed.
The original qualification, genealogy and physical audit functions are intact.
"""

from collections import OrderedDict
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import is_dataclass
from io import BytesIO
import threading
from time import perf_counter
import numpy as np
import torch

from quality_recovery.conditional_planning import public_state, planning_value
from quality_recovery.operational import _hash
from apo.backbone import PartitionedConditionModel
from apo.model import VERSION as MODEL_VERSION

VERSION = "request-local-lossless-symbolic-graph-cache-v102-1"
FIELDS = frozenset(
    (
        "features",
        "types",
        "edges",
        "relations",
        "edge_features",
        "action_nodes",
        "actions",
        "base_logits",
        "metadata",
        "case_action_features",
    )
)
ACTIVE = False


class SymbolicGraphCache:
    def __init__(self, *, namespace, max_entries=1024, max_bytes=128 * 1024 * 1024):
        if not isinstance(namespace, str) or not namespace:
            raise ValueError("Bind one nonempty request namespace.")
        if (
            type(max_entries) is not int
            or max_entries < 1
            or type(max_bytes) is not int
            or max_bytes < 1
        ):
            raise ValueError("Cache bounds must be positive integers.")
        self.namespace = namespace
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self.rows = OrderedDict()
        self.resident_bytes = 0
        self.stats = {
            "hits": 0,
            "misses": 0,
            "evictions": 0,
            "oversize_bypasses": 0,
            "key_seconds": 0.0,
            "encode_seconds": 0.0,
            "compress_seconds": 0.0,
            "restore_seconds": 0.0,
            "peak_resident_compressed_bytes": 0,
            "peak_entries": 0,
        }

    def key(self, model, env, contract):
        started = perf_counter()
        config = model.config
        value = (
            self.namespace,
            config["model_version"],
            config["view"],
            env.scenario.observation_end,
            _hash(public_state(env, env.scenario.observation_end)),
            _hash(planning_value(contract)),
        )
        self.stats["key_seconds"] += perf_counter() - started
        return value

    @staticmethod
    def pack(graph):
        if not is_dataclass(graph) or frozenset(vars(graph)) != FIELDS:
            raise ValueError("Review changed symbolic graph fields before enabling this cache.")
        arrays = {}
        specs = {}
        values = {}
        for name, value in vars(graph).items():
            if torch.is_tensor(value):
                if value.device.type != "cpu" or value.requires_grad:
                    raise ValueError("Cache supports detached CPU symbolic inputs only.")
                arrays[name] = value.detach().numpy()
                specs[name] = (str(value.dtype), tuple(value.shape), tuple(value.stride()))
            else:
                values[name] = deepcopy(value)
        stream = BytesIO()
        np.savez_compressed(stream, **arrays)
        return type(graph), specs, values, stream.getvalue()

    @staticmethod
    def restore(packed):
        cls, specs, values, raw = packed
        result = deepcopy(values)
        with np.load(BytesIO(raw), allow_pickle=False) as arrays:
            if set(arrays.files) != set(specs):
                raise ValueError("Cached tensor fields changed.")
            for name, (dtype, shape, stride) in specs.items():
                tensor = torch.from_numpy(np.array(arrays[name], copy=True, order="K"))
                if str(tensor.dtype) != dtype or tuple(tensor.shape) != shape:
                    raise ValueError("Cached tensor layout changed.")
                if tuple(tensor.stride()) != stride:
                    tensor = torch.empty_strided(shape, stride, dtype=tensor.dtype).copy_(tensor)
                result[name] = tensor
        return cls(**result)

    def encode(self, original, model, env, contract):
        if model.config.get("model_version") != MODEL_VERSION:
            return original(model, env, contract)
        key = self.key(model, env, contract)
        if key in self.rows:
            self.stats["hits"] += 1
            packed = self.rows.pop(key)
            self.rows[key] = packed
            started = perf_counter()
            answer = self.restore(packed)
            self.stats["restore_seconds"] += perf_counter() - started
            return answer
        self.stats["misses"] += 1
        started = perf_counter()
        answer = original(model, env, contract)
        self.stats["encode_seconds"] += perf_counter() - started
        started = perf_counter()
        packed = self.pack(answer)
        self.stats["compress_seconds"] += perf_counter() - started
        size = len(packed[-1])
        if size > self.max_bytes:
            self.stats["oversize_bypasses"] += 1
            return answer
        while self.rows and (
            len(self.rows) >= self.max_entries or self.resident_bytes + size > self.max_bytes
        ):
            _, old = self.rows.popitem(last=False)
            self.resident_bytes -= len(old[-1])
            self.stats["evictions"] += 1
        self.rows[key] = packed
        self.resident_bytes += size
        self.stats["peak_resident_compressed_bytes"] = max(
            self.stats["peak_resident_compressed_bytes"], self.resident_bytes
        )
        self.stats["peak_entries"] = max(self.stats["peak_entries"], len(self.rows))
        return answer

    def report(self):
        return {
            "version": VERSION,
            **self.stats,
            "resident_compressed_bytes": self.resident_bytes,
            "resident_entries": len(self.rows),
            "max_entries": self.max_entries,
            "max_compressed_bytes": self.max_bytes,
            "cache_scope": "One explicit request; complete public history and original C keyed together.",
            "model_scores_cached": False,
            "weights_changed": False,
            "qualification_rules_changed": False,
            "future_conditions_promoted_to_current_facts": False,
            "compressed_tensor_budget_is_total_RSS_limit": False,
        }

    def clear(self):
        self.rows.clear()
        self.resident_bytes = 0


@contextmanager
def compressed_symbolic_graphs(*, namespace, max_entries=1024, max_bytes=128 * 1024 * 1024):
    global ACTIVE
    if ACTIVE or threading.active_count() != 1:
        raise RuntimeError("Use one cache on one isolated Python thread.")
    original = PartitionedConditionModel.encode
    cache = SymbolicGraphCache(namespace=namespace, max_entries=max_entries, max_bytes=max_bytes)

    def encode(model, env, contract):
        return cache.encode(original, model, env, contract)

    ACTIVE = True
    PartitionedConditionModel.encode = encode
    try:
        yield cache
    finally:
        PartitionedConditionModel.encode = original
        ACTIVE = False
        cache.clear()
