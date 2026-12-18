"""Copy-safe canonical templates for recursively immutable domain records.

Only a record's literal representation is memoized. Public-history selection,
qualification, branch construction, scores and output ordering stay unchanged.
Mutable records and whole scenario/catalog wrappers are converted afresh.
"""

from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import fields, is_dataclass
from enum import Enum
import json, math, threading
from quality_recovery import schema, scheduling_schema, planning_schema, operational_schema, ledger
from apo import canonical

VERSION = "copy-safe-immutable-record-canonical-templates-v102-1"
ACTIVE = False
SCALARS = frozenset((str, int, float, bool, type(None)))
ALLOWED = frozenset(
    value
    for module in (schema, scheduling_schema, planning_schema, operational_schema, ledger)
    for name, value in vars(module).items()
    if isinstance(value, type)
    and is_dataclass(value)
    and getattr(value, "__dataclass_params__").frozen
    and name not in ("Catalog", "RecoveryScenario", "Verdict", "Reason")
)


def clone_json(value):
    kind = type(value)
    if kind is dict:
        return {key: clone_json(item) for key, item in value.items()}
    if kind is list:
        return [clone_json(item) for item in value]
    return value


def node_count(value):
    if type(value) is dict:
        return 1 + sum(1 + node_count(item) for item in value.values())
    if type(value) is list:
        return 1 + sum(node_count(item) for item in value)
    return 1


class ImmutableRecordValues:
    def __init__(self, base, *, max_records=2048, max_nodes=250000):
        if (
            type(max_records) is not int
            or max_records <= 0
            or type(max_nodes) is not int
            or max_nodes <= 0
        ):
            raise ValueError("Canonical template bounds must be positive integers.")
        self.base = base
        self.max_records = max_records
        self.max_nodes = max_nodes
        self.cache = OrderedDict()
        self.nodes = 0
        self.stats = {
            "record_hits": 0,
            "record_misses": 0,
            "mutable_record_bypasses": 0,
            "oversize_bypasses": 0,
            "evictions": 0,
            "peak_records": 0,
            "peak_cached_tree_nodes": 0,
        }

    def immutable(self, value):
        kind = type(value)
        if kind in SCALARS:
            return True
        if kind is tuple or kind is frozenset:
            return all(self.immutable(item) for item in value)
        if isinstance(value, Enum):
            return type(value.value) in SCALARS
        if kind in ALLOWED:
            cached = self.cache.get(id(value))
            if cached is not None and cached[0] is value:
                return True
            return all(self.immutable(getattr(value, field.name)) for field in fields(value))
        return False

    def record(self, value):
        key = id(value)
        stored = self.cache.get(key)
        if stored is not None and stored[0] is value:
            self.stats["record_hits"] += 1
            self.cache.move_to_end(key)
            return clone_json(stored[1])
        self.stats["record_misses"] += 1
        immutable = self.immutable(value)
        result = {}
        for name, default in canonical._metadata(type(value)):
            item = getattr(value, name)
            if default is canonical._MISSING or item != default:
                result[name] = self.value(item)
        if not immutable:
            self.stats["mutable_record_bypasses"] += 1
            return result
        count = node_count(result)
        if count > self.max_nodes:
            self.stats["oversize_bypasses"] += 1
            return result
        while self.cache and (
            len(self.cache) >= self.max_records or self.nodes + count > self.max_nodes
        ):
            _, old = self.cache.popitem(last=False)
            self.nodes -= old[2]
            self.stats["evictions"] += 1
        self.cache[key] = (value, result, count)
        self.nodes += count
        self.stats["peak_records"] = max(self.stats["peak_records"], len(self.cache))
        self.stats["peak_cached_tree_nodes"] = max(self.stats["peak_cached_tree_nodes"], self.nodes)
        return clone_json(result)

    def value(self, value):
        kind = type(value)
        if kind is str or kind is int or kind is bool or value is None:
            return value
        if kind is float:
            return value if math.isfinite(value) else "unbounded"
        if kind is dict:
            return {key: self.value(item) for key, item in value.items()}
        if kind is tuple or kind is list:
            return [self.value(item) for item in value]
        if kind is set or kind is frozenset:
            return sorted(
                (self.value(item) for item in value), key=lambda item: json.dumps(item, sort_keys=True)
            )
        if kind in ALLOWED:
            return self.record(value)
        if is_dataclass(value):
            return {
                name: self.value(getattr(value, name))
                for name, default in canonical._metadata(kind)
                if default is canonical._MISSING or getattr(value, name) != default
            }
        return self.base(value)

    def clear(self):
        self.cache.clear()
        self.nodes = 0

    def report(self):
        return {
            "version": VERSION,
            **self.stats,
            "resident_records": len(self.cache),
            "resident_cached_tree_nodes": self.nodes,
            "max_records": self.max_records,
            "max_cached_tree_nodes": self.max_nodes,
            "scope": "Literal canonical templates for recursively immutable domain records; fresh mutable return values.",
            "qualification_decisions_memoized": False,
            "actual_public_history_selection_cached": False,
            "neural_scores_cached": False,
            "tree_node_budget_is_total_RSS_limit": False,
        }


@contextmanager
def immutable_record_values(*, max_records=2048, max_nodes=250000):
    global ACTIVE
    if ACTIVE or canonical._ACTIVE or threading.active_count() != 1:
        raise RuntimeError("Enter one record-template context outside the native canonical context.")
    original = canonical.exact_value
    serializer = ImmutableRecordValues(original, max_records=max_records, max_nodes=max_nodes)
    canonical.exact_value = serializer.value
    ACTIVE = True
    try:
        yield serializer
    finally:
        canonical.exact_value = original
        serializer.clear()
        ACTIVE = False
