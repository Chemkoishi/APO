"""Reduce reflection overhead while preserving frozen canonical values.

Only immutable dataclass field descriptions are cached. No qualification,
history, duration, plan, source hash or serialized result is cached. This is
an opt-in single-thread process context; source files and policy rules stay
unchanged. All imported aliases are restored even when the operation raises.
"""

from contextlib import contextmanager
from dataclasses import fields, is_dataclass
from enum import Enum
from functools import lru_cache
import json
import math
import sys
import threading
from quality_recovery.conditional_planning import planning_value as ORIGINAL
from quality_recovery.serialization import json_value

VERSION = "exact-canonical-field-metadata-runtime-v43-1"
_ACTIVE = False
_MISSING = object()
_DEFAULTS = {
    "Event": {"evidence_rule_id": None, "work_task_id": None},
    "RecoveryScenario": {"work_estimates": (), "route_revisions": ()},
    "PlanCase": {"work_estimates": (), "route_revisions": (), "task_result_rules": ()},
    "Task": {
        "evidence_rule_ids": (),
        "route_revision_id": None,
        "required_result_rule_ids": (),
        "required_result_requirement_ids": (),
    },
    "SimulationOutcome": {"route_revision_id": None},
    "EvidenceRule": {"operation_ids": frozenset()},
    "WorkEstimate": {"basis_mode": "observed_work"},
    "ObservedTask": {"route_revision_id": None},
    "Delivery": {"acceptance_requirement_ids": ()},
    "Catalog": {
        "evidence_mode": "legacy_synthetic",
        "evidence_rules": (),
        "acceptance_rules": (),
        "hold_flowdown": "unconfirmed",
        "task_result_rules": (),
    },
}


@lru_cache(maxsize=512)
def _metadata(cls):
    defaults = _DEFAULTS.get(cls.__name__, {})
    return tuple((field.name, defaults.get(field.name, _MISSING)) for field in fields(cls))


def exact_value(value):
    kind = type(value)
    if kind is str or kind is int or kind is bool or value is None:
        return value
    if kind is float:
        return value if math.isfinite(value) else "unbounded"
    if kind is dict:
        return {key: exact_value(item) for key, item in value.items()}
    if kind is tuple or kind is list:
        return [exact_value(item) for item in value]
    if kind is set or kind is frozenset:
        return sorted(
            (exact_value(item) for item in value), key=lambda item: json.dumps(item, sort_keys=True)
        )
    if is_dataclass(value):
        result = {}
        for name, default in _metadata(kind):
            item = getattr(value, name)
            if default is _MISSING or item != default:
                result[name] = exact_value(item)
        return result
    if isinstance(value, dict):
        return {key: exact_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [exact_value(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted(
            (exact_value(item) for item in value), key=lambda item: json.dumps(item, sort_keys=True)
        )
    if isinstance(value, Enum):
        return value.value
    return json_value(value)


def _module_bindings(function):
    for module in tuple(sys.modules.values()):
        namespace = getattr(module, "__dict__", None)
        if namespace is None or module is sys.modules[__name__]:
            continue
        for name, value in tuple(namespace.items()):
            if value is function:
                yield namespace, name


@contextmanager
def exact_canonical_runtime():
    global _ACTIVE
    if _ACTIVE or threading.active_count() != 1:
        raise RuntimeError(
            "Use one non-nested process-local canonical context on a single Python thread."
        )
    _ACTIVE = True
    _metadata.cache_clear()
    originals = list(_module_bindings(ORIGINAL))
    existing_fast = {(id(namespace), name) for namespace, name in _module_bindings(exact_value)}
    try:
        for namespace, name in originals:
            namespace[name] = exact_value
        yield {"version": VERSION, "cached_values": False, "source_files_modified": False}
    finally:
        # Includes aliases imported by modules loaded during the context.
        for namespace, name in _module_bindings(exact_value):
            if (id(namespace), name) not in existing_fast:
                namespace[name] = ORIGINAL
        for namespace, name in originals:
            namespace[name] = ORIGINAL
        _metadata.cache_clear()
        _ACTIVE = False
