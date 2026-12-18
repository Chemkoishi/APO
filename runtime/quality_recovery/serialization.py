"""Canonical JSON and execution summaries."""

from dataclasses import asdict, is_dataclass
from enum import Enum
import numpy as np


def json_value(value):
    if is_dataclass(value):
        return json_value(asdict(value))
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, frozenset, set)):
        return [json_value(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return "unbounded"
    return value


def result_of(env, steps):
    return {
        "metrics": env.metrics(),
        "evaluation_time": env.current_time,
        "segments": env.segments,
        "actions": env.log,
        "events": env.engine.events,
        "ledger": env.ledger.history,
        "steps": steps,
        "blockers": env.blockers(),
    }
