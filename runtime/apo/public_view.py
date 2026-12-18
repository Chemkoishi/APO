"""An opt-in public clone without constructing an engine that is discarded.

The native public-history filtering is applied verbatim. The forked engine,
ledger, mutable task state, logs and segments remain isolated from the source.
Unknown environment classes or fields retain the native implementation.
"""

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
import sys, threading
from quality_recovery import conditional_planning as planning
from quality_recovery.operational import _ObservedEnv

ORIGINAL = planning._public
VERSION = "single-isolated-public-clone-v102-1"
ACTIVE = False
FIELDS = frozenset(
    (
        "_impact_snapshots",
        "_sequence",
        "busy",
        "combination_limit",
        "current_time",
        "done",
        "engine",
        "ledger",
        "log",
        "order_completion",
        "order_first_completion",
        "outcomes",
        "part_locks",
        "plan_changes",
        "planner_actor",
        "producers",
        "queue",
        "resources",
        "scenario",
        "segments",
        "shop_actor",
        "state",
        "tasks",
        "terminal_reason",
    )
)
SHARED = (
    "scenario",
    "planner_actor",
    "shop_actor",
    "combination_limit",
    "tasks",
    "resources",
    "producers",
)


def single_public_view(env, observation_end):
    if type(env) not in (_ObservedEnv, planning._ForecastEnv) or set(vars(env)) != FIELDS:
        return ORIGINAL(env, observation_end)
    view = object.__new__(_ObservedEnv)
    for name in SHARED:
        setattr(view, name, getattr(env, name))
    view.engine = env.engine.fork()
    view.engine.__class__ = planning._PublicEngine
    view.engine._public_at = env.current_time
    view.ledger = env.ledger.clone(view.engine)
    view.current_time = env.current_time
    view.state = {key: replace(value) for key, value in env.state.items()}
    view.busy, view.part_locks = dict(env.busy), dict(env.part_locks)
    view.outcomes, view.queue, view._impact_snapshots = {}, [], {}
    view._sequence = env._sequence
    view.segments, view.log = deepcopy(env.segments), deepcopy(env.log)
    view.order_completion, view.order_first_completion = (
        dict(env.order_completion),
        dict(env.order_first_completion),
    )
    view.plan_changes, view.done, view.terminal_reason = env.plan_changes, env.done, env.terminal_reason
    view.scenario = replace(
        env.scenario,
        initial_events=(),
        external_events=(),
        outcomes=(),
        conditional_events=(),
        observation_end=observation_end,
        work_estimates=tuple(
            row for row in env.scenario.work_estimates if row.known_at <= env.current_time
        ),
    )
    view.scenario = replace(
        view.scenario,
        route_revisions=tuple(
            row for row in env.scenario.route_revisions if row.known_at <= env.current_time
        ),
    )
    view.scenario = replace(
        view.scenario,
        catalog=replace(
            view.scenario.catalog,
            task_result_rules=tuple(
                row for row in env.scenario.catalog.task_result_rules if row.known_at <= env.current_time
            ),
        ),
    )
    view.engine.catalog = view.scenario.catalog
    view.log = [
        {**row, **({"emitted_event_ids": []} if row["action"] == "completed" else {})}
        for row in view.log
    ]
    return view


def bindings(function):
    for module in tuple(sys.modules.values()):
        namespace = getattr(module, "__dict__", None)
        if namespace is None or module is sys.modules[__name__]:
            continue
        for name, value in tuple(namespace.items()):
            if value is function:
                yield namespace, name


@contextmanager
def single_public_clone():
    global ACTIVE
    if ACTIVE or threading.active_count() != 1:
        raise RuntimeError("Use one process-local public-clone context on one thread.")
    originals = list(bindings(ORIGINAL))
    existing = {(id(namespace), name) for namespace, name in bindings(single_public_view)}
    ACTIVE = True
    try:
        for namespace, name in originals:
            namespace[name] = single_public_view
        yield {
            "version": VERSION,
            "eligibility_values_cached": False,
            "history_filters_changed": False,
            "native_fallback_for_unknown_shape": True,
        }
    finally:
        for namespace, name in bindings(single_public_view):
            if (id(namespace), name) not in existing:
                namespace[name] = ORIGINAL
        for namespace, name in originals:
            namespace[name] = ORIGINAL
        ACTIVE = False
