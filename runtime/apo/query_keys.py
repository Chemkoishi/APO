"""Exact typed query keys with fast paths for native scalar/sequence inputs.

Only key construction is substituted. Cache ownership, query evaluation and
all journal/work/genealogy invalidation remain in the frozen engine.
"""

from contextlib import contextmanager
import threading
from quality_recovery import engine

VERSION = "native-typed-query-key-fast-path-v102-1"
ORIGINAL = engine._query_key
ACTIVE = False
SCALARS = frozenset((str, int, float, bool, type(None)))


def fast_query_key(value):
    kind = type(value)
    if kind in SCALARS:
        return kind, value
    if kind is tuple or kind is list:
        answer = []
        for item in value:
            item_type = type(item)
            answer.append((item_type, item) if item_type in SCALARS else fast_query_key(item))
        return kind, tuple(answer)
    if kind is dict:
        return kind, tuple(sorted((key, fast_query_key(item)) for key, item in value.items()))
    if kind is frozenset or kind is set:
        return kind, frozenset(fast_query_key(item) for item in value)
    # Subclasses, MappingProxyType, enums and other records retain the exact
    # original precedence and representation. Recursive children use this same
    # equivalent routine through the engine's global lookup.
    return ORIGINAL(value)


@contextmanager
def native_query_keys():
    global ACTIVE
    if ACTIVE or threading.active_count() != 1 or engine._query_key is not ORIGINAL:
        raise RuntimeError("Use one query-key context in an isolated Python thread.")
    ACTIVE = True
    engine._query_key = fast_query_key
    try:
        yield {
            "version": VERSION,
            "query_values_cached_differently": False,
            "invalidation_unchanged": True,
        }
    finally:
        engine._query_key = ORIGINAL
        ACTIVE = False
