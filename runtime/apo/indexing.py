"""Substitute one exact encoder loop without editing any frozen source."""

from contextlib import contextmanager
import threading
from quality_recovery.schema import Scope
from apo.scopes import ORIGINAL, direct_match
from apo import exposure_base, graph
from . import topology
from .indexed_graph import encode

VERSION = "ordered-static-declared-scope-index-v95-1"


@contextmanager
def indexed_condition_encoding():
    if (
        topology.ACTIVE
        or threading.active_count() != 1
        or exposure_base.core_encode is not graph.encode
        or Scope.matches not in (ORIGINAL, direct_match)
    ):
        raise RuntimeError("Use one non-nested verified topology context on one Python thread.")
    original = exposure_base.core_encode
    topology.matching.cache_clear()
    topology.ACTIVE = True
    exposure_base.core_encode = encode
    result = {
        "version": VERSION,
        "static_selector_topology_cached": True,
        "actual_facts_or_eligibility_cached": False,
        "scores_cached": False,
        "source_files_modified": False,
    }
    try:
        yield result
    finally:
        stats = topology.matching.cache_info()
        result.update(
            {
                "hits": stats.hits,
                "misses": stats.misses,
                "resident_scope_keys": stats.currsize,
                "max_scope_keys": topology.MAX_SCOPES,
            }
        )
        exposure_base.core_encode = original
        topology.ACTIVE = False
        topology.matching.cache_clear()
