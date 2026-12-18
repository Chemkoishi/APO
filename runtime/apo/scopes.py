"""Evaluate the same six intersected scope selectors without tuple generators."""

from contextlib import contextmanager
import threading
from quality_recovery.schema import Scope

VERSION = "exact-six-field-scope-predicate-runtime-v80-1"
ORIGINAL = Scope.matches
_ACTIVE = False


def direct_match(self, part, assembly, slot, order):
    # Read every operand in the original order, including operands of clauses
    # later short-circuited by all(). Never inspect versions, facts or time.
    pids, pid = self.part_ids, part.part_id
    batches, batch = self.batch_ids, part.batch_id
    oids, oid = self.order_ids, order.order_id
    aids, aid = self.assembly_ids, assembly.assembly_id
    requirements, requirement = self.requirement_ids, slot.requirement_id
    configurations, configuration = self.configuration_ids, order.configuration_id
    return (
        (not pids or pid in pids)
        and (not batches or batch in batches)
        and (not oids or oid in oids)
        and (not aids or aid in aids)
        and (not requirements or requirement in requirements)
        and (not configurations or configuration in configurations)
    )


@contextmanager
def exact_scope_runtime():
    global _ACTIVE
    if _ACTIVE or threading.active_count() != 1 or Scope.matches is not ORIGINAL:
        raise RuntimeError(
            "Use one non-nested scope context on one Python thread with the frozen predicate."
        )
    _ACTIVE = True
    try:
        Scope.matches = direct_match
        yield {"version": VERSION, "facts_cached": False, "source_files_modified": False}
    finally:
        Scope.matches = ORIGINAL
        _ACTIVE = False
