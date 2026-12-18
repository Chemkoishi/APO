"""Cache six-selector incidence only; never cache eligibility or actual facts."""

from functools import lru_cache
from types import SimpleNamespace
from quality_recovery.schema import Scope
from apo.scopes import ORIGINAL, direct_match

ACTIVE = False
MAX_SCOPES = 512


@lru_cache(maxsize=MAX_SCOPES)
def matching(scope, parts, assemblies, orders):
    # These lightweight records carry exactly the attributes Scope.matches reads.
    ps = [SimpleNamespace(part_id=pid, batch_id=batch) for pid, batch in parts]
    os = {oid: SimpleNamespace(order_id=oid, configuration_id=config) for oid, config in orders}
    result = []
    for aid, oid, requirements in assemblies:
        assembly = SimpleNamespace(assembly_id=aid)
        order = os[oid]
        for position, requirement in enumerate(requirements):
            slot = SimpleNamespace(requirement_id=requirement)
            for part in ps:
                if scope.matches(part, assembly, slot, order):
                    result.append((aid, position, part.part_id))
    return tuple(result)


def scope_uses(scope, engine):
    if not ACTIVE or Scope.matches not in (ORIGINAL, direct_match):
        raise RuntimeError(
            "Static scope index requires its verified single-thread context and original predicate."
        )
    parts = tuple((p.part_id, p.batch_id) for p in engine.parts.values())
    assemblies = tuple(
        (a.assembly_id, a.order_id, tuple(s.requirement_id for s in a.slots))
        for a in engine.assemblies.values()
    )
    orders = tuple((o.order_id, o.configuration_id) for o in engine.orders.values())
    # Keep insertion/slot/part order. Versions, deadlines and actual genealogy
    # are not Scope.matches operands; the original encoder reads them afresh.
    return matching(scope, parts, assemblies, orders)
