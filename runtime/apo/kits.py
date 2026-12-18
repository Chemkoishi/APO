"""Finite static packing over whole qualified kits and known future starts.

This is neither a future qualification forecast nor a full schedule optimum.
Every option uses currently qualified physical units, respects received
changes over its individual nominal interval, and passes a joint cloned-ledger
transaction. Incomplete searches are explicit and cannot certify a loss.
"""

from dataclasses import dataclass

from quality_recovery.public_planning import known_interval_legal
from quality_recovery.scheduling_schema import TaskKind
from apo.requirements import preassembly_requirements

VERSION = "bounded-public-whole-kit-preservation-v6-1"


@dataclass(frozen=True)
class Kit:
    task_id: str
    assembly_id: str
    assignments: tuple
    releases: tuple


def candidate_pools(env, *, max_options=512):
    gaps, pools = preassembly_requirements(env), {}
    total = 0
    for key, task in env.tasks.items():
        if (
            task.kind is not TaskKind.ASSEMBLY
            or env.state[key].status not in {"pending", "paused"}
            or gaps.get(key)
        ):
            continue
        allocation = env.ledger.allocations.get(task.assembly_id)
        # Work already frozen/installed has its specific recovery path. The
        # new packing considers freely allocatable pending assemblies only.
        if allocation and (allocation.frozen or allocation.state != "reserved"):
            continue
        start = max(env.current_time, task.release_time)
        end = start + env.state[key].remaining
        candidates = []
        try:
            for mapping, releases in env._combinations(task):
                if not known_interval_legal(env, task.assembly_id, dict(mapping), start, end):
                    continue
                candidates.append(Kit(key, task.assembly_id, mapping, releases))
                total += 1
                if total > max_options:
                    return {
                        "complete": False,
                        "reason": "kit_option_budget",
                        "pools": {},
                        "options_seen": total,
                    }
        except RuntimeError as error:
            if "Candidate combination limit exceeded" not in str(error):
                raise
            return {
                "complete": False,
                "reason": "future_pool_combination_limit",
                "pools": {},
                "options_seen": total,
            }
        if candidates:
            pools[key] = tuple(candidates)
    return {"complete": True, "reason": None, "pools": pools, "options_seen": total}
