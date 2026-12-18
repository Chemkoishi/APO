"""Public downstream preassembly requirements, used to rank rather than forbid actions.

A completed inspection without a current signed result can still receive a
late signature. This module never calls that order permanently infeasible.
It prefers another currently dispatchable action when committing material to
an assembly whose downstream work still needs such a receipt or a new method.
"""

from functools import lru_cache


from quality_recovery.evidence import required_results
from quality_recovery.scheduling_schema import TaskKind


def downstream_gaps(env):
    children = {key: set() for key in env.tasks}
    for key, task in env.tasks.items():
        for predecessor in task.predecessors:
            children[predecessor].add(key)

    @lru_cache(None)
    def descendants(key):
        return frozenset({key}.union(*(descendants(child) for child in children[key])))

    policies = {row.policy_id: row for row in env.scenario.catalog.task_result_rules}
    pending = {}
    for key, task in env.tasks.items():
        if env.state[key].status == "finished":
            continue
        gaps = []
        for row in required_results(env.engine, task, env.current_time):
            if row["allowed"]:
                continue
            capabilities = (
                {row["rule_id"]}
                if "rule_id" in row
                else set().union(
                    *(policies[identity].evidence_rule_ids for identity in row.get("policy_ids", ()))
                )
            )
            producers = {env.engine.evidence_rules[identity].task_id for identity in capabilities}
            if producers:
                gaps.append(
                    {
                        "task_id": key,
                        "rule_id": row.get("rule_id"),
                        "requirement_id": row.get("requirement_id"),
                        "producer_task_ids": sorted(producers),
                        "reason": "downstream_work_still_needs_current_result_or_method",
                        "current_gate_reason": row["reason"],
                        "producer_work_complete": all(
                            env.state[producer].status == "finished" for producer in producers
                        ),
                    }
                )
        if gaps:
            pending[key] = gaps
    return {
        key: [row for target in sorted(descendants(key)) for row in pending.get(target, ())]
        for key, task in env.tasks.items()
        if task.kind is TaskKind.ASSEMBLY
    }
