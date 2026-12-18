"""Causal preassembly checks over received result requirements and legal actions.

Only prerequisites whose declared producers are outside an assembly's future
work chain can be ready before that assembly. Its own future inspection must
not become a spurious reason to defer starting the assembly.
"""

from functools import lru_cache


from .downstream import downstream_gaps

VERSION = "causal-preassembly-result-ranking-v5-1"


def preassembly_requirements(env):
    gaps = downstream_gaps(env)
    children = {key: set() for key in env.tasks}
    for key, task in env.tasks.items():
        for predecessor in task.predecessors:
            children[predecessor].add(key)

    @lru_cache(None)
    def descendants(key):
        return frozenset({key}.union(*(descendants(child) for child in children[key])))

    return {
        key: [
            row
            for row in rows
            if all(producer not in descendants(key) for producer in row["producer_task_ids"])
        ]
        for key, rows in gaps.items()
    }
