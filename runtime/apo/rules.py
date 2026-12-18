"""Three deterministic public rankers; qualification stays in the legal set."""

from quality_recovery.conditional_planning import _public

VERSION = "public-rules-with-explicit-undated-order-ranking-v88-1"
RULES = ("rule-blocking-due", "rule-shortest", "rule-due")


def due_component(orders, horizon, now):
    known = [order.due_time for order in orders if order.due_time is not None]
    # This is a priority key, never an imputed deadline or a quality fact.
    if known:
        return min(known) - now
    return float("inf") if orders else horizon - now


class PublicRulePolicy:
    def __init__(self, name, observation_end):
        if name not in RULES:
            raise ValueError("Unknown fixed public rule.")
        self.name = name
        self.observation_end = observation_end
        self.calls = 0

    def choose(self, env):
        p = _public(env, self.observation_end)
        legal = p.actions()
        work = [a for a in legal if not a.is_wait]
        self.calls += 1
        if not work:
            if not legal:
                raise ValueError("No current action exists after termination.")
            return legal[0]
        children = {tid: set() for tid in p.tasks}
        for tid, task in p.tasks.items():
            for predecessor in task.predecessors:
                children[predecessor].add(tid)

        def reachable(tid):
            result = set()
            pending = list(children[tid])
            while pending:
                node = pending.pop()
                if node not in result:
                    result.add(node)
                    pending.extend(children[node])
            return result

        def order_for(task):
            oid = task.order_id
            if oid is None and task.assembly_id:
                oid = p.engine.assemblies[task.assembly_id].order_id
            return p.engine.orders.get(oid)

        def rank(action):
            task = p.tasks[action.task_id]
            runtime = p.state[action.task_id]
            duration = max(0.0, runtime.remaining)
            if runtime.segment_start is not None:
                duration = max(0.0, duration - (p.current_time - runtime.segment_start))
            descendants = [
                p.tasks[t] for t in reachable(task.task_id) if p.state[t].status != "finished"
            ]
            orders = [o for o in (order_for(t) for t in [task, *descendants]) if o is not None]
            priority = max((o.priority for o in orders), default=0)
            due = due_component(orders, p.scenario.horizon, p.current_time)
            subjects = {need.part_id for need in task.quality_needs}
            if task.part_id:
                subjects.add(task.part_id)
            for _, pid in action.assignments:
                subjects.add(pid)
                subjects.update(p.engine.physical_units(pid, p.current_time, p.current_time))
            potential_needs = sum(
                any(n.part_id in subjects for n in t.quality_needs)
                for tid, t in p.tasks.items()
                if p.state[tid].status != "finished"
            )
            tie = (
                action.task_id,
                tuple(action.resources),
                tuple(action.assignments),
                tuple(action.release_reservations),
            )
            if self.name == "rule-shortest":
                return (duration, -priority, due, tie)
            if self.name == "rule-due":
                return (-priority, due, duration, tie)
            return (
                -potential_needs,
                -priority,
                -sum(t.required for t in descendants),
                due,
                duration,
                tie,
            )

        return min(work, key=rank)
