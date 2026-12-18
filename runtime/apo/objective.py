"""Five-component objective with worst-case-first ordering."""


def plan_profile(session, plan):
    values = []
    details = []
    for forecast in plan["forecasts"]:
        metrics = forecast["hypothetical_execution"]["metrics"]
        unserved = sum(
            session._env.engine.orders[k].priority
            for k, valid in metrics["order_valid"].items()
            if not valid
        )
        vector = [
            unserved,
            metrics["unfinished_required_tasks"],
            metrics["weighted_tardiness"],
            metrics["plan_changes"],
            metrics["makespan"],
        ]
        values.append(vector)
        details.append({"case_id": forecast["case_id"], "vector": vector})
    return sorted(values, reverse=True), details
