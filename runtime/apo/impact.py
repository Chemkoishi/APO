"""Compare each declared signed-result requirement at one physical state."""

from copy import deepcopy
from quality_recovery.evidence import required_results
from quality_recovery.impact import event_impact as base_impact, capture, _restore, _paths


def row_key(row):
    return (
        ("requirement", row["requirement_id"]) if "requirement_id" in row else ("method", row["rule_id"])
    )


def event_impact(env, event_id, at_time=None, *, transition="effective", combination_limit=None):
    report = base_impact(
        env, event_id, at_time, transition=transition, combination_limit=combination_limit
    )
    at = report["at_time"]
    recorded = env._impact_snapshots.get((event_id, transition))
    snapshot = recorded if recorded is not None and recorded.at_time == at else capture(env)
    if snapshot.at_time != at:
        raise ValueError("Requirement comparison requires the same recorded physical boundary.")
    after = _restore(env, snapshot)
    before = (
        _restore(env, snapshot, unexpire=event_id)
        if transition == "expired"
        else _restore(env, snapshot, excluded={event_id})
    )
    changes = []
    paths = deepcopy(report["affected_paths"])
    influences = []
    for task in sorted(after.tasks.values(), key=lambda t: t.task_id):
        state = after.state[task.task_id].status
        if state == "finished":
            continue
        old = {row_key(r): r for r in required_results(before.engine, task, at, known=at)}
        new = {row_key(r): r for r in required_results(after.engine, task, at, known=at)}
        for key in sorted(set(old) | set(new)):
            left, right = old.get(key), new.get(key)
            if left == right:
                continue
            old_allowed = bool(left and left["allowed"])
            new_allowed = bool(right and right["allowed"])
            old_gate, new_gate = before._gate(task), after._gate(task)
            other_old = sorted(k for k, r in old.items() if k != key and not r["allowed"])
            other_new = sorted(k for k, r in new.items() if k != key and not r["allowed"])
            unchanged_blocked = old_gate == new_gate == False and old_allowed != new_allowed
            change = {
                "task_id": task.task_id,
                "order_id": task.order_id,
                "state_at_boundary": state,
                "requirement_kind": key[0],
                "requirement_id": key[1],
                "before": left,
                "after": right,
                "individual_status_changed": old_allowed != new_allowed,
                "change_kind": "result_lost"
                if old_allowed and not new_allowed
                else "result_restored"
                if new_allowed and not old_allowed
                else "evidence_or_policy_changed",
                "whole_task_gate_before": old_gate,
                "whole_task_gate_after": new_gate,
                "whole_task_gate_changed": old_gate != new_gate,
                "unchanged_gate_with_requirement_status_change": unchanged_blocked,
                "other_unsatisfied_requirements_before": [list(k) for k in other_old],
                "other_unsatisfied_requirements_after": [list(k) for k in other_new],
                "masked_by_other_unsatisfied_requirements": unchanged_blocked
                and bool(set(other_old) & set(other_new)),
            }
            changes.append(change)
            affected = _paths(after, {f"task:{task.task_id}"})
            prefix = [f"event:{event_id}", f"result_requirement:{task.task_id}:{key[0]}:{key[1]}"]
            traced = {node: prefix + path for node, path in affected.items()}
            influences.append(
                {
                    "task_id": task.task_id,
                    "requirement_kind": key[0],
                    "requirement_id": key[1],
                    "paths": traced,
                }
            )
            for node, path in traced.items():
                paths.setdefault(node, path)
    related = {r["task_id"]: r for r in report["related_tasks"]}
    for task in after.tasks.values():
        if f"task:{task.task_id}" in paths and task.task_id not in related:
            related[task.task_id] = {
                "task_id": task.task_id,
                "kind": task.kind.value,
                "state_at_cutoff": after.state[task.task_id].status,
                "authorization_related": False,
            }
    return {
        **report,
        "impact_revision": "result-requirements-v24-1",
        "result_requirement_changes": changes,
        "requirement_influence_paths": influences,
        "affected_paths": paths,
        "affected_node_ids": sorted(paths),
        "affected_order_ids": sorted(n.removeprefix("order:") for n in paths if n.startswith("order:")),
        "related_tasks": [related[k] for k in sorted(related)],
        "result_requirement_scope": "Each unfinished task requirement is compared separately on the same actual physical and work state. A new missing requirement remains affected when the whole task was already blocked by another requirement. This is a current-state evidence change, not proof of delay or exclusive causation.",
    }
