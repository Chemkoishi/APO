"""Conditional compatibility options, explicitly separate from qualified stock.

Only a missing current leaf-part release may be relaxed for this heuristic,
and only when an already declared approved release method exists. No event,
legal action or exact packing certificate is created from these options.
"""

import itertools

from quality_recovery.evidence import rule_valid
from quality_recovery.ledger import AllocationError
from quality_recovery.schema import EventKind
from quality_recovery.scheduling_schema import TaskKind

RELAXABLE_CODES = {
    "VERSION_PERMITTED",
    "CURRENT_RELEASE_PRESENT",
    "CURRENT_RELEASE_MISSING",
    "COMBINATION_PERMITTED",
}


def conditional_pools(env, *, max_options=512):
    pools, total = {}, 0
    owners = {
        part: (identity, slot, allocation)
        for identity, allocation in env.ledger.allocations.items()
        for slot, part in allocation.assignments
    }
    bindings = env.ledger.order_bindings
    now = env.current_time
    visible_ids = {event.event_id for event in env.engine.snapshot(now)}

    def method_declared(part, assembly, slot, at):
        for rule in env.engine.evidence_rules.values():
            task = env.tasks.get(rule.task_id)
            if (
                rule.event_kind is EventKind.RELEASE
                and rule_valid(env.engine, rule, at, now)
                and part.version in rule.permitted_versions
                and rule.basis == "work_completion"
                and task
                and rule.scope.matches(part, assembly, slot, env.engine.orders[assembly.order_id])
                and task.kind is TaskKind.INSPECTION
                and rule.rule_id in task.evidence_rule_ids
                and part.part_id
                in (
                    {task.part_id, task.replacement_part_id}
                    | {row.part_id for row in task.quality_needs}
                )
                and (not task.authorization_event_id or task.authorization_event_id in visible_ids)
                and (not rule.operation_ids or task.operation_id in rule.operation_ids)
                and (task.route_revision_id is None or task.operation_id in rule.operation_ids)
            ):
                return True
        return False

    def potentially_compatible(part, assembly, slot, at):
        if part.part_id in env.ledger.quarantined_parts:
            return False
        owner = owners.get(part.part_id)
        if owner and owner[0] != assembly.assembly_id:
            identity, prior_slot, allocation = owner
            if allocation.frozen or allocation.state != "reserved":
                return False
            prior_assembly, previous_slot = env.engine.context(identity, prior_slot)
            if not env.engine.actor_allowed(
                env.planner_actor, "reallocate", part, prior_assembly, previous_slot
            ):
                return False
        source_order = env.engine.assemblies[owner[0]].order_id if owner else bindings.get(part.part_id)
        if source_order is None and not part.shared_pool:
            return False
        permission = "reallocate" if assembly.assembly_id in env.ledger.allocations else "allocate"
        if not env.engine.actor_allowed(env.planner_actor, permission, part, assembly, slot):
            return False
        try:
            env.ledger._require_transfer(part.part_id, source_order, assembly, slot, now, now)
        except AllocationError:
            return False
        verdict = env.engine.qualify(
            part.part_id, assembly.assembly_id, slot.slot_id, at, knowledge_time=now
        )
        if verdict.allowed:
            return True
        return (
            part.structure_kind == "leaf"
            and {row.code for row in verdict.reasons} <= RELAXABLE_CODES
            and method_declared(part, assembly, slot, at)
        )

    for key, task in env.tasks.items():
        if task.kind is not TaskKind.ASSEMBLY or env.state[key].status not in {"pending", "paused"}:
            continue
        prior = env.ledger.allocations.get(task.assembly_id)
        if prior and (prior.frozen or prior.state != "reserved"):
            continue
        assembly = env.engine.assemblies[task.assembly_id]
        policy = env.engine.combination_rules.get(assembly.combination_rule_id)
        if policy is None:
            continue
        start = max(now, task.release_time)
        end = start + env.state[key].remaining
        checkpoints = {start, end} | {
            event.effective_at
            for event in env.engine.events
            if event.known_at <= now and event.occurred_at <= now and start <= event.effective_at <= end
        }
        checkpoints.update(at for at in env.engine.known_policy_boundaries(now) if start <= at <= end)
        candidates = [
            tuple(
                part.part_id
                for part in env.scenario.catalog.parts
                if part.item_id in env.engine.use_rules[slot.use_rule_id].item_ids
                and potentially_compatible(part, assembly, slot, start)
            )
            for slot in assembly.slots
        ]
        rows = (
            sorted(policy.part_combinations)
            if policy.part_combinations is not None
            else itertools.product(*candidates)
        )
        results = []
        for parts in rows:
            total += 1
            if total > max_options:
                return {"complete": False, "reason": "conditional_option_budget", "pools": {}}
            if any(part not in candidates[index] for index, part in enumerate(parts)):
                continue
            mapping = dict(zip((slot.slot_id for slot in assembly.slots), parts))
            verdicts = [
                env.engine.check_combination(assembly.assembly_id, mapping, at, knowledge_time=now)
                for at in checkpoints
            ]
            if all(
                verdict.allowed or {row.code for row in verdict.reasons} <= RELAXABLE_CODES
                for verdict in verdicts
            ):
                results.append(frozenset(parts))
        if results:
            pools[key] = tuple(results)
    return {
        "complete": True,
        "reason": None,
        "pools": pools,
        "scope": "Conditional compatibility under a future signed release from an already declared approved method; not currently qualified inventory, an approval, a predicted outcome or an exact capacity certificate.",
    }


def conditional_exposure(action, pools):
    chosen = {part for _, part in action.assignments}
    emptied, fraction = 0, 0.0
    for key, kits in pools.items():
        if key == action.task_id:
            continue
        survivors = sum(not chosen & kit for kit in kits)
        emptied += survivors == 0
        fraction += (len(kits) - survivors) / len(kits)
    return emptied, fraction
