"""Controlled destination contexts for actual embedded physical units.

Projection changes applicability, never the journal, physical contents or actor
permissions. Source qualification and the output's own release remain required.
"""

from types import MethodType

from .engine import _covers
from .schema import Decision, EventKind, Scope, Slot, combine, verdict


RESTRICTIVE = {
    EventKind.HOLD,
    EventKind.VERSION_EFFECTIVE,
    EventKind.REWORK_APPROVED,
    EventKind.EVIDENCE_REVOKED,
}
QUALIFICATION_FACTS = {
    EventKind.RELEASE,
    EventKind.HOLD,
    EventKind.RESTORE,
    EventKind.REWORK_APPROVED,
    EventKind.REWORK_COMPLETED,
    EventKind.INSPECTION_PASSED,
    EventKind.ASSEMBLY_RELEASE,
    EventKind.EVIDENCE_REVOKED,
}


def descendants(engine, root_id, at, known, *, path=()):
    if root_id in path:
        return ()
    allocation = engine.source_allocation(root_id, at, known)
    if allocation is None or allocation.state not in {"installed", "awaiting_release"}:
        return ()
    rows = []
    for slot_id, child_id in allocation.assignments:
        source, slot = engine.context(allocation.assembly_id, slot_id)
        rows.append((child_id, source, slot, (*path, root_id, child_id)))
        rows.extend(descendants(engine, child_id, at, known, path=(*path, root_id)))
    return tuple(rows)


def scope_matches(
    engine,
    scope,
    part,
    source,
    origin_slot,
    destination,
    requirements,
    *,
    assembly_context="destination",
    configuration_context="destination",
):
    order = engine.orders[destination.order_id]
    assembly_id = source.assembly_id if assembly_context == "origin" else destination.assembly_id
    configuration = (
        engine.orders[source.order_id].configuration_id
        if configuration_context == "origin"
        else order.configuration_id
    )
    return all(
        (
            not scope.part_ids or part.part_id in scope.part_ids,
            not scope.batch_ids or part.batch_id in scope.batch_ids,
            not scope.order_ids or order.order_id in scope.order_ids,
            not scope.assembly_ids or assembly_id in scope.assembly_ids,
            not scope.requirement_ids or bool(scope.requirement_ids & set(requirements)),
            not scope.configuration_ids or configuration in scope.configuration_ids,
        )
    )


def _requirements(engine, policy, origin_slot):
    result = set(policy.requirement_ids) | {origin_slot.requirement_id}
    if policy.additional_use_rule_id:
        result.add(engine.use_rules[policy.additional_use_rule_id].requirement_id)
    return result


def _authorized(engine, policy, child, source, origin_slot, destination):
    authority = engine.authorities.get(policy.approved_by)
    if authority is None or "approve_projection_rule" not in authority.permissions:
        return False
    order = engine.orders[destination.order_id]
    return all(
        _covers(
            authority.scope,
            Scope(
                part_ids={child.part_id},
                batch_ids={child.batch_id} if child.batch_id else set(),
                order_ids={order.order_id},
                assembly_ids={destination.assembly_id},
                requirement_ids={requirement},
                configuration_ids={order.configuration_id},
            ),
        )
        for requirement in _requirements(engine, policy, origin_slot)
    )


def _potential_restrictions(engine, child, source, origin_slot, destination, target_slot, visible):
    source_order = engine.orders[source.order_id]
    destination_order = engine.orders[destination.order_id]
    use_ids = {origin_slot.use_rule_id} | {
        rule.rule_id
        for rule in engine.catalog.use_rules
        if child.item_id in rule.item_ids and rule.configuration_id == destination_order.configuration_id
    }
    requirements = {origin_slot.requirement_id, target_slot.requirement_id} | {
        engine.use_rules[key].requirement_id for key in use_ids
    }

    def possible(event):
        return any(
            scope_matches(
                engine,
                event.scope,
                child,
                source,
                origin_slot,
                destination,
                requirements,
                assembly_context=assembly,
                configuration_context=configuration,
            )
            for assembly in ("origin", "destination")
            for configuration in ("origin", "destination")
        )

    restored = {
        event.related_event_id
        for event in visible
        if event.kind is EventKind.RESTORE and possible(event)
    }
    source_ids = {event.event_id for event in engine.matching(visible, child, source, origin_slot)}
    relevant = []
    for event in visible:
        if (
            event.kind not in RESTRICTIVE
            or event.scope.matches(child, source, origin_slot, source_order)
            or not possible(event)
        ):
            continue
        if event.kind is EventKind.HOLD and event.event_id in restored:
            continue
        if event.kind is EventKind.VERSION_EFFECTIVE and event.rule_id not in use_ids:
            continue
        if event.kind is EventKind.EVIDENCE_REVOKED:
            original = engine._by_id.get(event.related_event_id)
            if (
                original is None
                or original.event_id not in source_ids
                or original.kind
                not in {EventKind.RELEASE, EventKind.INSPECTION_PASSED, EventKind.ASSEMBLY_RELEASE}
            ):
                continue
        relevant.append(event)
    return tuple(relevant)


def _whole_assembly_evidence(engine, event, source):
    original = (
        engine._by_id.get(event.related_event_id) if event.kind is EventKind.EVIDENCE_REVOKED else event
    )
    return bool(
        original
        and original.kind in {EventKind.ASSEMBLY_RELEASE, EventKind.INSPECTION_PASSED}
        and source.assembly_id in original.scope.assembly_ids
        and not (original.scope.part_ids or original.scope.batch_ids or original.scope.requirement_ids)
    )


def _actual_order_holds(engine, child, destination, visible):
    """Confirmed physical+order restriction; no inferred technical aliases."""
    if engine.catalog.hold_flowdown != "actual_genealogy":
        return (), set()

    def matches(event):
        scope = event.scope
        return bool(
            scope.order_ids
            and (scope.part_ids or scope.batch_ids)
            and not (scope.assembly_ids or scope.configuration_ids or scope.requirement_ids)
            and destination.order_id in scope.order_ids
            and (not scope.part_ids or child.part_id in scope.part_ids)
            and (not scope.batch_ids or child.batch_id in scope.batch_ids)
        )

    holds = [event for event in visible if event.kind is EventKind.HOLD and matches(event)]
    restored = {
        event.related_event_id for event in visible if event.kind is EventKind.RESTORE and matches(event)
    }
    # A broad physical restore may lift its referenced hold; all selectors still
    # intersect, and it never restores another hold by time or part coincidence.
    for event in visible:
        scope = event.scope
        if (
            event.kind is EventKind.RESTORE
            and not (scope.assembly_ids or scope.configuration_ids or scope.requirement_ids)
            and (not scope.order_ids or destination.order_id in scope.order_ids)
            and (not scope.part_ids or child.part_id in scope.part_ids)
            and (not scope.batch_ids or child.batch_id in scope.batch_ids)
        ):
            restored.add(event.related_event_id)
    return tuple(event for event in holds if event.event_id not in restored), {
        event.event_id for event in holds
    }


def destination_qualification(
    engine, root_id, destination, target_slot, at, known, exclude, path, *, details=None
):
    visible = engine.snapshot(at, known, exclude=exclude)
    if not engine.catalog.projection_rules and not any(
        event.kind in RESTRICTIVE
        and (
            event.scope.order_ids
            or event.scope.assembly_ids
            or event.scope.configuration_ids
            or event.scope.requirement_ids
        )
        for event in visible
    ):
        return None
    checks, additions, shared, assemblies, additional = [], {}, {}, set(), []
    for child_id, source, origin_slot, lineage in descendants(engine, root_id, at, known):
        child = engine.parts[child_id]
        detail = {
            "part_id": child_id,
            "physical_path": list(lineage),
            "origin_assembly_id": source.assembly_id,
            "origin_slot_id": origin_slot.slot_id,
            "origin_use_rule_id": origin_slot.use_rule_id,
            "destination_assembly_id": destination.assembly_id,
            "destination_order_id": destination.order_id,
            "destination_use_rule_id": target_slot.use_rule_id,
        }
        if details is not None:
            details.append(detail)
        active_holds, handled_holds = _actual_order_holds(engine, child, destination, visible)
        if handled_holds:
            detail["hold_flowdown"] = "actual_genealogy"
            detail["active_flowdown_event_ids"] = [event.event_id for event in active_holds]
            if active_holds:
                checks.append(
                    verdict(
                        Decision.DENIED,
                        "ACTUAL_GENEALOGY_ORDER_HOLD",
                        *(event.evidence_id for event in active_holds),
                    )
                )
                checks.append(
                    verdict(
                        Decision.DENIED,
                        "ACTIVE_QUALITY_HOLD",
                        *(event.evidence_id for event in active_holds),
                    )
                )
        policies = [
            policy
            for policy in engine.catalog.projection_rules
            if policy.origin_use_rule_id == origin_slot.use_rule_id
            and policy.destination_use_rule_id == target_slot.use_rule_id
            and policy.known_at <= known
            and policy.effective_at <= at
            and scope_matches(
                engine,
                policy.scope,
                child,
                source,
                origin_slot,
                destination,
                _requirements(engine, policy, origin_slot),
            )
        ]
        if not policies:
            relevant = tuple(
                event
                for event in _potential_restrictions(
                    engine, child, source, origin_slot, destination, target_slot, visible
                )
                if event.event_id not in handled_holds
            )
            detail.update(
                status="missing_rule"
                if relevant
                else "actual_genealogy_hold"
                if active_holds
                else "no_destination_restriction",
                policy_ids=[],
                relevant_event_ids=[event.event_id for event in relevant],
            )
            if relevant:
                checks.append(
                    verdict(
                        Decision.UNKNOWN,
                        "EMBEDDED_SCOPE_PROJECTION_MISSING",
                        *(event.evidence_id for event in relevant),
                    )
                )
            continue
        latest = max((policy.effective_at, policy.known_at) for policy in policies)
        active = [policy for policy in policies if (policy.effective_at, policy.known_at) == latest]
        detail["policy_ids"] = [policy.rule_id for policy in active]
        semantics = {
            (
                policy.mode,
                frozenset(_requirements(engine, policy, origin_slot)),
                policy.assembly_context,
                policy.configuration_context,
                policy.additional_use_rule_id,
            )
            for policy in active
        }
        if len(semantics) != 1:
            detail["status"] = "conflicting_rules"
            checks.append(
                verdict(
                    Decision.UNKNOWN,
                    "EMBEDDED_PROJECTION_POLICIES_CONFLICT",
                    *(policy.evidence_id for policy in active),
                )
            )
            continue
        if not all(
            _authorized(engine, policy, child, source, origin_slot, destination) for policy in active
        ):
            detail["status"] = "rule_not_authorized"
            checks.append(
                verdict(
                    Decision.UNKNOWN,
                    "EMBEDDED_PROJECTION_NOT_AUTHORIZED",
                    *(policy.evidence_id for policy in active),
                )
            )
            continue
        policy = active[0]
        detail.update(
            status="controlled_application",
            mode=policy.mode,
            assembly_context=policy.assembly_context,
            configuration_context=policy.configuration_context,
            requirement_ids=sorted(_requirements(engine, policy, origin_slot)),
            additional_use_rule_id=policy.additional_use_rule_id,
        )
        checks.append(
            verdict(
                Decision.ALLOWED,
                "EMBEDDED_SCOPE_DIRECT_ONLY"
                if policy.mode == "direct_only"
                else "EMBEDDED_SCOPE_PROPAGATED",
                *(row.evidence_id for row in active),
            )
        )
        if policy.mode == "direct_only":
            continue
        applicable = tuple(
            event
            for event in visible
            if scope_matches(
                engine,
                event.scope,
                child,
                source,
                origin_slot,
                destination,
                _requirements(engine, policy, origin_slot),
                assembly_context=policy.assembly_context,
                configuration_context=policy.configuration_context,
            )
        )
        detail["applicable_event_ids"] = [event.event_id for event in applicable]
        extras = tuple(
            event
            for event in applicable
            if event.kind in QUALIFICATION_FACTS
            and (
                event.kind is not EventKind.RELEASE
                or origin_slot.requirement_id in event.scope.requirement_ids
            )
        )
        key = child_id, source.assembly_id, origin_slot.slot_id
        additions.setdefault(key, []).extend(extras)
        assemblies.add(source.assembly_id)
        shared.setdefault(source.assembly_id, []).extend(
            event for event in extras if _whole_assembly_evidence(engine, event, source)
        )
        destination_rework = [
            event
            for event in applicable
            if event.kind is EventKind.REWORK_APPROVED
            and not event.scope.matches(child, source, origin_slot, engine.orders[source.order_id])
        ]
        if destination_rework:
            stamp = max((event.effective_at, event.occurred_at) for event in destination_rework)
            current = [
                event for event in destination_rework if (event.effective_at, event.occurred_at) == stamp
            ]
            if len(current) != 1:
                checks.append(
                    verdict(
                        Decision.UNKNOWN,
                        "EMBEDDED_DESTINATION_REWORK_CONFLICT",
                        *(event.evidence_id for event in current),
                    )
                )
            else:
                # A later approval in the source order cannot discharge a
                # destination-specific route merely by winning a timestamp sort.
                checks.append(
                    engine._qualify_context(
                        child_id,
                        source,
                        origin_slot,
                        at,
                        known,
                        exclude=exclude,
                        _lineage_path=path | {root_id},
                        _check_projection=False,
                        _matched_override=tuple(
                            dict.fromkeys(
                                (*engine.matching(visible, child, source, origin_slot), *extras)
                            )
                        ),
                        _required_rework_id=current[0].event_id,
                    )
                )
        policies_for_version = [
            event
            for event in applicable
            if event.kind is EventKind.VERSION_EFFECTIVE
            and event.rule_id == origin_slot.use_rule_id
            and not event.scope.matches(child, source, origin_slot, engine.orders[source.order_id])
        ]
        if policies_for_version:
            stamp = max((event.effective_at, event.occurred_at) for event in policies_for_version)
            current = [
                event
                for event in policies_for_version
                if (event.effective_at, event.occurred_at) == stamp
            ]
            if len({event.permitted_versions for event in current}) != 1:
                checks.append(
                    verdict(
                        Decision.UNKNOWN,
                        "EMBEDDED_DESTINATION_VERSIONS_CONFLICT",
                        *(event.evidence_id for event in current),
                    )
                )
            else:
                allowed = child.version in current[0].permitted_versions
                checks.append(
                    verdict(
                        Decision.ALLOWED if allowed else Decision.DENIED,
                        "EMBEDDED_DESTINATION_VERSION_PERMITTED"
                        if allowed
                        else "EMBEDDED_DESTINATION_VERSION_NOT_PERMITTED",
                        *(event.evidence_id for event in current),
                    )
                )
        if policy.additional_use_rule_id:
            use = engine.use_rules[policy.additional_use_rule_id]
            slot = Slot(origin_slot.slot_id, use.requirement_id, use.rule_id)
            extra_facts = tuple(
                event
                for event in visible
                if scope_matches(
                    engine,
                    event.scope,
                    child,
                    source,
                    origin_slot,
                    destination,
                    {use.requirement_id},
                    assembly_context=policy.assembly_context,
                    configuration_context=policy.configuration_context,
                )
            )
            additional.append(
                engine._qualify_context(
                    child_id,
                    destination,
                    slot,
                    at,
                    known,
                    exclude=exclude,
                    _lineage_path=path | {root_id},
                    _check_projection=False,
                    _matched_override=extra_facts,
                )
            )
    if assemblies:
        view = engine.fork()
        base_matching = view.matching

        def matching(self, events, part, assembly, slot):
            actual = tuple(events)
            visible_ids = {event.event_id for event in actual}
            extra = (
                *additions.get((part.part_id, assembly.assembly_id, slot.slot_id), ()),
                *shared.get(assembly.assembly_id, ()),
            )
            return tuple(
                dict.fromkeys(
                    (
                        *base_matching(actual, part, assembly, slot),
                        *(event for event in extra if event.event_id in visible_ids),
                    )
                )
            )

        view.matching = MethodType(matching, view)
        view._projection_overlay = True
        ledger = engine._lineage_ledger.clone(view)
        for assembly_id in sorted(assemblies):
            checks.append(
                ledger.readiness(assembly_id, at, known, exclude=exclude, _lineage_path=path | {root_id})
            )
    checks.extend(additional)
    return combine(checks) if checks else None
