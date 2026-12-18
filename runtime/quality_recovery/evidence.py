"""Controlled inspection claims and semantic delivery requirements.

Rules describe what a task can attest; completion and signed results remain
external observations. Certificate IDs are never used as inspection capability.
"""

from .schema import EventKind, Scope, time_value


POSITIVE_KINDS = {
    EventKind.RELEASE,
    EventKind.INSPECTION_PASSED,
    EventKind.ASSEMBLY_RELEASE,
    EventKind.FINAL_ACCEPTANCE,
    EventKind.RETURN_TO_STOCK,
}


def validate_catalog_evidence(catalog):
    if catalog.evidence_mode not in {"legacy_synthetic", "controlled"}:
        raise ValueError("Evidence mode must explicitly select controlled or legacy_synthetic.")
    if catalog.evidence_mode == "legacy_synthetic" and (
        catalog.evidence_rules or catalog.acceptance_rules or catalog.task_result_rules
    ):
        raise ValueError("Controlled evidence declarations cannot silently use legacy semantics.")
    authorities = {row.actor_id for row in catalog.authorities}
    parts, orders = {row.part_id for row in catalog.parts}, {row.order_id for row in catalog.orders}
    assemblies = {row.assembly_id: row for row in catalog.assemblies}
    requirements = {row.requirement_id for row in catalog.use_rules}

    def identity(rows, key):
        ids = [getattr(row, key) for row in rows]
        if any(not key for key in ids) or len(ids) != len(set(ids)):
            raise ValueError("Empty or duplicate controlled evidence identity.")

    identity(catalog.evidence_rules, "rule_id")
    identity(catalog.acceptance_rules, "policy_id")
    identity(catalog.task_result_rules, "policy_id")
    for row in (*catalog.evidence_rules, *catalog.acceptance_rules, *catalog.task_result_rules):
        if row.approved_by not in authorities or not row.evidence_id:
            raise ValueError("Evidence and acceptance rules require an authority and controlled basis.")
        for field in ("known_at", "effective_at"):
            time_value(getattr(row, field), field)
        if row.valid_until is not None:
            time_value(row.valid_until, "valid_until")
            if row.valid_until <= row.effective_at:
                raise ValueError("Evidence policy expires before effectivity.")
    for row in catalog.evidence_rules:
        if (
            row.event_kind not in POSITIVE_KINDS
            or not isinstance(row.scope, Scope)
            or not row.scope.bounded
        ):
            raise ValueError("Evidence rules must bound a positive inspection claim.")
        if row.basis not in {"prior_record", "work_completion"} or (row.task_id is None) != (
            row.basis == "prior_record"
        ):
            raise ValueError(
                "Evidence basis must explicitly distinguish epoch stock from performed inspection."
            )
        if (
            row.event_kind in {EventKind.RELEASE, EventKind.INSPECTION_PASSED, EventKind.RETURN_TO_STOCK}
            and not row.permitted_versions
        ):
            raise ValueError("Versioned inspection claims require explicit versions.")
        if row.event_kind is EventKind.RELEASE and not row.scope.requirement_ids:
            raise ValueError("Release capability must explicitly name its qualification requirements.")
        if (
            not row.scope.part_ids <= parts
            or not row.scope.order_ids <= orders
            or not row.scope.assembly_ids <= assemblies.keys()
            or not row.scope.requirement_ids <= requirements
            or not row.scope.batch_ids <= {part.batch_id for part in catalog.parts if part.batch_id}
            or not row.scope.configuration_ids <= {order.configuration_id for order in catalog.orders}
        ):
            raise ValueError("Evidence rule scope refers to unknown identities.")
    rules = {row.rule_id: row for row in catalog.evidence_rules}
    families = {}
    for row in catalog.task_result_rules:
        if (
            not row.requirement_id
            or not row.task_id
            or row.event_kind not in POSITIVE_KINDS
            or not isinstance(row.scope, Scope)
            or not row.scope.bounded
            or not row.evidence_rule_ids
            or not row.evidence_rule_ids <= rules.keys()
            or any(
                rules[key].basis != "work_completion"
                or rules[key].event_kind is not row.event_kind
                or not _covers(rules[key].scope, row.scope)
                for key in row.evidence_rule_ids
            )
        ):
            raise ValueError(
                "Task result requirement must name controlled work methods covering its complete claim."
            )
        if (
            not row.scope.part_ids <= parts
            or not row.scope.order_ids <= orders
            or not row.scope.assembly_ids <= assemblies.keys()
            or not row.scope.requirement_ids <= requirements
            or not row.scope.batch_ids <= {part.batch_id for part in catalog.parts if part.batch_id}
            or not row.scope.configuration_ids <= {order.configuration_id for order in catalog.orders}
        ):
            raise ValueError("Task result requirement refers to unknown scope identities.")
        family = row.task_id, row.requirement_id
        obligation = row.event_kind, row.scope
        if family in families and families[family] != obligation:
            raise ValueError("A method revision cannot narrow or replace the mandatory result claim.")
        families[family] = obligation
    for row in catalog.acceptance_rules:
        if (
            not row.requirement_id
            or row.order_id not in orders
            or not row.evidence_rule_ids
            or not row.assembly_ids <= assemblies.keys()
            or any(assemblies[key].order_id != row.order_id for key in row.assembly_ids)
            or not row.evidence_rule_ids <= rules.keys()
            or any(
                rules[key].event_kind is not EventKind.FINAL_ACCEPTANCE for key in row.evidence_rule_ids
            )
        ):
            raise ValueError(
                "Acceptance requirement must bind its order, assemblies and final-inspection capabilities."
            )


def validate_scenario_evidence(scenario):
    controlled = scenario.catalog.evidence_mode == "controlled"
    rules = {row.rule_id: row for row in scenario.catalog.evidence_rules}
    from .route_revisions import variants

    all_tasks = variants(scenario)
    tasks = {row.task_id: row for row in scenario.tasks}
    union_predecessors = {key: set(task.predecessors) for key, task in tasks.items()}
    for task in all_tasks:
        union_predecessors[task.task_id].update(task.predecessors)
    for policy in scenario.catalog.task_result_rules:
        if policy.task_id not in tasks:
            raise ValueError("Task result policy must identify an existing consumer task.")
        seen, pending = set(), list(union_predecessors[policy.task_id])
        while pending:
            identity = pending.pop()
            if identity not in seen:
                seen.add(identity)
                pending.extend(union_predecessors[identity])
        if any(rules[key].task_id not in seen for key in policy.evidence_rule_ids):
            raise ValueError("A replacement result method must remain predecessor inspection work.")
    for rule in rules.values():
        if rule.task_id is not None and (
            rule.task_id not in tasks or tasks[rule.task_id].kind.value != "inspection"
        ):
            raise ValueError(
                "Evidence rule must identify its inspection task; the executed version separately selects its capabilities."
            )
    for task in all_tasks:
        if (
            len(task.evidence_rule_ids) != len(set(task.evidence_rule_ids))
            or not set(task.evidence_rule_ids) <= rules.keys()
        ):
            raise ValueError("Task evidence rules must be unique and declared.")
        if any(rules[key].task_id != task.task_id for key in task.evidence_rule_ids):
            raise ValueError("An inspection cannot borrow another task's evidence capability.")
        if controlled and task.kind.value == "inspection" and not task.evidence_rule_ids:
            raise ValueError("Controlled inspection requires an explicit result capability.")
        required = task.required_result_rule_ids
        if len(required) != len(set(required)) or not set(required) <= rules.keys():
            raise ValueError("Required result capabilities must be unique and declared.")
        seen, pending = set(), list(task.predecessors)
        while pending:
            identity = pending.pop()
            if identity not in seen:
                seen.add(identity)
                pending.extend(tasks[identity].predecessors)
        if any(
            rules[key].basis != "work_completion" or rules[key].task_id not in seen for key in required
        ):
            raise ValueError(
                "Required results must come from a declared predecessor inspection, not stock or self-certification."
            )
        families = {
            row.requirement_id
            for row in scenario.catalog.task_result_rules
            if row.task_id == task.task_id
        }
        if (
            len(task.required_result_requirement_ids) != len(set(task.required_result_requirement_ids))
            or not set(task.required_result_requirement_ids) <= families
        ):
            raise ValueError(
                "Task result requirement families must be unique and declared for this task."
            )
    for delivery in scenario.deliveries:
        families = {
            row.requirement_id
            for row in scenario.catalog.acceptance_rules
            if row.order_id == delivery.order_id
        }
        if (
            len(delivery.acceptance_requirement_ids) != len(set(delivery.acceptance_requirement_ids))
            or not set(delivery.acceptance_requirement_ids) <= families
        ):
            raise ValueError("Delivery refers to an unknown or repeated acceptance requirement.")
        if controlled and (not delivery.acceptance_requirement_ids or delivery.acceptance_event_ids):
            raise ValueError(
                "Controlled delivery requires semantic requirements, not preassigned certificate IDs."
            )
        if not controlled and delivery.acceptance_requirement_ids:
            raise ValueError("Semantic acceptance requires controlled evidence mode.")


def _covers(grant, requested):
    from .engine import _covers as covers

    return covers(grant, requested)


def rule_valid(engine, rule, at, known):
    actor = engine.authorities.get(rule.approved_by)
    return bool(
        rule.known_at <= known
        and rule.effective_at <= at
        and (rule.valid_until is None or at < rule.valid_until)
        and actor
        and "approve_evidence_rule" in actor.permissions
        and _covers(actor.scope, rule.scope)
    )


def evidence_error(engine, event, *, check_work=True, check_time=True):
    if engine.catalog.evidence_mode != "controlled" or event.kind not in POSITIVE_KINDS:
        return None
    rule = engine.evidence_rules.get(event.evidence_rule_id)
    if rule is None:
        return "EVIDENCE_CAPABILITY_MISSING"
    if rule.event_kind is not event.kind or not _covers(rule.scope, event.scope):
        return "EVIDENCE_CLAIM_OUTSIDE_CAPABILITY"
    if event.part_version is not None and event.part_version not in rule.permitted_versions:
        return "EVIDENCE_VERSION_OUTSIDE_CAPABILITY"
    if rule.basis == "prior_record":
        if (
            any(getattr(event, name) != 0 for name in ("occurred_at", "known_at", "effective_at"))
            or event.work_task_id is not None
        ):
            return "EVIDENCE_PRIOR_BASIS_INVALID"
        work_at = 0.0
    else:
        if event.work_task_id != rule.task_id or event.work_completed_at is None:
            return "EVIDENCE_WORK_BINDING_MISSING"
        work_at = event.work_completed_at
        if check_work:
            if engine._verified_work.get(rule.task_id) != work_at:
                return "EVIDENCE_WORK_NOT_VERIFIED"
            task = engine._work_tasks.get(rule.task_id)
            if (
                task is None
                or event.evidence_rule_id not in task.evidence_rule_ids
                or task.kind.value != "inspection"
            ):
                return "EVIDENCE_TASK_NOT_COVERED"
            if (
                rule.operation_ids
                and task.operation_id not in rule.operation_ids
                or task.route_revision_id is not None
                and task.operation_id not in rule.operation_ids
            ):
                return "EVIDENCE_METHOD_NOT_COVERED"
            if event.kind is EventKind.INSPECTION_PASSED and event.inspection_id != task.inspection_id:
                return "EVIDENCE_INSPECTION_PROJECT_MISMATCH"
            if (
                event.related_event_id is not None
                and event.kind
                in {EventKind.RELEASE, EventKind.INSPECTION_PASSED, EventKind.ASSEMBLY_RELEASE}
                and event.related_event_id != task.authorization_event_id
            ):
                return "EVIDENCE_WORK_AUTHORIZATION_MISMATCH"
            if not work_scope_allowed(engine, task, event, work_at):
                return "EVIDENCE_EXCEEDS_PERFORMED_WORK"
    if check_time and not rule_valid(engine, rule, work_at, min(work_at, event.known_at)):
        return "EVIDENCE_CAPABILITY_NOT_EFFECTIVE_OR_AUTHORIZED"
    return None


def work_scope_allowed(engine, task, event, at):
    scope = event.scope
    if (
        event.kind is EventKind.FINAL_ACCEPTANCE
        and scope.order_ids
        and not (scope.assembly_ids or scope.part_ids or scope.batch_ids or scope.requirement_ids)
        and (
            task.assembly_id is not None
            or task.part_id is not None
            or task.replacement_part_id is not None
            or task.quality_needs
        )
    ):
        # A whole-order claim needs an explicitly order-level inspection task;
        # an assembly-specific task cannot acquire all sibling targets merely
        # by dropping its physical selector from the certificate.
        return False
    roots = {part for part in (task.part_id, task.replacement_part_id) if part}
    roots.update(need.part_id for need in task.quality_needs)
    if task.assembly_id:
        roots.update(
            row.part_id
            for row in engine.catalog.assembly_outputs
            if row.assembly_id == task.assembly_id
            and engine.output_policy_allowed(row, at, event.known_at)
        )
        allocation = (
            engine._lineage_ledger.allocations_at(at).get(task.assembly_id)
            if engine._lineage_ledger
            else None
        )
        if allocation:
            roots.update(part for _, part in allocation.assignments)
    physical = {part for root in roots for part in engine.physical_units(root, at, event.known_at)}
    return not (
        scope.part_ids
        and not scope.part_ids <= physical
        or scope.batch_ids
        and not scope.batch_ids <= {engine.parts[part].batch_id for part in physical}
        or scope.assembly_ids
        and not scope.assembly_ids <= {task.assembly_id}
        or scope.order_ids
        and not scope.order_ids <= {task.order_id}
    )


def task_evidence_ready(env, task):
    if env.engine.catalog.evidence_mode != "controlled":
        return True
    if task.kind.value == "inspection" and not task.evidence_rule_ids:
        return False
    if any(
        (env.engine.evidence_rules[key].operation_ids or task.route_revision_id is not None)
        and task.operation_id not in env.engine.evidence_rules[key].operation_ids
        for key in task.evidence_rule_ids
    ):
        return False
    runtime = env.state[task.task_id]
    left = runtime.remaining - (
        env.current_time - runtime.segment_start if runtime.segment_start is not None else 0.0
    )
    end = env.current_time + max(0.0, left)
    return all(
        rule_valid(env.engine, env.engine.evidence_rules[key], env.current_time, env.current_time)
        and (
            env.engine.evidence_rules[key].valid_until is None
            or end < env.engine.evidence_rules[key].valid_until
        )
        for key in task.evidence_rule_ids
    )


def required_results(engine, task, at, known=None):
    """Fresh, signed results from prior work; completion alone cannot clear a gate."""
    if not (task.required_result_rule_ids or task.required_result_requirement_ids):
        return []
    known = at if known is None else known
    visible = engine.snapshot(at, known)
    revocations = [event for event in visible if event.kind is EventKind.EVIDENCE_REVOKED]
    rows = []
    for key in task.required_result_rule_ids:
        rule = engine.evidence_rules[key]
        rows.append(
            {"rule_id": key, **_result_check(engine, {key}, rule.scope, visible, revocations, at, known)}
        )
    for family in task.required_result_requirement_ids:
        policies = [
            row
            for row in engine.catalog.task_result_rules
            if row.task_id == task.task_id
            and row.requirement_id == family
            and row.known_at <= known
            and row.effective_at <= at
        ]
        base = {"requirement_id": family, "allowed": False, "evidence_ids": []}
        if not policies:
            rows.append({**base, "reason": "RESULT_POLICY_NOT_KNOWN_OR_EFFECTIVE"})
            continue
        stamp = max((row.effective_at, row.known_at) for row in policies)
        current = [row for row in policies if (row.effective_at, row.known_at) == stamp]
        base["policy_ids"] = sorted(row.policy_id for row in current)
        if len({(row.evidence_rule_ids, row.valid_until) for row in current}) != 1:
            rows.append({**base, "reason": "RESULT_POLICIES_CONFLICT"})
            continue
        policy = current[0]
        authorized = all(
            (actor := engine.authorities.get(row.approved_by))
            and "approve_task_result_rule" in actor.permissions
            and _covers(actor.scope, row.scope)
            for row in current
        )
        if not authorized or policy.valid_until is not None and at >= policy.valid_until:
            rows.append({**base, "reason": "RESULT_POLICY_EXPIRED_OR_UNAUTHORIZED"})
            continue
        rows.append(
            {
                **base,
                **_result_check(
                    engine, policy.evidence_rule_ids, policy.scope, visible, revocations, at, known
                ),
            }
        )
    return rows


def _result_check(engine, capabilities, scope, visible, revocations, at, known):
    subjects = set(scope.part_ids)
    if scope.batch_ids:
        subjects.update(
            part.part_id
            for part in engine.catalog.parts
            if part.batch_id in scope.batch_ids
            and (not scope.part_ids or part.part_id in scope.part_ids)
        )
    allocations = engine._lineage_ledger.allocations_at(at, known) if engine._lineage_ledger else {}
    assembly_ids = scope.assembly_ids
    if not (scope.part_ids or scope.batch_ids or assembly_ids):
        assembly_ids = {
            row.assembly_id
            for row in engine.catalog.assemblies
            if (not scope.order_ids or row.order_id in scope.order_ids)
            and (
                not scope.configuration_ids
                or engine.orders[row.order_id].configuration_id in scope.configuration_ids
            )
        }
    if not (scope.part_ids or scope.batch_ids):
        for aid in assembly_ids:
            if aid in allocations:
                subjects.update(part for _, part in allocations[aid].assignments)
    changes = [engine.physical_change_time(part, at, known) for part in subjects]
    if not (scope.part_ids or scope.batch_ids):
        for aid in assembly_ids:
            allocation = allocations.get(aid)
            changes.append(allocation.installed_at if allocation else None)
            if allocation and allocation.replaced_at is not None:
                changes.append(allocation.replaced_at)
    fresh = max((value for value in changes if value is not None), default=0.0)
    candidates = [
        event
        for event in visible
        if event.evidence_rule_id in capabilities
        and _covers(event.scope, scope)
        and engine.evidence_time(event) >= fresh
        and evidence_error(engine, event) is None
        and (
            scope == engine.evidence_rules[event.evidence_rule_id].scope
            or result_claim_applies(engine, event, scope, at, known)
        )
        and not result_revoked(engine, event, revocations, at, known, scope)
    ]
    physical_known = all(engine.parts[part].structure_kind != "unknown" for part in subjects)
    selectors_coherent = not scope.batch_ids or all(
        engine.parts[part].batch_id in scope.batch_ids for part in scope.part_ids
    )
    allowed = (
        bool(candidates)
        and physical_known
        and selectors_coherent
        and all(value is not None for value in changes)
    )
    return {
        "allowed": allowed,
        "fresh_since": fresh,
        "evidence_ids": sorted(event.evidence_id for event in candidates) if allowed else [],
        "reason": "CURRENT_SIGNED_RESULT_PRESENT" if allowed else "CURRENT_SIGNED_RESULT_MISSING",
    }


def _scope_intersects(scope, frame):
    return all(
        not getattr(scope, name) or bool(getattr(scope, name) & getattr(frame, name))
        for name in Scope.__dataclass_fields__
    )


def _result_frames(engine, event, at, known):
    """The physical subjects and contexts actually included in this inspection."""
    task = engine._work_tasks[event.work_task_id]
    allocations = engine._lineage_ledger.allocations_at(at, known) if engine._lineage_ledger else {}
    order_id = task.order_id or (
        engine.assemblies[task.assembly_id].order_id if task.assembly_id else None
    )
    order = engine.orders.get(order_id)
    frames = []

    def add(part_id, assemblies, requirements, path=frozenset()):
        if part_id in path:
            return
        part = engine.parts[part_id]
        frames.append(
            Scope(
                part_ids={part_id},
                batch_ids={part.batch_id} if part.batch_id else (),
                assembly_ids=assemblies,
                requirement_ids=requirements,
                order_ids={order_id} if order_id else (),
                configuration_ids={order.configuration_id} if order else (),
            )
        )
        allocation = engine.source_allocation(part_id, at, known)
        if allocation is not None and allocation.installed_at is not None:
            source = engine.assemblies[allocation.assembly_id]
            for slot_id, child in allocation.assignments:
                slot = next(row for row in source.slots if row.slot_id == slot_id)
                add(child, assemblies | {source.assembly_id}, {slot.requirement_id}, path | {part_id})

    assembly_ids = {task.assembly_id} if task.assembly_id else set()
    for part in {value for value in (task.part_id, task.replacement_part_id) if value}:
        add(part, assembly_ids, set(event.scope.requirement_ids))
    for need in task.quality_needs:
        _, slot = engine.context(need.assembly_id, need.slot_id)
        add(need.part_id, {need.assembly_id}, {slot.requirement_id})
    targets = assembly_ids or (
        {row.assembly_id for row in engine.catalog.assemblies if row.order_id == order_id}
        if not frames
        else set()
    )
    for aid in targets:
        allocation = allocations.get(aid)
        if allocation is not None and allocation.installed_at is not None:
            assembly = engine.assemblies[aid]
            for slot_id, part in allocation.assignments:
                slot = next(row for row in assembly.slots if row.slot_id == slot_id)
                add(part, {aid}, {slot.requirement_id})
        for output in engine.catalog.assembly_outputs:
            if output.assembly_id == aid and engine.output_policy_allowed(output, at, known):
                add(output.part_id, {aid}, set(event.scope.requirement_ids))
    if not frames:
        frames.append(
            Scope(
                assembly_ids=assembly_ids,
                order_ids={order_id} if order_id else (),
                configuration_ids={order.configuration_id} if order else (),
            )
        )

    # A narrow signed claim does not acquire sibling physical units merely
    # because its inspection task also worked on them.
    return [frame for frame in frames if _scope_intersects(event.scope, frame)]


def result_claim_applies(engine, event, requested, at, known):
    """A broad assembly capability covers its actual members, not arbitrary IDs."""
    frames = [
        frame
        for frame in _result_frames(engine, event, at, known)
        if _scope_intersects(requested, frame)
    ]
    return bool(frames) and all(
        all(
            any(identity in getattr(frame, name) for frame in frames)
            for identity in getattr(requested, name)
        )
        for name in Scope.__dataclass_fields__
    )


def result_revoked(engine, event, revocations, at, known, requested):
    """Intersect a withdrawal with the performed claim and required subclaim.

    Source inspection results and destination use qualifications are separate.
    Physical membership and slot requirements stay together in each frame.
    """
    related = [
        row
        for row in revocations
        if row.kind is EventKind.EVIDENCE_REVOKED and row.related_event_id == event.event_id
    ]
    if not related:
        return False
    covered = [
        frame
        for frame in _result_frames(engine, event, at, known)
        if _scope_intersects(requested, frame)
    ]
    return any(_scope_intersects(row.scope, frame) for row in related for frame in covered)


def _target(engine, delivery, assembly_id, at):
    assembly_ids = {assembly_id} if assembly_id else set(delivery.assembly_ids)
    parts, requirements = set(), set()
    allocations = engine._lineage_ledger.allocations_at(at) if engine._lineage_ledger else {}
    for identity in assembly_ids:
        allocation = allocations.get(identity)
        if allocation:
            for slot_id, root in allocation.assignments:
                parts.update(engine.physical_units(root, at))
                requirements.add(engine.context(identity, slot_id)[1].requirement_id)
                from .projection import descendants

                requirements.update(
                    slot.requirement_id for _, _, slot, _ in descendants(engine, root, at, at)
                )
    return assembly_ids, parts, requirements


def _fresh_at(engine, delivery, assembly_id, at):
    assemblies, parts, _ = _target(engine, delivery, assembly_id, at)
    allocations = engine._lineage_ledger.allocations_at(at) if engine._lineage_ledger else {}
    stamps = [0.0]
    for identity in assemblies:
        allocation = allocations.get(identity)
        if allocation:
            stamps.extend((allocation.installed_at or 0.0, allocation.replaced_at or 0.0))
    stamps.extend(engine.physical_change_time(part, at) or 0.0 for part in parts)
    ancestors, pending = set(delivery.terminal_tasks), list(delivery.terminal_tasks)
    while pending:
        task = engine._work_tasks.get(pending.pop())
        for predecessor in task.predecessors if task else ():
            if predecessor not in ancestors:
                ancestors.add(predecessor)
                pending.append(predecessor)
    for tid, finished in engine._verified_work.items():
        task = engine._work_tasks.get(tid)
        if (
            finished <= at
            and task
            and task.kind.value in {"production", "rework", "assembly", "replacement"}
            and (
                task.assembly_id in assemblies
                or task.part_id in parts
                or task.replacement_part_id in parts
                or not delivery.assembly_ids
                and tid in ancestors
            )
        ):
            stamps.append(finished)
    return max(stamps)


def _revoked_for(engine, event, delivery, assembly_id, at):
    if engine.catalog.evidence_mode == "controlled" and event.work_task_id in engine._work_tasks:
        requested = Scope(
            order_ids={delivery.order_id},
            assembly_ids={assembly_id} if assembly_id else set(delivery.assembly_ids),
        )
        return result_revoked(engine, event, engine.snapshot(at), at, at, requested)
    assemblies, parts, requirements = _target(engine, delivery, assembly_id, at)
    order = engine.orders[delivery.order_id]
    batches = {engine.parts[part].batch_id for part in parts}
    for revocation in engine.snapshot(at):
        scope = revocation.scope
        if (
            revocation.kind is not EventKind.EVIDENCE_REVOKED
            or revocation.related_event_id != event.event_id
        ):
            continue
        if all(
            (
                not scope.order_ids or order.order_id in scope.order_ids,
                not scope.configuration_ids or order.configuration_id in scope.configuration_ids,
                not scope.assembly_ids or bool(scope.assembly_ids & assemblies),
                not scope.part_ids or bool(scope.part_ids & parts),
                not scope.batch_ids or bool(scope.batch_ids & batches),
                not scope.requirement_ids or bool(scope.requirement_ids & requirements),
            )
        ):
            return True
    return False


def acceptance_report(engine, delivery, at):
    """All requirement families and all physical targets must be discharged."""
    checks, accepted, covered = [], [], set()
    order = engine.orders[delivery.order_id]
    for family in delivery.acceptance_requirement_ids:
        policies = [
            row
            for row in engine.catalog.acceptance_rules
            if row.order_id == delivery.order_id
            and row.requirement_id == family
            and row.known_at <= at
            and row.effective_at <= at
        ]
        if not policies:
            checks.append(
                {
                    "requirement_id": family,
                    "allowed": False,
                    "reason": "ACCEPTANCE_POLICY_NOT_KNOWN_OR_EFFECTIVE",
                }
            )
            continue
        stamp = max((row.effective_at, row.known_at) for row in policies)
        current = [row for row in policies if (row.effective_at, row.known_at) == stamp]
        semantics = {(row.evidence_rule_ids, row.assembly_ids, row.valid_until) for row in current}
        if len(semantics) != 1:
            checks.append(
                {"requirement_id": family, "allowed": False, "reason": "ACCEPTANCE_POLICIES_CONFLICT"}
            )
            continue
        policy = current[0]
        requested = Scope(
            order_ids={order.order_id},
            assembly_ids=policy.assembly_ids,
            configuration_ids={order.configuration_id},
        )
        authorized = all(
            (actor := engine.authorities.get(row.approved_by))
            and "approve_acceptance_rule" in actor.permissions
            and _covers(actor.scope, requested)
            for row in current
        )
        if not authorized or policy.valid_until is not None and at >= policy.valid_until:
            checks.append(
                {
                    "requirement_id": family,
                    "allowed": False,
                    "reason": "ACCEPTANCE_POLICY_EXPIRED_OR_UNAUTHORIZED",
                }
            )
            continue
        covered.update(policy.assembly_ids or delivery.assembly_ids)
        targets = sorted(policy.assembly_ids) if policy.assembly_ids else [None]
        for identity in targets:
            scope = Scope(
                order_ids={order.order_id},
                assembly_ids={identity} if identity else (),
                configuration_ids={order.configuration_id},
            )
            fresh = _fresh_at(engine, delivery, identity, at)
            candidates = [
                event
                for event in engine.snapshot(at)
                if event.kind is EventKind.FINAL_ACCEPTANCE
                and event.evidence_rule_id in policy.evidence_rule_ids
                and evidence_error(engine, event) is None
                and _covers(event.scope, scope)
                and engine.evidence_time(event) >= fresh
                and not _revoked_for(engine, event, delivery, identity, at)
            ]
            checks.append(
                {
                    "requirement_id": family,
                    "policy_ids": [row.policy_id for row in current],
                    "assembly_id": identity,
                    "allowed": bool(candidates),
                    "fresh_work_at_or_after": fresh,
                    "evidence_ids": [event.event_id for event in candidates],
                    "reason": "ACCEPTANCE_REQUIREMENT_MET"
                    if candidates
                    else "ACCEPTANCE_EVIDENCE_MISSING_OR_NOT_APPLICABLE",
                }
            )
            accepted.extend(candidates)
    coverage = set(delivery.assembly_ids) <= covered
    return {
        "allowed": bool(checks) and coverage and all(row["allowed"] for row in checks),
        "evidence": tuple(dict.fromkeys(accepted)),
        "requirements": checks,
        "uncovered_assembly_ids": sorted(set(delivery.assembly_ids) - covered),
        "scope": "Controlled acceptance evidence; physical readiness and terminal work are checked separately.",
    }
