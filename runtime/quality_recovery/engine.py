"""Deterministic eligibility and complete-combination checks.

No optimizer or learned policy can override this module's verdicts. The event
journal is append-only; queries use both evaluation time and knowledge time.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping as MappingABC
from copy import copy
from functools import wraps
from types import MappingProxyType
from typing import Mapping, Iterable

from .schema import (
    Assembly,
    Catalog,
    Decision,
    Event,
    EventKind,
    Part,
    Scope,
    Slot,
    Verdict,
    combine,
    time_value,
    verdict,
)


def _covers(grant: Scope, requested: Scope) -> bool:
    return all(
        not outer or bool(inner) and inner <= outer
        for outer, inner in (
            (grant.part_ids, requested.part_ids),
            (grant.batch_ids, requested.batch_ids),
            (grant.order_ids, requested.order_ids),
            (grant.assembly_ids, requested.assembly_ids),
            (grant.requirement_ids, requested.requirement_ids),
            (grant.configuration_ids, requested.configuration_ids),
        )
    )


def _query_key(value):
    if isinstance(value, MappingABC):
        return (type(value), tuple(sorted((key, _query_key(item)) for key, item in value.items())))
    if isinstance(value, (list, tuple)):
        return (type(value), tuple(_query_key(item) for item in value))
    if isinstance(value, (set, frozenset)):
        return (type(value), frozenset(_query_key(item) for item in value))
    return (type(value), value)


def _cached_query(method):
    """Immutable read results, invalidated by journal/work/genealogy changes."""

    @wraps(method)
    def query(self, *args, **kwargs):
        if not self.query_cache_enabled:
            return method(self, *args, **kwargs)
        key = (method.__name__, _query_key(args), _query_key(kwargs))
        if key not in self._query_cache:
            result = method(self, *args, **kwargs)
            if len(self._query_cache) >= 8192:
                self._query_cache.clear()
            self._query_cache[key] = result
        return self._query_cache[key]

    return query


class EligibilityEngine:
    def __init__(self, catalog: Catalog, events: Iterable[Event] = ()) -> None:
        catalog.validate()
        self.catalog = catalog
        self.parts = MappingProxyType({p.part_id: p for p in catalog.parts})
        self.orders = MappingProxyType({o.order_id: o for o in catalog.orders})
        self.assemblies = MappingProxyType({a.assembly_id: a for a in catalog.assemblies})
        self.use_rules = MappingProxyType({r.rule_id: r for r in catalog.use_rules})
        self.combination_rules = MappingProxyType({r.rule_id: r for r in catalog.combination_rules})
        self.authorities = MappingProxyType({a.actor_id: a for a in catalog.authorities})
        self.assembly_outputs = MappingProxyType({row.part_id: row for row in catalog.assembly_outputs})
        self.projection_rules = MappingProxyType({row.rule_id: row for row in catalog.projection_rules})
        self.evidence_rules = MappingProxyType({row.rule_id: row for row in catalog.evidence_rules})
        self.acceptance_rules = MappingProxyType(
            {row.policy_id: row for row in catalog.acceptance_rules}
        )
        self._work_tasks, self._verified_work = MappingProxyType({}), MappingProxyType({})
        self._lineage_ledger = None
        self.query_cache_enabled = True
        self._query_cache = {}
        self._events: list[Event] = []
        self._by_id: dict[str, Event] = {}
        for event in events:
            self.append(event)

    def bind_ledger(self, ledger):
        if ledger.engine is not self:
            raise ValueError("Genealogy ledger must use this eligibility engine.")
        self._lineage_ledger = ledger
        self._invalidate_queries()

    def _invalidate_queries(self):
        self._query_cache.clear()

    def fork(self):
        other = copy(self)
        other._events, other._by_id = list(self._events), dict(self._by_id)
        other._lineage_ledger = None
        other._query_cache = {}
        return other

    def bind_work(self, tasks, completed):
        self._work_tasks = MappingProxyType(dict(tasks))
        self._verified_work = MappingProxyType(dict(completed))
        self._invalidate_queries()

    def controlled_rules(self):
        """Declared policies; callers must filter by knowledge before exposing them."""
        return tuple(
            (kind, identity, rule)
            for kind, rows, key in (
                ("use_rule", self.catalog.use_rules, "rule_id"),
                ("combination_rule", self.catalog.combination_rules, "rule_id"),
                ("assembly_output", self.catalog.assembly_outputs, "part_id"),
                ("projection_rule", self.catalog.projection_rules, "rule_id"),
                ("evidence_rule", self.catalog.evidence_rules, "rule_id"),
                ("acceptance_rule", self.catalog.acceptance_rules, "policy_id"),
                ("task_result_rule", self.catalog.task_result_rules, "policy_id"),
            )
            for rule in rows
            for identity in (getattr(rule, key),)
        )

    def known_policy_boundaries(self, knowledge_time):
        return frozenset(
            at
            for _, _, rule in self.controlled_rules()
            if rule.known_at <= knowledge_time
            for at in (rule.effective_at, getattr(rule, "valid_until", None))
            if at is not None
        )

    def projection_report(self, part_id, assembly_id, slot_id, at_time, knowledge_time=None):
        """Explain actual embedded contexts; this report grants no work permission."""
        from .projection import destination_qualification

        known = at_time if knowledge_time is None else knowledge_time
        assembly, slot = self.context(assembly_id, slot_id)
        details = []
        projected = destination_qualification(
            self, part_id, assembly, slot, at_time, known, frozenset(), frozenset(), details=details
        )
        return {
            "part_id": part_id,
            "assembly_id": assembly_id,
            "slot_id": slot_id,
            "at_time": at_time,
            "knowledge_time": known,
            "contexts": details,
            "projection_verdict": projected,
            "full_qualification": self.qualify(part_id, assembly_id, slot_id, at_time, known),
            "scope": "Actual physical genealogy and declared applicability; physical access and work authorization remain separate.",
        }

    def output_policy_allowed(self, rule, at_time, knowledge_time):
        authority = self.authorities.get(rule.approved_by)
        assembly = self.assemblies[rule.assembly_id]
        order = self.orders[assembly.order_id]
        scope = Scope(
            part_ids={rule.part_id},
            assembly_ids={rule.assembly_id},
            batch_ids={self.parts[rule.part_id].batch_id}
            if self.parts[rule.part_id].batch_id
            else set(),
            order_ids={order.order_id},
            configuration_ids={order.configuration_id},
        )
        return bool(
            rule.known_at <= knowledge_time
            and rule.effective_at <= at_time
            and authority
            and "approve_output_rule" in authority.permissions
            and _covers(authority.scope, scope)
        )

    @_cached_query
    def source_allocation(self, part_id, at_time, knowledge_time=None):
        known = at_time if knowledge_time is None else knowledge_time
        rule = self.assembly_outputs.get(part_id)
        if (
            rule is None
            or self._lineage_ledger is None
            or not self.output_policy_allowed(rule, at_time, known)
        ):
            return None
        return self._lineage_ledger.allocations_at(at_time, known).get(rule.assembly_id)

    @_cached_query
    def physical_units(self, part_id, at_time, knowledge_time=None, *, _path=frozenset()):
        if part_id in _path:
            return frozenset({part_id})
        allocation = self.source_allocation(part_id, at_time, knowledge_time)
        result = {part_id}
        if allocation is not None:
            for _, child in allocation.assignments:
                result.update(
                    self.physical_units(child, at_time, knowledge_time, _path=_path | {part_id})
                )
        return frozenset(result)

    @_cached_query
    def physical_change_time(
        self, part_id, at_time, knowledge_time=None, *, exclude=frozenset(), _path=frozenset()
    ):
        if part_id in _path:
            return None
        part = self.parts[part_id]
        changes = [0.0] + [
            max(e.occurred_at, e.effective_at)
            for e in self.physical_rework_events(part_id, at_time, knowledge_time, exclude=exclude)
        ]
        if part.structure_kind == "assembly":
            allocation = self.source_allocation(part_id, at_time, knowledge_time)
            if allocation is None or allocation.installed_at is None:
                return None
            changes.extend((allocation.installed_at, allocation.replaced_at or 0.0))
            for _, child in allocation.assignments:
                changed = self.physical_change_time(
                    child, at_time, knowledge_time, exclude=exclude, _path=_path | {part_id}
                )
                if changed is None:
                    return None
                changes.append(changed)
        return max(changes)

    def _genealogy_qualification(self, part_id, at_time, knowledge_time, exclude, path):
        part = self.parts[part_id]
        if part.structure_kind == "unknown":
            return verdict(Decision.UNKNOWN, "PHYSICAL_STRUCTURE_UNCONFIRMED"), None
        if part.structure_kind != "assembly":
            return None, None
        if part_id in path:
            return verdict(Decision.UNKNOWN, "GENEALOGY_CYCLE"), None
        rule = self.assembly_outputs.get(part_id)
        if rule is None:
            return verdict(Decision.UNKNOWN, "OUTPUT_POLICY_MISSING"), None
        if rule.qualification_mode != "live_source_and_fresh_release":
            return verdict(Decision.UNKNOWN, "OUTPUT_POLICY_MODE_UNSUPPORTED", rule.evidence_id), None
        if not self.output_policy_allowed(rule, at_time, knowledge_time):
            return verdict(
                Decision.UNKNOWN, "OUTPUT_POLICY_NOT_EFFECTIVE_OR_AUTHORIZED", rule.evidence_id
            ), None
        allocation = self.source_allocation(part_id, at_time, knowledge_time)
        if allocation is None:
            return verdict(Decision.UNKNOWN, "GENEALOGY_NOT_RECORDED", rule.evidence_id), None
        checks = [
            verdict(
                Decision.ALLOWED if allocation.state == "installed" else Decision.UNKNOWN,
                "SOURCE_ASSEMBLY_INSTALLED"
                if allocation.state == "installed"
                else "SOURCE_ASSEMBLY_NOT_INSTALLED",
                rule.evidence_id,
            ),
            self._lineage_ledger.readiness(
                rule.assembly_id,
                at_time,
                knowledge_time,
                exclude=exclude,
                _lineage_path=path | {part_id},
            ),
        ]
        return combine(checks), self.physical_change_time(
            part_id, at_time, knowledge_time, exclude=exclude
        )

    @property
    def events(self) -> tuple[Event, ...]:
        return tuple(self._events)

    @staticmethod
    def evidence_time(event):
        return event.occurred_at if event.work_completed_at is None else event.work_completed_at

    def append(self, event: Event) -> None:
        if not isinstance(event.kind, EventKind):
            raise ValueError("An event requires an explicit supported kind.")
        if not event.event_id or event.event_id in self._by_id or not event.evidence_id:
            raise ValueError("Events require unique IDs and evidence.")
        if not event.scope.bounded:
            raise ValueError("External events must explicitly bound their scope.")
        for name in ("occurred_at", "known_at", "effective_at"):
            time_value(getattr(event, name), name)
        if event.known_at < event.occurred_at:
            raise ValueError("A fact cannot be known before it occurred.")
        if event.work_completed_at is not None:
            time_value(event.work_completed_at, "work_completed_at")
            if event.kind not in {
                EventKind.REWORK_COMPLETED,
                EventKind.INSPECTION_PASSED,
                EventKind.RELEASE,
                EventKind.ASSEMBLY_RELEASE,
                EventKind.FINAL_ACCEPTANCE,
                EventKind.RETURN_TO_STOCK,
            }:
                raise ValueError("Only actual work evidence can carry a work completion basis.")
            if event.work_completed_at > event.occurred_at:
                raise ValueError("A fact cannot precede its supporting work.")
            if event.kind is EventKind.REWORK_COMPLETED and event.work_completed_at != event.occurred_at:
                raise ValueError(
                    "Physical rework completion time must match actual completion; knowledge may be delayed."
                )
        if event.kind is not EventKind.HOLD and event.effective_at < event.occurred_at:
            raise ValueError("This event cannot take effect before it occurred.")
        authority = self.authorities.get(event.actor_id)
        if (
            authority is None
            or event.kind.value not in authority.permissions
            or not _covers(authority.scope, event.scope)
        ):
            raise ValueError("Actor lacks authority for this event and scope.")
        known_selectors = (
            (event.scope.part_ids, self.parts.keys()),
            (event.scope.batch_ids, {p.batch_id for p in self.catalog.parts if p.batch_id}),
            (event.scope.order_ids, self.orders.keys()),
            (event.scope.assembly_ids, self.assemblies.keys()),
            (
                event.scope.requirement_ids,
                {s.requirement_id for a in self.catalog.assemblies for s in a.slots}
                | {rule.requirement_id for rule in self.catalog.use_rules},
            ),
            (event.scope.configuration_ids, {o.configuration_id for o in self.catalog.orders}),
        )
        if any(not set(selected) <= set(known) for selected, known in known_selectors):
            raise ValueError("Event scope references unknown identities.")
        related = self._by_id.get(event.related_event_id or "")
        expected = {
            EventKind.RESTORE: {EventKind.HOLD},
            EventKind.REWORK_COMPLETED: {EventKind.REWORK_APPROVED},
            EventKind.RETURN_TO_STOCK: {EventKind.REWORK_APPROVED},
            EventKind.ASSEMBLY_RELEASE: {EventKind.REPLACEMENT_APPROVED},
            EventKind.EVIDENCE_REVOKED: {
                EventKind.RELEASE,
                EventKind.INSPECTION_PASSED,
                EventKind.ASSEMBLY_RELEASE,
                EventKind.FINAL_ACCEPTANCE,
                EventKind.TRANSFER_APPROVED,
            },
        }
        if event.kind in expected:
            if related is None or related.kind not in expected[event.kind]:
                raise ValueError("Event requires a reference to the appropriate prior event.")
        elif event.related_event_id is not None:
            kinds = (
                {EventKind.REWORK_APPROVED}
                if event.kind is EventKind.RELEASE
                else {EventKind.REWORK_APPROVED, EventKind.REPLACEMENT_APPROVED}
                if event.kind is EventKind.INSPECTION_PASSED
                else set()
            )
            if related is None or related.kind not in kinds:
                raise ValueError("Invalid related event.")
        if related is not None and event.occurred_at < max(related.occurred_at, related.effective_at):
            raise ValueError("A dependent fact precedes its authorization or subject.")
        if event.kind in {EventKind.RELEASE, EventKind.INSPECTION_PASSED}:
            if not event.part_version:
                raise ValueError("Release and inspection facts require a component version.")
        if event.kind is EventKind.RELEASE and not event.scope.requirement_ids:
            raise ValueError("A release must identify its requirement, not imply universal approval.")
        if event.kind is EventKind.RELEASE and not (event.scope.part_ids or event.scope.batch_ids):
            raise ValueError("Component release must identify physical units or batches.")
        if event.kind is EventKind.INSPECTION_PASSED and not (
            event.scope.part_ids or event.scope.batch_ids or event.scope.assembly_ids
        ):
            raise ValueError(
                "Inspection evidence must identify physical units, batches or an actual assembly."
            )
        if event.kind is EventKind.REWORK_APPROVED:
            if not event.approved_route or not (event.scope.part_ids or event.scope.batch_ids):
                raise ValueError("Rework requires a physical scope and explicit approved route.")
        if event.kind is EventKind.REWORK_COMPLETED:
            if not (event.scope.part_ids or event.scope.batch_ids):
                raise ValueError("Physical rework completion must identify its physical scope.")
            actual = {p.part_id for p in self.catalog.parts if self.physically_matches(event.scope, p)}
            approved = {
                p.part_id for p in self.catalog.parts if self.physically_matches(related.scope, p)
            }
            if not actual or not actual <= approved:
                raise ValueError("Physical completion exceeds the approved unit/batch scope.")
        if event.kind is EventKind.RETURN_TO_STOCK:
            if not (event.scope.part_ids or event.scope.batch_ids) or not event.part_version:
                raise ValueError("Return-to-stock evidence requires a physical scope and version.")
        if len(set(event.required_inspections)) != len(event.required_inspections):
            raise ValueError("Required inspection IDs must be unique.")
        if event.kind is EventKind.INSPECTION_PASSED and not event.inspection_id:
            raise ValueError("Inspection results require a project/inspection ID.")
        if event.kind is EventKind.VERSION_EFFECTIVE:
            if event.rule_id not in self.use_rules or event.permitted_versions is None:
                raise ValueError("Effectivity must specify a known rule and an explicit version set.")
        if event.kind is EventKind.REPLACEMENT_APPROVED:
            if (
                not event.scope.part_ids
                or not event.scope.assembly_ids
                or event.replacement_part_id not in self.parts
            ):
                raise ValueError("Replacement requires old-part, assembly and new-part identities.")
            if event.replacement_part_id in event.scope.part_ids:
                raise ValueError("A replacement must be a different physical part.")
        if event.kind is EventKind.ASSEMBLY_RELEASE:
            if (
                not event.scope.assembly_ids
                or event.scope.part_ids
                or event.scope.batch_ids
                or event.scope.requirement_ids
            ):
                raise ValueError("Assembly release must explicitly cover an entire assembly.")
        if event.kind is EventKind.FINAL_ACCEPTANCE and not (
            event.scope.order_ids or event.scope.assembly_ids
        ):
            raise ValueError("Final acceptance must explicitly identify an order or assembly.")
        if event.kind is EventKind.TRANSFER_APPROVED:
            if (
                event.source_order_id not in self.orders
                or event.destination_order_id not in self.orders
                or event.source_order_id == event.destination_order_id
                or event.scope.order_ids
                != frozenset({event.source_order_id, event.destination_order_id})
                or not (event.scope.part_ids or event.scope.batch_ids)
                or event.rule_id not in self.use_rules
                or not event.permitted_versions
            ):
                raise ValueError(
                    "Transfer approval requires physical scope, source/destination, use rule and versions."
                )
            if event.valid_until is not None:
                time_value(event.valid_until, "valid_until")
                if event.valid_until <= event.effective_at:
                    raise ValueError("Transfer approval expires before it can be used.")
        self._events.append(event)
        self._by_id[event.event_id] = event
        self._invalidate_queries()

    @_cached_query
    def snapshot(
        self,
        at_time: float,
        knowledge_time: float | None = None,
        *,
        exclude: frozenset[str] = frozenset(),
    ) -> tuple[Event, ...]:
        time_value(at_time, "at_time")
        knowledge_time = at_time if knowledge_time is None else knowledge_time
        time_value(knowledge_time, "knowledge_time")
        return tuple(
            e
            for e in self._events
            if e.event_id not in exclude
            and e.occurred_at <= at_time
            and e.effective_at <= at_time
            and e.known_at <= knowledge_time
        )

    def context(self, assembly_id: str, slot_id: str) -> tuple[Assembly, Slot]:
        assembly = self.assemblies[assembly_id]
        slot = next((s for s in assembly.slots if s.slot_id == slot_id), None)
        if slot is None:
            raise KeyError(f"Unknown slot {slot_id} in {assembly_id}.")
        return assembly, slot

    def actor_allowed(
        self, actor_id: str, permission: str, part: Part, assembly: Assembly, slot: Slot
    ) -> bool:
        actor = self.authorities.get(actor_id)
        return bool(
            actor is not None
            and permission in actor.permissions
            and actor.scope.matches(part, assembly, slot, self.orders[assembly.order_id])
        )

    def matching(
        self, events: Iterable[Event], part: Part, assembly: Assembly, slot: Slot
    ) -> tuple[Event, ...]:
        order = self.orders[assembly.order_id]
        return tuple(
            e
            for e in events
            if self.physically_matches(e.scope, part) and e.scope.matches(part, assembly, slot, order)
        )

    @staticmethod
    def physically_matches(scope: Scope, part: Part) -> bool:
        return (not scope.part_ids or part.part_id in scope.part_ids) and (
            not scope.batch_ids or part.batch_id in scope.batch_ids
        )

    def physical_rework_events(
        self,
        part_id: str,
        at_time: float,
        knowledge_time: float | None = None,
        *,
        exclude: frozenset[str] = frozenset(),
    ) -> tuple[Event, ...]:
        part = self.parts[part_id]
        return tuple(
            e
            for e in self.snapshot(at_time, knowledge_time, exclude=exclude)
            if e.kind is EventKind.REWORK_COMPLETED and self.physically_matches(e.scope, part)
        )

    def unrevoked(self, events: tuple[Event, ...]) -> tuple[Event, ...]:
        revoked = {e.related_event_id for e in events if e.kind is EventKind.EVIDENCE_REVOKED}
        from .evidence import evidence_error

        return tuple(e for e in events if e.event_id not in revoked and evidence_error(self, e) is None)

    @_cached_query
    def qualify(
        self,
        part_id: str,
        assembly_id: str,
        slot_id: str,
        at_time: float,
        knowledge_time: float | None = None,
        *,
        exclude: frozenset[str] = frozenset(),
        _lineage_path=frozenset(),
    ) -> Verdict:
        assembly, slot = self.context(assembly_id, slot_id)
        return self._qualify_context(
            part_id,
            assembly,
            slot,
            at_time,
            knowledge_time,
            exclude=exclude,
            _lineage_path=_lineage_path,
        )

    @_cached_query
    def _qualify_context(
        self,
        part_id,
        assembly,
        slot,
        at_time,
        knowledge_time=None,
        *,
        exclude=frozenset(),
        _lineage_path=frozenset(),
        _check_projection=True,
        _matched_override=None,
        _required_rework_id=None,
    ):
        part = self.parts.get(part_id)
        if part is None:
            return verdict(Decision.UNKNOWN, "UNKNOWN_PHYSICAL_PART")
        order = self.orders[assembly.order_id]
        rule = self.use_rules[slot.use_rule_id]
        results: list[Verdict] = []
        visible = self.snapshot(at_time, knowledge_time, exclude=exclude)
        known = at_time if knowledge_time is None else knowledge_time
        lineage, source_changed_at = self._genealogy_qualification(
            part_id, at_time, known, exclude, _lineage_path
        )
        if lineage is not None:
            results.append(lineage)
        if (
            _check_projection
            and part.structure_kind == "assembly"
            and not getattr(self, "_projection_overlay", False)
        ):
            from .projection import destination_qualification

            projected = destination_qualification(
                self, part_id, assembly, slot, at_time, known, exclude, _lineage_path
            )
            if projected is not None:
                results.append(projected)
        if part.available_from > at_time:
            results.append(verdict(Decision.DENIED, "PART_NOT_YET_AVAILABLE"))
        if part.item_id not in rule.item_ids:
            results.append(verdict(Decision.DENIED, "ITEM_NOT_PERMITTED", rule.evidence_id))
        if rule.requirement_id != slot.requirement_id or rule.configuration_id != order.configuration_id:
            results.append(verdict(Decision.DENIED, "USE_RULE_CONTEXT_MISMATCH", rule.evidence_id))
        rule_valid = (
            rule.known_at <= known
            and rule.effective_at <= at_time
            and self.actor_allowed(rule.approved_by, "approve_use_rule", part, assembly, slot)
        )
        if not rule_valid:
            results.append(
                verdict(Decision.UNKNOWN, "USE_RULE_NOT_EFFECTIVE_OR_AUTHORIZED", rule.evidence_id)
            )

        matched = (
            self.matching(visible, part, assembly, slot)
            if _matched_override is None
            else _matched_override
        )
        physical = self.physical_rework_events(part_id, at_time, knowledge_time, exclude=exclude)
        visible_by_id = {e.event_id: e for e in visible}
        physical_approvals = tuple(
            visible_by_id[e.related_event_id] for e in physical if e.related_event_id in visible_by_id
        )
        # Physical modification changes the evidence basis for every use. This
        # imports its history, never permission to manufacture for another order.
        matched = tuple(dict.fromkeys((*matched, *physical, *physical_approvals)))
        visible_ids = {e.event_id for e in visible}
        orphaned = [
            e
            for e in matched
            if e.related_event_id is not None
            and e.kind in {EventKind.REWORK_COMPLETED, EventKind.INSPECTION_PASSED, EventKind.RELEASE}
            and e.related_event_id not in visible_ids
        ]
        if orphaned:
            results.append(
                verdict(
                    Decision.UNKNOWN,
                    "RELATED_AUTHORIZATION_NOT_VISIBLE",
                    *(e.evidence_id for e in orphaned),
                )
            )
        facts = self.unrevoked(matched)
        policies = [
            e for e in matched if e.kind is EventKind.VERSION_EFFECTIVE and e.rule_id == rule.rule_id
        ]
        versions, policy_evidence = rule.permitted_versions, (rule.evidence_id,)
        if policies:
            latest = max((e.effective_at, e.occurred_at) for e in policies)
            active = [e for e in policies if (e.effective_at, e.occurred_at) == latest]
            if len({e.permitted_versions for e in active}) > 1:
                results.append(
                    verdict(
                        Decision.UNKNOWN,
                        "CONFLICTING_VERSION_POLICIES",
                        *(e.evidence_id for e in active),
                    )
                )
                rule_valid = False
            else:
                versions = active[0].permitted_versions
                policy_evidence = tuple(e.evidence_id for e in active)
        if rule_valid:
            results.append(
                verdict(
                    Decision.ALLOWED if part.version in versions else Decision.DENIED,
                    "VERSION_PERMITTED" if part.version in versions else "VERSION_NOT_PERMITTED",
                    *policy_evidence,
                )
            )

        restored = {e.related_event_id for e in matched if e.kind is EventKind.RESTORE}
        holds = [e for e in matched if e.kind is EventKind.HOLD and e.event_id not in restored]
        if holds:
            results.append(
                verdict(Decision.DENIED, "ACTIVE_QUALITY_HOLD", *(e.evidence_id for e in holds))
            )

        approvals = [
            e
            for e in matched
            if e.kind is EventKind.REWORK_APPROVED
            and (_required_rework_id is None or e.event_id == _required_rework_id)
        ]
        current_rework: Event | None = None
        completed: Event | None = None
        inspections_finished_at = 0.0
        if approvals:
            latest = max((e.effective_at, e.occurred_at) for e in approvals)
            current = [e for e in approvals if (e.effective_at, e.occurred_at) == latest]
            if len(current) != 1:
                results.append(
                    verdict(
                        Decision.UNKNOWN,
                        "CONFLICTING_REWORK_APPROVALS",
                        *(e.evidence_id for e in current),
                    )
                )
            else:
                current_rework = current[0]
                completions = [
                    e
                    for e in matched
                    if e.kind is EventKind.REWORK_COMPLETED
                    and e.related_event_id == current_rework.event_id
                ]
                completed = min(completions, key=lambda e: e.occurred_at) if completions else None
                if completed is None:
                    results.append(
                        verdict(
                            Decision.UNKNOWN, "REWORK_COMPLETION_MISSING", current_rework.evidence_id
                        )
                    )
                for inspection in current_rework.required_inspections:
                    passed = [
                        e
                        for e in facts
                        if e.kind is EventKind.INSPECTION_PASSED
                        and e.related_event_id == current_rework.event_id
                        and e.inspection_id == inspection
                        and e.part_version == part.version
                        and completed is not None
                        and self.evidence_time(e) >= max(completed.occurred_at, completed.effective_at)
                    ]
                    if not passed:
                        results.append(
                            verdict(
                                Decision.UNKNOWN,
                                f"REINSPECTION_MISSING:{inspection}",
                                current_rework.evidence_id,
                            )
                        )
                    else:
                        inspections_finished_at = max(
                            inspections_finished_at,
                            min(max(e.occurred_at, e.effective_at) for e in passed),
                        )
                        results.append(
                            verdict(
                                Decision.ALLOWED,
                                f"REINSPECTION_PASSED:{inspection}",
                                *(e.evidence_id for e in passed),
                            )
                        )

        releases = [e for e in facts if e.kind is EventKind.RELEASE and e.part_version == part.version]
        if part.structure_kind == "assembly":
            releases = [
                e
                for e in releases
                if source_changed_at is not None and self.evidence_time(e) >= source_changed_at
            ]
            if not releases:
                results.append(verdict(Decision.UNKNOWN, "OUTPUT_RELEASE_NOT_CURRENT_TO_SOURCE"))
        if approvals:
            releases = [
                e
                for e in releases
                if current_rework is not None
                and completed is not None
                and e.related_event_id == current_rework.event_id
                and self.evidence_time(e) >= max(completed.occurred_at, completed.effective_at)
                and e.occurred_at
                >= max(completed.occurred_at, completed.effective_at, inspections_finished_at)
            ]
        else:
            releases = [e for e in releases if e.related_event_id is None]
        if not releases:
            results.append(verdict(Decision.UNKNOWN, "CURRENT_RELEASE_MISSING"))
        else:
            results.append(
                verdict(Decision.ALLOWED, "CURRENT_RELEASE_PRESENT", *(e.evidence_id for e in releases))
            )
        return combine(results)

    @_cached_query
    def check_combination(
        self,
        assembly_id: str,
        assignment: Mapping[str, str],
        at_time: float,
        knowledge_time: float | None = None,
        *,
        exclude: frozenset[str] = frozenset(),
        _lineage_path=frozenset(),
    ) -> Verdict:
        assembly = self.assemblies[assembly_id]
        expected = tuple(s.slot_id for s in assembly.slots)
        results: list[Verdict] = []
        if set(assignment) - set(expected):
            results.append(verdict(Decision.DENIED, "UNKNOWN_ASSEMBLY_ROLE"))
        if set(expected) - set(assignment):
            results.append(verdict(Decision.UNKNOWN, "ASSEMBLY_ROLE_MISSING"))
        if len(set(assignment.values())) != len(assignment):
            results.append(verdict(Decision.DENIED, "PHYSICAL_PART_USED_TWICE"))
        used_units = set()
        for part_id in assignment.values():
            if part_id not in self.parts:
                continue
            units = self.physical_units(part_id, at_time, knowledge_time)
            if used_units & units:
                results.append(verdict(Decision.DENIED, "PHYSICAL_CONTENT_USED_TWICE"))
            used_units.update(units)
        for slot in assembly.slots:
            if slot.slot_id in assignment:
                results.append(
                    self.qualify(
                        assignment[slot.slot_id],
                        assembly_id,
                        slot.slot_id,
                        at_time,
                        knowledge_time,
                        exclude=exclude,
                        _lineage_path=_lineage_path,
                    )
                )
        rule = self.combination_rules.get(assembly.combination_rule_id)
        known = at_time if knowledge_time is None else knowledge_time
        if rule is None:
            results.append(verdict(Decision.UNKNOWN, "COMBINATION_POLICY_MISSING"))
        else:
            if (
                rule.configuration_id != self.orders[assembly.order_id].configuration_id
                or rule.operation_id != assembly.operation_id
            ):
                results.append(
                    verdict(Decision.DENIED, "COMBINATION_RULE_CONTEXT_MISMATCH", rule.evidence_id)
                )
            physical = [self.parts.get(assignment.get(s.slot_id, "")) for s in assembly.slots]
            authorized = all(
                p is not None
                and self.actor_allowed(rule.approved_by, "approve_combination_rule", p, assembly, s)
                for p, s in zip(physical, assembly.slots)
            )
            if rule.known_at > known or rule.effective_at > at_time or not authorized:
                results.append(
                    verdict(
                        Decision.UNKNOWN,
                        "COMBINATION_RULE_NOT_EFFECTIVE_OR_AUTHORIZED",
                        rule.evidence_id,
                    )
                )
            elif all(p is not None for p in physical):
                version_tuple = tuple(p.version for p in physical)
                part_tuple = tuple(p.part_id for p in physical)
                valid = version_tuple in rule.version_combinations and (
                    rule.part_combinations is None or part_tuple in rule.part_combinations
                )
                results.append(
                    verdict(
                        Decision.ALLOWED if valid else Decision.DENIED,
                        "COMBINATION_PERMITTED" if valid else "COMBINATION_NOT_PERMITTED",
                        rule.evidence_id,
                    )
                )
        return combine(results)

    def impact(
        self,
        event_id: str,
        at_time: float,
        knowledge_time: float | None = None,
        *,
        assignments: Mapping[str, Mapping[str, str]] | None = None,
    ) -> dict:
        visible = self.snapshot(at_time, knowledge_time)
        event = self._by_id[event_id]
        if event not in visible:
            raise ValueError("Cannot analyze a future or not-yet-known event.")
        changes, potential, assigned, subjects = [], set(), set(), set()
        assignments = assignments or {}
        for assembly in self.catalog.assemblies:
            for slot in assembly.slots:
                rule = self.use_rules[slot.use_rule_id]
                for part in self.catalog.parts:
                    if part.item_id not in rule.item_ids:
                        continue
                    before = self.qualify(
                        part.part_id,
                        assembly.assembly_id,
                        slot.slot_id,
                        at_time,
                        knowledge_time,
                        exclude=frozenset({event_id}),
                    )
                    after = self.qualify(
                        part.part_id, assembly.assembly_id, slot.slot_id, at_time, knowledge_time
                    )
                    if before != after:
                        subjects.add(part.part_id)
                        potential.add(assembly.assembly_id)
                        if assignments.get(assembly.assembly_id, {}).get(slot.slot_id) == part.part_id:
                            assigned.add(assembly.assembly_id)
                        changes.append(
                            {
                                "part_id": part.part_id,
                                "assembly_id": assembly.assembly_id,
                                "slot_id": slot.slot_id,
                                "before": before.to_dict(),
                                "after": after.to_dict(),
                                "status_changed": before.decision != after.decision,
                            }
                        )
        graph: dict[str, list[str]] = {}
        for edge in self.catalog.dependencies:
            graph.setdefault(edge.source, []).append(edge.target)
        for assembly in self.catalog.assemblies:
            graph.setdefault(f"assembly:{assembly.assembly_id}", []).append(f"order:{assembly.order_id}")
        for output in self.catalog.assembly_outputs:
            if self.output_policy_allowed(
                output, at_time, at_time if knowledge_time is None else knowledge_time
            ):
                graph.setdefault(f"assembly:{output.assembly_id}", []).append(f"part:{output.part_id}")
        if self.catalog.assembly_outputs:
            for aid, mapping in assignments.items():
                for part_id in mapping.values():
                    graph.setdefault(f"part:{part_id}", []).append(f"assembly:{aid}")

        def trace(assemblies: set[str]) -> dict[str, list[str]]:
            paths = {f"assembly:{a}": [f"assembly:{a}"] for a in sorted(assemblies)}
            queue = deque(paths)
            while queue:
                source = queue.popleft()
                for target in sorted(graph.get(source, ())):
                    if target not in paths:
                        paths[target] = paths[source] + [target]
                        queue.append(target)
            return paths

        assigned_paths, potential_paths = trace(assigned), trace(potential)
        return {
            "event_id": event_id,
            "at_time": at_time,
            "knowledge_time": at_time if knowledge_time is None else knowledge_time,
            "part_ids": sorted(subjects),
            "qualification_changes": changes,
            "assigned_assemblies": sorted(assigned),
            "potential_assemblies": sorted(potential),
            "assigned_paths": assigned_paths,
            "potential_paths": potential_paths,
            "assigned_orders": sorted(
                n.removeprefix("order:") for n in assigned_paths if n.startswith("order:")
            ),
            "potential_orders": sorted(
                n.removeprefix("order:") for n in potential_paths if n.startswith("order:")
            ),
            "comparison": "current snapshot versus same snapshot with this event excluded; not a forecast of delay",
        }
