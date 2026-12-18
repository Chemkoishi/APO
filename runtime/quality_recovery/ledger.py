"""Atomic physical-unit allocation and recorded installed-part replacement."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping

from .engine import EligibilityEngine
from .schema import Decision, EventKind, Verdict, combine, verdict, time_value


class AllocationError(ValueError):
    pass


@dataclass(frozen=True)
class Allocation:
    assembly_id: str
    assignments: tuple[tuple[str, str], ...]
    state: str = "reserved"
    frozen: bool = False
    replacement_event_id: str | None = None
    replaced_at: float | None = None
    installed_at: float | None = None

    def mapping(self) -> dict[str, str]:
        return dict(self.assignments)


@dataclass(frozen=True)
class LedgerRecord:
    sequence: int
    action: str
    at_time: float
    knowledge_time: float
    actor_id: str
    allocations: tuple[Allocation, ...]
    quarantined_parts: frozenset[str]
    used_permits: frozenset[str]
    part_order_bindings: tuple[tuple[str, str], ...]


class AllocationLedger:
    def __init__(self, engine: EligibilityEngine, *, bind=True) -> None:
        self.engine = engine
        self._allocations: dict[str, Allocation] = {}
        self._quarantined: set[str] = set()
        self._used_permits: set[str] = set()
        # Releasing a reservation does not erase an order's transfer restriction.
        self._bindings: dict[str, str] = {
            p.part_id: p.owner_order_id for p in engine.catalog.parts if p.owner_order_id is not None
        }
        self._history: list[LedgerRecord] = []
        self._read_only = False
        if bind:
            engine.bind_ledger(self)

    @classmethod
    def from_records(cls, engine, records):
        ledger = cls(engine)
        ledger._history = list(records)
        if ledger._history:
            last = ledger._history[-1]
            ledger._allocations = {a.assembly_id: a for a in last.allocations}
            ledger._quarantined, ledger._used_permits = (
                set(last.quarantined_parts),
                set(last.used_permits),
            )
            ledger._bindings = dict(last.part_order_bindings)
        ledger._read_only = True
        return ledger

    @property
    def history(self) -> tuple[LedgerRecord, ...]:
        return tuple(self._history)

    @property
    def quarantined_parts(self) -> frozenset[str]:
        return frozenset(self._quarantined)

    @property
    def allocations(self) -> dict[str, Allocation]:
        return dict(self._allocations)

    @property
    def order_bindings(self) -> dict[str, str]:
        return dict(self._bindings)

    def clone(self, engine: EligibilityEngine | None = None) -> AllocationLedger:
        target = (
            engine
            if engine is not None
            else self.engine.fork()
            if self.engine.catalog.assembly_outputs
            else self.engine
        )
        other = AllocationLedger(target, bind=target is not self.engine)
        other._allocations = dict(self._allocations)
        other._quarantined = set(self._quarantined)
        other._used_permits = set(self._used_permits)
        other._bindings = dict(self._bindings)
        other._history = list(self._history)
        return other

    def assignments_at(
        self, at_time: float, knowledge_time: float | None = None
    ) -> dict[str, dict[str, str]]:
        return {
            key: value.mapping() for key, value in self.allocations_at(at_time, knowledge_time).items()
        }

    def allocations_at(
        self, at_time: float, knowledge_time: float | None = None
    ) -> dict[str, Allocation]:
        known = at_time if knowledge_time is None else knowledge_time
        time_value(at_time, "at_time")
        time_value(known, "knowledge_time")
        # knowledge_time on a record describes decision inputs, not permission
        # to reveal an action before the action itself was recorded.
        visible = [r for r in self._history if r.at_time <= at_time and r.at_time <= known]
        return {a.assembly_id: a for a in visible[-1].allocations} if visible else {}

    def _time(self, at_time: float, knowledge_time: float | None) -> float:
        if self._read_only:
            raise AllocationError("Recorded genealogy is read-only.")
        known = at_time if knowledge_time is None else knowledge_time
        time_value(at_time, "at_time")
        time_value(known, "knowledge_time")
        if known > at_time:
            raise AllocationError("An action cannot use information from its future.")
        if self._history and (
            at_time < self._history[-1].at_time or known < self._history[-1].knowledge_time
        ):
            raise AllocationError("Ledger actions cannot rewrite an earlier snapshot.")
        return known

    def _commit(
        self,
        action: str,
        actor_id: str,
        at_time: float,
        known: float,
        allocations: dict[str, Allocation],
        *,
        quarantined: set[str] | None = None,
        permits: set[str] | None = None,
        bindings: dict[str, str] | None = None,
    ) -> None:
        # Inputs have already passed all checks; mutations occur only here.
        self._allocations = allocations
        self._quarantined = set(self._quarantined if quarantined is None else quarantined)
        self._used_permits = set(self._used_permits if permits is None else permits)
        self._bindings = dict(self._bindings if bindings is None else bindings)
        self._history.append(
            LedgerRecord(
                len(self._history),
                action,
                at_time,
                known,
                actor_id,
                tuple(allocations[key] for key in sorted(allocations)),
                frozenset(self._quarantined),
                frozenset(self._used_permits),
                tuple(sorted(self._bindings.items())),
            )
        )
        self.engine._invalidate_queries()

    def _require_transfer(self, part_id, source_order, assembly, slot, at_time, known):
        if source_order is None or source_order == assembly.order_id:
            return
        if not all(
            self.engine.orders[oid].allow_reallocation for oid in (source_order, assembly.order_id)
        ):
            raise AllocationError("Cross-order reallocation is not allowed by both order policies.")
        part = self.engine.parts[part_id]
        facts = self.engine.unrevoked(
            self.engine.matching(self.engine.snapshot(at_time, known), part, assembly, slot)
        )
        if not any(
            e.kind is EventKind.TRANSFER_APPROVED
            and e.source_order_id == source_order
            and e.destination_order_id == assembly.order_id
            and e.rule_id == slot.use_rule_id
            and part.version in e.permitted_versions
            and (e.valid_until is None or at_time < e.valid_until)
            for e in facts
        ):
            raise AllocationError(
                "Cross-order transfer lacks a matching, effective approval for this part and use."
            )

    def allocate(
        self,
        assignments: Mapping[str, Mapping[str, str]],
        *,
        actor_id: str,
        at_time: float,
        knowledge_time: float | None = None,
        frozen: bool = False,
        release_reservations: tuple[str, ...] = (),
    ) -> None:
        """Commit an entire reallocation atomically, including simultaneous swaps."""
        known = self._time(at_time, knowledge_time)
        if not assignments and not release_reservations:
            raise AllocationError("An allocation transaction must change something.")
        old_owners = {p: a.assembly_id for a in self._allocations.values() for _, p in a.assignments}
        candidate = dict(self._allocations)
        candidate_bindings = dict(self._bindings)
        for assembly_id in release_reservations:
            previous = candidate.get(assembly_id)
            if previous is None or previous.frozen or previous.state != "reserved":
                raise AllocationError("Only unfrozen reservations can be released during a replan.")
            assembly = self.engine.assemblies[assembly_id]
            if any(
                not self.engine.actor_allowed(
                    actor_id,
                    "reallocate",
                    self.engine.parts[p],
                    assembly,
                    self.engine.context(assembly_id, s)[1],
                )
                for s, p in previous.assignments
            ):
                raise AllocationError("Actor lacks authority to release a displaced reservation.")
            del candidate[assembly_id]
        for assembly_id, mapping in assignments.items():
            assembly = self.engine.assemblies[assembly_id]
            previous = candidate.get(assembly_id)
            if previous is not None and (previous.frozen or previous.state != "reserved"):
                raise AllocationError(
                    "Installed or frozen assignments require their specific recovery path."
                )
            check = self.engine.check_combination(assembly_id, mapping, at_time, known)
            if not check.allowed:
                raise AllocationError(f"Combination is not allowed: {check.to_dict()}")
            permission = "reallocate" if previous else "allocate"
            if previous:
                for previous_slot, previous_part in previous.assignments:
                    if not self.engine.actor_allowed(
                        actor_id,
                        "reallocate",
                        self.engine.parts[previous_part],
                        assembly,
                        self.engine.context(assembly_id, previous_slot)[1],
                    ):
                        raise AllocationError("Actor lacks authority to release previous parts.")
            for slot in assembly.slots:
                part = self.engine.parts[mapping[slot.slot_id]]
                if not self.engine.actor_allowed(actor_id, permission, part, assembly, slot):
                    raise AllocationError("Actor lacks allocation authority.")
                if part.part_id in self._quarantined:
                    raise AllocationError("A removed installed part remains in quarantine.")
                source_id = old_owners.get(part.part_id)
                source_order = (
                    self.engine.assemblies[source_id].order_id
                    if source_id
                    else self._bindings.get(part.part_id)
                )
                if source_order is None and not part.shared_pool:
                    raise AllocationError("Physical unit ownership/shared-stock status is unconfirmed.")
                self._require_transfer(part.part_id, source_order, assembly, slot, at_time, known)
                candidate_bindings[part.part_id] = assembly.order_id
            candidate[assembly_id] = Allocation(
                assembly_id, tuple(sorted(mapping.items())), frozen=frozen
            )
        all_parts = [p for a in candidate.values() for _, p in a.assignments]
        if len(all_parts) != len(set(all_parts)):
            raise AllocationError("A physical part is already owned by another assembly.")
        self._commit("allocate", actor_id, at_time, known, candidate, bindings=candidate_bindings)

    def release_reservation(
        self, assembly_id: str, *, actor_id: str, at_time: float, knowledge_time: float | None = None
    ) -> None:
        known = self._time(at_time, knowledge_time)
        allocation = self._allocations[assembly_id]
        if allocation.state != "reserved" or allocation.frozen:
            raise AllocationError("Cannot freely unbind installed or frozen parts.")
        assembly = self.engine.assemblies[assembly_id]
        for slot in assembly.slots:
            if not self.engine.actor_allowed(
                actor_id,
                "reallocate",
                self.engine.parts[allocation.mapping()[slot.slot_id]],
                assembly,
                slot,
            ):
                raise AllocationError("Actor lacks release authority.")
        candidate = dict(self._allocations)
        del candidate[assembly_id]
        self._commit("release_reservation", actor_id, at_time, known, candidate)

    def install(
        self, assembly_id: str, *, actor_id: str, at_time: float, knowledge_time: float | None = None
    ) -> None:
        known = self._time(at_time, knowledge_time)
        allocation = self._allocations[assembly_id]
        if allocation.state != "reserved":
            raise AllocationError("Assembly is not a reserved, uninstalled combination.")
        if not self.engine.check_combination(assembly_id, allocation.mapping(), at_time, known).allowed:
            raise AllocationError("Qualification changed before installation.")
        assembly = self.engine.assemblies[assembly_id]
        if any(
            not self.engine.actor_allowed(
                actor_id,
                "install",
                self.engine.parts[p],
                assembly,
                self.engine.context(assembly_id, s)[1],
            )
            for s, p in allocation.assignments
        ):
            raise AllocationError("Actor lacks installation authority.")
        candidate = dict(self._allocations)
        candidate[assembly_id] = replace(allocation, state="installed", installed_at=at_time)
        self._commit("install", actor_id, at_time, known, candidate)

    def replace_installed(
        self,
        assembly_id: str,
        slot_id: str,
        new_part_id: str,
        *,
        permit_event_id: str,
        actor_id: str,
        at_time: float,
        knowledge_time: float | None = None,
    ) -> None:
        known = self._time(at_time, knowledge_time)
        allocation = self._allocations[assembly_id]
        if allocation.state != "installed":
            raise AllocationError(
                "Replacement requires an installed assembly without pending restoration."
            )
        if permit_event_id in self._used_permits:
            raise AllocationError("This physical replacement permit has already been used.")
        assembly, slot = self.engine.context(assembly_id, slot_id)
        old_part = self.engine.parts[allocation.mapping()[slot_id]]
        new_part = self.engine.parts.get(new_part_id)
        permit = next(
            (e for e in self.engine.snapshot(at_time, known) if e.event_id == permit_event_id), None
        )
        if (
            permit is None
            or permit.kind is not EventKind.REPLACEMENT_APPROVED
            or permit.replacement_part_id != new_part_id
            or not permit.scope.matches(old_part, assembly, slot, self.engine.orders[assembly.order_id])
        ):
            raise AllocationError("No applicable, currently known replacement authorization.")
        if new_part is None or new_part_id in self._quarantined:
            raise AllocationError("Replacement part is unknown or quarantined.")
        if any(p == new_part_id for a in self._allocations.values() for _, p in a.assignments):
            raise AllocationError("Replacement part is already allocated or installed.")
        source_order = self._bindings.get(new_part_id)
        if source_order is None and not new_part.shared_pool:
            raise AllocationError("Replacement-unit ownership/shared-stock status is unconfirmed.")
        self._require_transfer(new_part_id, source_order, assembly, slot, at_time, known)
        if not all(
            self.engine.actor_allowed(actor_id, "replace_installed", part, assembly, slot)
            for part in (old_part, new_part)
        ):
            raise AllocationError("Actor lacks physical replacement authority.")
        mapping = allocation.mapping()
        mapping[slot_id] = new_part_id
        if not self.engine.check_combination(assembly_id, mapping, at_time, known).allowed:
            raise AllocationError("The replacement produces an illegal or unknown combination.")
        candidate = dict(self._allocations)
        candidate[assembly_id] = replace(
            allocation,
            assignments=tuple(sorted(mapping.items())),
            state="awaiting_release",
            replacement_event_id=permit_event_id,
            replaced_at=at_time,
        )
        self._commit(
            "replace_installed",
            actor_id,
            at_time,
            known,
            candidate,
            quarantined=self._quarantined | {old_part.part_id},
            permits=self._used_permits | {permit_event_id},
            bindings={**self._bindings, new_part_id: assembly.order_id},
        )

    def _restoration_evidence(
        self, allocation: Allocation, at_time: float, known: float, *, exclude=frozenset()
    ) -> Verdict:
        if allocation.replacement_event_id is None:
            return verdict(Decision.ALLOWED, "NO_REPLACEMENT_RESTORATION_REQUIRED")
        permit = next(
            (
                e
                for e in self.engine.snapshot(at_time, known, exclude=exclude)
                if e.event_id == allocation.replacement_event_id
            ),
            None,
        )
        if permit is None:
            return verdict(Decision.UNKNOWN, "REPLACEMENT_AUTHORIZATION_NOT_VISIBLE")
        assembly = self.engine.assemblies[allocation.assembly_id]
        visible = self.engine.snapshot(at_time, known, exclude=exclude)
        results, last_inspection = [], allocation.replaced_at
        for inspection in permit.required_inspections:
            matches = []
            for slot_id, part_id in allocation.assignments:
                slot = self.engine.context(allocation.assembly_id, slot_id)[1]
                part = self.engine.parts[part_id]
                facts = self.engine.unrevoked(self.engine.matching(visible, part, assembly, slot))
                matches.extend(
                    e
                    for e in facts
                    if e.kind is EventKind.INSPECTION_PASSED
                    and e.related_event_id == permit.event_id
                    and e.inspection_id == inspection
                    and assembly.assembly_id in e.scope.assembly_ids
                    and e.part_version == part.version
                    and self.engine.evidence_time(e) >= allocation.replaced_at
                )
            if not matches:
                results.append(
                    verdict(
                        Decision.UNKNOWN,
                        f"REPLACEMENT_REINSPECTION_MISSING:{inspection}",
                        permit.evidence_id,
                    )
                )
            else:
                first_valid = min(max(e.occurred_at, e.effective_at) for e in matches)
                last_inspection = max(last_inspection, first_valid)
                results.append(
                    verdict(
                        Decision.ALLOWED,
                        f"REPLACEMENT_REINSPECTION_PASSED:{inspection}",
                        *(e.evidence_id for e in matches),
                    )
                )
        contextual = tuple(
            dict.fromkeys(
                e
                for slot_id, part_id in allocation.assignments
                for e in self.engine.matching(
                    visible,
                    self.engine.parts[part_id],
                    assembly,
                    self.engine.context(assembly.assembly_id, slot_id)[1],
                )
            )
        )
        releases = [
            e
            for e in self.engine.unrevoked(contextual)
            if e.kind is EventKind.ASSEMBLY_RELEASE
            and e.related_event_id == permit.event_id
            and assembly.assembly_id in e.scope.assembly_ids
            and e.occurred_at >= last_inspection
            and self.engine.evidence_time(e) >= allocation.replaced_at
        ]
        results.append(
            verdict(
                Decision.ALLOWED if releases else Decision.UNKNOWN,
                "ASSEMBLY_RESTORATION_RELEASE_PRESENT"
                if releases
                else "ASSEMBLY_RESTORATION_RELEASE_MISSING",
                *(e.evidence_id for e in releases),
            )
        )
        return combine(results)

    def readiness(
        self,
        assembly_id: str,
        at_time: float,
        knowledge_time: float | None = None,
        *,
        exclude=frozenset(),
        _lineage_path=frozenset(),
    ) -> Verdict:
        known = at_time if knowledge_time is None else knowledge_time
        allocation = self.allocations_at(at_time, known).get(assembly_id)
        if allocation is None:
            return verdict(Decision.UNKNOWN, "ASSEMBLY_NOT_ALLOCATED")
        results = [
            self.engine.check_combination(
                assembly_id,
                allocation.mapping(),
                at_time,
                known,
                exclude=exclude,
                _lineage_path=_lineage_path,
            ),
            self._restoration_evidence(allocation, at_time, known, exclude=exclude),
        ]
        if allocation.state == "awaiting_release":
            results.append(verdict(Decision.UNKNOWN, "PHYSICAL_RESTORATION_NOT_CONFIRMED"))
        return combine(results)

    def confirm_restoration(
        self, assembly_id: str, *, actor_id: str, at_time: float, knowledge_time: float | None = None
    ) -> None:
        known = self._time(at_time, knowledge_time)
        allocation = self._allocations[assembly_id]
        if allocation.state != "awaiting_release":
            raise AllocationError("Assembly is not awaiting restoration.")
        checks = [
            self.engine.check_combination(assembly_id, allocation.mapping(), at_time, known),
            self._restoration_evidence(allocation, at_time, known),
        ]
        if not combine(checks).allowed:
            raise AllocationError("Restoration still lacks valid inspection/release evidence.")
        assembly = self.engine.assemblies[assembly_id]
        if any(
            not self.engine.actor_allowed(
                actor_id,
                "confirm_restoration",
                self.engine.parts[p],
                assembly,
                self.engine.context(assembly_id, s)[1],
            )
            for s, p in allocation.assignments
        ):
            raise AllocationError("Actor lacks restoration-recording authority.")
        candidate = dict(self._allocations)
        candidate[assembly_id] = replace(allocation, state="installed")
        self._commit("confirm_restoration", actor_id, at_time, known, candidate)

    def return_removed_part(
        self,
        part_id: str,
        *,
        return_event_id: str,
        assembly_id: str,
        slot_id: str,
        actor_id: str,
        at_time: float,
        knowledge_time: float | None = None,
    ) -> None:
        """Accept a removed unit only after new rework, release and stock acceptance.

        The supplied assembly/role is a qualification context, not a new
        allocation. Other destinations still require their own qualification.
        """
        known = self._time(at_time, knowledge_time)
        if part_id not in self._quarantined or return_event_id in self._used_permits:
            raise AllocationError("Unit is not awaiting stock acceptance, or evidence was already used.")
        removed_at = max(
            r.at_time
            for previous, r in zip((None, *self._history), self._history)
            if part_id in r.quarantined_parts
            and (previous is None or part_id not in previous.quarantined_parts)
        )
        assembly, slot = self.engine.context(assembly_id, slot_id)
        part = self.engine.parts[part_id]
        facts = self.engine.unrevoked(
            self.engine.matching(self.engine.snapshot(at_time, known), part, assembly, slot)
        )
        acceptance = next(
            (
                e
                for e in facts
                if e.event_id == return_event_id
                and e.kind is EventKind.RETURN_TO_STOCK
                and e.part_version == part.version
                and self.engine.evidence_time(e)
                >= max(removed_at, self.engine.physical_change_time(part_id, at_time, known) or 0.0)
            ),
            None,
        )
        approval = next(
            (
                e
                for e in facts
                if acceptance is not None
                and e.event_id == acceptance.related_event_id
                and e.kind is EventKind.REWORK_APPROVED
                and e.occurred_at >= removed_at
            ),
            None,
        )
        released = [
            e
            for e in facts
            if approval is not None
            and e.kind is EventKind.RELEASE
            and e.related_event_id == approval.event_id
            and e.part_version == part.version
            and acceptance.occurred_at >= max(e.occurred_at, e.effective_at)
        ]
        if (
            approval is None
            or not released
            or not self.engine.qualify(part_id, assembly_id, slot_id, at_time, known).allowed
            or not self.engine.qualify(
                part_id, assembly_id, slot_id, acceptance.occurred_at, known
            ).allowed
            or approval
            != max(
                (e for e in facts if e.kind is EventKind.REWORK_APPROVED),
                key=lambda e: (e.effective_at, e.occurred_at),
            )
            or not self.engine.actor_allowed(actor_id, "return_removed_part", part, assembly, slot)
        ):
            raise AllocationError(
                "Removed unit lacks current rework, qualification and stock-acceptance evidence."
            )
        self._commit(
            "return_removed_part",
            actor_id,
            at_time,
            known,
            dict(self._allocations),
            quarantined=self._quarantined - {part_id},
            permits=self._used_permits | {return_event_id},
        )
