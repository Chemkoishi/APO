"""Explicit identities, approved policies and time-aware external facts."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math


class Decision(str, Enum):
    ALLOWED = "allowed"
    DENIED = "denied"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class Reason:
    code: str
    evidence_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class Verdict:
    decision: Decision
    reasons: tuple[Reason, ...]

    @property
    def allowed(self) -> bool:
        return self.decision is Decision.ALLOWED

    def to_dict(self) -> dict:
        return {
            "decision": self.decision.value,
            "reasons": [{"code": r.code, "evidence_ids": list(r.evidence_ids)} for r in self.reasons],
        }


def verdict(decision: Decision, code: str, *evidence: str) -> Verdict:
    return Verdict(decision, (Reason(code, tuple(evidence)),))


def combine(verdicts: list[Verdict]) -> Verdict:
    status = Decision.ALLOWED
    if any(v.decision is Decision.DENIED for v in verdicts):
        status = Decision.DENIED
    elif any(v.decision is Decision.UNKNOWN for v in verdicts):
        status = Decision.UNKNOWN
    return Verdict(status, tuple(dict.fromkeys(r for v in verdicts for r in v.reasons)))


def time_value(value: float, name: str) -> None:
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative.")


@dataclass(frozen=True)
class Scope:
    """All nonempty selectors are intersected; an empty scope is universal.

    Universal scopes are useful for explicit authority grants. External events
    must have a nonempty selector and can never silently default to global.
    """

    part_ids: frozenset[str] = frozenset()
    batch_ids: frozenset[str] = frozenset()
    order_ids: frozenset[str] = frozenset()
    assembly_ids: frozenset[str] = frozenset()
    requirement_ids: frozenset[str] = frozenset()
    configuration_ids: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in (
            "part_ids",
            "batch_ids",
            "order_ids",
            "assembly_ids",
            "requirement_ids",
            "configuration_ids",
        ):
            object.__setattr__(self, name, frozenset(getattr(self, name)))

    @property
    def bounded(self) -> bool:
        return any(
            (
                self.part_ids,
                self.batch_ids,
                self.order_ids,
                self.assembly_ids,
                self.requirement_ids,
                self.configuration_ids,
            )
        )

    def matches(self, part: Part, assembly: Assembly, slot: Slot, order: Order) -> bool:
        return all(
            not choices or value in choices
            for choices, value in (
                (self.part_ids, part.part_id),
                (self.batch_ids, part.batch_id),
                (self.order_ids, order.order_id),
                (self.assembly_ids, assembly.assembly_id),
                (self.requirement_ids, slot.requirement_id),
                (self.configuration_ids, order.configuration_id),
            )
        )


class EventKind(str, Enum):
    RELEASE = "release"
    HOLD = "hold"
    RESTORE = "restore"
    REWORK_APPROVED = "rework_approved"
    REWORK_COMPLETED = "rework_completed"
    INSPECTION_PASSED = "inspection_passed"
    VERSION_EFFECTIVE = "version_effective"
    REPLACEMENT_APPROVED = "replacement_approved"
    ASSEMBLY_RELEASE = "assembly_release"
    EVIDENCE_REVOKED = "evidence_revoked"
    RETURN_TO_STOCK = "return_to_stock"
    FINAL_ACCEPTANCE = "final_acceptance"
    TRANSFER_APPROVED = "transfer_approved"


@dataclass(frozen=True)
class Authority:
    actor_id: str
    permissions: frozenset[str]
    scope: Scope = Scope()

    def __post_init__(self) -> None:
        object.__setattr__(self, "permissions", frozenset(self.permissions))


@dataclass(frozen=True)
class Part:
    part_id: str
    item_id: str
    version: str
    batch_id: str = ""
    available_from: float = 0.0
    provenance: str = "unconfirmed"
    owner_order_id: str | None = None
    shared_pool: bool = False
    structure_kind: str = "leaf"  # legacy leaf, assembly output, or explicitly unknown


@dataclass(frozen=True)
class Order:
    order_id: str
    configuration_id: str
    due_time: float | None = None
    priority: float = 1.0
    allow_reallocation: bool = False


@dataclass(frozen=True)
class Slot:
    slot_id: str
    requirement_id: str
    use_rule_id: str


@dataclass(frozen=True)
class Assembly:
    assembly_id: str
    order_id: str
    operation_id: str
    slots: tuple[Slot, ...]
    combination_rule_id: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "slots", tuple(self.slots))


@dataclass(frozen=True)
class UseRule:
    rule_id: str
    item_ids: frozenset[str]
    configuration_id: str
    requirement_id: str
    permitted_versions: frozenset[str]
    approved_by: str
    evidence_id: str
    known_at: float = 0.0
    effective_at: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "item_ids", frozenset(self.item_ids))
        object.__setattr__(self, "permitted_versions", frozenset(self.permitted_versions))


@dataclass(frozen=True)
class CombinationRule:
    rule_id: str
    configuration_id: str
    operation_id: str
    slot_ids: tuple[str, ...]
    version_combinations: frozenset[tuple[str, ...]]
    approved_by: str
    evidence_id: str
    # None explicitly means this rule imposes no additional serial-pair test.
    part_combinations: frozenset[tuple[str, ...]] | None = None
    known_at: float = 0.0
    effective_at: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "slot_ids", tuple(self.slot_ids))
        object.__setattr__(
            self, "version_combinations", frozenset(tuple(row) for row in self.version_combinations)
        )
        if self.part_combinations is not None:
            object.__setattr__(
                self, "part_combinations", frozenset(tuple(row) for row in self.part_combinations)
            )


@dataclass(frozen=True)
class Event:
    event_id: str
    kind: EventKind
    scope: Scope
    actor_id: str
    evidence_id: str
    occurred_at: float
    known_at: float
    effective_at: float
    related_event_id: str | None = None
    part_version: str | None = None
    rule_id: str | None = None
    permitted_versions: frozenset[str] | None = None
    approved_route: tuple[str, ...] = ()
    required_inspections: tuple[str, ...] = ()
    inspection_id: str | None = None
    replacement_part_id: str | None = None
    source_order_id: str | None = None
    destination_order_id: str | None = None
    valid_until: float | None = None
    # Actual work supporting this fact; issuing/learning a certificate may be later.
    work_completed_at: float | None = None
    evidence_rule_id: str | None = None
    work_task_id: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "approved_route", tuple(self.approved_route))
        object.__setattr__(self, "required_inspections", tuple(self.required_inspections))
        if self.permitted_versions is not None:
            object.__setattr__(self, "permitted_versions", frozenset(self.permitted_versions))


@dataclass(frozen=True)
class Dependency:
    source: str
    target: str
    relation: str


@dataclass(frozen=True)
class AssemblyOutput:
    """Controlled output identity; actual contents come from installed history."""

    part_id: str
    assembly_id: str
    approved_by: str
    evidence_id: str
    known_at: float = 0.0
    effective_at: float = 0.0
    qualification_mode: str = "live_source_and_fresh_release"


@dataclass(frozen=True)
class ProjectionRule:
    """Controlled application of descendant facts in a destination use context.

    scope selects the descendant in the destination assembly/order, using its
    original requirement. Requirement aliases apply only to restrictive facts;
    a release for a different requirement never becomes positive evidence.
    """

    rule_id: str
    origin_use_rule_id: str
    destination_use_rule_id: str
    mode: str
    approved_by: str
    evidence_id: str
    scope: Scope = Scope()
    requirement_ids: frozenset[str] = frozenset()
    assembly_context: str = "destination"
    configuration_context: str = "destination"
    additional_use_rule_id: str | None = None
    known_at: float = 0.0
    effective_at: float = 0.0

    def __post_init__(self):
        object.__setattr__(self, "requirement_ids", frozenset(self.requirement_ids))


@dataclass(frozen=True)
class EvidenceRule:
    rule_id: str
    task_id: str | None
    event_kind: EventKind
    scope: Scope
    permitted_versions: frozenset[str]
    approved_by: str
    evidence_id: str
    basis: str = "work_completion"
    known_at: float = 0.0
    effective_at: float = 0.0
    valid_until: float | None = None
    operation_ids: frozenset[str] = frozenset()

    def __post_init__(self):
        object.__setattr__(self, "permitted_versions", frozenset(self.permitted_versions))
        object.__setattr__(self, "operation_ids", frozenset(self.operation_ids))


@dataclass(frozen=True)
class AcceptanceRule:
    policy_id: str
    requirement_id: str
    order_id: str
    evidence_rule_ids: frozenset[str]
    assembly_ids: frozenset[str]
    approved_by: str
    evidence_id: str
    known_at: float = 0.0
    effective_at: float = 0.0
    valid_until: float | None = None

    def __post_init__(self):
        object.__setattr__(self, "evidence_rule_ids", frozenset(self.evidence_rule_ids))
        object.__setattr__(self, "assembly_ids", frozenset(self.assembly_ids))


@dataclass(frozen=True)
class TaskResultRule:
    """A version of a mandatory task result, permitting explicit methods."""

    policy_id: str
    requirement_id: str
    task_id: str
    event_kind: EventKind
    scope: Scope
    evidence_rule_ids: frozenset[str]
    approved_by: str
    evidence_id: str
    known_at: float = 0.0
    effective_at: float = 0.0
    valid_until: float | None = None

    def __post_init__(self):
        object.__setattr__(self, "evidence_rule_ids", frozenset(self.evidence_rule_ids))


@dataclass(frozen=True)
class Catalog:
    """One Part represents one traceable physical unit, never a type-level BOM."""

    parts: tuple[Part, ...]
    orders: tuple[Order, ...]
    assemblies: tuple[Assembly, ...]
    use_rules: tuple[UseRule, ...]
    combination_rules: tuple[CombinationRule, ...]
    authorities: tuple[Authority, ...]
    dependencies: tuple[Dependency, ...] = ()
    provenance: str = "unconfirmed"
    assembly_outputs: tuple[AssemblyOutput, ...] = ()
    projection_rules: tuple[ProjectionRule, ...] = ()
    evidence_mode: str = "legacy_synthetic"
    evidence_rules: tuple[EvidenceRule, ...] = ()
    acceptance_rules: tuple[AcceptanceRule, ...] = ()
    hold_flowdown: str = "unconfirmed"
    task_result_rules: tuple[TaskResultRule, ...] = ()

    def __post_init__(self) -> None:
        for name in (
            "parts",
            "orders",
            "assemblies",
            "use_rules",
            "combination_rules",
            "authorities",
            "dependencies",
            "assembly_outputs",
            "projection_rules",
            "evidence_rules",
            "acceptance_rules",
            "task_result_rules",
        ):
            object.__setattr__(self, name, tuple(getattr(self, name)))

    def validate(self) -> None:
        if self.hold_flowdown not in {"unconfirmed", "actual_genealogy"}:
            raise ValueError("Unknown order-scoped hold flowdown rule.")
        for records, key in (
            (self.parts, "part_id"),
            (self.orders, "order_id"),
            (self.assemblies, "assembly_id"),
            (self.use_rules, "rule_id"),
            (self.combination_rules, "rule_id"),
            (self.authorities, "actor_id"),
            (self.projection_rules, "rule_id"),
        ):
            identities = [getattr(record, key) for record in records]
            if any(not identity for identity in identities) or len(identities) != len(set(identities)):
                raise ValueError(f"Empty or duplicate {key}.")
        parts = {p.part_id for p in self.parts}
        orders = {o.order_id: o for o in self.orders}
        rules = {r.rule_id: r for r in self.use_rules}
        combos = {r.rule_id: r for r in self.combination_rules}
        actors = {a.actor_id for a in self.authorities}
        for part in self.parts:
            time_value(part.available_from, "available_from")
            if not part.item_id or not part.version:
                raise ValueError("Physical parts require an item and version.")
            if part.structure_kind not in {"leaf", "assembly", "unknown"}:
                raise ValueError("Unknown physical structure kind.")
            if part.owner_order_id is not None and (
                part.owner_order_id not in orders or part.shared_pool
            ):
                raise ValueError(
                    "Part ownership must name a known order and cannot also be shared stock."
                )
        for order in self.orders:
            if order.due_time is not None:
                time_value(order.due_time, "due_time")
            if not math.isfinite(order.priority) or order.priority <= 0:
                raise ValueError("Order priority must be positive and finite.")
        for rule in (*self.use_rules, *self.combination_rules):
            time_value(rule.known_at, "rule known_at")
            time_value(rule.effective_at, "rule effective_at")
            if not rule.evidence_id or rule.approved_by not in actors:
                raise ValueError("Policies require a known authority and evidence.")
        for rule in self.use_rules:
            if not rule.item_ids or not rule.permitted_versions:
                raise ValueError("Use rules require explicit items and permitted versions.")
        for rule in self.combination_rules:
            if not rule.slot_ids or len(set(rule.slot_ids)) != len(rule.slot_ids):
                raise ValueError("Combination roles must be unique.")
            if any(len(row) != len(rule.slot_ids) for row in rule.version_combinations):
                raise ValueError("Version combinations must describe every role.")
            if rule.part_combinations is not None and any(
                len(row) != len(rule.slot_ids) or not set(row) <= parts for row in rule.part_combinations
            ):
                raise ValueError("Serial combinations must reference every role and known parts.")
        for assembly in self.assemblies:
            if assembly.order_id not in orders:
                raise ValueError("Assembly references an unknown order.")
            slot_ids = tuple(s.slot_id for s in assembly.slots)
            if not slot_ids or len(set(slot_ids)) != len(slot_ids):
                raise ValueError("Assembly slots must be nonempty and unique.")
            if any(s.use_rule_id not in rules for s in assembly.slots):
                raise ValueError("Slot references an unknown use rule.")
            # Missing policy is a valid incomplete input and yields UNKNOWN.
            combo = combos.get(assembly.combination_rule_id)
            if combo is not None and combo.slot_ids != slot_ids:
                raise ValueError("Assembly roles and combination-policy roles differ.")
        if len({row.part_id for row in self.assembly_outputs}) != len(self.assembly_outputs) or len(
            {row.assembly_id for row in self.assembly_outputs}
        ) != len(self.assembly_outputs):
            raise ValueError(
                "An assembly output must identify one unique physical unit and source assembly."
            )
        by_part = {p.part_id: p for p in self.parts}
        assembly_ids = {a.assembly_id for a in self.assemblies}
        for output in self.assembly_outputs:
            if (
                output.part_id not in parts
                or output.assembly_id not in assembly_ids
                or by_part[output.part_id].structure_kind != "assembly"
            ):
                raise ValueError("Assembly output requires a declared composite unit and known source.")
            if not output.evidence_id or output.approved_by not in actors:
                raise ValueError("Assembly output policy requires an authority and evidence.")
            time_value(output.known_at, "output known_at")
            time_value(output.effective_at, "output effective_at")
        requirements = {rule.requirement_id for rule in self.use_rules} | {
            slot.requirement_id for a in self.assemblies for slot in a.slots
        }
        from .evidence import validate_catalog_evidence

        validate_catalog_evidence(self)
        for projection in self.projection_rules:
            if (
                projection.origin_use_rule_id not in rules
                or projection.destination_use_rule_id not in rules
                or projection.additional_use_rule_id is not None
                and projection.additional_use_rule_id not in rules
            ):
                raise ValueError("Projection refers to an unknown use rule.")
            if projection.mode not in {"propagate", "direct_only"}:
                raise ValueError("Unsupported controlled projection mode.")
            if projection.assembly_context not in {
                "origin",
                "destination",
            } or projection.configuration_context not in {"origin", "destination"}:
                raise ValueError("Projection contexts must explicitly choose origin or destination.")
            if projection.mode == "direct_only" and projection.additional_use_rule_id is not None:
                raise ValueError("A direct-only projection cannot silently impose an embedded use rule.")
            if (
                projection.additional_use_rule_id is not None
                and rules[projection.additional_use_rule_id].configuration_id
                != rules[projection.destination_use_rule_id].configuration_id
            ):
                raise ValueError(
                    "Additional embedded qualification must match the destination configuration."
                )
            if (
                not projection.evidence_id
                or projection.approved_by not in actors
                or not isinstance(projection.scope, Scope)
            ):
                raise ValueError("Projection requires an authority, scope and evidence.")
            if not projection.requirement_ids <= requirements:
                raise ValueError("Projection requirement aliases reference unknown requirements.")
            selectors = (
                (projection.scope.part_ids, parts),
                (projection.scope.batch_ids, {part.batch_id for part in self.parts if part.batch_id}),
                (projection.scope.order_ids, orders),
                (projection.scope.assembly_ids, {a.assembly_id for a in self.assemblies}),
                (projection.scope.requirement_ids, requirements),
                (projection.scope.configuration_ids, {order.configuration_id for order in self.orders}),
            )
            if any(not set(selected) <= set(known) for selected, known in selectors):
                raise ValueError("Projection scope references unknown identities.")
            time_value(projection.known_at, "projection known_at")
            time_value(projection.effective_at, "projection effective_at")
        graph: dict[str, set[str]] = {}
        for edge in self.dependencies:
            if not edge.source or not edge.target or not edge.relation:
                raise ValueError("Dependency edges require source, target and relation.")
            graph.setdefault(edge.source, set()).add(edge.target)
        for assembly in self.assemblies:
            graph.setdefault(f"assembly:{assembly.assembly_id}", set()).add(f"order:{assembly.order_id}")
        for output in self.assembly_outputs:
            graph.setdefault(f"assembly:{output.assembly_id}", set()).add(f"part:{output.part_id}")
        visiting: set[str] = set()
        finished: set[str] = set()

        def visit(node: str) -> None:
            if node in visiting:
                raise ValueError("Dependency graph contains a cycle.")
            if node in finished:
                return
            visiting.add(node)
            for successor in graph.get(node, ()):
                visit(successor)
            visiting.remove(node)
            finished.add(node)

        for node in graph:
            visit(node)
