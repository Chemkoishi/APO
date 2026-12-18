"""Independent quality-eligibility and assembly-recovery model.

Rules and authority grants are inputs from a controlled source. Synthetic
examples in this package are mechanism tests, not manufacturing approvals.
"""

from .schema import (
    AcceptanceRule,
    Assembly,
    AssemblyOutput,
    Authority,
    Catalog,
    CombinationRule,
    Decision,
    Dependency,
    EvidenceRule,
    Event,
    EventKind,
    Order,
    Part,
    ProjectionRule,
    Scope,
    Slot,
    UseRule,
    Verdict,
)
from .engine import EligibilityEngine
from .ledger import AllocationLedger, AllocationError

__all__ = [
    "AcceptanceRule",
    "AllocationError",
    "AllocationLedger",
    "Assembly",
    "AssemblyOutput",
    "Authority",
    "Catalog",
    "EvidenceRule",
    "CombinationRule",
    "Decision",
    "Dependency",
    "EligibilityEngine",
    "Event",
    "EventKind",
    "Order",
    "Part",
    "ProjectionRule",
    "Scope",
    "Slot",
    "UseRule",
    "Verdict",
]
