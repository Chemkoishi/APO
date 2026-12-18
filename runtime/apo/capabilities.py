"""Reject event validity clauses for which the frozen execution has no semantics."""

from collections.abc import Mapping

VERSION = "explicit-event-validity-capability-v14-1"
SUPPORTED_EXPIRY_KINDS = frozenset({"transfer_approved"})


def _child(path, key):
    return path + "/" + str(key).replace("~", "~0").replace("/", "~1")


def _issues(value, path):
    issues = []
    if isinstance(value, Mapping):
        # Restrict the check to event records; controlled methods and result
        # policies have their own implemented validity windows.
        if all(key in value for key in ("event_id", "kind", "scope", "actor_id")):
            kind = value["kind"]
            if value.get("valid_until") is not None and kind not in SUPPORTED_EXPIRY_KINDS:
                issues.append(
                    {
                        "path": _child(path, "valid_until"),
                        "event_id": value["event_id"],
                        "kind": kind,
                        "code": "UNSUPPORTED_EVENT_VALIDITY_CLAUSE",
                        "severity": "error",
                        "detail": "This execution version implements event expiry only for transfer approvals. Retain this clause as unresolved; do not silently treat this authorization or fact as indefinite.",
                    }
                )
        for key, child in value.items():
            issues.extend(_issues(child, _child(path, key)))
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            issues.extend(_issues(child, _child(path, index)))
    return issues


def review_input_terms(observation, conditions=None):
    issues = _issues(observation, "/observation")
    if conditions is not None:
        issues.extend(_issues(conditions, "/conditions"))
    return {
        "version": VERSION,
        "ready": not issues,
        "issues": issues,
        "supported_event_expiry_kinds": sorted(SUPPORTED_EXPIRY_KINDS),
        "scope": "Supplemental capability check, not a substitute for provenance, history, authority, scope, qualification or execution validation. No input clauses are removed or rewritten.",
    }
