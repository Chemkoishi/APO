"""Read JSON execution evidence as typed data for independent offline auditing."""

import json
from pathlib import Path

from .ledger import Allocation, LedgerRecord
from .schema import Event, EventKind, Scope


def trace_from_dict(payload):
    result = dict(payload)
    result["events"] = tuple(
        Event(**{**row, "kind": EventKind(row["kind"]), "scope": Scope(**row["scope"])})
        for row in payload["events"]
    )
    records = []
    for row in payload["ledger"]:
        allocations = tuple(
            Allocation(**{**a, "assignments": tuple(tuple(pair) for pair in a["assignments"])})
            for a in row["allocations"]
        )
        records.append(
            LedgerRecord(
                **{
                    **row,
                    "allocations": allocations,
                    "quarantined_parts": frozenset(row["quarantined_parts"]),
                    "used_permits": frozenset(row["used_permits"]),
                    "part_order_bindings": tuple(tuple(pair) for pair in row["part_order_bindings"]),
                }
            )
        )
    result["ledger"] = tuple(records)
    return result


def load_trace(path):
    return trace_from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
