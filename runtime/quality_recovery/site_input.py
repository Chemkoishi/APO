"""Strict, provenance-aware JSON ingress. No simulator outcomes enter site history."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import MISSING, asdict, dataclass, fields, is_dataclass
from datetime import datetime
from enum import Enum
import json
import math
from pathlib import Path
import types
from functools import lru_cache
from typing import Union, get_args, get_origin, get_type_hints

from .engine import EligibilityEngine
from .ledger import AllocationLedger, LedgerRecord
from .operational_schema import ObservedTask, WorkSnapshot
from .planning_schema import PlanCase, PlanContract
from .schema import (
    AcceptanceRule,
    TaskResultRule,
    EvidenceRule,
    Assembly,
    AssemblyOutput,
    Authority,
    Catalog,
    CombinationRule,
    Dependency,
    ProjectionRule,
    Event,
    EventKind,
    Order,
    Part,
    UseRule,
)
from .schedule_audit import audit_run
from .scheduling_schema import (
    Delivery,
    RecoveryScenario,
    Resource,
    RouteRevision,
    SimulationOutcome,
    Task,
    TaskKind,
    WorkEstimate,
)


VERSION = "quality-recovery-input-v1"
HISTORY_MODES = {"site_history", "synthetic_observation"}
MODES = {"synthetic_validation", *HISTORY_MODES}
SOURCE_KINDS = {"site_fact", "controlled_rule", "synthetic", "unconfirmed"}
PROVENANCE_TYPES = {
    RecoveryScenario,
    WorkEstimate,
    RouteRevision,
    Catalog,
    Part,
    Order,
    Assembly,
    UseRule,
    CombinationRule,
    Authority,
    Dependency,
    AssemblyOutput,
    Task,
    Resource,
    Delivery,
    Event,
    SimulationOutcome,
    LedgerRecord,
    ObservedTask,
    WorkSnapshot,
    ProjectionRule,
    PlanCase,
    PlanContract,
    EvidenceRule,
    AcceptanceRule,
    TaskResultRule,
}
POLICY_TYPES = {
    RouteRevision,
    WorkEstimate,
    Authority,
    UseRule,
    CombinationRule,
    AssemblyOutput,
    Task,
    Delivery,
    ProjectionRule,
    EvidenceRule,
    AcceptanceRule,
    TaskResultRule,
}
FACT_TYPES = {Part, Event, LedgerRecord, ObservedTask, WorkSnapshot}
PHYSICAL_FACTS = {
    EventKind.REWORK_COMPLETED,
    EventKind.INSPECTION_PASSED,
    EventKind.RELEASE,
    EventKind.ASSEMBLY_RELEASE,
    EventKind.FINAL_ACCEPTANCE,
    EventKind.RETURN_TO_STOCK,
}
_INVALID = object()
_hints = lru_cache(None)(get_type_hints)
IDENTITY_FIELDS = {
    Part: ("part_id",),
    Order: ("order_id",),
    Assembly: ("assembly_id",),
    UseRule: ("rule_id",),
    CombinationRule: ("rule_id",),
    Authority: ("actor_id",),
    Task: ("task_id",),
    Resource: ("resource_id",),
    Delivery: ("order_id",),
    AssemblyOutput: ("part_id", "assembly_id"),
    Event: ("event_id",),
    SimulationOutcome: ("task_id",),
    LedgerRecord: ("sequence",),
    ObservedTask: ("task_id",),
    ProjectionRule: ("rule_id",),
    EvidenceRule: ("rule_id",),
    AcceptanceRule: ("policy_id",),
    TaskResultRule: ("policy_id",),
    WorkEstimate: ("estimate_id",),
    RouteRevision: ("revision_id",),
}


def child(path, key):
    return path + "/" + str(key).replace("~", "~0").replace("/", "~1")


@dataclass(frozen=True)
class InputIssue:
    path: str
    code: str
    severity: str
    detail: str


class InputNotReady(ValueError):
    pass


class _Decoder:
    def __init__(self, mode):
        self.mode, self.issues, self.sources = mode, [], {}

    def issue(self, path, code, detail, severity="error"):
        self.issues.append(InputIssue(path or "/", code, severity, detail))

    def source(self, value, path, cls=None):
        if not isinstance(value, dict):
            self.issue(path, "SOURCE_MISSING", "缺少逐记录来源，记录未被删除。", "unconfirmed")
            return
        allowed = {"kind", "system", "record_id", "basis", "work_task_id"}
        for key in value.keys() - allowed:
            self.issue(child(path, key), "SOURCE_FIELD_UNKNOWN", "未识别的来源字段。")
        kind = value.get("kind")
        if not isinstance(kind, str) or kind not in SOURCE_KINDS:
            self.issue(child(path, "kind"), "SOURCE_KIND_INVALID", "来源类型必须明确。")
            kind = None
        for key in ("system", "record_id"):
            if not isinstance(value.get(key), str) or not value[key].strip():
                self.issue(
                    child(path, key),
                    "SOURCE_REFERENCE_MISSING",
                    "需要来源系统／文件和原始记录号。",
                    "unconfirmed",
                )
        for key in ("basis", "work_task_id"):
            if (
                key in value
                and value[key] is not None
                and (not isinstance(value[key], str) or not value[key].strip())
            ):
                self.issue(
                    child(path, key), "SOURCE_VALUE_INVALID", "来源关联字段必须为非空文本或空值。"
                )
        if kind == "unconfirmed":
            self.issue(path, "SOURCE_UNCONFIRMED", "来源尚待确认。", "unconfirmed")
        if self.mode == "site_history":
            if kind == "synthetic":
                self.issue(path, "SYNTHETIC_IN_SITE_HISTORY", "合成记录不能作为现场事实或授权。")
            definition = cls is Event and path.startswith("/scenario/conditional_events/")
            if (cls in POLICY_TYPES or definition) and kind not in {"controlled_rule", "unconfirmed"}:
                self.issue(path, "POLICY_SOURCE_REQUIRED", "规则、权限及工艺需要受控依据。")
            if cls in FACT_TYPES and not definition and kind not in {"site_fact", "unconfirmed"}:
                self.issue(path, "FACT_SOURCE_REQUIRED", "实物或历史事实需要实际记录来源。")
        self.sources[path.removesuffix("/_source")] = deepcopy(value)

    def decode(self, cls, value, path):
        if cls is type(None):
            return None if value is None else self.bad_type(path, "空值")
        origin, args = get_origin(cls), get_args(cls)
        if origin in (Union, types.UnionType):
            if value is None and type(None) in args:
                return None
            choices = [arg for arg in args if arg is not type(None)]
            if len(choices) == 1:
                return self.decode(choices[0], value, path)
            return self.bad_type(path, "已支持的可空类型")
        if cls is str:
            return value if isinstance(value, str) else self.bad_type(path, "文本")
        if cls is bool:
            return value if type(value) is bool else self.bad_type(path, "布尔值")
        if cls is int:
            return value if type(value) is int else self.bad_type(path, "整数")
        if cls is float:
            try:
                finite = type(value) in (int, float) and math.isfinite(value)
            except OverflowError:
                finite = False
            if not finite:
                return self.bad_type(path, "有限数值；不接受文本数值或布尔值")
            return float(value)
        if isinstance(cls, type) and issubclass(cls, Enum):
            try:
                return cls(value)
            except (ValueError, TypeError):
                self.issue(path, "ENUM_VALUE_UNSUPPORTED", "未支持的枚举值；没有转换成默认行为。")
                return _INVALID
        if origin in (tuple, frozenset, list):
            if not isinstance(value, list):
                return self.bad_type(path, "JSON 数组")
            variable = origin is not tuple or len(args) == 2 and args[1] is Ellipsis
            if not variable and len(value) != len(args):
                self.issue(path, "TUPLE_LENGTH_INVALID", "记录列数与契约不符。")
                return _INVALID
            decoded = [
                self.decode(args[0] if variable else args[i], row, child(path, i))
                for i, row in enumerate(value)
            ]
            if any(row is _INVALID for row in decoded):
                return _INVALID
            if variable and args[0] in IDENTITY_FIELDS:
                identities = (
                    (("task_id", "route_revision_id"),)
                    if args[0] is SimulationOutcome
                    else tuple((key,) for key in IDENTITY_FIELDS[args[0]])
                )
                for identity_fields in identities:
                    identity = identity_fields[0]
                    seen = {}
                    for i, row in enumerate(decoded):
                        key = tuple(getattr(row, name) for name in identity_fields)
                        if key in seen:
                            self.issue(
                                child(child(path, i), identity),
                                "RECORD_ID_DUPLICATE",
                                "身份重复；首条记录位于 " + child(child(path, seen[key]), identity),
                            )
                        seen[key] = i
            if origin is frozenset:
                if len(set(decoded)) != len(decoded):
                    self.issue(path, "SET_VALUE_DUPLICATE", "集合字段有重复项。")
                return frozenset(decoded)
            return tuple(decoded) if origin is tuple else decoded
        if origin is dict:
            if not isinstance(value, dict):
                return self.bad_type(path, "JSON 对象")
            decoded = {}
            for key, row in value.items():
                k = self.decode(args[0], key, path)
                v = self.decode(args[1], row, child(path, key))
                if k is _INVALID or v is _INVALID:
                    return _INVALID
                decoded[k] = v
            return decoded
        if is_dataclass(cls):
            return self.record(cls, value, path)
        raise TypeError(f"No strict input decoder for {cls!r}")

    def bad_type(self, path, expected):
        self.issue(path, "FIELD_TYPE_INVALID", "需要" + expected + "。")
        return _INVALID

    def record(self, cls, value, path):
        if not isinstance(value, dict):
            return self.bad_type(path, "逐记录对象")
        raw = dict(value)
        source = raw.pop("_source", None)
        if cls in PROVENANCE_TYPES or source is not None:
            self.source(source, child(path, "_source"), cls)
        specs = {f.name: f for f in fields(cls)}
        for key in raw.keys() - specs.keys():
            self.issue(child(path, key), "FIELD_UNKNOWN", "字段不在输入契约中；原记录保留。")
        if cls is Part:
            if "structure_kind" not in raw:
                raw["structure_kind"] = "unknown"
            if raw["structure_kind"] == "unknown":
                self.issue(
                    child(path, "structure_kind"),
                    "PHYSICAL_STRUCTURE_UNCONFIRMED",
                    "未确认叶件或装配产出；不沿用旧数据的叶件默认值。",
                    "unconfirmed",
                )
            if raw.get("owner_order_id") is None and raw.get("shared_pool") is not True:
                self.issue(
                    path, "STOCK_OWNERSHIP_UNCONFIRMED", "未明确归属订单或共享库存依据。", "unconfirmed"
                )
        provenance = raw.get("provenance", "")
        if (
            self.mode == "site_history"
            and isinstance(provenance, str)
            and any(marker in provenance.lower() for marker in ("synthetic", "unconfirmed"))
        ):
            self.issue(
                child(path, "provenance"),
                "PROVENANCE_DECLARATION_CONFLICT",
                "原记录声明为合成或待确认，不能仅改入口标签当作现场证据。",
            )
        explicit = {
            Authority: {"scope"},
            AssemblyOutput: {"qualification_mode", "known_at", "effective_at"},
            EvidenceRule: {"basis", "known_at", "effective_at", "valid_until"},
            AcceptanceRule: {"known_at", "effective_at", "valid_until"},
            TaskResultRule: {"known_at", "effective_at", "valid_until", "scope"},
            ProjectionRule: {
                "scope",
                "requirement_ids",
                "assembly_context",
                "configuration_context",
                "additional_use_rule_id",
                "known_at",
                "effective_at",
            },
            UseRule: {"known_at", "effective_at"},
            CombinationRule: {"part_combinations", "known_at", "effective_at"},
            Part: {"batch_id", "available_from"},
            Order: {"due_time", "priority", "allow_reallocation"},
            Task: {"predecessors", "release_time", "required", "quality_needs", "interruption_policy"},
            Resource: {"windows"},
            Delivery: set() if raw.get("acceptance_requirement_ids") else {"acceptance_event_ids"},
        }
        for key in explicit.get(cls, set()):
            if key not in raw:
                self.issue(
                    child(path, key),
                    "CONTROLLED_VALUE_MISSING",
                    "受控条件不能由兼容默认值代填。",
                    "unconfirmed",
                )
        if (
            self.mode == "site_history"
            and cls is Delivery
            and not (raw.get("acceptance_event_ids") or raw.get("acceptance_requirement_ids"))
        ):
            self.issue(
                child(path, "acceptance_event_ids"),
                "DELIVERY_ACCEPTANCE_REQUIREMENT_UNCONFIRMED",
                "需要明确合格交付依据，不能只以生产完工作为现场交付。",
                "unconfirmed",
            )
        if cls is Resource and isinstance(raw.get("windows"), list):
            windows = []
            for i, row in enumerate(raw["windows"]):
                if isinstance(row, list) and len(row) == 2 and row[1] == "unbounded":
                    # The only supported nonfinite marker, confined to a calendar end.
                    windows.append([row[0], 1e300])
                else:
                    windows.append(row)
            raw["windows"] = windows
        hints, kwargs, invalid = _hints(cls), {}, False
        for key, spec in specs.items():
            if key not in raw:
                if spec.default is MISSING and spec.default_factory is MISSING:
                    self.issue(child(path, key), "FIELD_REQUIRED", "缺少必填字段。")
                    invalid = True
                continue
            row = self.decode(hints[key], raw[key], child(path, key))
            invalid |= row is _INVALID
            kwargs[key] = row
        if invalid:
            return _INVALID
        try:
            result = cls(**kwargs)
            if cls is Resource and "windows" in raw:
                restored = tuple(
                    (left, math.inf if original[1] == "unbounded" else right)
                    for (left, right), original in zip(result.windows, value["windows"])
                )
                result = Resource(result.resource_id, restored)
            return result
        except (TypeError, ValueError) as exc:
            self.issue(path, "RECORD_INVALID", str(exc))
            return _INVALID


@dataclass(frozen=True)
class WorkSegment:
    task_id: str
    kind: TaskKind
    start: float
    end: float
    resources: tuple[str, ...]
    part_ids: tuple[str, ...]
    assignments: dict[str, str]
    end_reason: str
    route_revision_id: str | None = None


PROVENANCE_TYPES.add(WorkSegment)
FACT_TYPES.add(WorkSegment)


@dataclass(frozen=True)
class TraceMetrics:
    order_completion: dict[str, float | None]
    order_valid: dict[str, bool]
    order_first_completion: dict[str, float]
    unfulfilled_orders: int
    unfinished_required_tasks: int
    weighted_tardiness: float
    makespan: float
    plan_changes: int
    quality_pauses: int
    terminal_reason: str | None


ACTION_FIELDS = {
    "dispatch": {
        "task_id": str,
        "resources": tuple[str, ...],
        "assignments": dict[str, str],
        "released_reservations": tuple[str, ...],
    },
    "completed": {"task_id": str, "emitted_event_ids": tuple[str, ...]},
    "pause": {
        "task_id": str,
        "trigger_event_id": str | None,
        "trigger_event_ids": tuple[str, ...],
        "marginal_trigger_event_ids": tuple[str, ...],
    },
    "quality_fact_effective": {"event_id": str},
    "transfer_approval_expired": {"event_id": str},
    "controlled_policy_boundary": {"policy_id": str, "policy_kind": str},
    "work_estimate_applied": {
        "task_id": str,
        "estimate_id": str,
        "previous_remaining": float,
        "remaining": float,
    },
}


def _trace(decoder, raw, path="/history"):
    if not isinstance(raw, dict):
        return decoder.bad_type(path, "执行历史对象")
    decoder.source(raw.get("_source"), child(path, "_source"), LedgerRecord)
    specs = {
        "metrics": TraceMetrics,
        "evaluation_time": float,
        "segments": tuple[WorkSegment, ...],
        "actions": list[dict],
        "events": tuple[Event, ...],
        "ledger": tuple[LedgerRecord, ...],
        "steps": int,
        "blockers": dict,
        "inference_seconds": float,
        "work_snapshot": WorkSnapshot,
    }
    for key in raw.keys() - specs.keys() - {"_source"}:
        decoder.issue(child(path, key), "TRACE_FIELD_UNKNOWN", "未识别的执行历史字段。")
    result = {}
    for key, cls in specs.items():
        if key in {"blockers", "inference_seconds"} or key == "work_snapshot" and key not in raw:
            continue
        if key not in raw:
            decoder.issue(child(path, key), "FIELD_REQUIRED", "缺少执行历史字段。")
            continue
        if key == "actions":
            actions = []
            if not isinstance(raw[key], list):
                decoder.bad_type(child(path, key), "动作数组")
                continue
            for i, action in enumerate(raw[key]):
                action_path = child(child(path, key), i)
                if not isinstance(action, dict):
                    decoder.bad_type(action_path, "动作记录")
                    continue
                decoder.source(action.get("_source"), child(action_path, "_source"), WorkSegment)
                kind = action.get("action")
                if not isinstance(kind, str) or kind not in ACTION_FIELDS:
                    decoder.issue(
                        child(action_path, "action"), "ACTION_UNSUPPORTED", "未识别的历史动作。"
                    )
                    continue
                action_specs = {"at_time": float, "action": str, **ACTION_FIELDS[kind]}
                if kind == "pause" and "trigger_policy_ids" in action:
                    action_specs["trigger_policy_ids"] = tuple[str, ...]
                for name in action.keys() - action_specs.keys() - {"_source"}:
                    decoder.issue(child(action_path, name), "ACTION_FIELD_UNKNOWN", "未识别的动作字段。")
                row = {}
                for name, dtype in action_specs.items():
                    if name not in action:
                        decoder.issue(child(action_path, name), "FIELD_REQUIRED", "缺少动作字段。")
                    else:
                        row[name] = decoder.decode(dtype, action[name], child(action_path, name))
                actions.append(row)
            result[key] = actions
        else:
            result[key] = decoder.decode(cls, raw[key], child(path, key))
    if "segments" in result and result["segments"] is not _INVALID:
        result["segments"] = [{**asdict(row), "kind": row.kind.value} for row in result["segments"]]
        for row in result["segments"]:
            if row.get("route_revision_id") is None:
                row.pop("route_revision_id", None)
    if "metrics" in result and result["metrics"] is not _INVALID:
        result["metrics"] = asdict(result["metrics"])
    for key in ("evaluation_time", "steps"):
        if key in result and result[key] is not _INVALID and result[key] < 0:
            decoder.issue(child(path, key), "HISTORY_VALUE_NEGATIVE", "历史截止时点和步数不能为负值。")
    result["blockers"] = deepcopy(raw.get("blockers", {}))
    return result


class ImportedInput:
    def __init__(self, raw, decoder, scenario=None, history=None, audit=None):
        self._raw, self._scenario, self._history = deepcopy(raw), scenario, history
        self.mode = raw.get("mode") if isinstance(raw, dict) else None
        self.issues, self.sources, self.audit = tuple(decoder.issues), deepcopy(decoder.sources), audit

    @property
    def ready(self):
        return not self.issues and self._scenario is not None

    @property
    def status(self):
        if any(row.severity == "error" for row in self.issues):
            return "rejected"
        if not self.ready:
            return "needs_information"
        return (
            "ready_history"
            if self.mode == "site_history"
            else "ready_observation"
            if self.mode == "synthetic_observation"
            else "ready_synthetic"
        )

    def report(self):
        scenario = self._raw.get("scenario", {}) if isinstance(self._raw, dict) else {}
        catalog = scenario.get("catalog", {}) if isinstance(scenario, dict) else {}
        orders = catalog.get("orders", []) if isinstance(catalog, dict) else []
        return {
            "schema_version": VERSION,
            "mode": self.mode,
            "status": self.status,
            "ready": self.ready,
            "issues": [asdict(row) for row in self.issues],
            "record_sources": deepcopy(self.sources),
            "retained_order_ids": [row.get("order_id") for row in orders if isinstance(row, dict)],
            "raw_input": deepcopy(self._raw),
            "history_audit": deepcopy(self.audit),
            "scope": "Declared source references and model consistency; no independent authentication of plant documents.",
        }

    def synthetic_scenario(self):
        if not self.ready or self.mode != "synthetic_validation":
            raise InputNotReady("输入未完成核对，或不是合成验证用途。")
        return self._scenario

    def history_snapshot(self, *, event_ids=()):
        if not self.ready or self.mode not in HISTORY_MODES or not self.audit or not self.audit["valid"]:
            raise InputNotReady("现场历史输入尚未通过完整性与合法性核对。")
        engine = EligibilityEngine(self._scenario.catalog, self._history["events"])
        ledger = AllocationLedger.from_records(engine, self._history["ledger"])
        completed = {
            row["task_id"]: row["at_time"]
            for row in self._history["actions"]
            if row["action"] == "completed"
        }
        from .route_revisions import tasks_at

        engine.bind_work(
            tasks_at(self._scenario, self._history["evaluation_time"], completed), completed
        )
        at = self._history["evaluation_time"]
        qualifications = [
            {
                "part_id": p.part_id,
                "assembly_id": a.assembly_id,
                "slot_id": s.slot_id,
                "order_id": a.order_id,
                "qualification": engine.qualify(p.part_id, a.assembly_id, s.slot_id, at).to_dict(),
            }
            for a in engine.catalog.assemblies
            for s in a.slots
            for p in engine.catalog.parts
            if p.item_id in engine.use_rules[s.use_rule_id].item_ids
        ]
        assignments = ledger.assignments_at(at)
        return {
            "at_time": at,
            "knowledge_time": at,
            "qualification": qualifications,
            "actual_assignments": assignments,
            "genealogy": {
                p.part_id: sorted(engine.physical_units(p.part_id, at))
                for p in engine.catalog.parts
                if p.structure_kind == "assembly"
            },
            "assembly_readiness": {aid: ledger.readiness(aid, at).to_dict() for aid in assignments},
            "delivery": deepcopy(self._history["metrics"]),
            "history_audit": deepcopy(self.audit),
            "current_event_impacts": [
                engine.impact(eid, at, assignments=assignments) for eid in event_ids
            ],
            "scope": "Read-only verified history and current-state impact, not a new production plan or a historical before-reaction snapshot.",
        }

    def decision_session(self, *, planner_actor, shop_actor):
        from .operational import OperationalSession

        return OperationalSession(self, planner_actor=planner_actor, shop_actor=shop_actor)


def _json_values(decoder, value, path=""):
    if isinstance(value, dict):
        for key, row in value.items():
            if not isinstance(key, str):
                decoder.issue(path, "JSON_KEY_INVALID", "JSON 字段名必须是文本。")
            _json_values(decoder, row, child(path, key))
    elif isinstance(value, list):
        for i, row in enumerate(value):
            _json_values(decoder, row, child(path, i))
    elif value is not None and type(value) not in (str, int, float, bool):
        decoder.issue(path, "JSON_VALUE_INVALID", "需要原生 JSON 值。")
    elif type(value) is float and not math.isfinite(value):
        decoder.issue(path, "NONFINITE_VALUE", "不接受 NaN 或无穷数值。")


def parse_document(raw):
    mode = raw.get("mode") if isinstance(raw, dict) else None
    decoder = _Decoder(mode)
    _json_values(decoder, raw)
    if not isinstance(raw, dict):
        decoder.issue("/", "DOCUMENT_OBJECT_REQUIRED", "输入必须是 JSON 对象。")
        return ImportedInput(raw, decoder)
    for key in raw.keys() - {"schema_version", "mode", "time_basis", "scenario", "history"}:
        decoder.issue(child("", key), "DOCUMENT_FIELD_UNKNOWN", "未识别的入口字段。")
    if raw.get("schema_version") != VERSION:
        decoder.issue("/schema_version", "SCHEMA_VERSION_UNSUPPORTED", "输入版本不受支持。")
    if not isinstance(mode, str) or mode not in MODES:
        decoder.issue("/mode", "INPUT_MODE_UNSUPPORTED", "需要合成验证、合成观察或现场历史用途。")
    basis = raw.get("time_basis")
    if not isinstance(basis, dict) or set(basis) != {"origin", "unit"}:
        decoder.issue("/time_basis", "TIME_BASIS_REQUIRED", "需要带时区的时间原点及统一单位。")
    else:
        try:
            origin = datetime.fromisoformat(basis["origin"])
            if origin.tzinfo is None:
                raise ValueError("timezone missing")
        except (ValueError, TypeError):
            decoder.issue(
                "/time_basis/origin", "TIME_ORIGIN_INVALID", "时间原点须为带时区的 ISO 日期时间。"
            )
        if not isinstance(basis["unit"], str) or basis["unit"] not in {
            "seconds",
            "minutes",
            "hours",
            "synthetic",
        }:
            decoder.issue("/time_basis/unit", "TIME_UNIT_UNSUPPORTED", "时间单位不受支持。")
        if mode == "site_history" and basis["unit"] == "synthetic":
            decoder.issue(
                "/time_basis/unit", "SYNTHETIC_TIME_IN_SITE_HISTORY", "现场历史需使用实际时间单位。"
            )
    scenario = decoder.decode(RecoveryScenario, raw.get("scenario"), "/scenario")
    history = _trace(decoder, raw["history"]) if raw.get("history") is not None else None
    if scenario is _INVALID:
        scenario = None
    if scenario is not None:
        if mode == "site_history" and scenario.catalog.hold_flowdown != "actual_genealogy":
            decoder.issue(
                "/scenario/catalog/hold_flowdown",
                "HOLD_FLOWDOWN_NOT_DECLARED",
                "已确认限定订单的部件暂停须按实际装入谱系传递。",
                "unconfirmed",
            )
        if mode == "site_history" and scenario.catalog.evidence_mode != "controlled":
            decoder.issue(
                "/scenario/catalog/evidence_mode",
                "INSPECTION_COVERAGE_UNCONFIRMED",
                "现场历史需要受控检验能力和交付依据；兼容合成模式不能作为现场规则。",
                "unconfirmed",
            )
        try:
            # A required future acceptance identity is a delivery requirement,
            # not a fact already observed in a closed historical journal.
            scenario.validate(allow_unobserved_acceptance=mode in HISTORY_MODES)
        except (ValueError, KeyError, TypeError, RecursionError) as exc:
            decoder.issue("/scenario", "SCENARIO_CONSTRAINT_INVALID", str(exc))
    audit = None
    if mode in HISTORY_MODES:
        if (
            scenario is not None
            and history is not None
            and any(row.known_at > history["evaluation_time"] for row in scenario.route_revisions)
        ):
            decoder.issue(
                "/scenario/route_revisions",
                "UNOBSERVED_ROUTE_REVISION",
                "观察历史不能预载尚未获知的路线修订。",
            )
        if (
            scenario is not None
            and history is not None
            and any(row.known_at > history["evaluation_time"] for row in scenario.work_estimates)
        ):
            decoder.issue(
                "/scenario/work_estimates",
                "UNOBSERVED_WORK_ESTIMATE",
                "观察历史不能预载尚未获知的工时修订。",
            )
        if (
            scenario is not None
            and history is not None
            and any(
                row.known_at > history["evaluation_time"] for row in scenario.catalog.task_result_rules
            )
        ):
            decoder.issue(
                "/scenario/catalog/task_result_rules",
                "UNOBSERVED_TASK_RESULT_RULE",
                "观察历史不能预载尚未获知的检验要求版本。",
            )
        if scenario is not None and scenario.outcomes:
            decoder.issue(
                "/scenario/outcomes",
                "ORACLE_OUTCOMES_IN_SITE_HISTORY",
                "现场历史只能使用实际记录，不接受模拟检验结果。",
            )
        if history is None:
            decoder.issue(
                "/history",
                "HISTORY_REQUIRED",
                "现场历史需有实际作业、实物账本及事实记录。",
                "unconfirmed",
            )
        if scenario is not None and history is not None and not decoder.issues:
            try:
                declared = {}
                for name in ("initial_events", "external_events"):
                    for i, event in enumerate(getattr(scenario, name)):
                        declared[event.event_id] = decoder.sources[f"/scenario/{name}/{i}"]
                for i, event in enumerate(history["events"]):
                    if (
                        event.event_id in declared
                        and declared[event.event_id] != decoder.sources[f"/history/events/{i}"]
                    ):
                        decoder.issue(
                            f"/history/events/{i}/_source",
                            "EVENT_SOURCE_CONFLICT",
                            "同一事实在情境与历史中的来源或作业关联不一致。",
                        )
                _site_work_evidence(decoder, scenario, history)
                if not decoder.issues:
                    audit = audit_run(scenario, history, recorded_work=mode == "site_history")
                    if not audit["valid"]:
                        decoder.issue(
                            "/history",
                            "HISTORY_AUDIT_FAILED",
                            "历史记录的独立核查未通过，详见核查明细。",
                        )
                    elif history.get("work_snapshot") is not None:
                        from .operational import validate_work_snapshot

                        for issue in validate_work_snapshot(scenario, history):
                            decoder.issue(issue["path"], issue["code"], issue["detail"])
            except (KeyError, ValueError, TypeError, IndexError, AttributeError, StopIteration) as exc:
                decoder.issue("/history", "HISTORY_CONSTRAINT_INVALID", str(exc))
    return ImportedInput(raw, decoder, scenario, history, audit)


def _site_work_evidence(decoder, scenario, history):
    """Actual work links are checked independently of simulator outcome templates."""
    completed = {
        row["task_id"]: row["at_time"] for row in history["actions"] if row["action"] == "completed"
    }
    from .route_revisions import tasks_at

    tasks = tasks_at(scenario, history["evaluation_time"], completed)
    engine = EligibilityEngine(scenario.catalog, history["events"])
    ledger = AllocationLedger.from_records(engine, history["ledger"])
    engine.bind_work(tasks, completed)
    evaluation = history["evaluation_time"]

    def ancestors(tid):
        seen, pending = set(), list(tasks[tid].predecessors)
        while pending:
            pid = pending.pop()
            if pid not in seen:
                seen.add(pid)
                pending.extend(tasks[pid].predecessors)
        return seen

    for i, event in enumerate(history["events"]):
        path = f"/history/events/{i}"
        source = decoder.sources[path]
        from .evidence import evidence_error

        problem = evidence_error(engine, event)
        if problem:
            severity = (
                "unconfirmed"
                if problem in {"EVIDENCE_CAPABILITY_MISSING", "EVIDENCE_WORK_BINDING_MISSING"}
                else "error"
            )
            decoder.issue(
                path, problem, "该质量依据没有满足其受控检验能力、工作关联、版本或范围。", severity
            )
        if event.occurred_at > evaluation or event.known_at > evaluation:
            decoder.issue(
                path,
                "FACT_NOT_KNOWN_AT_HISTORY_CUTOFF",
                "历史输入包含截止时点尚未发生或尚未知晓的事实。",
            )
        if event.kind not in PHYSICAL_FACTS:
            continue
        basis = source.get("basis")
        if basis == "prior_record" and event.occurred_at == 0 and event.known_at == 0:
            if source.get("work_task_id") is not None:
                decoder.issue(
                    path, "PRIOR_RECORD_WORK_LINK_CONFLICT", "期初外部依据不能同时声称当前任务完工。"
                )
            continue
        if basis != "recorded_task":
            decoder.issue(
                path + "/_source/basis",
                "FACT_WORK_BASIS_MISSING",
                "需要实际任务依据；只有时间原点的期初证据可注明 prior_record。",
                "unconfirmed",
            )
            continue
        tid = source.get("work_task_id")
        if scenario.catalog.evidence_mode == "controlled" and event.work_task_id != tid:
            decoder.issue(path, "EVIDENCE_SOURCE_WORK_LINK_CONFLICT", "事实与来源的实际任务关联不一致。")
        task = tasks.get(tid)
        if event.work_completed_at is None:
            decoder.issue(
                path + "/work_completed_at",
                "FACT_WORK_COMPLETION_TIME_MISSING",
                "需填写检验或实作完成时点，不能用晚签发时间代替。",
                "unconfirmed",
            )
            continue
        if (
            task is None
            or tid not in completed
            or event.work_completed_at != completed[tid]
            or completed[tid] > event.occurred_at
        ):
            decoder.issue(path, "FACT_WITHOUT_CORRESPONDING_WORK", "事实依据未对应实际任务完工时点。")
            continue
        required_kind = (
            TaskKind.REWORK if event.kind is EventKind.REWORK_COMPLETED else TaskKind.INSPECTION
        )
        if task.kind is not required_kind:
            decoder.issue(
                path, "FACT_WORK_KIND_MISMATCH", "生产或其他作业不能代替返工、检验和放行工作。"
            )
        if event.kind is EventKind.INSPECTION_PASSED and event.inspection_id != task.inspection_id:
            decoder.issue(path, "FACT_INSPECTION_PROJECT_MISMATCH", "检验结果与实际检验项目不符。")
        if (
            event.kind is EventKind.REWORK_COMPLETED
            and event.related_event_id != task.authorization_event_id
        ):
            decoder.issue(path, "FACT_REWORK_AUTHORIZATION_MISMATCH", "返工实作与批准记录不符。")
        if (
            event.kind in {EventKind.INSPECTION_PASSED, EventKind.RELEASE, EventKind.ASSEMBLY_RELEASE}
            and event.related_event_id is not None
            and event.related_event_id != task.authorization_event_id
        ):
            decoder.issue(
                path, "FACT_WORK_AUTHORIZATION_MISMATCH", "检验或恢复依据不属于所关联作业的批准。"
            )
        physical = {p for p in (task.part_id, task.replacement_part_id) if p}
        physical.update(need.part_id for need in task.quality_needs)
        if task.assembly_id:
            physical.update(
                row.part_id
                for row in scenario.catalog.assembly_outputs
                if row.assembly_id == task.assembly_id
                and engine.output_policy_allowed(row, event.work_completed_at, event.known_at)
            )
            allocation = ledger.allocations_at(event.work_completed_at).get(task.assembly_id)
            if allocation:
                physical.update(p for _, p in allocation.assignments)
        physical = {
            p
            for root in physical
            for p in engine.physical_units(root, event.work_completed_at, event.known_at)
        }
        if (
            event.scope.part_ids
            and not event.scope.part_ids <= physical
            or event.scope.batch_ids
            and not event.scope.batch_ids <= {engine.parts[p].batch_id for p in physical}
            or event.scope.assembly_ids
            and not event.scope.assembly_ids <= {task.assembly_id}
            or event.scope.order_ids
            and not event.scope.order_ids <= {task.order_id}
        ):
            decoder.issue(
                path, "FACT_EXCEEDS_RECORDED_WORK_SCOPE", "事实对象超出了所关联的实际作业范围。"
            )
        if event.kind is EventKind.REWORK_COMPLETED:
            approval = next(e for e in history["events"] if e.event_id == event.related_event_id)
            eligible, previous, used = ancestors(tid) | {tid}, None, set()
            for operation in approval.approved_route:
                candidates = [
                    t
                    for t in tasks.values()
                    if t.task_id in eligible
                    and t.task_id not in used
                    and t.kind is TaskKind.REWORK
                    and t.operation_id == operation
                    and t.part_id == task.part_id
                    and t.authorization_event_id == approval.event_id
                    and completed.get(t.task_id, math.inf) <= event.occurred_at
                    and (previous is None or previous in ancestors(t.task_id))
                ]
                if not candidates:
                    decoder.issue(
                        path, "FACT_REWORK_ROUTE_INCOMPLETE", "返工完工依据未覆盖批准路径及先后顺序。"
                    )
                    break
                selected = min(candidates, key=lambda t: (len(ancestors(t.task_id)), t.task_id))
                previous = selected.task_id
                used.add(previous)


def load_document(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("JSON_KEY_DUPLICATE: " + key)
            result[key] = value
        return result

    content = Path(path).read_text(encoding="utf-8-sig")
    try:
        raw = json.loads(
            content,
            object_pairs_hook=unique,
            parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError("JSON_CONSTANT_INVALID: " + value)
            ),
        )
    except (json.JSONDecodeError, ValueError, RecursionError) as exc:
        decoder = _Decoder(None)
        decoder.issue("/", "JSON_DOCUMENT_INVALID", str(exc))
        return ImportedInput({"unparsed_text": content}, decoder)
    return parse_document(raw)
