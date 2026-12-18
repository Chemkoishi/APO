"""Nonanticipative conditional schedules from a verified observation.

Every projected completion and future fact is a condition, not an observation.
Policies see one public state per common history and never an outcome table.
"""

from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict, fields, is_dataclass, replace
from enum import Enum
import json
import math
from pathlib import Path

from .engine import EligibilityEngine
from .operational import _ObservedEnv, _hash
from .planning_schema import PlanContract
from .schedule_audit import audit_run
from .scheduler import RecoveryEnv
from .schema import EventKind
from .scheduling_schema import DispatchAction, TaskKind
from .site_input import InputNotReady, _Decoder, _INVALID, _json_values
from .serialization import json_value, result_of
from .trace_io import trace_from_dict


VERSION = "quality-recovery-conditional-plan-v1"
WORK_FACTS = {
    EventKind.REWORK_COMPLETED,
    EventKind.INSPECTION_PASSED,
    EventKind.RELEASE,
    EventKind.FINAL_ACCEPTANCE,
    EventKind.ASSEMBLY_RELEASE,
    EventKind.RETURN_TO_STOCK,
}


def planning_value(value):
    """Canonical unordered selectors, preserving route and role sequence."""
    if is_dataclass(value):
        compatibility_defaults = {
            "Event": {"evidence_rule_id": None, "work_task_id": None},
            "RecoveryScenario": {"work_estimates": (), "route_revisions": ()},
            "PlanCase": {"work_estimates": (), "route_revisions": (), "task_result_rules": ()},
            "Task": {
                "evidence_rule_ids": (),
                "route_revision_id": None,
                "required_result_rule_ids": (),
                "required_result_requirement_ids": (),
            },
            "SimulationOutcome": {"route_revision_id": None},
            "EvidenceRule": {"operation_ids": frozenset()},
            "WorkEstimate": {"basis_mode": "observed_work"},
            "ObservedTask": {"route_revision_id": None},
            "Delivery": {"acceptance_requirement_ids": ()},
            "Catalog": {
                "evidence_mode": "legacy_synthetic",
                "evidence_rules": (),
                "acceptance_rules": (),
                "hold_flowdown": "unconfirmed",
                "task_result_rules": (),
            },
        }
        defaults = compatibility_defaults.get(type(value).__name__, {})
        return {
            field.name: planning_value(getattr(value, field.name))
            for field in fields(value)
            if field.name not in defaults or getattr(value, field.name) != defaults[field.name]
        }
    if isinstance(value, dict):
        return {key: planning_value(item) for key, item in value.items()}
    if isinstance(value, (set, frozenset)):
        return sorted(
            (planning_value(item) for item in value), key=lambda item: json.dumps(item, sort_keys=True)
        )
    if isinstance(value, (tuple, list)):
        return [planning_value(item) for item in value]
    if isinstance(value, Enum):
        return value.value
    return json_value(value)


def parse_contract(raw, session, *, max_cases=16):
    decoder = _Decoder("conditional_plan")
    _json_values(decoder, raw)
    contract = decoder.decode(PlanContract, raw, "/plan")
    for path, source in decoder.sources.items():
        allowed = (
            {"controlled_rule"}
            if session._imported.mode == "site_history"
            else {"controlled_rule", "synthetic"}
        )
        if source.get("kind") not in allowed:
            decoder.issue(
                path,
                "PROSPECTIVE_CONTROLLED_SOURCE_REQUIRED",
                "方案条件须为受控声明，不能当作已发生的现场事实。",
            )
    if decoder.issues or contract is _INVALID:
        raise InputNotReady(json.dumps([asdict(issue) for issue in decoder.issues], ensure_ascii=False))
    if contract.schema_version != VERSION or contract.observation_sha256 != session.input_hash:
        raise InputNotReady("条件方案版本不支持，或没有绑定当前已核查的观察记录。")
    if (
        not 0 < len(contract.cases) <= max_cases
        or len({case.case_id for case in contract.cases}) != len(contract.cases)
        or any(not case.case_id for case in contract.cases)
    ):
        raise InputNotReady("需要有界、非空且身份唯一的条件分支；不静默删除超限分支。")
    for case in contract.cases:
        _scenario(session, case)
    return contract


def load_contract(path, session, **kwargs):
    def unique(pairs):
        row = {}
        for key, value in pairs:
            if key in row:
                raise InputNotReady("条件输入含重复 JSON 字段：" + key)
            row[key] = value
        return row

    return parse_contract(
        json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=unique),
        session,
        **kwargs,
    )


def _scenario(session, case):
    observed = session._env
    actual_estimates = {row.estimate_id for row in observed.scenario.work_estimates}
    if any(
        row.known_at <= observed.current_time or row.estimate_id in actual_estimates
        for row in case.work_estimates
    ):
        raise InputNotReady("未来工时修订必须在当前信息截止后获知，且不能覆盖已有记录。")
    actual_routes = {row.revision_id for row in observed.scenario.route_revisions}
    if any(
        row.known_at <= observed.current_time or row.revision_id in actual_routes
        for row in case.route_revisions
    ):
        raise InputNotReady("未来路线修订必须在当前信息截止后获知，且不能覆盖已有路线版本。")
    actual_results = {row.policy_id for row in observed.scenario.catalog.task_result_rules}
    if any(
        row.known_at <= observed.current_time or row.policy_id in actual_results
        for row in case.task_result_rules
    ):
        raise InputNotReady("未来检验要求版本必须在当前信息截止后获知，且不能覆盖已有要求版本。")
    if any(
        outcome.task_id not in observed.tasks or observed.state[outcome.task_id].status == "finished"
        for outcome in case.outcomes
    ):
        raise InputNotReady("不能为未知或已经完工的任务重新声明未来结果。")
    actual_ids = {event.event_id for event in observed.engine.events}
    prospective = (*case.notices, *(event for outcome in case.outcomes for event in outcome.events))
    if any(event.event_id in actual_ids for event in prospective):
        raise InputNotReady("未来条件不能覆盖已有事实身份。")
    if any(
        event.known_at <= observed.current_time or event.occurred_at > event.known_at
        for event in case.notices
    ):
        raise InputNotReady("外部未来条件必须明确在当前信息截止之后获知。")
    work_links = dict(case.notice_work_links)
    if len(work_links) != len(case.notice_work_links) or set(work_links) != {
        event.event_id for event in case.notices if event.kind in WORK_FACTS
    }:
        raise InputNotReady("晚收到的实作依据必须逐条关联已完成的实际工作；新工作结果应绑定未来任务。")
    for event in case.notices:
        if event.kind not in WORK_FACTS:
            continue
        tid = work_links[event.event_id]
        if (
            tid not in observed.tasks
            or observed.state[tid].status != "finished"
            or event.work_completed_at != observed.state[tid].finished_at
        ):
            raise InputNotReady("外部迟到依据的实际工作时点与已核查记录不符。")
        task = observed.tasks[tid]
        if (
            event.kind
            in {
                EventKind.RELEASE,
                EventKind.FINAL_ACCEPTANCE,
                EventKind.ASSEMBLY_RELEASE,
                EventKind.INSPECTION_PASSED,
            }
            and task.kind is not TaskKind.INSPECTION
        ):
            raise InputNotReady("生产完工不能作为检验或放行条件的实作依据。")
        if event.kind is EventKind.INSPECTION_PASSED and event.inspection_id != task.inspection_id:
            raise InputNotReady("未来迟到检验依据与实际检验项目不符。")
        if event.kind is EventKind.REWORK_COMPLETED and (
            task.kind is not TaskKind.REWORK or event.related_event_id != task.authorization_event_id
        ):
            raise InputNotReady("物理返工依据必须关联其实际批准路径。")
        if not _work_scope_allowed(observed, event, task, event.work_completed_at):
            raise InputNotReady("迟到的质量依据超出其实际实作对象或批准范围。")
    # Observed results stay in the external journal. Prospective results remain
    # separate until their declared work is nominally completed in this model.
    initial_ids = {event.event_id for event in observed.scenario.initial_events}
    scenario = replace(
        observed.scenario,
        catalog=replace(
            observed.scenario.catalog,
            task_result_rules=observed.scenario.catalog.task_result_rules + case.task_result_rules,
        ),
        initial_events=tuple(event for event in observed.engine.events if event.event_id in initial_ids),
        external_events=tuple(
            event for event in observed.engine.events if event.event_id not in initial_ids
        )
        + case.notices,
        outcomes=tuple(
            replace(
                outcome,
                events=tuple(
                    replace(event, work_completed_at=event.occurred_at)
                    if event.kind in WORK_FACTS and event.work_completed_at is None
                    else event
                    for event in outcome.events
                ),
            )
            for outcome in case.outcomes
        ),
        observation_end=observed.scenario.horizon,
        work_estimates=observed.scenario.work_estimates + case.work_estimates,
        route_revisions=observed.scenario.route_revisions + case.route_revisions,
    )
    scenario.validate(allow_unobserved_acceptance=True)
    return scenario


def _work_scope_allowed(env, event, task, at):
    if event.kind not in WORK_FACTS:
        return True
    from .evidence import evidence_error

    if evidence_error(env.engine, event):
        return False
    expected = TaskKind.REWORK if event.kind is EventKind.REWORK_COMPLETED else TaskKind.INSPECTION
    if task.kind is not expected:
        return False
    if (
        event.related_event_id is not None
        and event.kind
        in {
            EventKind.REWORK_COMPLETED,
            EventKind.INSPECTION_PASSED,
            EventKind.RELEASE,
            EventKind.ASSEMBLY_RELEASE,
        }
        and event.related_event_id != task.authorization_event_id
    ):
        return False
    roots = {part for part in (task.part_id, task.replacement_part_id) if part}
    roots.update(need.part_id for need in task.quality_needs)
    if task.assembly_id:
        roots.update(
            rule.part_id
            for rule in env.scenario.catalog.assembly_outputs
            if rule.assembly_id == task.assembly_id
            and env.engine.output_policy_allowed(rule, at, env.current_time)
        )
        allocation = env.ledger.allocations_at(at).get(task.assembly_id)
        if allocation:
            roots.update(part for _, part in allocation.assignments)
    physical = {part for root in roots for part in env.engine.physical_units(root, at, env.current_time)}
    scope = event.scope
    return not (
        scope.part_ids
        and not scope.part_ids <= physical
        or scope.batch_ids
        and not scope.batch_ids <= {env.engine.parts[part].batch_id for part in physical}
        or scope.assembly_ids
        and not scope.assembly_ids <= {task.assembly_id}
        or scope.order_ids
        and not scope.order_ids <= {task.order_id}
    )


class _ForecastEnv(_ObservedEnv):
    """Mutable hypothetical timeline; never returned as an actual session."""

    def step(self, action):
        RecoveryEnv.step(self, action)

    def _settle(self):
        RecoveryEnv._settle(self)
        # An observed worker can still be running when a newly declared window
        # closes. Its future safe stop is another explicit plan condition.
        for tid, runtime in self.state.items():
            if (
                runtime.status == "processing"
                and runtime.remaining > 0
                and any(
                    not any(
                        left <= self.current_time < right for left, right in self.resources[rid].windows
                    )
                    for rid in runtime.resources
                )
            ):
                self._close_segment(tid, "resource_pause")
                runtime.status = "paused"
                runtime.generation += 1
                self.log.append(
                    {
                        "at_time": self.current_time,
                        "action": "pause",
                        "task_id": tid,
                        "trigger_event_id": None,
                        "trigger_event_ids": [],
                        "marginal_trigger_event_ids": [],
                    }
                )


class _PublicEngine(EligibilityEngine):
    @property
    def events(self):
        return tuple(
            event
            for event in self._events
            if event.known_at <= self._public_at and event.occurred_at <= self._public_at
        )


def _public(env, observation_end):
    view = env.clone()  # Read-only step from _ObservedEnv is retained.
    view.engine = env.engine.fork()
    view.engine.__class__ = _PublicEngine
    view.engine._public_at = env.current_time
    view.ledger = env.ledger.clone(view.engine)
    view.outcomes, view.queue, view._impact_snapshots = {}, [], {}
    view.scenario = replace(
        env.scenario,
        initial_events=(),
        external_events=(),
        outcomes=(),
        conditional_events=(),
        observation_end=observation_end,
        work_estimates=tuple(
            row for row in env.scenario.work_estimates if row.known_at <= env.current_time
        ),
    )
    view.scenario = replace(
        view.scenario,
        route_revisions=tuple(
            row for row in env.scenario.route_revisions if row.known_at <= env.current_time
        ),
    )
    view.scenario = replace(
        view.scenario,
        catalog=replace(
            view.scenario.catalog,
            task_result_rules=tuple(
                row for row in env.scenario.catalog.task_result_rules if row.known_at <= env.current_time
            ),
        ),
    )
    view.engine.catalog = view.scenario.catalog
    # A completion record cannot disclose its not-yet-received result IDs.
    view.log = [
        {**row, **({"emitted_event_ids": []} if row["action"] == "completed" else {})}
        for row in view.log
    ]
    return view


def public_state(env, observation_end):
    view = _public(env, observation_end)
    tasks = {
        tid: {
            "status": runtime.status,
            "remaining": max(
                0.0,
                runtime.remaining
                - (
                    env.current_time - runtime.segment_start
                    if runtime.segment_start is not None
                    else 0.0
                ),
            ),
            "started_at": runtime.started_at,
            "finished_at": runtime.finished_at,
            "resources": runtime.resources,
            "assignments": runtime.assignments,
            "retained_parts": runtime.locked_parts if runtime.status in {"processing", "paused"} else (),
        }
        for tid, runtime in view.state.items()
    }
    for tid, runtime in view.state.items():
        if runtime.route_revision_id is not None:
            tasks[tid]["route_revision_id"] = runtime.route_revision_id
    return planning_value(
        {
            "at_time": view.current_time,
            "definitions": view.scenario,
            "tasks": tasks,
            "facts": sorted(view.engine.events, key=lambda event: event.event_id),
            "ledger": view.ledger.history,
            "actions": view.log,
            "order_completion": view.order_completion,
            "order_first_completion": view.order_first_completion,
            "busy": view.busy,
            "part_locks": view.part_locks,
        }
    )


def _environment(session, case):
    env = session._env.clone()
    env.__class__ = _ForecastEnv
    env.scenario = _scenario(session, case)
    env.engine = EligibilityEngine(
        env.scenario.catalog, (*env.scenario.initial_events, *env.scenario.external_events)
    )
    env.ledger = session._env.ledger.clone(env.engine)
    from .route_revisions import outcomes_by_version

    env.outcomes = outcomes_by_version(env.scenario.outcomes)
    env.queue, env._sequence, env._impact_snapshots = [], 0, {}
    env.done, env.terminal_reason = False, None
    now = env.current_time
    env._schedule_estimates(now)
    env._schedule_routes(now)
    for event in env.engine.events:
        activation = max(event.occurred_at, event.known_at, event.effective_at)
        if activation > now:
            env._queue(activation, 0, "quality", event.event_id)
        if now < event.known_at < activation:
            env._queue(event.known_at, 2, "wake", "known:" + event.event_id)
        if (
            event.kind is EventKind.TRANSFER_APPROVED
            and event.valid_until is not None
            and now < event.valid_until
        ):
            env._queue(event.valid_until, 0, "approval_expired", event.event_id)
    for kind, identity, rule in env.engine.controlled_rules():
        if max(rule.known_at, rule.effective_at) > now:
            env._queue(max(rule.known_at, rule.effective_at), 0, "policy_boundary", (kind, identity))
        if now < rule.known_at < rule.effective_at:
            env._queue(rule.known_at, 2, "wake", "known-policy:" + kind + ":" + identity)
        if getattr(rule, "valid_until", None) is not None and rule.valid_until > now:
            env._queue(rule.valid_until, 0, "policy_boundary", (kind, identity))
    for task in env.scenario.tasks:
        if task.release_time > now:
            env._queue(task.release_time, 2, "wake", task.task_id)
        if env.state[task.task_id].status == "processing":
            runtime = env.state[task.task_id]
            env._queue(now + runtime.remaining, 1, "complete", (task.task_id, runtime.generation))
    for part in env.scenario.catalog.parts:
        if part.available_from > now:
            env._queue(part.available_from, 2, "wake", part.part_id)
    for resource in env.scenario.resources:
        for pair in resource.windows:
            for at in pair:
                if now < at and math.isfinite(at):
                    env._queue(at, 2, "wake", resource.resource_id)
    env._queue(env.scenario.horizon, 2, "wake", "conditional-plan-horizon")
    env._sync_work_evidence()
    return env


def _execution(env, steps):
    result = deepcopy(result_of(env, steps))
    for tid, runtime in env.state.items():
        if runtime.status == "processing":
            result["segments"].append(
                {
                    "task_id": tid,
                    "kind": env.tasks[tid].kind.value,
                    "start": runtime.segment_start,
                    "end": env.current_time,
                    "resources": list(runtime.resources),
                    "part_ids": list(runtime.locked_parts),
                    "assignments": dict(runtime.assignments),
                    "end_reason": "evaluation_budget_cutoff",
                }
            )
            if runtime.route_revision_id is not None:
                result["segments"][-1]["route_revision_id"] = runtime.route_revision_id
    result["metrics"]["quality_pauses"] = sum(
        row["end_reason"] == "quality_pause" for row in result["segments"]
    )
    return result


def _actual_work_context(session):
    if session._imported.mode != "site_history":
        return None
    env = session._env
    return {
        "at_time": env.current_time,
        "remaining": {
            tid: max(
                0.0,
                runtime.remaining
                - (
                    env.current_time - runtime.segment_start
                    if runtime.segment_start is not None
                    else 0.0
                ),
            )
            for tid, runtime in env.state.items()
        },
    }


def build_plan(session, contract, choose, *, policy_identity=None, max_decisions=4000):
    if isinstance(contract, dict):
        contract = parse_contract(contract, session)
    # Typed callers have the same binding and route validation as JSON callers.
    if contract.schema_version != VERSION or contract.observation_sha256 != session.input_hash:
        raise InputNotReady("条件方案未绑定当前观察。")
    if not contract.cases or len({case.case_id for case in contract.cases}) != len(contract.cases):
        raise InputNotReady("分支身份必须唯一且非空。")
    if type(max_decisions) is not int or max_decisions <= 0:
        raise ValueError("A positive conditional decision limit is required.")
    before = session.observed_state()
    public_end = session._env.scenario.observation_end
    worlds = {case.case_id: _environment(session, case) for case in contract.cases}
    nodes, counts, stopped = [], defaultdict(int), False
    # Actual pause confirmation is a common initial condition, never a write to
    # the received observation. It is explicitly carried by every later guard.
    pauses = session.propose(choose, max_dispatches=1)["required_pauses"]
    for env in worlds.values():
        for stop in pauses:
            tid = stop["task_id"]
            env._close_segment(tid, stop["pause_kind"])
            env.state[tid].status = "paused"
            env.state[tid].generation += 1
            env.log.append(
                {
                    "at_time": env.current_time,
                    "action": "pause",
                    "task_id": tid,
                    "trigger_event_id": None,
                    "trigger_event_ids": [],
                    "marginal_trigger_event_ids": [],
                }
            )
    while any(not env.done for env in worlds.values()):
        if len(nodes) >= max_decisions:
            stopped = True
            break
        groups = defaultdict(list)
        for identity, env in worlds.items():
            if not env.done:
                groups[_hash(public_state(env, public_end))].append(identity)
        # Finish one common information state at a time; the policy is called
        # once, then the same whole action is imposed on every matching history.
        key, members = min(groups.items(), key=lambda item: (worlds[item[1][0]].current_time, item[0]))
        first = worlds[members[0]]
        view = _public(first, public_end)
        action = choose(view)
        legal = view.actions()
        if action not in legal:
            raise ValueError("Conditional policy selected an illegal action.")
        if any(action not in worlds[identity].actions() for identity in members):
            raise RuntimeError(
                "Equal public histories have different legal actions; conditional plan rejected."
            )
        state = public_state(first, public_end)
        node = {
            "node_id": "node-" + str(len(nodes)),
            "case_ids": members,
            "at_time": first.current_time,
            "public_state_sha256": key,
            "action": json_value(action),
            "requires_fresh_actual_observation_match": True,
            "required_actual_pause_confirmations": deepcopy(pauses),
            "hypothetical_facts_to_confirm": [
                event
                for event in state["facts"]
                if event["event_id"] not in {actual.event_id for actual in session._env.engine.events}
            ],
            "nominal_completions_to_confirm": [
                row
                for row in state["actions"]
                if row["action"] == "completed" and row not in session._imported._history["actions"]
            ],
            "nominal_pauses_to_confirm": [
                row
                for row in state["actions"]
                if row["action"] == "pause" and row not in session._imported._history["actions"]
            ],
            "no_unmodeled_changes_assumed": True,
        }
        estimates = [
            row
            for row in state["definitions"].get("work_estimates", [])
            if row["estimate_id"]
            not in {actual.estimate_id for actual in session._env.scenario.work_estimates}
        ]
        if estimates:
            node["hypothetical_work_estimates_to_confirm"] = estimates
        routes = [
            row
            for row in state["definitions"].get("route_revisions", [])
            if row["revision_id"]
            not in {actual.revision_id for actual in session._env.scenario.route_revisions}
        ]
        if routes:
            node["hypothetical_route_revisions_to_confirm"] = routes
        if action.is_wait:
            target = min(
                first.scenario.horizon,
                first.current_time + 1 if first.dispatch_actions() else first.scenario.horizon,
                *(env.queue[0][0] for identity in members if (env := worlds[identity]).queue),
            )
            node["nominal_wait_until"] = target
            if target <= first.current_time:
                raise RuntimeError("Conditional clock did not advance.")
            for identity in members:
                worlds[identity].current_time = target
                worlds[identity]._settle()
                counts[identity] += 1
        else:
            node["nominal_end"] = first.current_time + first.state[action.task_id].remaining
            for identity in members:
                worlds[identity].step(action)
                counts[identity] += 1
        nodes.append(node)
    forecasts = []
    for identity, env in worlds.items():
        execution = _execution(env, counts[identity])
        audit = audit_run(env.scenario, execution, work_context=_actual_work_context(session))
        producers = {
            event.event_id: env.tasks[outcome.task_id]
            for outcome in env.scenario.outcomes
            for event in outcome.events
        }
        for event in env.engine.events:
            task = producers.get(event.event_id)
            if (
                task
                and event.kind in WORK_FACTS
                and not _work_scope_allowed(env, event, task, env.engine.evidence_time(event))
            ):
                audit["violations"].append(
                    {
                        "code": "CONDITIONAL_RESULT_EXCEEDS_WORK_SCOPE",
                        "event_id": event.event_id,
                        "task_id": task.task_id,
                    }
                )
                audit["valid"] = False
        fulfilled = (
            not execution["metrics"]["unfulfilled_orders"]
            and not execution["metrics"]["unfinished_required_tasks"]
        )
        forecasts.append(
            {
                "case_id": identity,
                "through_time": env.current_time,
                "status": "decision_limit"
                if not env.done
                else "conditionally_fulfilled"
                if fulfilled
                else "conditional_gaps_remain",
                "conditional_delivery": {
                    key: deepcopy(value)
                    for key, value in execution["metrics"].items()
                    if key not in {"makespan", "weighted_tardiness"}
                },
                "conditional_evaluation_scores": deepcopy(execution["metrics"]),
                "evaluation_score_scope": "Unfinished conditional work receives horizon penalties; these scores are not observed or promised completion dates.",
                "hypothetical_execution": execution,
                "conditional_execution_audit": audit,
                "is_actual_execution": False,
            }
        )
    result = {
        "schema_version": VERSION,
        "observation_sha256": session.input_hash,
        "contract_sha256": _hash(planning_value(contract)),
        "policy": deepcopy(policy_identity),
        "at_time": session._env.current_time,
        "nodes": nodes,
        "forecasts": forecasts,
        "actual_history_unchanged": before == session.observed_state(),
        "decision_limit_reached": stopped,
        "all_declared_cases_audited": all(
            row["conditional_execution_audit"]["valid"] for row in forecasts
        ),
        "future_actual_work_required": True,
        "unlisted_outcomes_covered": False,
        "probabilities_estimated": False,
        "scope": "Conditional schedules under explicit prospective records and nominal durations. No forecast is an actual approval, pass, allocation, completion or delivery; unexpected observations require replanning.",
    }
    result["plan_id"] = _hash(planning_value(result))
    if not result["actual_history_unchanged"] or not result["all_declared_cases_audited"]:
        raise RuntimeError(
            json.dumps(
                {
                    "actual_history_unchanged": result["actual_history_unchanged"],
                    "invalid_forecasts": [
                        {"case_id": row["case_id"], "audit": row["conditional_execution_audit"]}
                        for row in forecasts
                        if not row["conditional_execution_audit"]["valid"]
                    ],
                },
                ensure_ascii=False,
            )
        )
    return planning_value(result)


def audit_plan(session, contract, plan):
    """Replay recorded whole decisions without calling the policy again."""
    if isinstance(contract, dict):
        contract = parse_contract(contract, session)
    errors = []
    if plan.get("observation_sha256") != session.input_hash or plan.get("contract_sha256") != _hash(
        planning_value(contract)
    ):
        errors.append({"code": "PLAN_BINDING_MISMATCH"})
    if plan.get("plan_id") != _hash({key: value for key, value in plan.items() if key != "plan_id"}):
        errors.append({"code": "PLAN_CONTENT_CHANGED"})
    before = session.observed_state()
    worlds = {case.case_id: _environment(session, case) for case in contract.cases}
    initial_stops = session.propose(select_first, max_dispatches=1)["required_pauses"]
    for env in worlds.values():
        for stop in initial_stops:
            tid = stop["task_id"]
            env._close_segment(tid, stop["pause_kind"])
            env.state[tid].status = "paused"
            env.state[tid].generation += 1
            env.log.append(
                {
                    "at_time": env.current_time,
                    "action": "pause",
                    "task_id": tid,
                    "trigger_event_id": None,
                    "trigger_event_ids": [],
                    "marginal_trigger_event_ids": [],
                }
            )
    counts = defaultdict(int)
    end = session._env.scenario.observation_end
    for node in plan["nodes"]:
        members = node["case_ids"]
        if not members or len(members) != len(set(members)) or not set(members) <= worlds.keys():
            errors.append({"code": "PLAN_MEMBERS_INVALID", "node_id": node["node_id"]})
            break
        fingerprint = node["public_state_sha256"]
        matching = {
            identity
            for identity, env in worlds.items()
            if not env.done and _hash(public_state(env, end)) == fingerprint
        }
        if matching != set(members):
            errors.append({"code": "NONANTICIPATIVITY_VIOLATION", "node_id": node["node_id"]})
            break
        if any(worlds[identity].current_time != node["at_time"] for identity in members):
            errors.append({"code": "PLAN_CLOCK_MISMATCH", "node_id": node["node_id"]})
            break
        state = public_state(worlds[members[0]], end)
        expected_facts = [
            event
            for event in state["facts"]
            if event["event_id"] not in {event.event_id for event in session._env.engine.events}
        ]
        expected_completed = [
            row
            for row in state["actions"]
            if row["action"] == "completed" and row not in session._imported._history["actions"]
        ]
        expected_pauses = [
            row
            for row in state["actions"]
            if row["action"] == "pause" and row not in session._imported._history["actions"]
        ]
        expected_estimates = [
            row
            for row in state["definitions"].get("work_estimates", [])
            if row["estimate_id"]
            not in {actual.estimate_id for actual in session._env.scenario.work_estimates}
        ]
        expected_routes = [
            row
            for row in state["definitions"].get("route_revisions", [])
            if row["revision_id"]
            not in {actual.revision_id for actual in session._env.scenario.route_revisions}
        ]
        if (
            node.get("hypothetical_facts_to_confirm") != expected_facts
            or node.get("nominal_completions_to_confirm") != expected_completed
            or node.get("nominal_pauses_to_confirm") != expected_pauses
            or node.get("hypothetical_work_estimates_to_confirm", []) != expected_estimates
            or node.get("hypothetical_route_revisions_to_confirm", []) != expected_routes
            or node.get("required_actual_pause_confirmations") != initial_stops
            or node.get("requires_fresh_actual_observation_match") is not True
        ):
            errors.append({"code": "PLAN_GUARDS_OMITTED_OR_CHANGED", "node_id": node["node_id"]})
            break
        row = node["action"]
        action = DispatchAction(
            row["task_id"],
            tuple(row["resources"]),
            tuple(tuple(pair) for pair in row["assignments"]),
            tuple(row["release_reservations"]),
        )
        if any(action not in worlds[identity].actions() for identity in members):
            errors.append({"code": "PLAN_ILLEGAL_ACTION", "node_id": node["node_id"]})
            break
        if action.is_wait:
            first = worlds[members[0]]
            target = min(
                first.scenario.horizon,
                first.current_time + 1 if first.dispatch_actions() else first.scenario.horizon,
                *(env.queue[0][0] for identity in members if (env := worlds[identity]).queue),
            )
            if node.get("nominal_wait_until") != target or target <= first.current_time:
                errors.append({"code": "PLAN_WAIT_SKIPPED_BOUNDARY", "node_id": node["node_id"]})
                break
            for identity in members:
                worlds[identity].current_time = target
                worlds[identity]._settle()
                counts[identity] += 1
        else:
            for identity in members:
                worlds[identity].step(action)
                counts[identity] += 1
    saved = {row["case_id"]: row for row in plan["forecasts"]}
    if set(saved) != set(worlds) or len(saved) != len(plan["forecasts"]):
        errors.append({"code": "PLAN_BRANCH_OMITTED_OR_DUPLICATED"})
    if not errors:
        for identity, env in worlds.items():
            reconstructed = planning_value(_execution(env, counts[identity]))
            if reconstructed != saved[identity]["hypothetical_execution"]:
                errors.append({"code": "PLAN_EXECUTION_DOES_NOT_REPLAY", "case_id": identity})
            delivery = {
                key: value
                for key, value in reconstructed["metrics"].items()
                if key not in {"makespan", "weighted_tardiness"}
            }
            fulfilled = not delivery["unfulfilled_orders"] and not delivery["unfinished_required_tasks"]
            expected_status = (
                "decision_limit"
                if not env.done
                else "conditionally_fulfilled"
                if fulfilled
                else "conditional_gaps_remain"
            )
            if (
                saved[identity].get("conditional_delivery") != delivery
                or saved[identity].get("status") != expected_status
                or saved[identity].get("is_actual_execution") is not False
            ):
                errors.append({"code": "PLAN_DELIVERY_OR_STATUS_MISREPORTED", "case_id": identity})
            audit = audit_run(
                env.scenario,
                trace_from_dict(saved[identity]["hypothetical_execution"]),
                work_context=_actual_work_context(session),
            )
            errors.extend({**row, "case_id": identity} for row in audit["violations"])
            producers = {
                event.event_id: env.tasks[outcome.task_id]
                for outcome in env.scenario.outcomes
                for event in outcome.events
            }
            for event in env.engine.events:
                if event.event_id in producers and not _work_scope_allowed(
                    env, event, producers[event.event_id], env.engine.evidence_time(event)
                ):
                    errors.append(
                        {
                            "code": "CONDITIONAL_RESULT_EXCEEDS_WORK_SCOPE",
                            "case_id": identity,
                            "event_id": event.event_id,
                        }
                    )
    return {
        "valid": not errors and before == session.observed_state(),
        "violations": errors,
        "information_nodes_checked": len(plan["nodes"]),
        "cases_checked": len(worlds),
        "actual_history_unchanged": before == session.observed_state(),
        "scope": "Recorded decision replay and shared-public-history consistency under the declared conditions; not exhaustive uncertainty coverage or optimality.",
    }


def select_first(env):
    actions = env.actions()
    return actions[0] if actions else DispatchAction.wait()


def revalidate_plan(session, plan, imported, choose, *, policy_identity=None):
    """Only verified actual observations can reopen a forecast action."""
    if plan.get("schema_version") != VERSION or plan.get("observation_sha256") != session.input_hash:
        raise InputNotReady("条件方案不是从此观察记录产生。")
    if plan.get("plan_id") != _hash({key: value for key, value in plan.items() if key != "plan_id"}):
        raise InputNotReady("条件方案内容与其记录摘要不一致。")
    current = session.advance(imported)
    fingerprint = _hash(public_state(current._env, current._env.scenario.observation_end))
    matches = [node for node in plan["nodes"] if node["public_state_sha256"] == fingerprint]
    decision = current.propose(choose, policy_identity=policy_identity)
    return {
        "plan_id": plan["plan_id"],
        "observation_sha256": current.input_hash,
        "matched_forecast_node_ids": [node["node_id"] for node in matches],
        "matched_declared_case_ids": sorted({case for node in matches for case in node["case_ids"]}),
        "forecast_state_matched": bool(matches),
        "replan_required": not bool(matches),
        "actual_current_proposals": decision,
        "scope": "Fresh verified observations and current legal actions govern; matching a forecast never creates an actual fact or executes a stored command.",
    }


def markdown_plan(plan):
    lines = [
        "# 条件恢复方案",
        "",
        "以下安排依赖所列未来记录及名义工时，不能作为实际批准、检验通过或交付记录。执行前须用新的实际观察重新核查。",
        "",
        "| 分支 | 条件推演结果 | 推演截止 | 条件下未交付订单数 |",
        "|---|---|---:|---:|",
    ]
    labels = {
        "conditionally_fulfilled": "条件满足时可完成",
        "conditional_gaps_remain": "仍有恢复缺口",
        "decision_limit": "推演达到上限，未完成",
    }
    for row in plan["forecasts"]:
        lines.append(
            f"| {row['case_id']} | {labels[row['status']]} | {row['through_time']:g} | {row['conditional_delivery']['unfulfilled_orders']} |"
        )
    lines += [
        "",
        "| 信息节点 | 分支 | 名义时点 | 后续任务 | 资源 | 需确认的未来依据 |",
        "|---|---|---:|---|---|---|",
    ]
    for node in plan["nodes"]:
        action = node["action"]
        if action["task_id"] is None:
            continue
        facts = (
            ", ".join(event["event_id"] for event in node["hypothetical_facts_to_confirm"])
            or "此前实际记录及作业条件"
        )
        if node.get("hypothetical_work_estimates_to_confirm"):
            facts += "; 工时估计 " + ", ".join(
                row["estimate_id"] for row in node["hypothetical_work_estimates_to_confirm"]
            )
        if node.get("hypothetical_route_revisions_to_confirm"):
            facts += "; 路线修订 " + ", ".join(
                row["revision_id"] for row in node["hypothetical_route_revisions_to_confirm"]
            )
        lines.append(
            f"| {node['node_id']} | {', '.join(node['case_ids'])} | {node['at_time']:g} | {action['task_id']} | {', '.join(action['resources'])} | {facts} |"
        )
    lines += [
        "",
        "所有未来开工、完工和暂停都需实际记录确认；同一信息状态共用决策。未列出的结果、时点变化和新增限制需重新规划。完整条件、部件分配、资源占用及核查见 conditional_plan.json。",
        "",
    ]
    return "\n".join(lines)
