"""Observed history to lawful model proposals, without simulated execution."""

from copy import deepcopy
import hashlib
import json
import math

from .engine import EligibilityEngine
from .ledger import AllocationLedger
from .scheduler import RecoveryEnv, TaskState
from .scheduling_schema import TaskKind
from .site_input import HISTORY_MODES, InputNotReady


def _hash(value):
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    ).hexdigest()


class _ObservedEnv(RecoveryEnv):
    def step(self, action):
        raise InputNotReady("实际历史视图不推进模拟时钟，也不生成完工或质量事实。")

    def clone(self):
        other = super().clone()
        other.__class__ = _ObservedEnv
        other.log, other.segments = deepcopy(self.log), deepcopy(self.segments)
        return other

    def dispatch_actions(self):
        actions = super().dispatch_actions()

        def allowed(action):
            task = self.tasks[action.task_id]
            if self.current_time + self.state[action.task_id].remaining > self.scenario.horizon:
                return False
            if task.kind is TaskKind.ASSEMBLY:
                assembly = self.engine.assemblies[task.assembly_id]
                return all(
                    self.engine.actor_allowed(
                        self.shop_actor,
                        "install",
                        self.engine.parts[pid],
                        assembly,
                        self.engine.context(task.assembly_id, slot)[1],
                    )
                    for slot, pid in action.assignments
                )
            return True

        return tuple(action for action in actions if allowed(action))


def _base_view(scenario, history, planner_actor, shop_actor):
    env = object.__new__(_ObservedEnv)
    env.scenario, env.planner_actor, env.shop_actor = scenario, planner_actor, shop_actor
    env.combination_limit = 10000
    from .route_revisions import tasks_at

    completed = {
        row["task_id"]: row["at_time"] for row in history["actions"] if row["action"] == "completed"
    }
    env.tasks = tasks_at(scenario, history["evaluation_time"], completed)
    env.resources = {r.resource_id: r for r in scenario.resources}
    env.producers, env.outcomes = dict(scenario.part_producers), {}
    env.engine = EligibilityEngine(scenario.catalog, history["events"])
    env.ledger = AllocationLedger.from_records(env.engine, history["ledger"])
    env.current_time = history["evaluation_time"]
    env.state = {t.task_id: TaskState(remaining=t.duration) for t in scenario.tasks}
    env.busy, env.part_locks, env.queue = {}, {}, []
    env._sequence, env._impact_snapshots = 0, {}
    env.log, env.segments = deepcopy(history["actions"]), deepcopy(history["segments"])
    env.order_completion = {
        oid: at for oid, at in history["metrics"]["order_completion"].items() if at is not None
    }
    env.order_first_completion = dict(history["metrics"]["order_first_completion"])
    env.engine.bind_work(env.tasks, completed)
    env.plan_changes = history["metrics"]["plan_changes"]
    env.done, env.terminal_reason = False, None
    return env


def _restore(scenario, history, planner_actor, shop_actor, *, require_snapshot):
    env = _base_view(scenario, history, planner_actor, shop_actor)
    issues = []

    def issue(code, detail, path="/history/work_snapshot"):
        issues.append({"path": path, "code": code, "detail": detail})

    snapshot = history.get("work_snapshot")
    rows = {} if snapshot is None else {row.task_id: row for row in snapshot.tasks}
    if snapshot is not None:
        if snapshot.at_time != env.current_time:
            issue("WORK_SNAPSHOT_TIME_MISMATCH", "在制状态必须对应历史截止时点。")
        if set(rows) != set(env.tasks):
            issue("WORK_SNAPSHOT_TASK_SET_MISMATCH", "状态记录必须覆盖全部任务且不能包含未知任务。")
    completion = {
        row["task_id"]: row["at_time"] for row in history["actions"] if row["action"] == "completed"
    }
    for tid, task in env.tasks.items():
        runtime = env.state[tid]
        segments = sorted(
            (row for row in history["segments"] if row["task_id"] == tid),
            key=lambda row: (row["start"], row["end"]),
        )
        actions = [row for row in history["actions"] if row.get("task_id") == tid]
        dispatches = [row for row in actions if row["action"] == "dispatch"]
        from .work_estimates import remaining as estimated_remaining

        remaining = (
            0.0
            if tid in completion
            else estimated_remaining(scenario, tid, env.current_time, history["segments"])
        )
        runtime.remaining = remaining
        runtime.started_at = min((row["start"] for row in segments), default=None)
        runtime.route_revision_id = segments[-1].get("route_revision_id") if segments else None
        runtime.assignments = tuple(sorted(segments[-1]["assignments"].items())) if segments else ()
        row = rows.get(tid)
        if tid in completion:
            runtime.status, runtime.finished_at = "finished", completion[tid]
        elif not segments and not dispatches:
            runtime.status = "pending"
        elif row is None:
            if require_snapshot:
                issue(
                    "WORK_SNAPSHOT_REQUIRED",
                    f"任务 {tid} 已开始但未完工，需要明确运行／暂停及占用状态。",
                )
            continue
        else:
            if row.status.value not in {"processing", "paused"}:
                issue("UNFINISHED_WORK_STATE_INVALID", "已开工未完工任务不能被重置或直接标为完工。")
            runtime.status = row.status.value
        if row is None:
            continue
        if row.route_revision_id != runtime.route_revision_id:
            issue("WORK_ROUTE_VERSION_NOT_RECORDED", "在制路线版本与实际区间不符。")
        path = "/history/work_snapshot/tasks/" + str(list(rows).index(tid))
        if (
            row.status.value != runtime.status
            or row.remaining < 0
            or not math.isclose(row.remaining, remaining, abs_tol=1e-7)
        ):
            issue("WORK_STATE_NOT_SUPPORTED_BY_HISTORY", "状态或剩余工时与实际作业记录不符。", path)
        if dict(runtime.assignments) != row.assignments:
            issue(
                "WORK_ASSIGNMENT_NOT_SUPPORTED_BY_HISTORY", "状态中的角色分配与最近作业记录不符。", path
            )
        if runtime.status in {"pending", "finished"}:
            if row.resources or row.part_ids:
                issue("IDLE_TASK_CLAIMS_ACTIVE_OCCUPANCY", "未开工或已完工任务不能声明运行占用。", path)
            continue
        if runtime.status not in {"processing", "paused"}:
            issue(
                "WORK_STATE_NOT_SUPPORTED_BY_HISTORY", "已开工未完工任务须有明确运行或暂停状态。", path
            )
            continue
        if not segments or not dispatches:
            issue("WORK_START_RECORD_REQUIRED", "在制任务缺少实际开工及作业记录。", path)
            continue
        last = segments[-1]
        if runtime.status == "processing":
            if last["end"] != env.current_time or last["end_reason"] != "observation_cutoff":
                issue("RUNNING_SEGMENT_CUTOFF_REQUIRED", "运行任务需要截止时点的未闭合作业记录。", path)
            from .route_revisions import task_at

            executed_task = task_at(
                scenario, tid, env.current_time, revision_id=runtime.route_revision_id
            )
            if (
                tuple(last["resources"]) != row.resources
                or row.resources not in executed_task.resource_options
            ):
                issue(
                    "WORK_RESOURCES_NOT_SUPPORTED_BY_HISTORY", "运行资源与当前作业及允许组合不符。", path
                )
            runtime.segment_start, runtime.resources = env.current_time, row.resources
            for resource in row.resources:
                if resource in env.busy:
                    issue("OBSERVED_RESOURCE_OVERLAP", "多个运行任务声明占用同一资源。", path)
                env.busy[resource] = tid
        else:
            if (
                row.resources
                or last["end_reason"] not in {"quality_pause", "resource_pause"}
                or not any(
                    action["action"] == "pause" and action["at_time"] == last["end"]
                    for action in actions
                )
            ):
                issue("PAUSE_RECORD_REQUIRED", "暂停任务需有实际暂停记录，资源应已释放。", path)
        expected = set(env._parts_for(task, runtime.assignments))
        if set(row.part_ids) != expected or len(row.part_ids) != len(set(row.part_ids)):
            issue("WORK_PHYSICAL_OCCUPANCY_MISMATCH", "实物占用必须包含当前实际谱系，且不能重复。", path)
        if set(last["part_ids"]) != set(row.part_ids):
            issue("WORK_PHYSICAL_OCCUPANCY_NOT_RECORDED", "状态占用与最近实际作业记录不符。", path)
        runtime.locked_parts = tuple(row.part_ids)
        if task.kind is TaskKind.ASSEMBLY:
            allocation = env.ledger.allocations.get(task.assembly_id)
            if allocation is None or not allocation.frozen or allocation.mapping() != row.assignments:
                issue("WIP_ASSEMBLY_BINDING_NOT_RECORDED", "在制装配缺少相符的冻结实物绑定。", path)
    for tid, runtime in env.state.items():
        if runtime.status in {"processing", "paused"}:
            for part in runtime.locked_parts:
                env._refresh_part_lock(part)
    for part in env.part_locks:
        active = [
            tid
            for tid, runtime in env.state.items()
            if runtime.status == "processing" and part in runtime.locked_parts
        ]
        if len(active) > 1:
            issue("OBSERVED_PHYSICAL_OVERLAP", "多个运行任务声明占用同一实物。")
    return env, issues


def validate_work_snapshot(scenario, history):
    return _restore(scenario, history, None, None, require_snapshot=True)[1]


def work_snapshot(env):
    """Synthetic capture helper; provenance is added by the fixture exporter."""
    from .operational_schema import ObservedTask, WorkSnapshot, WorkStatus

    return WorkSnapshot(
        env.current_time,
        tuple(
            ObservedTask(
                tid,
                WorkStatus(runtime.status),
                max(
                    0.0,
                    runtime.remaining
                    - (
                        env.current_time - runtime.segment_start
                        if runtime.segment_start is not None
                        else 0.0
                    ),
                ),
                runtime.resources,
                runtime.locked_parts if runtime.status in {"processing", "paused"} else (),
                dict(runtime.assignments),
                runtime.route_revision_id,
            )
            for tid, runtime in env.state.items()
        ),
    )


class OperationalSession:
    """Verified observations in; lawful proposals out. Actual confirmations stay external."""

    def __init__(self, imported, *, planner_actor, shop_actor):
        if (
            not imported.ready
            or imported.mode not in HISTORY_MODES
            or not imported.audit
            or not imported.audit["valid"]
        ):
            raise InputNotReady("只有通过核查的观察历史可用于恢复当前决策状态。")
        authorities = {row.actor_id: row for row in imported._scenario.catalog.authorities}
        if planner_actor not in authorities or shop_actor not in authorities:
            raise InputNotReady("必须指定已登记的计划及实物操作角色，不能默认使用合成角色。")
        if not authorities[planner_actor].permissions & {"allocate", "reallocate"} or not authorities[
            shop_actor
        ].permissions & {"install", "replace_installed", "confirm_restoration", "return_removed_part"}:
            raise InputNotReady("所指定角色没有相应的计划／实物操作权限。")
        self._imported = imported
        self._env, issues = _restore(
            imported._scenario, imported._history, planner_actor, shop_actor, require_snapshot=True
        )
        if issues:
            raise InputNotReady(json.dumps(issues, ensure_ascii=False))
        self.planner_actor, self.shop_actor = planner_actor, shop_actor
        self.input_hash = _hash(imported._raw)
        self.previous_input_hash = None

    def observed_state(self):
        env = self._env
        result = {
            "observation_sha256": self.input_hash,
            "previous_observation_sha256": self.previous_input_hash,
            "input_mode": self._imported.mode,
            "at_time": env.current_time,
            "tasks": {
                tid: {
                    "status": row.status,
                    "remaining": row.remaining,
                    "finished_at": row.finished_at,
                    "assignments": dict(row.assignments),
                    "resources": list(row.resources),
                    "retained_parts": list(row.locked_parts),
                }
                for tid, row in env.state.items()
            },
            "busy_resources": dict(env.busy),
            "part_locks": dict(env.part_locks),
            "actual_assignments": env.ledger.assignments_at(env.current_time),
            "actual_events": [event.event_id for event in env.engine.events],
            "actual_delivery": self._observed_delivery(),
            "evaluation_scores": deepcopy(self._imported._history["metrics"]),
            "evaluation_score_scope": "Makespan and weighted tardiness include horizon penalties for unfinished work.",
        }
        for tid in {row.task_id for row in env.scenario.route_revisions}:
            result["tasks"][tid].update(
                executed_route_revision_id=env.state[tid].route_revision_id,
                applicable_route_revision_id=env.tasks[tid].route_revision_id,
            )
        return result

    def _observed_delivery(self):
        metrics = self._imported._history["metrics"]
        result = {
            key: deepcopy(metrics[key])
            for key in (
                "order_valid",
                "order_completion",
                "order_first_completion",
                "unfulfilled_orders",
                "unfinished_required_tasks",
                "plan_changes",
                "quality_pauses",
            )
        }
        result["past_due_unfulfilled_orders"] = {
            order.order_id: self._env.current_time - order.due_time
            for order in self._env.scenario.catalog.orders
            if order.due_time is not None
            and not metrics["order_valid"][order.order_id]
            and self._env.current_time > order.due_time
        }
        return result

    @staticmethod
    def _book(shadow, action):
        task, runtime = shadow.tasks[action.task_id], shadow.state[action.task_id]
        if task.kind is TaskKind.ASSEMBLY:
            previous = shadow.ledger.allocations.get(task.assembly_id)
            if previous is None or not previous.frozen:
                shadow.ledger.allocate(
                    {task.assembly_id: dict(action.assignments)},
                    actor_id=shadow.planner_actor,
                    at_time=shadow.current_time,
                    frozen=True,
                    release_reservations=action.release_reservations,
                )
        runtime.status, runtime.segment_start = "processing", shadow.current_time
        runtime.route_revision_id = task.route_revision_id
        if runtime.started_at is None:
            runtime.started_at = shadow.current_time
        runtime.resources, runtime.assignments = action.resources, action.assignments
        runtime.locked_parts = shadow._parts_for(task, action.assignments)
        for resource in action.resources:
            shadow.busy[resource] = task.task_id
        for part in runtime.locked_parts:
            shadow.part_locks[part] = task.task_id
        # No completion is queued; no quality fact or actual ledger is changed.

    def propose(self, choose, *, max_dispatches=16, policy_identity=None):
        if type(max_dispatches) is not int or max_dispatches <= 0:
            raise ValueError("A positive proposal count is required.")
        before = self.observed_state()
        env = self._env
        stops = []
        for tid, runtime in env.state.items():
            if runtime.status != "processing":
                continue
            quality = not env._processing_legal(tid)
            calendar = runtime.remaining > 0 and any(
                not any(left <= env.current_time < right for left, right in env.resources[rid].windows)
                for rid in runtime.resources
            )
            if quality or calendar:
                stops.append(
                    {
                        "task_id": tid,
                        "pause_kind": "quality_pause" if quality else "resource_pause",
                        "reason": "quality_or_authorization_no_longer_permits_processing"
                        if quality
                        else "current_resource_window_closed",
                        "retained_parts": list(runtime.locked_parts),
                        "currently_occupied_resources": list(runtime.resources),
                    }
                )
        shadow, proposals = env.clone(), []
        reason = "pause_confirmation_required" if stops else "no_current_legal_dispatch"
        if (
            not stops
            and all(
                not task.required or env.state[task.task_id].status == "finished"
                for task in env.scenario.tasks
            )
            and all(env._delivered(delivery) for delivery in env.scenario.deliveries)
        ):
            reason = "currently_fulfilled"
        elif not stops and env.current_time >= env.scenario.horizon:
            reason = "planning_horizon_exhausted"
        elif not stops:
            for _ in range(max_dispatches):
                legal = shadow.dispatch_actions()
                if not legal:
                    break
                action = choose(shadow)
                if action not in shadow.actions():
                    raise ValueError(
                        "The policy proposed an action outside the authoritative legal set."
                    )
                if action.is_wait:
                    reason = "policy_wait_with_current_legal_alternatives"
                    break
                task = shadow.tasks[action.task_id]
                end = shadow.current_time + shadow.state[action.task_id].remaining
                if end > shadow.scenario.horizon:
                    reason = "selected_work_exceeds_planning_horizon"
                    break
                proposals.append(
                    {
                        "task_id": action.task_id,
                        "kind": task.kind.value,
                        "order_id": task.order_id,
                        "assembly_id": task.assembly_id,
                        "resources": list(action.resources),
                        "assignments": dict(action.assignments),
                        "release_reservations": list(action.release_reservations),
                        "orders_with_released_reservations": sorted(
                            {
                                shadow.engine.assemblies[aid].order_id
                                for aid in action.release_reservations
                            }
                        ),
                        "nominal_start": env.current_time,
                        "nominal_end": end,
                        "resumes_paused_work": shadow.state[action.task_id].status == "paused",
                        "required_external_records": [
                            "actual_start_or_resume",
                            "actual_completion",
                            "applicable_signed_quality_results",
                        ],
                    }
                )
                if task.route_revision_id is not None:
                    proposals[-1].update(
                        route_revision_id=task.route_revision_id, operation_id=task.operation_id
                    )
                self._book(shadow, action)
                reason = "current_dispatch_proposals"
            if len(proposals) == max_dispatches and shadow.dispatch_actions():
                reason = "proposal_count_limit"
        known_boundaries = sorted(
            {at for task in env.scenario.tasks for at in (task.release_time,)}
            | {at for resource in env.scenario.resources for pair in resource.windows for at in pair}
            | {at for part in env.scenario.catalog.parts for at in (part.available_from,)}
            | {
                at
                for event in env.engine.events
                for at in (event.effective_at, event.valid_until)
                if at is not None
            }
            | set(env.engine.known_policy_boundaries(env.current_time))
            | {
                max(row.effective_at, row.known_at)
                for row in (*env.scenario.work_estimates, *env.scenario.route_revisions)
                if row.known_at <= env.current_time
            }
        )
        result = {
            "observation_sha256": self.input_hash,
            "previous_observation_sha256": self.previous_input_hash,
            "input_mode": self._imported.mode,
            "policy": deepcopy(policy_identity),
            "decision_roles": {"planner_actor": self.planner_actor, "shop_actor": self.shop_actor},
            "requires_revalidation_before_actual_execution": True,
            "at_time": env.current_time,
            "reason": reason,
            "required_pauses": stops,
            "required_quality_pauses": [row for row in stops if row["pause_kind"] == "quality_pause"],
            "dispatch_proposals": proposals,
            "known_future_boundaries": [
                at
                for at in known_boundaries
                if env.current_time < at <= env.scenario.horizon and math.isfinite(at)
            ],
            "actual_delivery": self._observed_delivery(),
            "evaluation_scores": deepcopy(self._imported._history["metrics"]),
            "evaluation_score_scope": "Makespan and weighted tardiness include horizon penalties for unfinished work.",
            "actual_history_unchanged": before == self.observed_state(),
            "blocking_conditions": env.blockers(),
            "scope": "Current lawful proposals only. Nominal ends do not confirm work or inspection results; same-time proposals reserve shadow resources and parts only.",
        }
        result["proposal_id"] = _hash(
            {key: value for key, value in result.items() if key != "blocking_conditions"}
        )
        return result

    def advance(self, imported):
        """Accept a fully verified extension, never edit or simulate past records."""
        other = OperationalSession(
            imported, planner_actor=self.planner_actor, shop_actor=self.shop_actor
        )
        if (
            imported.mode != self._imported.mode
            or imported._raw["time_basis"] != self._imported._raw["time_basis"]
        ):
            raise InputNotReady("历史延续不能改变来源用途或时间基准。")
        old, new = self._imported._history, imported._history
        if new["evaluation_time"] < old["evaluation_time"]:
            raise InputNotReady("历史更新不能回退截止时点。")
        for name in ("actions", "ledger", "events"):
            if tuple(new[name][: len(old[name])]) != tuple(old[name]):
                raise InputNotReady("历史更新不能删除、改写或重排已有 " + name + "。")

        def segments_by_source(imported):
            rows = {}
            for i, segment in enumerate(imported._history["segments"]):
                source = imported.sources[f"/history/segments/{i}"]
                identity = source["system"], source["record_id"]
                if identity in rows:
                    raise InputNotReady("作业区间需要唯一且稳定的源记录身份。")
                rows[identity] = segment, source
            return rows

        old_segments, new_segments = segments_by_source(self._imported), segments_by_source(imported)
        for identity, (previous, source) in old_segments.items():
            if identity not in new_segments or new_segments[identity][1] != source:
                raise InputNotReady("历史更新不能删除工作量或改写作业来源。")
            current = new_segments[identity][0]
            if (
                previous["end_reason"] == "observation_cutoff"
                and previous["end"] == old["evaluation_time"]
            ):
                static = set(previous) - {"end", "end_reason"}
                if (
                    any(previous[key] != current.get(key) for key in static)
                    or current["end"] < previous["end"]
                ):
                    raise InputNotReady("运行区间的后续确认不能改写已观察到的工作。")
            elif previous != current:
                raise InputNotReady("已经闭合的工作记录不可改写。")
        for event in new["events"][len(old["events"]) :]:
            if event.known_at < old["evaluation_time"]:
                raise InputNotReady("新增事实不能声称在上一信息截止之前已被获知。")
        old_scenario, new_scenario = self._imported._scenario, imported._scenario
        if (
            old_scenario.catalog.evidence_mode != new_scenario.catalog.evidence_mode
            or old_scenario.catalog.hold_flowdown != new_scenario.catalog.hold_flowdown
        ):
            raise InputNotReady("历史延续不能改写证据验证口径。")
        if (
            new_scenario.horizon < old_scenario.horizon
            or new_scenario.observation_end < old_scenario.observation_end
        ):
            raise InputNotReady("历史延续不能缩短既有规划窗口或观察承诺。")
        for name in ("initial_assignments", "initial_frozen_assemblies"):
            if getattr(old_scenario, name) != getattr(new_scenario, name):
                raise InputNotReady("期初状态不能在延续时改写。")
        rows = {row.estimate_id: row for row in new_scenario.work_estimates}
        if any(rows.get(row.estimate_id) != row for row in old_scenario.work_estimates):
            raise InputNotReady("已有工时估计必须保留；新估计需追加独立身份。")
        old_estimates = {row.estimate_id for row in old_scenario.work_estimates}
        if any(
            row.known_at < old["evaluation_time"]
            for row in new_scenario.work_estimates
            if row.estimate_id not in old_estimates
        ):
            raise InputNotReady("追加工时估计不能回填为上一截止前已获知。")
        rows = {row.revision_id: row for row in new_scenario.route_revisions}
        if any(rows.get(row.revision_id) != row for row in old_scenario.route_revisions):
            raise InputNotReady("已有路线版本不可改写，须追加独立修订。")
        old_routes = {row.revision_id for row in old_scenario.route_revisions}
        if any(
            row.known_at < old["evaluation_time"]
            for row in new_scenario.route_revisions
            if row.revision_id not in old_routes
        ):
            raise InputNotReady("新增路线不能回填为上一截止前已获知。")
        producers = dict(new_scenario.part_producers)
        if any(producers.get(part) != task for part, task in old_scenario.part_producers):
            raise InputNotReady("已有实物的生产任务关系不能改写。")
        if not set(old_scenario.catalog.dependencies) <= set(new_scenario.catalog.dependencies):
            raise InputNotReady("已有依赖关系不能在历史延续中移除。")
        for name, key in (
            ("tasks", "task_id"),
            ("resources", "resource_id"),
            ("deliveries", "order_id"),
        ):
            rows = {getattr(row, key): row for row in getattr(new_scenario, name)}
            if any(rows.get(getattr(row, key)) != row for row in getattr(old_scenario, name)):
                raise InputNotReady("已有计划或工艺定义不可在历史延续中被重写：" + name)
        for name, key in (
            ("parts", "part_id"),
            ("orders", "order_id"),
            ("assemblies", "assembly_id"),
            ("use_rules", "rule_id"),
            ("combination_rules", "rule_id"),
            ("authorities", "actor_id"),
            ("assembly_outputs", "part_id"),
            ("projection_rules", "rule_id"),
            ("evidence_rules", "rule_id"),
            ("acceptance_rules", "policy_id"),
            ("task_result_rules", "policy_id"),
        ):
            rows = {getattr(row, key): row for row in getattr(new_scenario.catalog, name)}
            if any(rows.get(getattr(row, key)) != row for row in getattr(old_scenario.catalog, name)):
                raise InputNotReady("已有实物或规则定义不可改写：" + name)
            if name == "task_result_rules":
                old_ids = {row.policy_id for row in old_scenario.catalog.task_result_rules}
                if any(
                    row.known_at < old["evaluation_time"]
                    for row in rows.values()
                    if row.policy_id not in old_ids
                ):
                    raise InputNotReady("新增检验要求版本不能回填为上一截止前已获知。")
        # Preserve source references for every historical journal row.
        for path, source in self._imported.sources.items():
            if (
                path.startswith(("/history/actions/", "/history/ledger/", "/history/events/"))
                and imported.sources.get(path) != source
            ):
                raise InputNotReady("历史记录的来源引用不可在延续时改写。")

        def definition_sources(document):
            result = {}
            for root, tables in (
                (
                    document["scenario"],
                    (
                        ("tasks", "task_id"),
                        ("resources", "resource_id"),
                        ("deliveries", "order_id"),
                        ("work_estimates", "estimate_id"),
                        ("route_revisions", "revision_id"),
                    ),
                ),
                (
                    document["scenario"]["catalog"],
                    (
                        ("parts", "part_id"),
                        ("orders", "order_id"),
                        ("assemblies", "assembly_id"),
                        ("use_rules", "rule_id"),
                        ("combination_rules", "rule_id"),
                        ("authorities", "actor_id"),
                        ("assembly_outputs", "part_id"),
                        ("projection_rules", "rule_id"),
                        ("evidence_rules", "rule_id"),
                        ("acceptance_rules", "policy_id"),
                        ("task_result_rules", "policy_id"),
                    ),
                ),
            ):
                for name, identity in tables:
                    for row in root.get(name, []):
                        result[name, row[identity]] = row.get("_source")
            return result

        before_sources, after_sources = (
            definition_sources(self._imported._raw),
            definition_sources(imported._raw),
        )
        if any(after_sources.get(key) != source for key, source in before_sources.items()):
            raise InputNotReady("已有实物、工艺或授权定义的来源引用不能改写。")
        other.previous_input_hash = self.input_hash
        return other
