"""Four read-only business outputs bound to a verified observation and plan."""

from copy import deepcopy
import itertools
import math

from .conditional_planning import _scenario, audit_plan, parse_contract, planning_value
from .engine import EligibilityEngine
from .availability import availability
from .ledger import AllocationError, AllocationLedger
from .operational import _hash, OperationalSession
from .route_revisions import task_at, tasks_at
from .schema import EventKind
from .scheduling_schema import DispatchAction
from .trace_io import trace_from_dict


VERSION = "quality-recovery-business-review-v1"
CHANGE_KINDS = {
    EventKind.HOLD,
    EventKind.RESTORE,
    EventKind.REWORK_APPROVED,
    EventKind.REWORK_COMPLETED,
    EventKind.REPLACEMENT_APPROVED,
    EventKind.VERSION_EFFECTIVE,
    EventKind.EVIDENCE_REVOKED,
}


def verify_proposals(session, proposal):
    expected = _hash(
        {
            key: value
            for key, value in proposal.items()
            if key not in {"proposal_id", "blocking_conditions", "source_file_sha256"}
        }
    )
    if (
        proposal.get("proposal_id") != expected
        or proposal.get("observation_sha256") != session.input_hash
    ):
        raise ValueError("Proposal contents or observation binding changed.")
    if proposal.get("actual_delivery") != session._observed_delivery():
        raise ValueError("Proposal actual delivery does not match the observation.")
    env = session._env
    stops = {
        tid
        for tid, runtime in env.state.items()
        if runtime.status == "processing"
        and (
            not env._processing_legal(tid)
            or runtime.remaining > 0
            and any(
                not any(left <= env.current_time < right for left, right in env.resources[rid].windows)
                for rid in runtime.resources
            )
        )
    }
    if {row["task_id"] for row in proposal["required_pauses"]} != stops:
        raise ValueError("Required stop confirmations differ from the current observed work.")
    shadow = session._env.clone()
    if proposal["required_pauses"] and proposal["dispatch_proposals"]:
        raise ValueError("Pending stop confirmations cannot be bypassed by dispatch proposals.")
    for row in proposal["dispatch_proposals"]:
        action = DispatchAction(
            row["task_id"],
            tuple(row["resources"]),
            tuple(sorted(row["assignments"].items())),
            tuple(row["release_reservations"]),
        )
        if (
            action not in shadow.dispatch_actions()
            or row["nominal_start"] != shadow.current_time
            or not math.isclose(
                row["nominal_end"],
                shadow.current_time + shadow.state[action.task_id].remaining,
                abs_tol=1e-7,
            )
        ):
            raise ValueError("Proposal is not a current lawful whole action.")
        OperationalSession._book(shadow, action)


def combination_review(env, *, limit):
    if type(limit) is not int or limit <= 0:
        raise ValueError("A positive per-assembly review limit is required.")
    output = []
    now = env.current_time
    for assembly in env.scenario.catalog.assemblies:
        policy = env.engine.combination_rules.get(assembly.combination_rule_id)
        pools = [
            tuple(
                sorted(
                    part.part_id
                    for part in env.scenario.catalog.parts
                    if part.item_id in env.engine.use_rules[slot.use_rule_id].item_ids
                )
            )
            for slot in assembly.slots
        ]
        explicit = None if policy is None else policy.part_combinations
        domain = sorted(explicit) if explicit is not None else itertools.product(*pools)
        count = len(explicit) if explicit is not None else math.prod(len(pool) for pool in pools)
        mappings = [tuple(row) for row in itertools.islice(domain, limit)]
        bound = env.ledger.allocations.get(assembly.assembly_id)
        recorded = tuple(bound.mapping()[slot.slot_id] for slot in assembly.slots) if bound else None
        if recorded is not None and recorded not in mappings:
            mappings.append(recorded)
        rows = []
        for parts in mappings:
            mapping = dict(zip((slot.slot_id for slot in assembly.slots), parts))
            verdict = env.engine.check_combination(assembly.assembly_id, mapping, now)
            units = {unit for part in parts for unit in env.engine.physical_units(part, now)}
            missing = sorted(part for part in parts if not env._part_present(part))
            locked = sorted(units & env.part_locks.keys())
            quarantined = sorted(units & env.ledger.quarantined_parts)
            is_current = parts == recorded
            eligible, reason, releases = False, None, ()
            if not verdict.allowed:
                reason = "COMBINATION_NOT_QUALIFIED"
            elif missing or quarantined:
                reason = "MATERIAL_NOT_AVAILABLE"
            elif bound and (bound.frozen or bound.state != "reserved"):
                reason = "BOUND_MATERIAL_REQUIRES_SPECIFIC_RECOVERY"
            elif locked:
                reason = "PHYSICAL_WORK_IN_PROGRESS"
            else:
                owners = {
                    part: row.assembly_id
                    for row in env.ledger.allocations.values()
                    for _, part in row.assignments
                }
                releases = tuple(
                    sorted(
                        {
                            owners[part]
                            for part in parts
                            if part in owners and owners[part] != assembly.assembly_id
                        }
                    )
                )
                try:
                    env.ledger.clone().allocate(
                        {assembly.assembly_id: mapping},
                        actor_id=env.planner_actor,
                        at_time=now,
                        release_reservations=releases,
                    )
                    eligible = True
                except AllocationError as exc:
                    reason = str(exc)
            rows.append(
                {
                    "assignments": mapping,
                    "qualification": verdict.to_dict(),
                    "currently_bound": is_current,
                    "bound_material_readiness": env.ledger.readiness(assembly.assembly_id, now).to_dict()
                    if is_current
                    else None,
                    "not_present_part_ids": missing,
                    "locked_physical_unit_ids": locked,
                    "quarantined_physical_unit_ids": quarantined,
                    "new_material_allocation_eligible": eligible,
                    "allocation_issue": reason,
                    "reservations_to_release": list(releases),
                    "scope": "Material qualification and reservation only; task precedence, access and resources are checked in dispatch proposals.",
                }
            )
        output.append(
            {
                "assembly_id": assembly.assembly_id,
                "operation_id": assembly.operation_id,
                "order_id": assembly.order_id,
                "candidate_domain": "explicit_serial_policy"
                if explicit is not None
                else "all_item_matching_tuples",
                "candidate_count": count,
                "reviewed_domain_count": min(count, limit),
                "all_candidates_reviewed": count <= limit,
                "recorded_binding_retained": recorded is not None,
                "rows": rows,
            }
        )
    return output


def _order_delivery(env, metrics):
    definitions = {row.order_id: row for row in env.scenario.deliveries}
    return [
        {
            "order_id": order.order_id,
            "workflow_completed": metrics["order_valid"][order.order_id],
            "qualified_delivery": metrics["order_valid"][order.order_id]
            if definitions[order.order_id].acceptance_event_ids
            or definitions[order.order_id].acceptance_requirement_ids
            else None,
            "quality_delivery_modelled": bool(
                definitions[order.order_id].acceptance_event_ids
                or definitions[order.order_id].acceptance_requirement_ids
            ),
            "completion": metrics["order_completion"][order.order_id],
            "first_completion": metrics["order_first_completion"].get(order.order_id),
            "due_time": order.due_time,
        }
        for order in env.scenario.catalog.orders
    ]


def build_review(
    session, proposal, *, conditions=None, plan=None, event_ids=None, previous=None, max_combinations=200
):
    before = session.observed_state()
    verify_proposals(session, proposal)
    env, now = session._env, session._env.current_time
    combinations = combination_review(env, limit=max_combinations)
    qualification = availability(env)
    for row in qualification["rows"]:
        row["locked_physical_unit_ids"] = sorted(
            env.engine.physical_units(row["part_id"], now) & env.part_locks.keys()
        )
    identities = list(
        dict.fromkeys(
            event_ids
            if event_ids is not None
            else [event.event_id for event in env.engine.snapshot(now) if event.kind in CHANGE_KINDS]
        )
    )
    impacts = [env.impact_report(identity, at_time=now) for identity in identities]
    reactions = [
        {
            "event_id": identity,
            "recorded_reactions": [
                deepcopy(row)
                for row in env.log
                if row.get("action") == "pause"
                and (
                    identity in row.get("trigger_event_ids", [])
                    or row.get("trigger_event_id") == identity
                )
            ],
        }
        for identity in identities
    ]
    actual = _order_delivery(env, env.metrics())
    prior_changes = []
    if previous is not None:
        if previous.input_hash != session.previous_input_hash:
            raise ValueError("Previous observation must be the verified parent of this session.")
        old = {row["order_id"]: row for row in _order_delivery(previous._env, previous._env.metrics())}
        prior_changes = [
            {
                "order_id": row["order_id"],
                "previous": old.get(row["order_id"]),
                "current": row,
                "scope": "Difference between received observations; other work may have occurred, so this is not an isolated event delay.",
            }
            for row in actual
        ]
    forecasts, plan_check = [], None
    if plan is not None:
        if conditions is None:
            raise ValueError(
                "Conditional results require their original conditions for independent replay."
            )
        contract = parse_contract(conditions, session) if isinstance(conditions, dict) else conditions
        plan_check = audit_plan(session, contract, plan)
        if not plan_check["valid"]:
            raise ValueError("Conditional plan failed independent replay.")
        cases = {row.case_id: row for row in contract.cases}
        actual_completed = {
            row["task_id"]: row["at_time"] for row in env.log if row["action"] == "completed"
        }
        for forecast in plan["forecasts"]:
            scenario = _scenario(session, cases[forecast["case_id"]])
            trace = trace_from_dict(forecast["hypothetical_execution"])
            completed = {
                row["task_id"]: row["at_time"]
                for row in trace["actions"]
                if row["action"] == "completed"
            }
            engine = EligibilityEngine(scenario.catalog, trace["events"])
            ledger = AllocationLedger.from_records(engine, trace["ledger"])
            engine.bind_work(tasks_at(scenario, forecast["through_time"], completed), completed)
            orders = _order_delivery(env, forecast["conditional_delivery"])
            for row in orders:
                current = next(item for item in actual if item["order_id"] == row["order_id"])
                row.update(
                    observed_qualified_delivery=current["qualified_delivery"],
                    observed_completion=current["completion"],
                    nominal_time_from_observation=None
                    if row["completion"] is None or current["qualified_delivery"] is True
                    else max(0.0, row["completion"] - now),
                )
            work = []
            for segment in trace["segments"]:
                tid = segment["task_id"]
                if segment["end"] <= now and not (
                    segment["end"] == now
                    and tid not in actual_completed
                    and segment["end_reason"] == "completed"
                ):
                    continue
                task = task_at(
                    scenario, tid, segment["start"], revision_id=segment.get("route_revision_id")
                )
                work.append(
                    {
                        **segment,
                        "start": max(now, segment["start"]),
                        "operation_id": task.operation_id,
                        "is_actual_execution": False,
                    }
                )
            forecasts.append(
                {
                    "case_id": forecast["case_id"],
                    "status": forecast["status"],
                    "through_time": forecast["through_time"],
                    "is_actual_execution": False,
                    "orders": orders,
                    "remaining_work": work,
                    "assembly_states": [
                        {
                            "assembly_id": aid,
                            "assignments": allocation.mapping(),
                            "state": allocation.state,
                            "observed_assignments": env.ledger.allocations[aid].mapping()
                            if aid in env.ledger.allocations
                            else None,
                            "observed_readiness": env.ledger.readiness(aid, now).to_dict()
                            if aid in env.ledger.allocations
                            else None,
                            "readiness": ledger.readiness(aid, forecast["through_time"]).to_dict(),
                        }
                        for aid, allocation in ledger.allocations.items()
                    ],
                    "operation_completions": [
                        {
                            "task_id": tid,
                            "actual_completion": actual_completed.get(tid),
                            "conditional_completion": at,
                            "operation_id": task_at(scenario, tid, at).operation_id,
                        }
                        for tid, at in sorted(completed.items())
                        if actual_completed.get(tid) != at
                    ],
                    "guard_node_ids": [
                        node["node_id"]
                        for node in plan["nodes"]
                        if forecast["case_id"] in node["case_ids"]
                    ],
                }
            )
    result = {
        "schema_version": VERSION,
        "observation_sha256": session.input_hash,
        "previous_observation_sha256": session.previous_input_hash,
        "input_mode": session._imported.mode,
        "proposal_id": proposal["proposal_id"],
        "plan_id": plan["plan_id"] if plan else None,
        "at_time": now,
        "knowledge_time": now,
        "qualification": qualification,
        "complete_combinations": combinations,
        "event_impacts": impacts,
        "recorded_event_reactions": reactions,
        "impact_scope": "Current-state counterfactual over the same physical state; recorded reactions are separate historical evidence, not a delay forecast.",
        "current_recovery_proposals": deepcopy(proposal),
        "observed_orders": actual,
        "observed_order_changes": prior_changes,
        "conditional_forecasts": forecasts,
        "conditional_plan_audit": plan_check,
        "combinations_analysis_complete": all(row["all_candidates_reviewed"] for row in combinations),
        "impact_analysis_complete": all(row["analysis_complete"] for row in impacts),
        "unmodelled_quality_delivery_order_ids": [
            row["order_id"] for row in actual if not row["quality_delivery_modelled"]
        ],
        "policy_change_scope": "Received route and work-estimate revisions affect current proposals and conditional work; isolated causal policy-impact attribution is not assessed here.",
        "actual_history_unchanged": before == session.observed_state(),
        "simulation_results_are_actual": False,
        "scope": "Four read-only outputs from declared physical and approval data. Missing qualification stays unknown; completion scores are not promised delivery dates.",
    }
    result = planning_value(result)
    result["review_id"] = _hash(result)
    return result


def audit_review(session, proposal, review, **kwargs):
    expected = build_review(session, proposal, **kwargs)
    return {
        "valid": expected == review,
        "actual_history_unchanged": expected["actual_history_unchanged"],
        "scope": "Recomputed qualification, complete kits, impact, lawful proposals and audited conditional delivery; no source-document authentication.",
    }


def markdown_review(review):
    labels = {"allowed": "允许", "denied": "禁止", "unknown": "待确认"}
    lines = [
        "# 资格、齐套与交付恢复核查",
        "",
        f"观察时点：{review['at_time']:g}。实际记录与后续条件推演分开列示。",
        "",
        "## 部件与完整组合",
        "",
        "| 实物 | 订单 | 装配及角色 | 用途资格 | 已制造／到位 |",
        "|---|---|---|---|---|",
    ]
    for row in review["qualification"]["rows"][:100]:
        lines.append(
            f"| {row['part_id']} | {row['order_id']} | {row['assembly_id']}/{row['slot_id']} | {labels[row['qualification']['decision']]} | {'是' if row['manufactured_and_arrived'] else '否'} |"
        )
    if not review["qualification"]["rows"]:
        lines += ["", "当前输入未建立实物与用途资格映射。"]
    elif len(review["qualification"]["rows"]) > 100:
        lines += ["", "此处显示前100条，完整逐用途资格保存在 JSON。"]
    lines += [
        "",
        "| 装配节点 | 角色与实物 | 组合资格 | 当前绑定 | 可新分配材料 |",
        "|---|---|---|---|---|",
    ]
    for assembly in review["complete_combinations"]:
        for row in assembly["rows"]:
            parts = ", ".join(f"{key}={value}" for key, value in row["assignments"].items())
            lines.append(
                f"| {assembly['assembly_id']} | {parts} | {labels[row['qualification']['decision']]} | {'是' if row['currently_bound'] else '否'} | {'是' if row['new_material_allocation_eligible'] else '否'} |"
            )
        if not assembly["all_candidates_reviewed"]:
            lines += [
                "",
                f"{assembly['assembly_id']} 的候选组合尚未全部枚举，详见 JSON 中的数量与上限。",
                "",
            ]
    lines += ["", "## 异常影响", "", "| 事件 | 当前受影响订单 | 当前受影响任务 |", "|---|---|---|"]
    for row in review["event_impacts"]:
        tasks = ", ".join(item["task_id"] for item in row["related_tasks"])
        lines.append(
            f"| {row['event_id']} | {', '.join(row['affected_order_ids']) or '当前状态无变化'} | {tasks or '当前无关联任务'} |"
        )
    lines += [
        "",
        "当前影响比较使用同一实物状态；历史停工记录另列在 JSON，不据此推算延期。",
        "",
        "## 当前恢复安排",
        "",
        "| 任务 | 建议 | 资源 | 名义开始 | 名义结束 |",
        "|---|---|---|---:|---:|",
    ]
    for row in review["current_recovery_proposals"]["required_pauses"]:
        lines.append(
            f"| {row['task_id']} | 暂停并保留实物，待实际确认 | {', '.join(row['currently_occupied_resources'])} | — | — |"
        )
    for row in review["current_recovery_proposals"]["dispatch_proposals"]:
        lines.append(
            f"| {row['task_id']} | {'恢复作业' if row['resumes_paused_work'] else '开始作业'} | {', '.join(row['resources'])} | {row['nominal_start']:g} | {row['nominal_end']:g} |"
        )
    lines += [
        "",
        "## 交付状态与条件变化",
        "",
        "| 订单 | 当前合格交付 | 当前完成时点 |",
        "|---|---|---:|",
    ]
    for row in review["observed_orders"]:
        status = (
            "未建模资格交付"
            if row["qualified_delivery"] is None
            else "是"
            if row["qualified_delivery"]
            else "否"
        )
        lines.append(
            f"| {row['order_id']} | {status} | {row['completion'] if row['completion'] is not None else '—'} |"
        )
    for case in review["conditional_forecasts"]:
        lines += [
            "",
            f"条件分支：{case['case_id']}。",
            "",
            "| 订单 | 条件下合格交付 | 条件完成时点 |",
            "|---|---|---:|",
        ]
        for row in case["orders"]:
            status = (
                "未建模"
                if row["qualified_delivery"] is None
                else "是"
                if row["qualified_delivery"]
                else "否"
            )
            lines.append(
                f"| {row['order_id']} | {status} | {row['completion'] if row['completion'] is not None else '—'} |"
            )
        lines += ["", "| 后续任务 | 操作 | 名义开始 | 名义结束 | 资源 |", "|---|---|---:|---:|---|"]
        for row in case["remaining_work"][:200]:
            lines.append(
                f"| {row['task_id']} | {row['operation_id']} | {row['start']:g} | {row['end']:g} | {', '.join(row['resources'])} |"
            )
        lines += ["", "| 装配节点 | 当前材料就绪 | 条件下材料就绪 |", "|---|---|---|"]
        for row in case["assembly_states"]:
            before = (
                labels[row["observed_readiness"]["decision"]]
                if row["observed_readiness"]
                else "尚未绑定"
            )
            lines.append(f"| {row['assembly_id']} | {before} | {labels[row['readiness']['decision']]} |")
    lines += [
        "",
        "后续工作、证据、路线和停工确认须按条件方案核实；未建模质量资格的流程完成不能视作合格交付。逐用途依据、完整工作安排和节点变化见 business_review.json。",
        "",
    ]
    return "\n".join(lines)
