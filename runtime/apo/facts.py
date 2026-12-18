"""Read-only current facts, with no dispatch or waiting recommendation."""

from copy import deepcopy
from quality_recovery.operational import _hash
from quality_recovery.conditional_planning import planning_value
from quality_recovery.business_review import verify_proposals
from apo.review import build_review

VERSION = "current-observation-without-complete-policy-facts-v96-1"


def current_facts(session, *, previous=None):
    before = session.observed_state()
    time_before = session._env.current_time

    def no_dispatch(env):
        return next(a for a in env.actions() if a.is_wait)

    reference = session.propose(
        no_dispatch,
        max_dispatches=1,
        policy_identity={"name": "current-facts-only-no-policy-adopted", "dispatch_selected": False},
    )
    if (
        reference["dispatch_proposals"]
        or before != session.observed_state()
        or time_before != session._env.current_time
    ):
        raise ValueError("Current-only collection cannot advance work, time or records.")
    reference.update(
        reason="no_complete_policy_current_observation_only",
        execution_recommendation=False,
        scope="Internal zero-dispatch evidence for current qualification and impact only; not a dispatch or WAIT recommendation.",
    )
    reference.pop("proposal_id")
    reference["proposal_id"] = _hash(
        {k: v for k, v in reference.items() if k not in {"blocking_conditions", "source_file_sha256"}}
    )
    verify_proposals(session, reference)
    review = build_review(session, reference, previous=previous)
    if (
        review["conditional_forecasts"]
        or review["plan_id"] is not None
        or review["conditional_plan_audit"] is not None
    ):
        raise ValueError("Current-only facts must not contain conditional forecasts.")
    names = (
        "observation_sha256",
        "previous_observation_sha256",
        "input_mode",
        "at_time",
        "knowledge_time",
        "qualification",
        "complete_combinations",
        "event_impacts",
        "recorded_event_reactions",
        "impact_scope",
        "observed_orders",
        "observed_order_changes",
        "combinations_analysis_complete",
        "impact_analysis_complete",
        "unmodelled_quality_delivery_order_ids",
        "policy_change_scope",
        "result_requirement_impact_complete",
        "result_requirement_scope",
    )
    result = {k: deepcopy(review[k]) for k in names}
    result.update(
        {
            "schema_version": VERSION,
            "basis": "verified_current_observation_only",
            "complete_candidate_policy_included": False,
            "dispatch_advice_generated": False,
            "waiting_advice_generated": False,
            "conditional_forecasts_generated": False,
            "declared_future_conditions_used_as_current_facts": False,
            "current_legality_constraints": {
                "required_pause_confirmations": deepcopy(reference["required_pauses"]),
                "current_blockers": deepcopy(reference["blocking_conditions"]),
                "pause_confirmations_are_actual_records": False,
            },
            "base_current_review_id": review["review_id"],
            "actual_history_unchanged": before == session.observed_state(),
            "scope": "Current qualification/material/impact facts only. No complete recovery policy, dispatch or waiting advice, future delivery forecast or physical shipment claim.",
        }
    )
    result = planning_value(result)
    result["facts_id"] = _hash(result)
    return result, {"reference": reference, "review": review}


def markdown_facts(result):
    labels = {"allowed": "允许", "denied": "禁止", "unknown": "待确认"}
    lines = [
        "# 当前资格与影响（无完整排程）",
        "",
        "当前候选在给定预算内尚未形成完整恢复策略，前缀保留供核查。以下仅说明已核验观察中的资格、材料组合、影响和现状，不包含派工或等待建议。",
        f"观察时点：{result['at_time']:g}；资料模式：{result['input_mode']}。未来声明没有转作当前批准或事实。",
        "",
        "## 部件用途资格",
        "",
        "| 实物 | 订单 | 装配/角色 | 当前资格 | 已制造并到位 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in result["qualification"]["rows"][:100]:
        lines.append(
            "| "
            + row["part_id"]
            + " | "
            + row["order_id"]
            + " | "
            + row["assembly_id"]
            + "/"
            + row["slot_id"]
            + " | "
            + labels[row["qualification"]["decision"]]
            + " | "
            + ("是" if row["manufactured_and_arrived"] else "否")
            + " |"
        )
    if len(result["qualification"]["rows"]) > 100:
        lines += ["", "此处预览前100条，全部已核查用途保存在JSON。"]
    if not result["qualification"]["rows"]:
        lines += ["", "本输入没有建立实物与用途资格映射。"]
    lines += [
        "",
        "## 材料组合",
        "",
        "材料资格与可新分配不等于可立即开工；工序前置、作业准入和资源还需完整排程核查。",
        "",
        "| 装配节点 | 角色对应实物 | 组合资格 | 当前绑定 | 材料层面可新分配 |",
        "| --- | --- | --- | --- | --- |",
    ]
    shown = 0
    for assembly in result["complete_combinations"]:
        for row in assembly["rows"]:
            if shown < 100:
                lines.append(
                    "| "
                    + assembly["assembly_id"]
                    + " | "
                    + ", ".join(k + "=" + v for k, v in row["assignments"].items())
                    + " | "
                    + labels[row["qualification"]["decision"]]
                    + " | "
                    + ("是" if row["currently_bound"] else "否")
                    + " | "
                    + ("是" if row["new_material_allocation_eligible"] else "否")
                    + " |"
                )
            shown += 1
        if not assembly["all_candidates_reviewed"]:
            lines += ["", assembly["assembly_id"] + "的组合枚举未覆盖全部候选，数量与上限见JSON。"]
    if shown > 100:
        lines += [
            "",
            "此处预览前100个已核查组合，完整已核查列表见JSON；预览范围与枚举是否完整分别记录。",
        ]
    lines += ["", "## 事件影响", "", "| 已收到事件 | 需复核订单 | 相关任务 |", "| --- | --- | --- |"]
    for row in result["event_impacts"]:
        lines.append(
            "| "
            + row["event_id"]
            + " | "
            + (", ".join(row["affected_order_ids"]) or "当前无变化")
            + " | "
            + (", ".join(t["task_id"] for t in row["related_tasks"]) or "当前无关联任务")
            + " |"
        )
    lines += [
        "",
        "需复核范围不等于已经失去资格或已经延期；实际绑定和可能用途的路径在JSON分别保存。",
        "",
        "## 当前质量/作业满足状态",
        "",
        "| 订单 | 作业满足 | 已建模质量满足 | 已有记录满足时点 |",
        "| --- | --- | --- | --- |",
    ]
    for row in result["observed_orders"]:
        quality = (
            "未建模"
            if row["qualified_delivery"] is None
            else "是"
            if row["qualified_delivery"]
            else "否"
        )
        lines.append(
            "| "
            + row["order_id"]
            + " | "
            + ("是" if row["workflow_completed"] else "否")
            + " | "
            + quality
            + " | "
            + str(row["completion"] if row["completion"] is not None else "—")
            + " |"
        )
    lines += ["", "## 当前需确认的停工约束", ""]
    pauses = result["current_legality_constraints"]["required_pause_confirmations"]
    for row in pauses:
        lines.append(
            "- "
            + row["task_id"]
            + "："
            + row["reason"]
            + "；实物仍按当前已收到记录保留，尚未生成新的停工确认记录。"
        )
    if not pauses:
        lines += ["当前输入未产生需新增确认的停工约束。"]
    lines += [
        "",
        "没有完整策略时，不由这些材料信息自动形成派工、调配或等待指令。质量/作业满足不是实际发货；上下层共享实物不能累加为交付量。",
        "",
    ]
    return "\n".join(lines)
