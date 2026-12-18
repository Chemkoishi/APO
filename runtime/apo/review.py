"""Keep the existing four outputs and add complete result-requirement impact."""

from quality_recovery.business_review import (
    build_review as base_review,
    markdown_review as base_markdown,
)
from quality_recovery.conditional_planning import planning_value
from quality_recovery.operational import _hash
from .impact import event_impact


def build_review(session, proposal, **kwargs):
    before = session.observed_state()
    base = base_review(session, proposal, **kwargs)
    impacts = [
        event_impact(session._env, r["event_id"], at_time=base["at_time"], transition=r["transition"])
        for r in base["event_impacts"]
    ]
    result = {
        **base,
        "schema_version": "quality-recovery-requirement-review-v24-1",
        "base_review_id": base["review_id"],
        "event_impacts": impacts,
        "result_requirement_impact_complete": True,
        "result_requirement_scope": "Individual signed-result requirements are compared even when other missing requirements already block dispatch. Affected orders require review; existing delivery validity and actual lateness are separate outputs.",
        "actual_history_unchanged": before == session.observed_state(),
    }
    result.pop("review_id")
    result = planning_value(result)
    result["review_id"] = _hash(result)
    return result


def audit_review(session, proposal, review, **kwargs):
    expected = build_review(session, proposal, **kwargs)
    return {
        "valid": expected == review,
        "actual_history_unchanged": expected["actual_history_unchanged"],
        "scope": "Recomputed original business outputs and per-requirement same-state quality effects; no claim of source authentication or actual delivery delay.",
    }


def markdown_review(review):
    text = base_markdown(review)
    lines = [
        "",
        "## 逐项结果缺口变化",
        "",
        "|事件|作业|结果要求|变化|其他缺口仍阻止派工|",
        "|---|---|---|---|---|",
    ]
    labels = {
        "result_lost": "原适用签署不再满足",
        "result_restored": "已收到适用签署",
        "evidence_or_policy_changed": "证据或适用政策变化",
    }
    for impact in review["event_impacts"]:
        for row in impact["result_requirement_changes"]:
            lines.append(
                f"|{impact['event_id']}|{row['task_id']}|{row['requirement_id']}|{labels[row['change_kind']]}|{'是' if row['masked_by_other_unsatisfied_requirements'] else '否'}|"
            )
    lines += [
        "",
        "任务本来缺少其他签署时，新增加或消除的缺口仍单独记录，并沿作业依赖列出需复核的订单。受影响不等于已经延期，实际合格交付状态保持单独核查。",
        "",
    ]
    return text + "\n".join(lines)
