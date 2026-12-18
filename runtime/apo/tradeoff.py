"""Compare two checked whole plans without turning forecasts into plant facts."""

from quality_recovery.conditional_planning import audit_plan, planning_value, _scenario
from quality_recovery.operational import _hash
from quality_recovery.engine import EligibilityEngine
from quality_recovery.ledger import AllocationLedger
from quality_recovery.route_revisions import tasks_at
from quality_recovery.trace_io import trace_from_dict

VERSION = "checked-conditional-order-allocation-tradeoff-v39-1"


def physical_view(session, case, forecast):
    scenario = _scenario(session, case)
    trace = trace_from_dict(forecast["hypothetical_execution"])
    at = forecast["through_time"]
    completed = {a["task_id"]: a["at_time"] for a in trace["actions"] if a["action"] == "completed"}
    engine = EligibilityEngine(scenario.catalog, trace["events"])
    ledger = AllocationLedger.from_records(engine, trace["ledger"])
    engine.bind_work(tasks_at(scenario, at, completed), completed)
    assemblies = {}
    for aid, allocation in sorted(ledger.allocations.items()):
        assemblies[aid] = {
            "order_id": engine.assemblies[aid].order_id,
            "state": allocation.state,
            "assignments": allocation.mapping(),
            "physical_units": {
                slot: sorted(engine.physical_units(pid, at, at)) for slot, pid in allocation.assignments
            },
            "role_qualification": {
                slot: engine.qualify(pid, aid, slot, at, at).to_dict()
                for slot, pid in allocation.assignments
            },
            "readiness": ledger.readiness(aid, at).to_dict(),
        }
    return {
        "through_time": at,
        "assemblies": assemblies,
        "part_order_bindings": dict(sorted(ledger.order_bindings.items())),
        "quarantined_part_ids": sorted(ledger.quarantined_parts),
        "is_actual_execution": False,
    }


def change_kind(left, right):
    if not left["qualified"] and right["qualified"]:
        return "qualified_only_in_selected"
    if left["qualified"] and not right["qualified"]:
        return "qualified_only_in_baseline"
    if not left["qualified"]:
        return "gap_in_both"
    if right["completion"] < left["completion"]:
        return "qualified_earlier_in_selected"
    if right["completion"] > left["completion"]:
        return "qualified_later_in_selected"
    return "same_qualified_time"


def order_state(order, metrics, horizon):
    valid = metrics["order_valid"][order.order_id]
    completion = metrics["order_completion"][order.order_id]
    effective = completion if valid else horizon
    return {
        "qualified": valid,
        "completion": completion,
        "priority": order.priority,
        "due_time": order.due_time,
        "weighted_tardiness_score": 0
        if order.due_time is None
        else order.priority * max(0, effective - order.due_time),
        "score_includes_horizon_penalty": not valid,
    }


def build_tradeoff(session, contract, baseline, selected):
    before = session.observed_state()
    for name, plan in (("baseline", baseline), ("selected", selected)):
        if not audit_plan(session, contract, plan)["valid"]:
            raise ValueError(name + " whole-policy witness is invalid.")
        if plan["decision_limit_reached"] or any(
            f["status"] == "decision_limit" for f in plan["forecasts"]
        ):
            raise ValueError("Incomplete prefixes do not support complete delivery tradeoffs.")
    left = {f["case_id"]: f for f in baseline["forecasts"]}
    right = {f["case_id"]: f for f in selected["forecasts"]}
    cases = []
    for case in contract.cases:
        l, r = left[case.case_id], right[case.case_id]
        lm = l["hypothetical_execution"]["metrics"]
        rm = r["hypothetical_execution"]["metrics"]
        orders = []
        for order in sorted(session._env.engine.catalog.orders, key=lambda o: o.order_id):
            a = order_state(order, lm, session._env.scenario.horizon)
            b = order_state(order, rm, session._env.scenario.horizon)
            kind = change_kind(a, b)
            orders.append(
                {
                    "order_id": order.order_id,
                    "baseline": a,
                    "selected": b,
                    "change": kind,
                    "observed_qualified": session._imported._history["metrics"]["order_valid"][
                        order.order_id
                    ],
                    "selected_minus_baseline_weighted_tardiness_score": b["weighted_tardiness_score"]
                    - a["weighted_tardiness_score"],
                }
            )
        lv, rv = physical_view(session, case, l), physical_view(session, case, r)
        changes = []
        for aid in sorted(lv["assemblies"].keys() | rv["assemblies"].keys()):
            a, b = lv["assemblies"].get(aid), rv["assemblies"].get(aid)
            if a != b:
                changes.append({"assembly_id": aid, "baseline": a, "selected": b})
        cases.append(
            {
                "case_id": case.case_id,
                "order_changes": orders,
                "benefiting_order_ids": [
                    o["order_id"]
                    for o in orders
                    if o["change"] in {"qualified_only_in_selected", "qualified_earlier_in_selected"}
                ],
                "worse_order_ids": [
                    o["order_id"]
                    for o in orders
                    if o["change"] in {"qualified_only_in_baseline", "qualified_later_in_selected"}
                ],
                "assembly_changes": changes,
                "baseline_physical_state": lv,
                "selected_physical_state": rv,
                "is_actual_execution": False,
            }
        )
    result = {
        "version": VERSION,
        "observation_sha256": session.input_hash,
        "contract_sha256": _hash(planning_value(contract)),
        "baseline_plan_id": baseline["plan_id"],
        "selected_plan_id": selected["plan_id"],
        "cases": cases,
        "actual_history_unchanged": before == session.observed_state(),
        "actual_delivery_gain_claimed": False,
        "probabilities_estimated": False,
        "scope": "Paired conditional consequences under identical declared cases and actual work. Qualification times are continuous current validity, not shipment transactions. Each physical state belongs to its own plan and time. Unfulfilled orders retain horizon score penalties; no expected economic benefit, isolated causal effect of a quality event, or actual future approval is asserted.",
    }
    result = planning_value(result)
    result["tradeoff_id"] = _hash(result)
    return result


def audit_tradeoff(session, contract, baseline, selected, report):
    expected = build_tradeoff(session, contract, baseline, selected)
    return {
        "valid": expected == report,
        "actual_history_unchanged": expected["actual_history_unchanged"],
        "scope": "Replayed both whole plans and recomputed every order time, gap, score and installed physical context. The report compares conditional plans, not observed effects.",
    }


def markdown_tradeoff(report):
    labels = {
        "qualified_only_in_selected": "仅所选方案满足",
        "qualified_only_in_baseline": "仅基准方案满足",
        "gap_in_both": "两方案仍有缺口",
        "qualified_earlier_in_selected": "所选方案较早满足",
        "qualified_later_in_selected": "所选方案较晚满足",
        "same_qualified_time": "满足时点相同",
    }
    lines = [
        "# 条件方案逐单取舍",
        "",
        "下表比较同一明确分支内的两份完整方案。时点表示资格持续有效的起点，不是已经发货；未满足订单的评分含截止惩罚。",
        "",
    ]
    for case in report["cases"]:
        lines += [
            f"## {case['case_id']}",
            "",
            "| 订单 | 基准条件时点 | 所选条件时点 | 变化 |",
            "|---|---:|---:|---|",
        ]
        for row in case["order_changes"]:
            a = row["baseline"]["completion"]
            b = row["selected"]["completion"]
            lines.append(
                f"| {row['order_id']} | {a if a is not None else '仍有缺口'} | {b if b is not None else '仍有缺口'} | {labels[row['change']]} |"
            )
        lines += ["", "| 装配节点 | 基准部件组合 | 所选部件组合 |", "|---|---|---|"]
        for row in case["assembly_changes"]:
            a = row["baseline"]
            b = row["selected"]
            lines.append(
                f"| {row['assembly_id']} | {a['assignments'] if a else '未绑定'} | {b['assignments'] if b else '未绑定'} |"
            )
        lines += ["", "部件谱系、逐用途资格与绑定在JSON中分别记录；两份方案的条件截止时点可能不同。", ""]
    lines += ["实际历史保持不变，未收到的完工、签署、恢复和调配记录仍需逐条确认。", ""]
    return "\n".join(lines)
