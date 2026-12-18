"""Select one physically checked complete policy over the original whole C."""

from dataclasses import dataclass
import hashlib
import math
from quality_recovery.conditional_planning import audit_plan, planning_value
from quality_recovery.operational import _hash
from apo.objective import plan_profile
from apo.families import MEMBERS as OLD, REFERENCES as OLD_REFERENCES, ALIASES
from apo.evidence import json_bytes

VERSION = "checked-ten-candidate-business-selection-v101-1"
MEMBERS = (*OLD, "joint-half--109311", "joint-half--109337")
NEURAL = MEMBERS[3:]
REFERENCES = {**OLD_REFERENCES, "union_eight": OLD, "joint_five": (*OLD[:3], *MEMBERS[-2:])}


@dataclass(frozen=True)
class CheckedCandidate:
    method: str
    observation_sha256: str
    contract_sha256: str
    plan_id: str
    canonical_plan_sha256: str
    complete: bool
    profile: tuple
    case_scores: tuple
    proof_source: str


def audit_fresh_candidate(session, contract, method, plan):
    before = session.observed_state()
    check = audit_plan(session, contract, plan)
    if not check["valid"] or before != session.observed_state():
        raise ValueError("候选未通过物理、实际绑定或共同历史核查。")
    if (
        method not in MEMBERS
        or plan["policy"]["name"] != method
        or plan["observation_sha256"] != session.input_hash
        or plan["contract_sha256"] != _hash(planning_value(contract))
        or len(plan["forecasts"]) != len(contract.cases)
        or {v["case_id"] for v in plan["forecasts"]} != {c.case_id for c in contract.cases}
    ):
        raise ValueError("候选必须绑定当前观察、完整原条件集和固定策略身份。")
    profile, scores = plan_profile(session, plan)
    profile = tuple(tuple(v) for v in profile)
    if not profile or any(len(v) != 5 or not all(math.isfinite(x) for x in v) for v in profile):
        raise ValueError("完整条件评分须为有限的五项向量。")
    complete = not plan["decision_limit_reached"] and all(
        v["status"] != "decision_limit" for v in plan["forecasts"]
    )
    return CheckedCandidate(
        method,
        session.input_hash,
        _hash(planning_value(contract)),
        plan["plan_id"],
        hashlib.sha256(json_bytes(plan)).hexdigest(),
        complete,
        profile,
        tuple(scores),
        "fresh physical audit " + _hash(planning_value(check)),
    ), check


def select_checked_candidates(observation_sha256, contract_sha256, candidates):
    if tuple(c.method for c in candidates) != MEMBERS:
        raise ValueError("须保留固定顺序的全部十个候选，原八在前、新两在后。")
    if any(
        c.observation_sha256 != observation_sha256
        or c.contract_sha256 != contract_sha256
        or not c.proof_source
        or not c.canonical_plan_sha256
        for c in candidates
    ):
        raise ValueError("候选缺少同一观察、原条件集或完整物理见证。")
    eligible = [(i, c) for i, c in enumerate(candidates) if c.complete]
    winner = min(eligible, key=lambda v: (v[1].profile, v[0]))[1] if eligible else None
    references = {}
    for name, members in REFERENCES.items():
        choices = [c for c in candidates if c.method in members and c.complete]
        best = min(choices, key=lambda c: (c.profile, members.index(c.method))) if choices else None
        no_worse = winner.profile <= best.profile if best is not None and winner is not None else None
        if best is not None and no_worse is not True:
            raise ValueError("并集不能遗漏自身的完整参考候选。")
        references[name] = {
            "complete_reference_available": best is not None,
            "selected_method": best.method if best else None,
            "selected_plan_id": best.plan_id if best else None,
            "canonical_plan_sha256": best.canonical_plan_sha256 if best else None,
            "profile": best.profile if best else None,
            "no_worse_than_reference": no_worse,
        }
    result = {
        "version": VERSION,
        "observation_sha256": observation_sha256,
        "contract_sha256": contract_sha256,
        "canonical_members": MEMBERS,
        "candidate_count": 10,
        "exact_inference_aliases": ALIASES,
        "candidates": [
            {
                "method": c.method,
                "ordinal": i,
                "plan_id": c.plan_id,
                "canonical_plan_sha256": c.canonical_plan_sha256,
                "eligible": c.complete,
                "status": "checked_complete_policy" if c.complete else "checked_prefix_only",
                "profile": c.profile,
                "case_scores": c.case_scores,
                "proof_source": c.proof_source,
            }
            for i, c in enumerate(candidates)
        ],
        "selected_method": winner.method if winner else None,
        "selected_plan_id": winner.plan_id if winner else None,
        "canonical_plan_sha256": winner.canonical_plan_sha256 if winner else None,
        "references": references,
        "status": "selected_checked_complete_union_policy" if winner else "no_complete_union_policy",
        "whole_original_condition_set": True,
        "selection_per_revealed_case": False,
        "prefixes_ranked_as_inferior": False,
        "equal_compute_to_eight_candidates_claimed": False,
        "individual_order_nonregression_claimed": False,
        "new_training": False,
        "actual_execution": False,
    }
    result = planning_value(result)
    result["selection_id"] = _hash(result)
    return result, winner.method if winner else None
