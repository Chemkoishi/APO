"""Read a sealed running job and publish a checked three-rule progress result.

The native ten-candidate run continues unchanged. This separate advisory output
represents only its three fixed rule candidates and never a partial plan.
"""

from argparse import Namespace
from pathlib import Path
from time import perf_counter
from quality_recovery.conditional_planning import planning_value
from quality_recovery.operational import _hash
from apo import planner as entry
from apo.release import selected_models
from apo.evidence import save_json_once
from apo.files import read, digest

VERSION = "checked-three-rule-progress-v102-1"
RULES = entry.MEMBERS[:3]


class ProgressNotReady(ValueError):
    """The sealed current job or all three committed rule candidates are absent."""


def _sha(value):
    return type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def checked_rule_progress(source, output, *, observation_sha256, contract_sha256):
    """Caller supplies its current S/C binding; source and models are read-only.

    A fresh physical/common-history audit checks each stored rule plan. A source
    snapshot is checked again before publishing. MES execution must revalidate
    the current observation, approvals, resources and the chosen action.
    """
    started = perf_counter()
    source = Path(source)
    output = Path(output)
    if not _sha(observation_sha256) or not _sha(contract_sha256):
        raise ValueError("Provide the current canonical observation and condition hashes.")
    if output.resolve().is_relative_to(source.resolve()) or source.resolve().is_relative_to(
        output.resolve()
    ):
        raise ValueError("Keep the progress output separate from the native job.")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Use an empty progress output directory.")
    prepared_path = source / "prepared.json"
    if not prepared_path.is_file():
        raise ProgressNotReady(
            "The native job has not sealed its current inputs and ten root decisions."
        )
    prepared = read(prepared_path)
    if (
        prepared["observation_sha256"] != observation_sha256
        or prepared["contract_sha256"] != contract_sha256
        or not prepared["all_ten_roots_before_any_future"]
        or [r["method"] for r in prepared["root_choices"]] != list(entry.MEMBERS)
    ):
        raise ValueError("The current job binding or sealed candidate family differs.")
    if prepared["version"] != entry.VERSION:
        raise ValueError("The progress reader requires the registered native entry version.")
    release, paths, release_sha = selected_models()
    if prepared["release_sha256"] != release_sha:
        raise ValueError("The running job uses another release.")
    for key in ("max_dispatches", "max_plan_decisions"):
        if type(prepared[key]) is not int or prepared[key] <= 0:
            raise ValueError("Preserve positive native job limits.")
    expected_inputs = {
        source / n
        for n in (
            "original_observation.json",
            "original_conditions.json",
            "all_roots_sealed.json",
            "root_graph.json.gz",
            "input_capability_review.json",
            "input_review.json",
        )
    }
    if (source / "prior_observation.json").exists():
        expected_inputs.add(source / "prior_observation.json")
    supplied = prepared["input_file_hashes"]
    if {Path(p).resolve() for p in supplied} != {p.resolve() for p in expected_inputs}:
        raise ValueError("The complete current-job input closure must remain bound.")
    snapshot = {str(prepared_path): digest(prepared_path)}
    for name, sha in supplied.items():
        p = Path(name)
        if not p.resolve().is_relative_to(source.resolve()) or digest(p) != sha:
            raise ValueError("A sealed current-job input changed.")
        snapshot[str(p)] = sha
    for name in RULES:
        directory = source / "candidates" / name
        if not (directory / "result.json").is_file():
            raise ProgressNotReady("All three rule candidates must have committed results.")
        saved = read(directory / "result.json")
        if {Path(p).resolve() for p in saved["files"]} != {
            (directory / n).resolve() for n in ("plan.json", "plan_check.json")
        }:
            raise ValueError("The rule witness closure differs from its native two files.")
        snapshot[str(directory / "result.json")] = digest(directory / "result.json")
        for p, sha in saved["files"].items():
            if digest(p) != sha:
                raise ValueError("A committed rule witness changed.")
            snapshot[p] = sha
    args = Namespace(
        **{
            k: prepared[k]
            for k in ("planner_actor", "shop_actor", "max_dispatches", "max_plan_decisions")
        }
    )
    session, previous, contract, _, _ = entry.load_current(source, args)
    if session.input_hash != observation_sha256 or _hash(planning_value(contract)) != contract_sha256:
        raise ValueError("The reloaded current observation or condition set differs.")
    before = session.observed_state()
    plans = {}
    summaries = {}
    checked = []
    products = {}
    with (
        entry.isolated_runtime(paths.values(), source),
        entry.exact_scope_runtime(),
        entry.exact_canonical_runtime(),
        entry.indexed_condition_encoding(),
    ):
        for name in RULES:
            plan, witness, summary = entry.candidate(
                source, prepared, session, contract, {}, name, release
            )
            plans[name] = plan
            summaries[name] = summary
            checked.append(witness)
        eligible = [c for c in checked if c.complete]
        winner = min(eligible, key=lambda c: (c.profile, RULES.index(c.method))) if eligible else None
        if winner is not None:
            choose, _ = entry.actor_for(session, contract, {}, winner.method)
            proposal = session.propose(
                choose,
                max_dispatches=args.max_dispatches,
                policy_identity=plans[winner.method]["policy"],
            )
            business = entry.build_review(
                session, proposal, previous=previous, conditions=contract, plan=plans[winner.method]
            )
            audit = entry.audit_review(
                session,
                proposal,
                business,
                previous=previous,
                conditions=contract,
                plan=plans[winner.method],
            )
            if not audit["valid"]:
                raise ValueError("The current advisory business result failed its fresh audit.")
            products = {
                "conditional_plan.json": plans[winner.method],
                "current_proposals.json": proposal,
                "business_review.json": business,
                "business_review_check.json": audit,
            }
    if before != session.observed_state() or any(digest(p) != sha for p, sha in snapshot.items()):
        raise ValueError(
            "The source observation, input binding or rule witnesses changed during the progress audit."
        )
    result = {
        "version": VERSION,
        "status": "checked_complete_rule_progress" if winner else "no_complete_rule_policy_available",
        "observation_sha256": observation_sha256,
        "contract_sha256": contract_sha256,
        "release_sha256": release_sha,
        "source_job": str(source.resolve()),
        "source_snapshot_hashes": snapshot,
        "evaluated_members": list(RULES),
        "selected_method": winner.method if winner else None,
        "selected_plan_id": winner.plan_id if winner else None,
        "canonical_plan_sha256": winner.canonical_plan_sha256 if winner else None,
        "complete_rule_candidates": len(eligible),
        "candidate_summaries": summaries,
        "whole_original_condition_set": True,
        "fresh_physical_common_history_audit": True,
        "current_business_review_audited": bool(winner),
        "evaluation_scope": "three fixed rule candidates from this same sealed job",
        "neural_candidate_results_read": False,
        "full_ten_candidate_selection_claimed": False,
        "partial_plan_adopted": False,
        "checkpoint_parameters_loaded": False,
        "historical_winner_lookup": False,
        "native_job_modified": False,
        "actual_execution": False,
        "actual_delivery_gain_claimed": False,
        "new_training": False,
        "default_entry_changed": False,
        "requires_current_MES_state_and_approval_revalidation_before_commit": True,
        "progress_audit_wall_seconds": perf_counter() - started,
    }
    output.mkdir(parents=True, exist_ok=True)
    for name, value in products.items():
        save_json_once(output / name, value)
    save_json_once(output / "rule_progress.json", result)
    return result
