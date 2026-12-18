"""Full current-input recovery prototype, including no-complete current facts."""

from argparse import ArgumentParser
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import builtins
import io
import os
import traceback
import uuid
import torch

from quality_recovery.site_input import load_document, InputNotReady
from quality_recovery.conditional_planning import (
    load_contract,
    build_plan,
    markdown_plan,
    planning_value,
    _public,
)
from quality_recovery.operational import _hash
from quality_recovery.state_hash import state_hash
from apo.files import read, digest
from apo.capabilities import review_input_terms
from apo.review import build_review, audit_review, markdown_review
from apo.actions import action_value
from apo.tradeoff import build_tradeoff, markdown_tradeoff
from apo.canonical import exact_canonical_runtime
from apo.parse import unique_document
from apo.graph import bind
from apo.policy import PublicModelPolicy
from apo.scopes import exact_scope_runtime
from apo.model import load, VERSION as MODEL_VERSION
from apo.rules import PublicRulePolicy
from apo.indexing import indexed_condition_encoding
from apo.facts import current_facts, markdown_facts
from apo.evidence import (
    save_json_once,
    save_gzip,
    graph_snapshot,
    canonical_graph_snapshot,
    commit_directory,
)
from apo.tracing import TracingModel
from .selection import MEMBERS, NEURAL, audit_fresh_candidate, select_checked_candidates
from .release import VERSION, WORKSPACE, selected_models

RUNNER = WORKSPACE / "plan.py"
EXPERIMENTS = (WORKSPACE / "experiments/quality_recovery").resolve()


@contextmanager
def isolated_runtime(paths, output=None):
    allowed = {Path(p).resolve() for p in paths}
    original = builtins.open
    original_io = io.open
    own_output = Path(output).resolve() if output is not None else None

    def wrap(op):
        def opening(file, mode="r", *args, **kwargs):
            if isinstance(file, (str, bytes, os.PathLike)) and ("r" in mode or "+" in mode):
                p = Path(os.fsdecode(file)).resolve()
                foreign_experiment = p.is_relative_to(EXPERIMENTS) and (
                    own_output is None or not p.is_relative_to(own_output)
                )
                if p not in allowed and (p.suffix.lower() in (".pt", ".pth") or foreign_experiment):
                    raise ValueError("业务运行不能读取未选权重、历史评测结果或教师标签。")
            return op(file, mode, *args, **kwargs)

        return opening

    with (
        patch("builtins.open", side_effect=wrap(original)),
        patch("io.open", side_effect=wrap(original_io)),
    ):
        yield


def load_current(output, args):
    raw = unique_document(output / "original_observation.json")
    declared = unique_document(output / "original_conditions.json")
    terms = review_input_terms(raw, declared)
    if not terms["ready"]:
        raise InputNotReady("输入含当前版本不支持的条款，原条款已保留。")
    imported = load_document(output / "original_observation.json")
    if not imported.ready:
        raise InputNotReady("当前观察未通过来源、实际谱系或历史核查。")
    session = imported.decision_session(planner_actor=args.planner_actor, shop_actor=args.shop_actor)
    previous = None
    if (output / "prior_observation.json").exists():
        previous = load_document(output / "prior_observation.json").decision_session(
            planner_actor=args.planner_actor, shop_actor=args.shop_actor
        )
        session = previous.advance(imported)
    contract = load_contract(output / "original_conditions.json", session)
    bind(session, contract)
    report = imported.report()
    report.pop("raw_input")
    return session, previous, contract, terms, report


def models_for_run():
    release, paths, release_sha = selected_models()
    reads = []
    actual = torch.load
    allowed = {p.resolve() for p in paths.values()}
    models = {}

    def selected_only(path, *args, **kwargs):
        p = Path(path).resolve()
        if p not in allowed:
            raise ValueError("入口只允许固定七份独立选权。")
        reads.append(str(p))
        return actual(path, *args, **kwargs)

    with isolated_runtime(paths.values()), patch("torch.load", side_effect=selected_only):
        for name in NEURAL:
            model, metadata = load(paths[name])
            expected = release["checkpoints"][name]
            if (
                metadata["training_seed"] != expected["seed"]
                or metadata["epoch"] != expected["epoch"]
                or model.config["model_version"] != MODEL_VERSION
                or model.config["view"] != "full"
                or model.config["pool_mode"] != "partitioned_type_mean"
                or sum(p.numel() for p in model.parameters()) != 44321
            ):
                raise ValueError("实际参数与发布清单的选权及结构不符。")
            models[name] = model
    if reads != [str(paths[n].resolve()) for n in NEURAL]:
        raise ValueError("固定七选权须按登记顺序各初始化一次。")
    return release, paths, release_sha, models, reads


def actor_for(session, contract, models, name):
    if name in models:
        actor = PublicModelPolicy(
            session, contract, TracingModel(models[name], session._env.scenario.observation_end)
        )
        return actor.choose, actor
    if name not in MEMBERS[:3]:
        raise ValueError("未登记的候选。")
    return PublicRulePolicy(name, session._env.scenario.observation_end).choose, None


def diagnostic(actor):
    return {
        **actor.report(),
        "public_graph_checks": list(actor.model.rows.values()),
        "graph_encoding_calls": actor.model.calls,
    }


def candidate(output, prepared, session, contract, models, name, release):
    directory = output / "candidates" / name
    final = directory / "result.json"
    signature = {"prepared_sha256": digest(output / "prepared.json"), "method": name}
    identity = {
        "name": name,
        "entry_version": VERSION,
        "original_L2D_required": False,
        "scope": "one fixed public policy over the entire original declared condition set",
    }
    if name in models:
        identity["checkpoint_sha256"] = release["checkpoints"][name]["sha256"]
    if final.exists():
        saved = read(final)
        if saved["signature"] != signature or any(
            not Path(p).resolve().is_relative_to(directory.resolve()) or digest(p) != sha
            for p, sha in saved["files"].items()
        ):
            raise ValueError("已有完整候选的来源或文件已改变。")
        plan = read(directory / "plan.json")
        if plan["policy"] != identity:
            raise ValueError("缓存候选不是当前固定策略身份。")
        checked, physical = audit_fresh_candidate(session, contract, name, plan)
        summary = saved["summary"]
        expected = {
            "complete": checked.complete,
            "profile": planning_value(checked.profile),
            "case_scores": planning_value(checked.case_scores),
            "nodes": len(plan["nodes"]),
            "plan_id": plan["plan_id"],
            "canonical_plan_sha256": checked.canonical_plan_sha256,
            "prefix_adopted": False,
        }
        if (
            saved["checked_candidate"] != planning_value(vars(checked))
            or physical != read(directory / "plan_check.json")
            or any(summary[k] != v for k, v in expected.items())
        ):
            raise ValueError("缓存候选的完整性、评分或物理证明与原计划不一致。")
        return plan, checked, summary
    if directory.exists():
        raise ValueError("保留未完成候选目录，不能覆盖。")
    temporary = output / "staging" / uuid.uuid4().hex
    temporary.mkdir(parents=True)
    choose, actor = actor_for(session, contract, models, name)
    before = session.observed_state()
    if action_value(choose(session._env)) != next(
        v["action"] for v in prepared["root_choices"] if v["method"] == name
    ):
        raise ValueError("候选首动作与未来展开前封存的动作不同。")
    plan = build_plan(
        session, contract, choose, policy_identity=identity, max_decisions=prepared["max_plan_decisions"]
    )
    checked, physical = audit_fresh_candidate(session, contract, name, plan)
    save_json_once(temporary / "plan.json", plan)
    save_json_once(temporary / "plan_check.json", physical)
    waits = None
    if actor:
        inference = diagnostic(actor)
        decisions = {v["public_state_sha256"]: v for v in inference["decisions"]}
        graphs = {v["public_state_sha256"]: v for v in inference["public_graph_checks"]}
        if (
            not inference["contract_unchanged"]
            or actor.calls != actor.model.calls
            or set(decisions) != set(graphs)
            or any(decisions[n["public_state_sha256"]]["action"] != n["action"] for n in plan["nodes"])
        ):
            raise ValueError("候选丢失公开图、合法动作或实际评分记录。")
        waiting = [n for n in plan["nodes"] if n["action"]["task_id"] is None]
        work = [n for n in waiting if graphs[n["public_state_sha256"]]["legal_work_count"]]
        waits = {
            "plan_wait_nodes": len(waiting),
            "wait_with_legal_work": len(work),
            "wait_with_legal_work_and_no_active_task": sum(
                not graphs[n["public_state_sha256"]]["active_tasks"] for n in work
            ),
            "calls": actor.calls,
            "unique_public_states": len(graphs),
        }
        save_json_once(temporary / "plan_inference.json", inference)
    if before != session.observed_state():
        raise ValueError("候选计算改变实际观察。")
    summary = {
        "complete": checked.complete,
        "profile": checked.profile,
        "case_scores": checked.case_scores,
        "nodes": len(plan["nodes"]),
        "plan_id": plan["plan_id"],
        "canonical_plan_sha256": checked.canonical_plan_sha256,
        "wait_diagnostics": waits,
        "prefix_adopted": False,
    }
    save_json_once(
        temporary / "result.json",
        {
            "signature": signature,
            "checked_candidate": vars(checked),
            "summary": summary,
            "files": {str(directory / p.name): digest(p) for p in temporary.iterdir() if p.is_file()},
        },
    )
    commit_directory(temporary, directory, output)
    return plan, checked, summary


def finish(
    output, args, prepared, session, previous, contract, release, paths, release_sha, models, reads
):
    before = session.observed_state()
    initial = {n: state_hash(m.state_dict()) for n, m in models.items()}
    if initial != prepared["model_state_hashes"]:
        raise ValueError("参数与根封存时不同。")
    plans = {}
    summaries = {}
    witnesses = []
    with (
        isolated_runtime(paths.values(), output),
        exact_scope_runtime(),
        exact_canonical_runtime(),
        indexed_condition_encoding(),
    ):
        for name in MEMBERS:
            plan, checked, summary = candidate(
                output, prepared, session, contract, models, name, release
            )
            plans[name] = plan
            summaries[name] = summary
            witnesses.append(checked)
        selection, selected = select_checked_candidates(
            session.input_hash, _hash(planning_value(contract)), witnesses
        )
        save_json_once(output / "policy_selection.json", selection)
        tradeoffs = {}
        seen = {}
        if selected is not None:
            for reference in ("union_eight", "joint_five", "rules_three"):
                record = selection["references"][reference]
                baseline = record["selected_method"]
                if baseline is None:
                    tradeoffs[reference] = None
                    continue
                key = tuple(
                    (plans[n]["plan_id"], summaries[n]["canonical_plan_sha256"])
                    for n in (baseline, selected)
                )
                if key not in seen:
                    seen[key] = build_tradeoff(session, contract, plans[baseline], plans[selected])
                tradeoffs[reference] = seen[key]
            choose, actor = actor_for(session, contract, models, selected)
            proposal = session.propose(
                choose, max_dispatches=args.max_dispatches, policy_identity=plans[selected]["policy"]
            )
            business = build_review(
                session, proposal, previous=previous, conditions=contract, plan=plans[selected]
            )
            checked_business = audit_review(
                session, proposal, business, previous=previous, conditions=contract, plan=plans[selected]
            )
            if not checked_business["valid"]:
                raise ValueError("当前完整业务建议核查失败。")
            for name, value in (
                ("conditional_plan.json", plans[selected]),
                ("current_proposals.json", proposal),
                ("business_review.json", business),
                ("business_review_check.json", checked_business),
            ):
                save_json_once(output / name, value)
            if actor:
                save_json_once(output / "selected_proposal_inference.json", diagnostic(actor))
            (output / "conditional_plan.md").write_text(markdown_plan(plans[selected]), encoding="utf-8")
            overview = "本次选中：" + selected + "。\n\n" + markdown_review(business)
        else:
            facts, evidence = current_facts(session, previous=previous)
            check = audit_review(session, evidence["reference"], evidence["review"], previous=previous)
            if (
                not check["valid"]
                or not check["actual_history_unchanged"]
                or any(
                    facts[k]
                    for k in (
                        "dispatch_advice_generated",
                        "waiting_advice_generated",
                        "conditional_forecasts_generated",
                        "declared_future_conditions_used_as_current_facts",
                    )
                )
            ):
                raise ValueError("仅当前事实核查失败。")
            for name, value in (
                ("current_facts_review.json", facts),
                ("current_facts_evidence.json", evidence),
                ("current_facts_review_check.json", check),
            ):
                save_json_once(output / name, value)
            (output / "当前资格与影响.md").write_text(markdown_facts(facts), encoding="utf-8")
            overview = (
                "十个候选均未形成完整策略。未生成派工、调配、检验执行或等待建议。\n\n"
                + markdown_facts(facts)
            )
        save_json_once(output / "reference_tradeoffs.json", tradeoffs)
        for name, trade in tradeoffs.items():
            if trade is not None:
                overview += "\n\n## 与" + name + "的逐订单取舍\n\n" + markdown_tradeoff(trade)
    if before != session.observed_state() or initial != {
        n: state_hash(m.state_dict()) for n, m in models.items()
    }:
        raise ValueError("业务计算改变实际观察或固定参数。")
    save_json_once(output / "observed_state.json", before)
    save_json_once(output / "candidate_summary.json", summaries)
    save_json_once(
        output / "delivery_measurement_scope.json",
        {
            "physical_shipment_transactions_modelled": False,
            "configured_quality_and_work_milestones_only": True,
            "additive_shipment_count_claimed": False,
            "multi_level_milestones_may_share_physical_units": bool(
                session._env.engine.catalog.assembly_outputs
            ),
        },
    )
    status = {
        "version": VERSION,
        "status": "checked_selected_whole_condition_policy" if selected else "no_complete_policy",
        "selected_method": selected,
        "candidate_count": 10,
        "complete_candidates": sum(v["complete"] for v in summaries.values()),
        "current_proposals_generated": selected is not None,
        "current_facts_generated": selected is None,
        "conditional_forecasts_generated": selected is not None,
        "prefixes_adopted": False,
        "actual_history_unchanged": True,
        "models_unchanged": True,
        "contract_unchanged": True,
        "checkpoint_read_paths": reads,
        "original_L2D_weights_read": False,
        "historical_result_lookup": False,
        "history_continuation_checked": previous is not None,
        "max_current_dispatches": args.max_dispatches,
        "max_plan_decisions": args.max_plan_decisions,
        "all_roots_before_future_witnesses": True,
        "selection_per_revealed_case": False,
        "new_training": False,
        "individual_order_nonregression_claimed": False,
        "equal_compute_to_eight_candidates_claimed": False,
        "actual_delivery_gain_claimed": False,
        "ready_for_field_replacement": False,
    }
    save_json_once(output / "recovery_status.json", status)
    overview += "\n\n七份参数来自两个共同初始化种子。保留所有候选和前缀。十候选需要额外计算。质量和作业就绪与发运分别记录。\n"
    (output / "组合模型恢复总览.md").write_text(overview, encoding="utf-8")
    manifest = {
        "version": VERSION,
        "release_sha256": release_sha,
        "runner_sha256": digest(RUNNER),
        "entry_source_sha256": digest(__file__),
        "prepared_sha256": digest(output / "prepared.json"),
        "checkpoints": release["checkpoints"],
        "checkpoint_read_paths": reads,
        "observation_sha256": session.input_hash,
        "contract_sha256": _hash(planning_value(contract)),
        "selected_method": selected,
        "actual_execution": False,
        "ready_for_field_replacement": False,
        "files": {
            str(p.relative_to(output)): digest(p)
            for p in output.rglob("*")
            if p.is_file() and "staging" not in p.relative_to(output).parts
        },
    }
    save_json_once(output / "manifest.json", manifest)
    return manifest


def run(args):
    torch.set_num_threads(1)
    if (
        type(args.max_dispatches) is not int
        or args.max_dispatches <= 0
        or type(args.max_plan_decisions) is not int
        or args.max_plan_decisions <= 0
    ):
        raise ValueError("建议数量和候选节点上限须为正整数。")
    output = Path(args.output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("请使用空输出目录，以保留原方案。")
    output.mkdir(parents=True, exist_ok=True)
    (output / "staging").mkdir()
    for argument, filename in (
        ("input", "original_observation.json"),
        ("conditions", "original_conditions.json"),
        ("prior_observation", "prior_observation.json"),
    ):
        if getattr(args, argument, None):
            (output / filename).write_bytes(Path(getattr(args, argument)).read_bytes())
    try:
        session, previous, contract, terms, report = load_current(output, args)
        save_json_once(output / "input_capability_review.json", terms)
        save_json_once(output / "input_review.json", report)
        release, paths, release_sha, models, reads = models_for_run()
    except (InputNotReady, ValueError, KeyError, TypeError, OSError) as exc:
        save_json_once(
            output / "recovery_status.json",
            {
                "version": VERSION,
                "status": "input_or_model_rejected",
                "reason": str(exc),
                "current_proposals_generated": False,
                "current_facts_generated": False,
                "conditional_forecasts_generated": False,
                "actual_history_unchanged": True,
                "ready_for_field_replacement": False,
            },
        )
        raise InputNotReady(str(exc)) from exc
    try:
        roots = []
        before = session.observed_state()
        with (
            isolated_runtime(paths.values(), output),
            exact_scope_runtime(),
            exact_canonical_runtime(),
            indexed_condition_encoding(),
        ):
            graph = models[NEURAL[0]].encode(
                _public(session._env, session._env.scenario.observation_end), contract
            )
            descriptor = save_gzip(output / "root_graph.json.gz", graph_snapshot(graph))
            graph_sha = _hash(canonical_graph_snapshot(graph))
            for name in MEMBERS:
                choose, actor = actor_for(session, contract, models, name)
                row = {"method": name, "action": action_value(choose(session._env))}
                if actor:
                    row["diagnostic"] = diagnostic(actor)
                    if (
                        len(actor.model.rows) != 1
                        or next(iter(actor.model.rows.values()))["graph_sha256"] != graph_sha
                    ):
                        raise ValueError("所有神经根须对应同一完整公开图。")
                roots.append(row)
        if before != session.observed_state():
            raise ValueError("根封存改变了实际观察。")
        seal = {
            "root_choices": roots,
            "full_graph": descriptor,
            "canonical_graph_sha256": graph_sha,
            "observation_sha256": session.input_hash,
            "contract_sha256": _hash(planning_value(contract)),
            "all_ten_roots_before_any_future": True,
        }
        save_json_once(output / "all_roots_sealed.json", seal)
        prepared = {
            **seal,
            "version": VERSION,
            "release_sha256": release_sha,
            "model_state_hashes": {n: state_hash(m.state_dict()) for n, m in models.items()},
            "planner_actor": args.planner_actor,
            "shop_actor": args.shop_actor,
            "max_dispatches": args.max_dispatches,
            "max_plan_decisions": args.max_plan_decisions,
            "input_file_hashes": {str(p): digest(p) for p in output.iterdir() if p.is_file()},
        }
        save_json_once(output / "prepared.json", prepared)
        return finish(
            output,
            args,
            prepared,
            session,
            previous,
            contract,
            release,
            paths,
            release_sha,
            models,
            reads,
        )
    except BaseException as exc:
        save_json_once(
            output / ("failure--" + uuid.uuid4().hex + ".json"),
            {"error": str(exc), "traceback": traceback.format_exc()},
        )
        raise


def continue_verified_run(args):
    """Internal recovery of an already fully sealed run; never re-seal roots."""
    output = Path(args.output)
    prepared = read(output / "prepared.json")
    if (output / "manifest.json").exists():
        raise ValueError("完整运行不能重复续写。")
    if any(
        prepared[k] != getattr(args, k)
        for k in ("planner_actor", "shop_actor", "max_dispatches", "max_plan_decisions")
    ):
        raise ValueError("恢复运行必须保留原角色与预算。")
    if any(digest(p) != sha for p, sha in prepared["input_file_hashes"].items()):
        raise ValueError("原输入或根封存字节已改变。")
    session, previous, contract, _, _ = load_current(output, args)
    release, paths, release_sha, models, reads = models_for_run()
    if (
        prepared["release_sha256"] != release_sha
        or prepared["observation_sha256"] != session.input_hash
        or prepared["contract_sha256"] != _hash(planning_value(contract))
    ):
        raise ValueError("原输入绑定或固定发布已改变。")
    return finish(
        output, args, prepared, session, previous, contract, release, paths, release_sha, models, reads
    )


def main():
    parser = ArgumentParser(description="质量资格变化下的合装齐套与交付恢复原型。")
    for name in ("input", "conditions", "output", "planner-actor", "shop-actor"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--prior-observation")
    parser.add_argument("--max-dispatches", type=int, default=16)
    parser.add_argument("--max-plan-decisions", type=int, default=240)
    args = parser.parse_args()
    try:
        result = run(args)
        print(
            {"output": str(Path(args.output)), "selected_method": result["selected_method"]}, flush=True
        )
    except (InputNotReady, ValueError) as exc:
        parser.exit(2, str(exc) + "\n")


if __name__ == "__main__":
    main()
