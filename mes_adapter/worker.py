"""One isolated calculation; no MES write operations are defined here."""

from pathlib import Path
from types import SimpleNamespace
import sys, traceback
from .service import ROOT, read, write, digest, file_sha


def execute(directory, mode):
    sys.path.insert(0, str(ROOT / "runtime"))
    from apo.planner import load_current, run
    from quality_recovery.site_input import InputNotReady, parse_document
    from apo.facts import current_facts
    from apo.review import audit_review
    from quality_recovery.conditional_planning import planning_value
    from quality_recovery.operational import _hash

    request = read(directory / "request.json")
    inputs = directory / "inputs"
    inputs.mkdir()
    for key, name in [
        ("observation", "observation.json"),
        ("conditions", "conditions.json"),
        ("prior_observation", "prior.json"),
    ]:
        if key in request:
            write(inputs / name, request[key])
    out = directory / "core"
    args = SimpleNamespace(
        input=str(inputs / "observation.json"),
        conditions=str(inputs / "conditions.json"),
        prior_observation=str(inputs / "prior.json") if "prior_observation" in request else None,
        output=str(out),
        planner_actor=request["planner_actor"],
        shop_actor=request["shop_actor"],
        max_dispatches=request.get("max_dispatches", 16),
        max_plan_decisions=request.get("max_plan_decisions", 240),
    )
    # All operations validate source, genealogy, S/C binding and prior history before inference.
    preview = directory / "validation"
    preview.mkdir()
    for src, dst in [
        ("observation.json", "original_observation.json"),
        ("conditions.json", "original_conditions.json"),
        ("prior.json", "prior_observation.json"),
    ]:
        if (inputs / src).exists():
            (preview / dst).write_bytes((inputs / src).read_bytes())
    result = {
        "schema_version": "apo-mes-recovery-response-1",
        "request_id": request["request_id"],
        "operation": mode,
        "adapter_version": "1.0.0",
        "adapter_source_hashes": {
            name: file_sha(ROOT / "mes_adapter" / name)
            for name in ["service.py", "worker.py", "mapping.py", "http_server.py"]
        },
        "snapshot_id": request["snapshot_id"],
        "snapshot_revision": request["snapshot_revision"],
        "execution_performed": False,
        "field_acceptance_completed": False,
        "recommendations": None,
        "current_facts": None,
        "business_review": None,
        "conditional_plan": None,
    }
    try:
        try:
            session, prior, contract, terms, report = load_current(preview, args)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            raise InputNotReady(str(exc)) from exc
        if request.get("expected_observation_sha256", session.input_hash) != session.input_hash:
            raise InputNotReady(
                "Expected observation hash does not match the verified current observation."
            )
        result["binding"] = {
            "observation_sha256": session.input_hash,
            "contract_sha256": _hash(planning_value(contract)),
            "request_sha256": digest(request),
            "release_sha256": file_sha(ROOT / "runtime/apo/release.json"),
        }
        write(preview / "input_review.json", report)
        write(preview / "input_capability_review.json", terms)
        if mode == "validate":
            result.update(status="validated", input_review=report)
        elif mode == "analyze":
            facts, evidence = current_facts(session, previous=prior)
            check = audit_review(session, evidence["reference"], evidence["review"], previous=prior)
            if not check["valid"] or not check["actual_history_unchanged"]:
                raise RuntimeError("Current fact audit failed")
            result.update(status="current_facts_only", current_facts=facts)
            write(preview / "current_facts.json", facts)
            write(preview / "current_facts_check.json", check)
        else:
            run(args)
            status = read(out / "recovery_status.json")
            result.update(
                status=status["status"],
                selected_method=status["selected_method"],
                candidate_count=status["candidate_count"],
                complete_candidates=status["complete_candidates"],
            )
            for filename, key in [
                ("current_proposals.json", "recommendations"),
                ("business_review.json", "business_review"),
                ("current_facts_review.json", "current_facts"),
                ("conditional_plan.json", "conditional_plan"),
            ]:
                if (out / filename).exists():
                    result[key] = read(out / filename)
        result["commit_preconditions"] = {
            "snapshot_id": request["snapshot_id"],
            "snapshot_revision": request["snapshot_revision"],
            "observation_sha256": session.input_hash,
            "MES_must_compare_current_revision_atomically": True,
            "MES_must_revalidate_qualification_authority_capacity_before_dispatch": True,
            "MES_owns_authorized_transaction_and_actual_feedback": True,
        }
        modules = {
            n: Path(m.__file__).resolve()
            for n, m in list(sys.modules.items())
            if n.startswith(("quality_recovery", "apo.")) and getattr(m, "__file__", None)
        }
        if any(not p.is_relative_to((ROOT / "runtime").resolve()) for p in modules.values()):
            raise RuntimeError("Runtime imports escaped the portable source directory")
        result["runtime_isolation"] = {
            "all_local_modules_within_package": True,
            "local_module_count": len(modules),
        }
    except InputNotReady as exc:
        result.update(status="input_rejected", error_code="CORE_INPUT_REJECTED", detail=str(exc))
        # Expose exact missing/source/history fields for MES onboarding while
        # preserving the rejected state and producing no business advice.
        try:
            report = parse_document(request["observation"]).report()
            report.pop("raw_input", None)
            result["input_review"] = report
            write(preview / "rejected_input_review.json", report)
        except (ValueError, KeyError, TypeError) as review_error:
            result["input_review_error"] = str(review_error)
    except Exception as exc:
        result.update(status="runtime_failed", error_code="CORE_RUNTIME_FAILED", detail=str(exc))
        (directory / "traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
    # Relative artifacts remain portable; core bytes and their native manifest stay intact.
    artifacts = {
        p.relative_to(directory).as_posix(): file_sha(p)
        for p in directory.rglob("*")
        if p.is_file() and p.name not in ("response.json", "worker.log", "request.lock")
    }
    result["audit"] = {
        "artifacts": artifacts,
        "artifact_endpoint": "/v1/runs/" + request["request_id"] + "/artifacts/",
        "history_lookup_used": False,
    }
    write(directory / "response.json", result)
    return result


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    result = execute(directory, sys.argv[2])
    print(result["status"], flush=True)
