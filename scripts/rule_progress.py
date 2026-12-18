from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runtime"))
"""Optional advisory progress reader for a running native ten-candidate job."""
from argparse import ArgumentParser
from pathlib import Path
import json
from apo.rule_progress import checked_rule_progress, ProgressNotReady
from apo.evidence import save_json_once
from apo.files import digest


def main():
    parser = ArgumentParser(
        description="Read this job's checked complete rule policies while its neural candidates continue."
    )
    parser.add_argument("--source-job", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--observation-sha256", required=True)
    parser.add_argument("--contract-sha256", required=True)
    args = parser.parse_args()
    try:
        result = checked_rule_progress(
            args.source_job,
            args.output,
            observation_sha256=args.observation_sha256,
            contract_sha256=args.contract_sha256,
        )
        output = Path(args.output)
        manifest = {
            "version": "checked-rule-progress-publication-v1",
            "status": result["status"],
            "observation_sha256": result["observation_sha256"],
            "contract_sha256": result["contract_sha256"],
            "runner_sha256": digest(__file__),
            "progress_reader_sha256": digest(ROOT / "runtime/apo/rule_progress.py"),
            "files": {p.name: digest(p) for p in output.iterdir() if p.is_file()},
            "requires_current_MES_state_and_approval_revalidation_before_commit": True,
            "actual_execution": False,
        }
        save_json_once(output / "progress_manifest.json", manifest)
        print(
            json.dumps(
                {k: result[k] for k in ("status", "selected_method", "complete_rule_candidates")},
                ensure_ascii=False,
            ),
            flush=True,
        )
        return 0 if result["selected_method"] else 4
    except ProgressNotReady as exc:
        print(
            json.dumps({"status": "progress_not_ready", "reason": str(exc)}, ensure_ascii=False),
            flush=True,
        )
        return 3
    except (ValueError, KeyError, TypeError, OSError) as exc:
        print(
            json.dumps(
                {"status": "progress_input_or_witness_rejected", "reason": str(exc)}, ensure_ascii=False
            ),
            flush=True,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
