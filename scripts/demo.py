"""Run a small synthetic repair case and print only the planning decisions."""

import json, sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mes_adapter.service import RecoveryService, read


def main():
    request = read(ROOT / "examples/request_success.json")
    with TemporaryDirectory() as work:
        result = RecoveryService(work, allowed_modes=("synthetic_observation",)).execute(request)
        if result["status"] != "checked_selected_whole_condition_policy":
            raise SystemExit(result.get("detail", result["status"]))
        cases = result["conditional_plan"]["forecasts"]
        print(
            json.dumps(
                {
                    "method": result["selected_method"],
                    "impacts": [
                        {"event": v["event_id"], "review_orders": v["affected_order_ids"]}
                        for v in result["business_review"]["event_impacts"]
                    ],
                    "current_work": [
                        {k: a[k] for k in ("task_id", "resources", "nominal_start", "nominal_end")}
                        for a in result["recommendations"]["dispatch_proposals"]
                    ],
                    "conditional_readiness": {
                        v["case_id"]: v["hypothetical_execution"]["metrics"]["order_completion"]
                        for v in cases
                    },
                    "executed": result["execution_performed"],
                },
                indent=2,
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
