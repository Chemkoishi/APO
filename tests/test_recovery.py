"""End-to-end checks for time, physical genealogy and conditional evidence."""

from pathlib import Path
from tempfile import TemporaryDirectory
import sys, unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mes_adapter.service import RecoveryService, read


class RecoveryTests(unittest.TestCase):
    def run_case(self, mode, name):
        with TemporaryDirectory() as work:
            request = read(ROOT / "examples" / ("request_" + name + ".json"))
            return RecoveryService(work).execute(request, mode)

    def test_rework_and_missing_inspection_receipt(self):
        value = self.run_case("plan", "success")
        self.assertEqual(value["status"], "checked_selected_whole_condition_policy")
        self.assertEqual(value["candidate_count"], 10)
        self.assertFalse(value["execution_performed"])
        self.assertEqual(
            [r["task_id"] for r in value["recommendations"]["dispatch_proposals"]], ["ADJUST"]
        )
        by_case = {
            f["case_id"]: f["hypothetical_execution"]["metrics"]["order_completion"]
            for f in value["conditional_plan"]["forecasts"]
        }
        self.assertEqual(by_case["passes"], {"ORDER-1": 9, "ORDER-2": 17})
        self.assertIsNone(by_case["declared-required-result-not-received"]["ORDER-2"])

    def test_installed_replacement_changes_actual_impact(self):
        def affected(name):
            result = self.run_case("analyze", name)
            self.assertEqual(result["status"], "current_facts_only")
            hold = next(
                r for r in result["current_facts"]["event_impacts"] if r["event_id"] == "child-hold"
            )
            return set(hold["assigned_orders"])

        self.assertEqual(affected("approval"), {"ORDER-1", "ORDER-2"})
        self.assertEqual(affected("replacement"), {"ORDER-1"})

    def test_observed_facts_ignore_future_variants(self):
        a = self.run_case("analyze", "no_complete")
        b = self.run_case("analyze", "no_complete_alternate")
        self.assertNotEqual(a["binding"]["contract_sha256"], b["binding"]["contract_sha256"])
        self.assertEqual(a["current_facts"], b["current_facts"])
        self.assertIsNone(a["recommendations"])


if __name__ == "__main__":
    unittest.main()
