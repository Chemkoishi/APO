from pathlib import Path
from tempfile import TemporaryDirectory
import json, os, socket, subprocess, sys, time, unittest, urllib.request, urllib.error

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mes_adapter.service import RecoveryService, AdapterError, read, load_json, write
from mes_adapter.mapping import map_export


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        self.request = read(ROOT / "examples/request_no_complete.json")

    def test_stale_snapshot_rejected(self):
        self.request["expected_snapshot_revision"] = "0"
        with TemporaryDirectory() as d:
            with self.assertRaises(AdapterError) as cm:
                RecoveryService(d).execute(self.request)
            self.assertEqual(cm.exception.code, "STALE_SNAPSHOT")
            self.assertEqual(list(Path(d).iterdir()), [])

    def test_bool_budget_rejected(self):
        self.request["max_plan_decisions"] = True
        with TemporaryDirectory() as d:
            with self.assertRaises(AdapterError):
                RecoveryService(d).execute(self.request)

    def test_duplicate_and_nonfinite_json_rejected(self):
        for raw in ['{"x":1,"x":2}', '{"x":NaN}']:
            with self.assertRaises(ValueError):
                load_json(raw)

    def test_actor_allowlist(self):
        with TemporaryDirectory() as d:
            with self.assertRaises(AdapterError) as cm:
                RecoveryService(d, allowed_actors=[("other", "other")]).execute(self.request)
            self.assertEqual(cm.exception.http_status, 403)

    def test_site_config_rejects_synthetic(self):
        with TemporaryDirectory() as d:
            with self.assertRaises(AdapterError):
                RecoveryService(d, allowed_modes=["site_history"]).execute(self.request)

    def test_mapping_and_missing_field(self):
        mappings = {"mappings": [{"source": "/one/parts", "target": "/scenario/catalog/parts"}]}
        self.assertEqual(
            map_export({"one": {"parts": [{"id": "P"}]}}, mappings)["scenario"]["catalog"]["parts"],
            [{"id": "P"}],
        )
        with self.assertRaises(AdapterError):
            map_export({}, mappings)

    def test_idempotent_cached_reply_and_conflict(self):
        with TemporaryDirectory() as d:
            directory = Path(d) / self.request["request_id"]
            directory.mkdir()
            from mes_adapter.service import digest

            write(
                directory / "request_meta.json",
                {"fingerprint": digest({"mode": "plan", "request": self.request})},
            )
            write(directory / "response.json", {"status": "test_cached_response"})
            service = RecoveryService(d)
            self.assertEqual(service.execute(self.request)["status"], "test_cached_response")
            self.request["snapshot_id"] = "changed"
            with self.assertRaises(AdapterError) as cm:
                service.execute(self.request)
            self.assertEqual(cm.exception.code, "IDEMPOTENCY_CONFLICT")

    def test_input_refusal_before_root_inference(self):
        with TemporaryDirectory() as d:
            r = RecoveryService(d).execute(read(ROOT / "examples/request_rejected.json"))
            self.assertEqual(r["status"], "input_rejected")
            self.assertFalse((Path(d) / r["request_id"] / "core/all_roots_sealed.json").exists())

    def test_missing_record_source_is_rejected(self):
        self.request["observation"]["scenario"]["catalog"]["parts"][0].pop("_source", None)
        with TemporaryDirectory() as d:
            r = RecoveryService(d).execute(self.request, "validate")
            self.assertEqual(r["status"], "input_rejected")
            self.assertTrue(
                any(issue["path"].endswith("/_source") for issue in r["input_review"]["issues"])
            )

    def test_unsupported_conditions_are_input_refusal(self):
        row = {
            "input": "examples/unsupported/observation.json",
            "conditions": "examples/unsupported/conditions.json",
        }
        self.request.update(
            request_id="unsupported-conditions-test",
            observation=read(ROOT / row["input"]),
            conditions=read(ROOT / row["conditions"]),
        )
        with TemporaryDirectory() as d:
            r = RecoveryService(d).execute(self.request, "validate")
            self.assertEqual(r["status"], "input_rejected")

    def test_validate_without_torch_checkpoint_reads(self):
        # The worker calls the same production validation path, with checkpoint reads trapped.
        from unittest.mock import patch
        from mes_adapter.worker import execute

        with TemporaryDirectory() as d:
            directory = Path(d)
            write(directory / "request.json", read(ROOT / "examples/request_success.json"))
            with patch(
                "torch.load", side_effect=AssertionError("validation must not read checkpoints")
            ) as mocked:
                r = execute(directory, "validate")
                self.assertEqual(r["status"], "validated")
                self.assertEqual(mocked.call_count, 0)

    def test_generated_contracts_accept_examples(self):
        try:
            from jsonschema import Draft202012Validator
        except ImportError:
            self.skipTest(
                "Optional jsonschema package unavailable; strict core validation is always active."
            )
        validator = Draft202012Validator(read(ROOT / "contracts/request.schema.json"))
        for p in (ROOT / "examples").glob("request_*.json"):
            self.assertEqual(list(validator.iter_errors(read(p))), [], str(p))


class HttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = TemporaryDirectory()
        cls.token = os.urandom(24).hex()
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            cls.port = sock.getsockname()[1]
        env = dict(os.environ)
        env["APO_TOKEN"] = cls.token
        env["PYTHONPATH"] = str(ROOT)
        cls.process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "mes_adapter",
                "serve",
                "--host",
                "127.0.0.1",
                "--port",
                str(cls.port),
                "--work-dir",
                cls.directory.name,
                "--config",
                str(ROOT / "contracts/service_config.example.json"),
            ],
            cwd=ROOT,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        cls.base = "http://127.0.0.1:" + str(cls.port)
        for _ in range(100):
            try:
                with urllib.request.urlopen(cls.base + "/health", timeout=1):
                    return
            except (OSError, urllib.error.URLError):
                time.sleep(0.1)
        raise RuntimeError("HTTP server did not start; check package manifest")

    @classmethod
    def tearDownClass(cls):
        cls.process.terminate()
        cls.process.wait(timeout=10)
        cls.directory.cleanup()

    def request(self, path, body=None, token=None):
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = "Bearer " + token
        return urllib.request.urlopen(
            urllib.request.Request(
                self.base + path,
                data=json.dumps(body).encode() if body is not None else None,
                headers=headers,
            ),
            timeout=120,
        )

    def test_unauthorized_model_request(self):
        with self.assertRaises(urllib.error.HTTPError) as cm:
            self.request("/v1/model")
        self.assertEqual(cm.exception.code, 401)

    def test_authenticated_model_identity(self):
        with self.request("/v1/model", token=self.token) as response:
            self.assertEqual(json.load(response)["distinct_checkpoints"], 7)
        with self.request("/v1/request.schema.json", token=self.token) as response:
            self.assertEqual(
                json.load(response)["properties"]["schema_version"]["const"],
                "apo-mes-recovery-request-1",
            )

    def test_validation_and_audit_artifact(self):
        payload = read(ROOT / "examples/request_success.json")
        payload["request_id"] = "http-validation"
        with self.request("/v1/validate", payload, self.token) as response:
            result = json.load(response)
        self.assertEqual(result["status"], "validated")
        with self.request(
            "/v1/runs/http-validation/artifacts/validation/input_review.json", token=self.token
        ) as response:
            self.assertTrue(json.load(response)["ready"])
        with self.assertRaises(urllib.error.HTTPError) as cm:
            self.request("/v1/runs/http-validation/artifacts/../../request.json", token=self.token)
        self.assertEqual(cm.exception.code, 404)

    def test_plan_endpoint_and_idempotency(self):
        payload = read(ROOT / "examples/request_no_complete.json")
        payload["request_id"] = "http-no-complete"
        with self.request("/v1/plan", payload, self.token) as response:
            result = json.load(response)
        self.assertEqual(result["status"], "no_complete_policy")
        self.assertIsNone(result["recommendations"])
        with self.request("/v1/plan", payload, self.token) as response:
            self.assertEqual(json.load(response), result)
        payload["snapshot_id"] = "another-snapshot"
        with self.assertRaises(urllib.error.HTTPError) as cm:
            self.request("/v1/plan", payload, self.token)
        self.assertEqual(cm.exception.code, 409)
