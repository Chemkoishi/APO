"""Process-isolated, revision-bound and idempotent planner calls."""

from __future__ import annotations
from pathlib import Path
from dataclasses import dataclass
import hashlib, json, os, re, subprocess, sys, uuid

ROOT = Path(__file__).resolve().parents[1]
IDENTITY = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")
MODES = {"validate", "analyze", "plan"}


def canonical(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_json(text):
    def unique(pairs):
        result = {}
        for k, v in pairs:
            if k in result:
                raise ValueError("Duplicate JSON key: " + k)
            result[k] = v
        return result

    return json.loads(
        text,
        object_pairs_hook=unique,
        parse_constant=lambda x: (_ for _ in ()).throw(ValueError("Nonfinite JSON value: " + x)),
    )


def read(path):
    return load_json(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    path = Path(path)
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temp.write_bytes(canonical(value) + b"\n")
    os.replace(temp, path)


@dataclass
class AdapterError(Exception):
    code: str
    detail: str
    http_status: int = 422

    def __str__(self):
        return self.code + ": " + self.detail


def validate_envelope(request):
    required = {
        "schema_version",
        "request_id",
        "snapshot_id",
        "snapshot_revision",
        "expected_snapshot_revision",
        "planner_actor",
        "shop_actor",
        "observation",
        "conditions",
    }
    optional = {
        "prior_observation",
        "max_dispatches",
        "max_plan_decisions",
        "expected_observation_sha256",
    }
    if not isinstance(request, dict) or required - set(request) or set(request) - required - optional:
        raise AdapterError(
            "INVALID_REQUEST", "Required/unknown envelope fields; see contracts/request.schema.json"
        )
    if request["schema_version"] != "apo-mes-recovery-request-1":
        raise AdapterError("UNSUPPORTED_VERSION", "Expected apo-mes-recovery-request-1")
    if not isinstance(request["request_id"], str) or not IDENTITY.fullmatch(request["request_id"]):
        raise AdapterError("INVALID_REQUEST_ID", "Use 1-96 ASCII letters, digits, _, ., -")
    for key in (
        "snapshot_id",
        "snapshot_revision",
        "expected_snapshot_revision",
        "planner_actor",
        "shop_actor",
    ):
        if not isinstance(request[key], str) or not request[key].strip() or len(request[key]) > 256:
            raise AdapterError("INVALID_FIELD", key)
    if request["snapshot_revision"] != request["expected_snapshot_revision"]:
        raise AdapterError("STALE_SNAPSHOT", "Re-export one consistent MES snapshot.", 409)
    for key in ("observation", "conditions", "prior_observation"):
        if key in request and not isinstance(request[key], dict):
            raise AdapterError("INVALID_DOCUMENT", key)
    if request["observation"].get("mode") not in ("site_history", "synthetic_observation"):
        raise AdapterError("INVALID_MODE", "Use site_history or synthetic_observation")
    if "expected_observation_sha256" in request and (
        not isinstance(request["expected_observation_sha256"], str)
        or not re.fullmatch("[0-9a-f]{64}", request["expected_observation_sha256"])
    ):
        raise AdapterError("INVALID_HASH", "expected_observation_sha256")
    for key, default, upper in [("max_dispatches", 16, 16), ("max_plan_decisions", 240, 400)]:
        val = request.get(key, default)
        if type(val) is not int or not 1 <= val <= upper:
            raise AdapterError("INVALID_BUDGET", key + " must be between 1 and " + str(upper))
    try:
        canonical(request)
    except (ValueError, TypeError) as exc:
        raise AdapterError("INVALID_JSON", str(exc)) from exc


class RecoveryService:
    def __init__(
        self,
        work_dir,
        *,
        timeout_seconds=900,
        allowed_actors=None,
        allowed_modes=("site_history", "synthetic_observation"),
    ):
        self.work_dir = Path(work_dir).resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.timeout_seconds = timeout_seconds
        self.allowed_actors = (
            set(tuple(x) for x in allowed_actors) if allowed_actors is not None else None
        )
        self.allowed_modes = set(allowed_modes)

    def execute(self, request, mode="plan"):
        if mode not in MODES:
            raise AdapterError("INVALID_OPERATION", mode)
        validate_envelope(request)
        if request["observation"]["mode"] not in self.allowed_modes:
            raise AdapterError(
                "INPUT_MODE_DISABLED", "This service accepts " + str(sorted(self.allowed_modes)), 403
            )
        if (
            self.allowed_actors is not None
            and (request["planner_actor"], request["shop_actor"]) not in self.allowed_actors
        ):
            raise AdapterError(
                "ACTOR_NOT_ALLOWED", "Actor pair is not configured for this service.", 403
            )
        key = request["request_id"]
        directory = self.work_dir / key
        fingerprint = digest({"mode": mode, "request": request})
        directory.mkdir(exist_ok=True)
        lock = directory / "request.lock"
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as exc:
            raise AdapterError(
                "REQUEST_BUSY", "Run is active, or a prior interrupted worker needs review.", 409
            ) from exc
        try:
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            saved = directory / "request_meta.json"
            response = directory / "response.json"
            if saved.exists():
                if read(saved)["fingerprint"] != fingerprint:
                    raise AdapterError(
                        "IDEMPOTENCY_CONFLICT",
                        "request_id already binds another body or operation.",
                        409,
                    )
                if response.exists():
                    return read(response)
                raise AdapterError(
                    "INTERRUPTED_RUN",
                    "Preserve this run; inspect artifacts and retry with a new request_id.",
                    409,
                )
            write(saved, {"fingerprint": fingerprint, "operation": mode, "request_id": key})
            write(directory / "request.json", request)
            env = dict(os.environ)
            env["PYTHONPATH"] = str(ROOT)
            env["PYTHONIOENCODING"] = "utf-8"
            # A subprocess contains the runtime's temporary global patches and torch state.
            with (directory / "worker.log").open("wb") as log:
                try:
                    result = subprocess.run(
                        [sys.executable, "-m", "mes_adapter.worker", str(directory), mode],
                        cwd=ROOT,
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        timeout=self.timeout_seconds,
                        check=False,
                    )
                except subprocess.TimeoutExpired:
                    failure = {
                        "schema_version": "apo-mes-recovery-response-1",
                        "request_id": key,
                        "status": "runtime_failed",
                        "error_code": "TIMEOUT",
                        "execution_performed": False,
                        "recommendations": None,
                    }
                    write(response, failure)
                    return failure
            if not response.exists():
                write(
                    response,
                    {
                        "schema_version": "apo-mes-recovery-response-1",
                        "request_id": key,
                        "status": "runtime_failed",
                        "error_code": "WORKER_EXIT",
                        "worker_exit_code": result.returncode,
                        "execution_performed": False,
                        "recommendations": None,
                    },
                )
            return read(response)
        finally:
            lock.unlink(missing_ok=True)


def verify_package(root=ROOT):
    root = Path(root)
    manifest = read(root / "PACKAGE_MANIFEST.json")
    bad = []
    for rel, sha in manifest["files"].items():
        p = (root / rel).resolve()
        if not p.is_relative_to(root.resolve()) or not p.is_file() or file_sha(p) != sha:
            bad.append(rel)
    return {
        "passed": not bad,
        "checked_files": len(manifest["files"]),
        "mismatches": bad,
        "package_version": manifest["package_version"],
    }
