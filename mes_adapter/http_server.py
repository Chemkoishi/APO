"""Small internal integration server; MES gateway owns TLS and user identity."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit, unquote
import hmac, json, os, threading
from .service import ROOT, RecoveryService, AdapterError, IDENTITY, read, load_json, verify_package


def serve(args):
    config = read(args.config)
    token = os.environ.get("APO_TOKEN", "")
    if args.host not in ("localhost", "127.0.0.1", "::1") and not token:
        raise ValueError("Set APO_TOKEN before listening beyond loopback.")
    verified = verify_package()
    if not verified["passed"]:
        raise ValueError("Package integrity verification failed: " + str(verified["mismatches"]))
    service = RecoveryService(
        args.work_dir,
        timeout_seconds=config.get("timeout_seconds", 900),
        allowed_actors=config["allowed_actor_pairs"],
        allowed_modes=config["allowed_input_modes"],
    )
    gate = threading.BoundedSemaphore(config.get("max_concurrent_runs", 1))

    class Handler(BaseHTTPRequestHandler):
        server_version = "APO/1.0"

        def reply(self, code, value):
            data = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def authorized(self):
            if token and not hmac.compare_digest(
                self.headers.get("Authorization", ""), "Bearer " + token
            ):
                self.reply(401, {"error_code": "UNAUTHORIZED"})
                return False
            return True

        def do_GET(self):
            path = unquote(urlsplit(self.path).path)
            if path == "/health":
                return self.reply(
                    200, {"status": "ok", "version": "1.0.0", "stage": "integration_candidate"}
                )
            if not self.authorized():
                return
            if path == "/v1/model":
                return self.reply(200, read(ROOT / "model_card.json"))
            if path == "/v1/openapi.json":
                return self.reply(200, read(ROOT / "contracts/openapi.json"))
            if path in ("/v1/request.schema.json", "/v1/response.schema.json"):
                return self.reply(200, read(ROOT / "contracts" / path.rsplit("/", 1)[1]))
            pieces = path.strip("/").split("/")
            if (
                len(pieces) >= 5
                and pieces[:2] == ["v1", "runs"]
                and IDENTITY.fullmatch(pieces[2])
                and pieces[3] == "artifacts"
            ):
                directory = service.work_dir / pieces[2]
                response = directory / "response.json"
                rel = "/".join(pieces[4:])
                target = (directory / rel).resolve()
                if (
                    response.is_file()
                    and target.is_relative_to(directory.resolve())
                    and rel in read(response).get("audit", {}).get("artifacts", {})
                ):
                    data = target.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
            self.reply(404, {"error_code": "NOT_FOUND"})

        def do_POST(self):
            if not self.authorized():
                return
            routes = {"/v1/validate": "validate", "/v1/analyze": "analyze", "/v1/plan": "plan"}
            operation = routes.get(urlsplit(self.path).path)
            if not operation:
                return self.reply(404, {"error_code": "NOT_FOUND"})
            if self.headers.get("Transfer-Encoding"):
                return self.reply(400, {"error_code": "CONTENT_LENGTH_REQUIRED"})
            try:
                length = int(self.headers.get("Content-Length", "-1"))
                if not 0 < length <= config.get("max_body_bytes", 8388608):
                    return self.reply(413, {"error_code": "BODY_SIZE_LIMIT"})
                if self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json":
                    return self.reply(415, {"error_code": "JSON_REQUIRED"})
                payload = load_json(self.rfile.read(length).decode("utf-8-sig"))
                if not gate.acquire(blocking=False):
                    return self.reply(
                        429, {"error_code": "SERVICE_BUSY", "retry_with_same_request_id": True}
                    )
                try:
                    result = service.execute(payload, operation)
                finally:
                    gate.release()
                self.reply(
                    422
                    if result["status"] == "input_rejected"
                    else 500
                    if result["status"] == "runtime_failed"
                    else 200,
                    result,
                )
            except AdapterError as exc:
                self.reply(exc.http_status, {"error_code": exc.code, "detail": exc.detail})
            except (ValueError, UnicodeError) as exc:
                self.reply(400, {"error_code": "INVALID_JSON", "detail": str(exc)})
            except Exception:
                self.reply(500, {"error_code": "SERVICE_FAILURE"})

        def log_message(self, fmt, *values):
            pass

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.timeout = 30
    print(
        json.dumps(
            {
                "url": f"http://{args.host}:{server.server_port}",
                "stage": "integration_candidate",
                "actual_MES_writes": False,
            }
        ),
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
