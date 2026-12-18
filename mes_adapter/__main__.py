from argparse import ArgumentParser
from .service import RecoveryService, read, verify_package, AdapterError
import json


def main():
    p = ArgumentParser(description="APO recovery integration package")
    s = p.add_subparsers(dest="command", required=True)
    for mode in ("validate", "analyze", "plan"):
        q = s.add_parser(mode)
        q.add_argument("--request", required=True)
        q.add_argument("--work-dir", default="./runs")
        q.add_argument("--timeout", type=int, default=900)
    s.add_parser("verify")
    q = s.add_parser("serve")
    q.add_argument("--host", default="127.0.0.1")
    q.add_argument("--port", type=int, default=8765)
    q.add_argument("--work-dir", default="./runs")
    q.add_argument("--config", default="contracts/service_config.example.json")
    args = p.parse_args()
    if args.command == "verify":
        result = verify_package()
        print(json.dumps(result, ensure_ascii=False))
        raise SystemExit(0 if result["passed"] else 1)
    if args.command == "serve":
        from .http_server import serve

        return serve(args)
    try:
        result = RecoveryService(args.work_dir, timeout_seconds=args.timeout).execute(
            read(args.request), args.command
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        raise SystemExit(
            2
            if result["status"] == "input_rejected"
            else 3
            if result["status"] == "runtime_failed"
            else 0
        )
    except (AdapterError, ValueError) as exc:
        p.exit(2, str(exc) + "\n")


if __name__ == "__main__":
    main()
