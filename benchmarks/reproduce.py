"""Recount historical paired outcomes or replan a supplied synthetic case."""

from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
import gzip, hashlib, json, math, sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
RULES = ("rule-blocking-due", "rule-shortest", "rule-due")
NAMES = tuple(json.loads((ROOT / "model_card.json").read_text(encoding="utf8"))["candidate_order"])
GROUPS = {
    "rules_three": RULES,
    "current_five": NAMES[:5],
    "date_on_five": RULES + NAMES[6:8],
    "union_eight": NAMES[:8],
    "original": ("early-model",),
}


def choose(profiles, members):
    complete = [(profiles[m], rank, m) for rank, m in enumerate(members) if profiles[m] is not None]
    if not complete:
        raise ValueError("No complete reference in this comparison")
    return min(complete)


def digest(obj):
    return hashlib.sha256(
        json.dumps(
            obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    ).hexdigest()


def rows():
    data = [
        json.loads(line) for line in (HERE / "profiles.jsonl").read_text(encoding="utf8").splitlines()
    ]
    if len(data) != 448 or len({r["case"] for r in data}) != 448:
        raise ValueError("Expected 448 distinct scenario IDs")
    return data


def summarize(data):
    result = {
        name: dict.fromkeys(["better", "same", "worse", "better_with_some_order_worse"], 0)
        for name in GROUPS
    }
    for row in data:
        scores = row["profiles"]
        if set(scores) != set(NAMES) | {"early-model"}:
            raise ValueError(row["case"])
        for profile in scores.values():
            if profile is not None and (
                not profile
                or profile != sorted(profile, reverse=True)
                or any(len(v) != 5 or not all(map(math.isfinite, v)) for v in profile)
            ):
                raise ValueError("Expected complete worst-first five-component profiles")
        full = choose(scores, NAMES)[0]
        for key, members in GROUPS.items():
            baseline = choose(scores, members)[0]
            outcome = "better" if full < baseline else "worse" if full > baseline else "same"
            result[key][outcome] += 1
            if outcome == "better" and key in row["order_tradeoffs"]:
                result[key]["better_with_some_order_worse"] += 1
    return result


def dataset(data):
    obj = json.loads(gzip.decompress((HERE / "synthetic.json.gz").read_bytes()))
    for key, value in obj["objects"].items():
        if digest(value) != key:
            raise ValueError("Invalid object hash")
    requests = {r["request_id"]: r for r in obj["requests"]}
    if set(requests) != {x["case"] for x in data} or len(requests) != len(obj["requests"]):
        raise ValueError("Request ID mismatch")
    for row in requests.values():
        for k in ("observation", "prior_observation", "conditions"):
            if k in row:
                row[k] = obj["objects"][row[k]]
        if row["observation"]["mode"] != "synthetic_observation" or row["conditions"][
            "observation_sha256"
        ] != digest(row["observation"]):
            raise ValueError("Invalid synthetic binding")
    return requests


def replay(row, request, work):
    from mes_adapter.service import RecoveryService

    result = RecoveryService(work, timeout_seconds=3600).execute(request, "plan")
    if result["status"] != "checked_selected_whole_condition_policy":
        raise RuntimeError(result["status"])
    actual = json.loads((work / row["case"] / "core/policy_selection.json").read_text(encoding="utf8"))
    profiles = {c["method"]: c["profile"] if c["eligible"] else None for c in actual["candidates"]}
    differences = [k for k in NAMES if profiles[k] != row["profiles"][k]]
    observed = choose(profiles, NAMES)
    if actual["selected_method"] != observed[2]:
        raise RuntimeError("Unexpected winner")
    print(
        json.dumps(
            {
                "case": row["case"],
                "selected": observed[2],
                "APO": observed[0],
                "rules": choose(profiles, RULES)[0],
                "historical_profile_differences": differences,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return not differences


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--case", help="Replan a scenario by ID")
    mode.add_argument("--all", action="store_true", help="Replan all 448 scenarios on CPU")
    mode.add_argument("--export", help="Export a standalone request by ID, without inference")
    parser.add_argument(
        "--output", type=Path, help="New file for --export or new directory for replay receipts"
    )
    args = parser.parse_args()
    data = rows()
    totals = summarize(data)
    if totals != json.loads((HERE / "summary.json").read_text(encoding="utf8")):
        raise ValueError("Reference counts changed")
    print(json.dumps(totals, indent=2))
    requests = dataset(data)
    if not any((args.case, args.all, args.export)):
        return
    key = args.case or args.export
    if key and key not in requests:
        parser.error("Unknown ID. See profiles.jsonl.")
    if args.export:
        if not args.output:
            parser.error("Specify --output FILE")
        with args.output.open("x", encoding="utf8") as f:
            json.dump(requests[key], f, ensure_ascii=False, indent=2)
        return
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
    changed = 0
    for row in data:
        if not args.all and row["case"] != key:
            continue
        with TemporaryDirectory() as folder:
            changed += int(not replay(row, requests[row["case"]], args.output or Path(folder)))
    if changed:
        raise SystemExit(
            f"{changed} scenarios differ from the archived single-policy profiles. See the reported methods."
        )


if __name__ == "__main__":
    main()
