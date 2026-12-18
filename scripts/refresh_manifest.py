"""Refresh local digests after an intentional source edit or training run."""

import hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dump(p, obj):
    p.write_bytes((json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode("utf8"))


def main():
    runtime = ROOT / "runtime"
    release = runtime / "apo/release.json"
    data = json.loads(release.read_text(encoding="utf8"))
    # Changes to the fixed weights require an explicit new model release.
    for info in data["checkpoints"].values():
        if sha(runtime / info["path"]) != info["sha256"]:
            raise ValueError("Unexpected change to the fixed model weights")
    data["runtime_source_hashes"] = {
        p.relative_to(runtime).as_posix(): sha(p)
        for p in sorted(runtime.rglob("*.py"))
        if p.name != "release_guard.py"
    }
    dump(release, data)
    (runtime / "apo/release_guard.py").write_bytes(f"RELEASE_SHA256 = '{sha(release)}'\n".encode())
    tracked = {}
    for segment in (
        "runtime",
        "mes_adapter",
        "examples",
        "benchmarks",
        "training",
        "contracts",
        "tests",
        "scripts",
    ):
        for p in sorted((ROOT / segment).rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and p.suffix not in (".pyc", ".log"):
                tracked[p.relative_to(ROOT).as_posix()] = sha(p)
    for name in ("requirements.txt", "requirements-dev.txt", "model_card.json"):
        tracked[name] = sha(ROOT / name)
    dump(
        ROOT / "PACKAGE_MANIFEST.json",
        {"package_version": "apo-public-1", "stage": "research", "files": tracked},
    )


if __name__ == "__main__":
    main()
