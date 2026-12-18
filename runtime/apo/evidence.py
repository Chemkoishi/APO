"""Lossless compressed witnesses and immutable, experiment-local commits."""

from pathlib import Path
import gzip
import hashlib
import json
import uuid
import torch
from quality_recovery.conditional_planning import planning_value
from apo.files import digest
from apo.actions import action_value


def json_bytes(value):
    return json.dumps(
        planning_value(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def save_json_once(path, value):
    path = Path(path)
    raw = json_bytes(value)
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError("Preserve an existing different JSON witness: " + str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "--" + uuid.uuid4().hex + ".tmp")
    temporary.write_bytes(raw)
    temporary.rename(path)


def save_gzip(path, value, *, logical=None):
    path = Path(path)
    raw = json_bytes(value)
    packed = gzip.compress(raw, mtime=0)
    if path.exists():
        if path.read_bytes() != packed:
            raise ValueError("Preserve an existing different compressed witness: " + str(path))
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + "--" + uuid.uuid4().hex + ".tmp")
        temporary.write_bytes(packed)
        temporary.rename(path)
    return {
        "path": str(logical if logical is not None else path),
        "sha256": hashlib.sha256(packed).hexdigest(),
        "uncompressed_sha256": hashlib.sha256(raw).hexdigest(),
    }


def load_gzip(descriptor):
    path = Path(descriptor["path"])
    if digest(path) != descriptor["sha256"]:
        raise ValueError("A compressed witness changed: " + str(path))
    raw = gzip.decompress(path.read_bytes())
    if hashlib.sha256(raw).hexdigest() != descriptor["uncompressed_sha256"]:
        raise ValueError("The complete uncompressed witness changed: " + str(path))
    return json.loads(raw.decode("utf-8"))


def graph_snapshot(graph):
    values = {}
    for name, value in vars(graph).items():
        if torch.is_tensor(value):
            if value.is_floating_point() and not torch.isfinite(value).all():
                raise ValueError("A graph snapshot cannot contain nonfinite values.")
            values[name] = {
                "kind": "tensor",
                "dtype": str(value.dtype),
                "shape": list(value.shape),
                "values": value.tolist(),
            }
        elif name == "actions":
            values[name] = {"kind": "actions", "values": [action_value(a) for a in value]}
        else:
            values[name] = {"kind": "value", "values": planning_value(value)}
    return values


def canonical_graph_snapshot(graph):
    values = graph_snapshot(graph)
    tensors = {name: values.pop(name) for name in ("edges", "relations", "edge_features")}
    edges = tensors["edges"]["values"]
    relations = tensors["relations"]["values"]
    attrs = tensors["edge_features"]["values"]
    if (
        len(edges) != 2
        or len(edges[0]) != len(edges[1])
        or len(edges[0]) != len(relations)
        or len(relations) != len(attrs)
    ):
        raise ValueError("A graph edge multiset requires every aligned edge attribute.")
    rows = [[edges[0][i], edges[1][i], relations[i], attrs[i]] for i in range(len(relations))]
    values["edge_multiset"] = {
        "tensor_layouts": {
            name: {k: v for k, v in tensor.items() if k != "values"} for name, tensor in tensors.items()
        },
        "rows": sorted(rows),
    }
    return values


def commit_directory(temporary, final, root):
    temporary = Path(temporary)
    final = Path(final)
    root = Path(root).resolve()
    if not all(p.resolve().is_relative_to(root) for p in (temporary, final)) or final.exists():
        raise ValueError("A new immutable directory must remain inside its experiment.")
    final.parent.mkdir(parents=True, exist_ok=True)
    temporary.rename(final)
