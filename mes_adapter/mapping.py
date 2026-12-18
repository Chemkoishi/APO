"""Explicit MES export mapping; missing facts are reported, never defaulted."""

from copy import deepcopy
from .service import AdapterError


def pointer(document, path):
    if path == "":
        return document
    if not path.startswith("/"):
        raise AdapterError("INVALID_MAPPING", "JSON pointer must start with /")
    value = document
    for key in path[1:].split("/"):
        key = key.replace("~1", "/").replace("~0", "~")
        try:
            value = value[int(key)] if isinstance(value, list) else value[key]
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise AdapterError("MISSING_MES_FIELD", path) from exc
    return value


def put(document, path, value):
    keys = [k.replace("~1", "/").replace("~0", "~") for k in path[1:].split("/")]
    node = document
    for key in keys[:-1]:
        node = node.setdefault(key, {})
    if keys[-1] in node:
        raise AdapterError("DUPLICATE_MAPPING", path)
    node[keys[-1]] = deepcopy(value)


def map_export(export, mapping):
    """Map controlled export sections. Record field names follow core schemas."""
    result = {}
    for row in mapping["mappings"]:
        value = pointer(export, row["source"])
        if not row["target"].startswith("/"):
            raise AdapterError("INVALID_MAPPING", "Target must be an absolute JSON pointer")
        put(result, row["target"], value)
    return result
