import json
from pathlib import Path
from quality_recovery.site_input import InputNotReady


def unique_document(path):
    def unique(pairs):
        row = {}
        for key, value in pairs:
            if key in row:
                raise InputNotReady("旧方案JSON含重复字段：" + key)
            row[key] = value
        return row

    return json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=unique)
