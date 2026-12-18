"""Runtime reads a fixed release and seven weights, never historical results."""

from pathlib import Path
from quality_recovery.site_input import InputNotReady
from apo.files import read, digest
from apo.model import VERSION as MODEL_VERSION
from .selection import MEMBERS, NEURAL, ALIASES

VERSION = "joint-quality-date-current-facts-business-entry-v101-1"
WORKSPACE = Path(__file__).resolve().parents[1]
RELEASE = Path(__file__).with_name("release.json")


def selected_models():
    try:
        from .release_guard import RELEASE_SHA256
    except ImportError as exc:
        raise InputNotReady("新模型尚未完成训练、完整验证和发布准备，当前不载入权重。") from exc
    if digest(RELEASE) != RELEASE_SHA256:
        raise InputNotReady("新模型发布清单已改变。")
    release = read(RELEASE)
    if (
        release["version"] != VERSION
        or release["model_version"] != MODEL_VERSION
        or release["candidates"] != list(MEMBERS)
        or release["neural_names"] != list(NEURAL)
        or release["aliases"] != ALIASES
        or set(release["checkpoints"]) != set(NEURAL)
        or release["old_network_weights_required"]
        or release["runtime_result_lookup"]
        or not release["synthetic_training_verified"]
    ):
        raise InputNotReady("新模型发布配置与固定十候选不符。")
    for relative, sha in release["runtime_source_hashes"].items():
        if digest(WORKSPACE / relative) != sha:
            raise InputNotReady("资格、公开特征或业务运行程序已改变：" + relative)
    paths = {}
    for name in NEURAL:
        record = release["checkpoints"][name]
        path = WORKSPACE / record["path"]
        if not path.resolve().is_relative_to(WORKSPACE.resolve()) or digest(path) != record["sha256"]:
            raise InputNotReady("固定独立网络权重已改变：" + name)
        paths[name] = path
    if len({p.resolve() for p in paths.values()}) != 7:
        raise InputNotReady("须恰好七份不同选权，不重复载入别名。")
    return release, paths, RELEASE_SHA256
