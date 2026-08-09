"""模型注册表：扫描 models/ 并合并 YAML 元信息。"""

from __future__ import annotations

from pathlib import Path

import yaml

from .predictor import feature_groups, feature_importance, input_columns, load_bundle

_REPO_ROOT = None
_YAML = None
_BUNDLE_CACHE: dict[str, dict] = {}


def find_repo_root() -> Path:
    """向上查找同时含 models/ 与 datasets/ 的目录作为仓库根。"""
    p = Path(__file__).resolve()
    for parent in [p, *p.parents]:
        if (parent / "models").is_dir() and (parent / "datasets").is_dir():
            return parent
    raise RuntimeError("无法定位仓库根目录（需同时含 models/ 与 datasets/）")


def repo_root() -> Path:
    global _REPO_ROOT
    if _REPO_ROOT is None:
        _REPO_ROOT = find_repo_root()
    return _REPO_ROOT


def _registry_yaml() -> Path:
    return Path(__file__).resolve().parent.parent / "registry" / "models.yaml"


def _load_yaml() -> list[dict]:
    global _YAML
    if _YAML is None:
        with open(_registry_yaml(), encoding="utf-8") as f:
            _YAML = yaml.safe_load(f)["models"]
    return _YAML


def _meta_by_id(model_id: str) -> dict:
    for m in _load_yaml():
        if m["id"] == model_id:
            return m
    raise KeyError(f"未知模型 id: {model_id}")


def get_bundle(model_id: str) -> dict:
    """加载并缓存模型包（joblib/pickle 加载有成本，按 id 复用）。"""
    if model_id not in _BUNDLE_CACHE:
        meta = _meta_by_id(model_id)
        path = repo_root() / meta["path"]
        if not path.exists():
            raise FileNotFoundError(f"模型文件不存在: {path}")
        bundle = load_bundle(path)
        if bundle.get("features") is None or bundle.get("model") is None:
            raise ValueError(f"模型包结构异常: {path}")
        _BUNDLE_CACHE[model_id] = bundle
    return _BUNDLE_CACHE[model_id]


def list_models() -> list[dict]:
    """轻量列表（不加载模型对象）。"""
    out = []
    for m in _load_yaml():
        out.append({
            "id": m["id"],
            "name": m["name"],
            "framework": m["framework"],
            "task": m["task"],
            "target": m["target"],
            "description": m["description"],
            "notes": m.get("notes", ""),
        })
    return out


def get_model_detail(model_id: str) -> dict:
    meta = _meta_by_id(model_id)
    bundle = get_bundle(model_id)
    return {
        "id": meta["id"],
        "name": meta["name"],
        "framework": meta["framework"],
        "task": meta["task"],
        "target": meta["target"],
        "target_description": meta.get("target_description", ""),
        "description": meta["description"],
        "notes": meta.get("notes", ""),
        "feature_count": len(bundle["features"]),
        "feature_groups": feature_groups(bundle),
        "input_columns": input_columns(bundle),
        "importance_preview": feature_importance(bundle, top_n=10),
        "output_example": meta.get("output_example"),
    }
