"""模拟登记：把预留公开数据身份加入名册并重新训练当前模型。"""
from pathlib import Path

import numpy as np

from .config import CURRENT_REGISTRY, MODEL_DIR
from .data import identity_indices, load_face_data, make_split
from .engine import fit_sklearn_bundle, load_sklearn_bundle, save_sklearn_bundle
from .storage import load_registry, save_registry


def baseline_model_path(model_key: str) -> Path:
    if model_key == "small_cnn":
        return MODEL_DIR / "small_cnn.pt"
    return MODEL_DIR / f"{model_key}.joblib"


def current_model_path(model_key: str) -> Path:
    if model_key == "small_cnn":
        return baseline_model_path(model_key)
    return MODEL_DIR / f"current_{model_key}.joblib"


def active_model_path(model_key: str) -> Path:
    current = current_model_path(model_key)
    return current if current.exists() else baseline_model_path(model_key)


def load_active_sklearn_bundle(model_key: str) -> dict:
    return load_sklearn_bundle(active_model_path(model_key))


def register_dataset_identity(model_key: str, dataset_target: int, display_name: str):
    """使用新身份的 6 张图训练、2 张图验证；保留独立陌生人用于阈值选择。"""
    display_name = display_name.strip()
    if not display_name:
        raise ValueError("住户显示名不能为空")
    registry = load_registry(prefer_current=True)
    if str(dataset_target) in registry["residents"]:
        raise ValueError("该公开数据身份已经登记")

    images, targets = load_face_data(download_if_missing=False)
    split = make_split(images, targets)
    if int(dataset_target) not in split.unknown_test_identities:
        raise ValueError("只能从预留的陌生人测试身份中选择模拟新住户")

    updated = {
        **registry,
        "residents": {**registry["residents"], str(int(dataset_target)): {
            "display_name": display_name,
            "source": "olivetti",
            "dataset_target": int(dataset_target),
        }},
    }
    train_images, train_labels, val_images, val_labels = [], [], [], []
    for label_text, info in updated["residents"].items():
        identity = int(info["dataset_target"])
        indices = identity_indices(targets, identity)
        train_images.append(images[indices["train"]])
        train_labels.append(np.full(len(indices["train"]), identity, dtype=np.int64))
        val_images.append(images[indices["val"]])
        val_labels.append(np.full(len(indices["val"]), identity, dtype=np.int64))

    bundle, _ = fit_sklearn_bundle(
        model_key,
        np.concatenate(train_images),
        np.concatenate(train_labels),
        np.concatenate(val_images),
        np.concatenate(val_labels),
        split.x_unknown_val,
    )
    save_sklearn_bundle(bundle, current_model_path(model_key))
    save_registry(updated, CURRENT_REGISTRY)
    return bundle, updated
