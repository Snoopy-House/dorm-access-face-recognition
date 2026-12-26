"""公开人脸数据加载与可复现的数据划分。"""
from dataclasses import dataclass
import json
from typing import Dict, List

import numpy as np
from sklearn.datasets import fetch_olivetti_faces

from .config import (
    DATA_DIR,
    RANDOM_SEED,
    TEST_PER_IDENTITY,
    TRAIN_PER_IDENTITY,
    UNKNOWN_TEST_IDENTITIES,
    UNKNOWN_VAL_IDENTITIES,
    VAL_PER_IDENTITY,
)


@dataclass
class DatasetSplit:
    images: np.ndarray
    targets: np.ndarray
    enrolled_identities: np.ndarray
    unknown_val_identities: np.ndarray
    unknown_test_identities: np.ndarray
    x_train: np.ndarray
    y_train: np.ndarray
    train_indices: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    val_indices: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    test_indices: np.ndarray
    x_unknown_val: np.ndarray
    unknown_val_indices: np.ndarray
    x_unknown_test: np.ndarray
    unknown_test_indices: np.ndarray


def load_face_data(download_if_missing: bool = True):
    """加载 Olivetti Faces：40 人、每人 10 张、64×64 灰度图。"""
    dataset = fetch_olivetti_faces(
        data_home=str(DATA_DIR),
        shuffle=False,
        download_if_missing=download_if_missing,
    )
    images = np.asarray(dataset.images, dtype=np.float32)
    targets = np.asarray(dataset.target, dtype=np.int64)
    return images, targets


def _ordered_identity_images(targets: np.ndarray, identity: int) -> np.ndarray:
    """同一身份按 6/2/2 划分，使用固定种子打乱但不改变其他身份。"""
    indices = np.flatnonzero(targets == identity)
    rng = np.random.RandomState(RANDOM_SEED + int(identity))
    return rng.permutation(indices)


def make_split(images: np.ndarray, targets: np.ndarray) -> DatasetSplit:
    """划分已知住户与从未参与训练的陌生人，避免身份信息泄漏。"""
    identities = np.unique(targets)
    rng = np.random.RandomState(RANDOM_SEED)
    shuffled = rng.permutation(identities)
    unknown_val = np.sort(shuffled[:UNKNOWN_VAL_IDENTITIES])
    unknown_test = np.sort(
        shuffled[UNKNOWN_VAL_IDENTITIES:UNKNOWN_VAL_IDENTITIES + UNKNOWN_TEST_IDENTITIES]
    )
    enrolled = np.sort(shuffled[UNKNOWN_VAL_IDENTITIES + UNKNOWN_TEST_IDENTITIES:])

    train_idx: List[int] = []
    val_idx: List[int] = []
    test_idx: List[int] = []
    for identity in enrolled:
        ordered = _ordered_identity_images(targets, int(identity))
        train_end = TRAIN_PER_IDENTITY
        val_end = train_end + VAL_PER_IDENTITY
        test_end = val_end + TEST_PER_IDENTITY
        train_idx.extend(ordered[:train_end].tolist())
        val_idx.extend(ordered[train_end:val_end].tolist())
        test_idx.extend(ordered[val_end:test_end].tolist())

    unknown_val_idx = np.flatnonzero(np.isin(targets, unknown_val))
    unknown_test_idx = np.flatnonzero(np.isin(targets, unknown_test))
    train_idx_arr = np.asarray(train_idx, dtype=np.int64)
    val_idx_arr = np.asarray(val_idx, dtype=np.int64)
    test_idx_arr = np.asarray(test_idx, dtype=np.int64)

    return DatasetSplit(
        images=images,
        targets=targets,
        enrolled_identities=enrolled,
        unknown_val_identities=unknown_val,
        unknown_test_identities=unknown_test,
        x_train=images[train_idx_arr],
        y_train=targets[train_idx_arr],
        train_indices=train_idx_arr,
        x_val=images[val_idx_arr],
        y_val=targets[val_idx_arr],
        val_indices=val_idx_arr,
        x_test=images[test_idx_arr],
        y_test=targets[test_idx_arr],
        test_indices=test_idx_arr,
        x_unknown_val=images[unknown_val_idx],
        unknown_val_indices=unknown_val_idx,
        x_unknown_test=images[unknown_test_idx],
        unknown_test_indices=unknown_test_idx,
    )


def identity_indices(targets: np.ndarray, identity: int) -> Dict[str, np.ndarray]:
    """返回某个公开数据身份固定的训练、验证和测试下标。"""
    ordered = _ordered_identity_images(targets, identity)
    return {
        "train": ordered[:TRAIN_PER_IDENTITY],
        "val": ordered[TRAIN_PER_IDENTITY:TRAIN_PER_IDENTITY + VAL_PER_IDENTITY],
        "test": ordered[TRAIN_PER_IDENTITY + VAL_PER_IDENTITY:TRAIN_PER_IDENTITY + VAL_PER_IDENTITY + TEST_PER_IDENTITY],
    }


def split_manifest(split: DatasetSplit) -> dict:
    """生成不包含真实姓名、可供复现核对的数据划分说明。"""
    return {
        "dataset": "Olivetti Faces",
        "dataset_source": "https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_olivetti_faces.html",
        "image_shape": [64, 64],
        "total_images": int(len(split.images)),
        "total_identities": int(len(np.unique(split.targets))),
        "random_seed": RANDOM_SEED,
        "per_enrolled_identity": {"train": 6, "validation": 2, "test": 2},
        "enrolled_identities": split.enrolled_identities.tolist(),
        "unknown_validation_identities": split.unknown_val_identities.tolist(),
        "unknown_test_identities": split.unknown_test_identities.tolist(),
        "counts": {
            "train": int(len(split.x_train)),
            "validation_known": int(len(split.x_val)),
            "test_known": int(len(split.x_test)),
            "validation_unknown": int(len(split.x_unknown_val)),
            "test_unknown": int(len(split.x_unknown_test)),
        },
    }


def save_split_manifest(split: DatasetSplit, path) -> None:
    path.write_text(json.dumps(split_manifest(split), ensure_ascii=False, indent=2), encoding="utf-8")
