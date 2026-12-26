"""模型训练、余弦相似度拒识和门禁指标评估。"""
import time
from typing import Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from .config import MODEL_NAMES
from .features import build_sklearn_pipeline


def _normalized(rows: np.ndarray) -> np.ndarray:
    array = np.asarray(rows, dtype=np.float64)
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    return array / np.maximum(norms, 1e-12)


def _class_centroids(features: np.ndarray, labels: np.ndarray, classes: np.ndarray) -> np.ndarray:
    return np.vstack([features[labels == label].mean(axis=0) for label in classes])


def _cosine_matrix(features: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    return _normalized(features) @ _normalized(centroids).T


def fit_sklearn_bundle(
    model_key: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_unknown_val: np.ndarray,
) -> Tuple[dict, pd.DataFrame]:
    """真正拟合模型，并用已知/未知验证身份共同选择拒识阈值。"""
    pipeline = build_sklearn_pipeline(model_key)
    pipeline.fit(x_train, y_train)
    classes = np.unique(y_train)
    train_features = pipeline[:-1].transform(x_train)
    centroids = _class_centroids(train_features, y_train, classes)
    bundle = {
        "kind": "sklearn",
        "model_key": model_key,
        "model_name": MODEL_NAMES[model_key],
        "pipeline": pipeline,
        "classes": classes,
        "centroids": centroids,
        "threshold": 0.0,
        "train_samples": int(len(x_train)),
        "registered_identities": classes.tolist(),
    }
    threshold, curve = tune_threshold(bundle, x_val, y_val, x_unknown_val)
    bundle["threshold"] = threshold
    return bundle, curve


def predict_sklearn(bundle: dict, images: np.ndarray) -> Dict[str, np.ndarray]:
    """返回分类结果、分类置信度、与预测类别中心的余弦相似度和放行判断。"""
    images = np.asarray(images, dtype=np.float32)
    if images.ndim == 2:
        images = images[None, ...]
    pipeline = bundle["pipeline"]
    predicted = np.asarray(pipeline.predict(images), dtype=np.int64)
    features = pipeline[:-1].transform(images)
    similarities = _cosine_matrix(features, bundle["centroids"])
    classes = np.asarray(bundle["classes"])
    class_positions = np.searchsorted(classes, predicted)
    similarity = similarities[np.arange(len(predicted)), class_positions]
    if hasattr(pipeline, "predict_proba"):
        probabilities = pipeline.predict_proba(images)
        confidence = probabilities.max(axis=1)
    else:
        confidence = (similarity + 1.0) / 2.0
    accepted = similarity >= float(bundle["threshold"])
    return {
        "predicted": predicted,
        "confidence": np.asarray(confidence, dtype=np.float64),
        "similarity": np.asarray(similarity, dtype=np.float64),
        "accepted": np.asarray(accepted, dtype=bool),
        "similarity_matrix": similarities,
    }


def predict_bundle(bundle: dict, images: np.ndarray) -> Dict[str, np.ndarray]:
    """统一传统模型与 CNN 的推理接口，延迟导入以避免不必要的框架依赖。"""
    if bundle.get("kind") == "sklearn":
        return predict_sklearn(bundle, images)
    if bundle.get("kind") == "small_cnn":
        from .cnn import predict_cnn
        return predict_cnn(bundle, images)
    raise ValueError(f"未知模型类型：{bundle.get('kind')}")


def _decision_rates(
    known_result: Dict[str, np.ndarray],
    y_known: np.ndarray,
    unknown_result: Dict[str, np.ndarray],
) -> dict:
    known_correct_accept = known_result["accepted"] & (known_result["predicted"] == y_known)
    known_wrong_accept = known_result["accepted"] & (known_result["predicted"] != y_known)
    known_reject = ~known_result["accepted"]
    unknown_accept = unknown_result["accepted"]
    return {
        "correct_accept_rate": float(known_correct_accept.mean()),
        "wrong_identity_accept_rate": float(known_wrong_accept.mean()),
        "false_reject_rate": float(known_reject.mean()),
        "false_accept_rate": float(unknown_accept.mean()),
        "unknown_reject_rate": float((~unknown_accept).mean()),
    }


def tune_threshold(bundle: dict, x_val: np.ndarray, y_val: np.ndarray, x_unknown_val: np.ndarray):
    """验证集目标：正确放行与陌生人拒绝尽量高，错误身份放行尽量低。"""
    known_result = predict_bundle(bundle, x_val)
    unknown_result = predict_bundle(bundle, x_unknown_val)
    candidates = np.linspace(-1.0, 1.0, 401)
    rows = []
    for threshold in candidates:
        known_trial = dict(known_result)
        unknown_trial = dict(unknown_result)
        known_trial["accepted"] = known_result["similarity"] >= threshold
        unknown_trial["accepted"] = unknown_result["similarity"] >= threshold
        rates = _decision_rates(known_trial, y_val, unknown_trial)
        objective = 0.5 * (
            rates["correct_accept_rate"] + rates["unknown_reject_rate"]
        ) - 0.5 * rates["wrong_identity_accept_rate"]
        rows.append({"threshold": float(threshold), "objective": float(objective), **rates})
    curve = pd.DataFrame(rows)
    best_objective = curve["objective"].max()
    best_index = curve.index[np.isclose(curve["objective"], best_objective)][-1]
    return float(curve.loc[best_index, "threshold"]), curve


def evaluate_sklearn_bundle(
    bundle: dict,
    x_known: np.ndarray,
    y_known: np.ndarray,
    x_unknown: np.ndarray,
    known_indices: Optional[np.ndarray] = None,
    unknown_indices: Optional[np.ndarray] = None,
):
    """在从未用于调参的测试身份与测试图像上评估闭集和开集表现。"""
    all_images = np.concatenate([x_known, x_unknown], axis=0)
    start = time.perf_counter()
    all_result = predict_bundle(bundle, all_images)
    elapsed = time.perf_counter() - start
    known_count = len(x_known)
    known_result = {key: value[:known_count] for key, value in all_result.items()}
    unknown_result = {key: value[known_count:] for key, value in all_result.items()}
    y_pred = known_result["predicted"]

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_known, y_pred, average="macro", zero_division=0
    )
    rates = _decision_rates(known_result, y_known, unknown_result)
    correct_known = known_result["accepted"] & (y_pred == y_known)
    rejected_unknown = ~unknown_result["accepted"]
    open_accuracy = float((correct_known.sum() + rejected_unknown.sum()) / len(all_images))
    metrics = {
        "model_key": bundle["model_key"],
        "model_name": bundle["model_name"],
        "threshold": float(bundle["threshold"]),
        "train_samples": int(bundle["train_samples"]),
        "known_test_samples": int(known_count),
        "unknown_test_samples": int(len(x_unknown)),
        "closed_set_accuracy": float(accuracy_score(y_known, y_pred)),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "open_set_accuracy": open_accuracy,
        "inference_ms_per_image": float(elapsed * 1000 / len(all_images)),
        **rates,
    }

    known_indices = np.arange(known_count) if known_indices is None else known_indices
    unknown_indices = np.arange(len(x_unknown)) if unknown_indices is None else unknown_indices
    records = []
    for i in range(known_count):
        records.append({
            "sample_index": int(known_indices[i]),
            "sample_type": "已登记住户",
            "true_label": int(y_known[i]),
            "predicted_label": int(y_pred[i]),
            "confidence": float(known_result["confidence"][i]),
            "similarity": float(known_result["similarity"][i]),
            "accepted": bool(known_result["accepted"][i]),
            "correct_decision": bool(correct_known[i]),
        })
    for i in range(len(x_unknown)):
        records.append({
            "sample_index": int(unknown_indices[i]),
            "sample_type": "陌生人",
            "true_label": -1,
            "predicted_label": int(unknown_result["predicted"][i]),
            "confidence": float(unknown_result["confidence"][i]),
            "similarity": float(unknown_result["similarity"][i]),
            "accepted": bool(unknown_result["accepted"][i]),
            "correct_decision": bool(rejected_unknown[i]),
        })
    predictions = pd.DataFrame(records)
    cm = confusion_matrix(y_known, y_pred, labels=bundle["classes"])
    return metrics, predictions, cm


def save_sklearn_bundle(bundle: dict, path) -> None:
    joblib.dump(bundle, path)


def load_sklearn_bundle(path) -> dict:
    bundle = joblib.load(path)
    if bundle.get("kind") != "sklearn":
        raise ValueError("模型文件不是 scikit-learn 门禁模型")
    return bundle


def recognize_one(bundle: dict, image: np.ndarray) -> dict:
    """应用层单张识别接口；不包含任何按文件名写死的预测。"""
    result = predict_bundle(bundle, np.asarray(image, dtype=np.float32)[None, ...])
    return {
        "label": int(result["predicted"][0]),
        "confidence": float(result["confidence"][0]),
        "similarity": float(result["similarity"][0]),
        "accepted": bool(result["accepted"][0]),
        "threshold": float(bundle["threshold"]),
    }
