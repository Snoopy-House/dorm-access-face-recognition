"""训练传统模型与可选 CNN，并生成真实评估结果。

运行：python train.py --with-cnn
"""
import argparse
import json
from pathlib import Path
import platform
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn

from src.config import (
    DEFAULT_MODEL_FILE,
    MODEL_DIR,
    MODEL_NAMES,
    RESULT_DIR,
    BASELINE_REGISTRY,
    CURRENT_REGISTRY,
    ensure_directories,
)
from src.data import load_face_data, make_split, save_split_manifest, split_manifest
from src.engine import evaluate_sklearn_bundle, fit_sklearn_bundle, save_sklearn_bundle
from src.storage import create_baseline_registry, save_registry

sns.set_theme(style="whitegrid")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def save_confusion(cm, classes, model_name, path):
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(cm, cmap="Blues", square=True, cbar=True, ax=ax,
                xticklabels=classes, yticklabels=classes)
    ax.set_title(f"{model_name}：已登记住户测试集混淆矩阵")
    ax.set_xlabel("预测类别（公开数据编号）")
    ax.set_ylabel("真实类别（公开数据编号）")
    plt.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_threshold_curves(curves, path):
    columns = 2 if len(curves) > 1 else 1
    rows = int(np.ceil(len(curves) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(6.5 * columns, 4.5 * rows), squeeze=False)
    flat_axes = axes.ravel()
    for ax in flat_axes:
        ax.axis("off")
    for ax, (model_key, curve) in zip(flat_axes, curves.items()):
        ax.axis("on")
        ax.plot(curve["threshold"], curve["correct_accept_rate"], label="正确放行率")
        ax.plot(curve["threshold"], curve["unknown_reject_rate"], label="陌生人拒识率")
        ax.plot(curve["threshold"], curve["objective"], label="验证集目标值", linestyle="--")
        best = curve.loc[np.isclose(curve["objective"], curve["objective"].max()), "threshold"].iloc[-1]
        ax.axvline(best, color="#c43c39", linestyle=":", label="选定阈值")
        ax.set_title(MODEL_NAMES[model_key])
        ax.set_xlabel("余弦相似度阈值")
        ax.set_ylabel("比例")
        ax.set_ylim(-0.05, 1.05)
        ax.legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_failure_cases(model_key, predictions, images, path):
    failures = predictions[~predictions["correct_decision"]].head(8)
    if failures.empty:
        return
    columns = 4
    rows = int(np.ceil(len(failures) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(12, 3.3 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (_, row) in zip(axes.ravel(), failures.iterrows()):
        index = int(row["sample_index"])
        ax.imshow(images[index], cmap="gray")
        ax.axis("off")
        true_text = "陌生人" if row["true_label"] == -1 else f"真实 {int(row['true_label'])}"
        decision = "放行" if row["accepted"] else "拒绝"
        ax.set_title(
            f"{true_text} → 预测 {int(row['predicted_label'])}\n"
            f"{decision}，相似度 {row['similarity']:.3f}",
            fontsize=10,
        )
    fig.suptitle(f"{MODEL_NAMES[model_key]}：门禁失败案例", fontsize=14)
    plt.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_model_comparison(metrics, path):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    names = metrics["model_name"]
    x = np.arange(len(metrics))
    width = 0.36
    axes[0, 0].bar(x - width / 2, metrics["closed_set_accuracy"], width, label="闭集身份准确率")
    axes[0, 0].bar(x + width / 2, metrics["open_set_accuracy"], width, label="开集门禁准确率")
    axes[0, 0].set_ylim(0, 1.05)
    axes[0, 0].set_title("身份识别与门禁决策")
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].bar(x, metrics["false_accept_rate"], color="#c44e52")
    axes[0, 1].set_ylim(0, 1.05)
    axes[0, 1].set_title("陌生人误放行率（越低越安全）")
    axes[1, 0].bar(x, metrics["macro_f1"], color="#55a868")
    axes[1, 0].set_ylim(0, 1.05)
    axes[1, 0].set_title("宏平均 F1")
    axes[1, 1].bar(x, metrics["inference_ms_per_image"], color="#8172b2")
    axes[1, 1].set_title("100 张批量平均单张耗时（毫秒）")
    for ax in axes.ravel():
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=12, fontsize=9)
    for ax in (axes[0, 0], axes[0, 1], axes[1, 0]):
        for container in ax.containers:
            ax.bar_label(container, fmt="%.2f", fontsize=8)
    for container in axes[1, 1].containers:
        axes[1, 1].bar_label(container, fmt="%.1f", fontsize=8)
    plt.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main(with_cnn=False):
    ensure_directories()
    print("[1/4] 加载公开人脸数据并划分……", flush=True)
    images, targets = load_face_data(download_if_missing=True)
    split = make_split(images, targets)
    save_split_manifest(split, DATA_MANIFEST := RESULT_DIR / "data_split.json")
    print(json.dumps(split_manifest(split)["counts"], ensure_ascii=False), flush=True)

    print("[2/4] 训练 PCA-KNN、PCA-SVM、HOG-逻辑回归……", flush=True)
    metrics_rows = []
    curves = {}
    for model_key in ("pca_knn", "pca_svm", "hog_logistic"):
        start = time.perf_counter()
        bundle, curve = fit_sklearn_bundle(
            model_key,
            split.x_train,
            split.y_train,
            split.x_val,
            split.y_val,
            split.x_unknown_val,
        )
        metrics, predictions, cm = evaluate_sklearn_bundle(
            bundle,
            split.x_test,
            split.y_test,
            split.x_unknown_test,
            split.test_indices,
            split.unknown_test_indices,
        )
        metrics["training_and_evaluation_seconds"] = time.perf_counter() - start
        save_sklearn_bundle(bundle, MODEL_DIR / f"{model_key}.joblib")
        predictions.to_csv(RESULT_DIR / f"predictions_{model_key}.csv", index=False, encoding="utf-8-sig")
        curve.to_csv(RESULT_DIR / f"threshold_curve_{model_key}.csv", index=False, encoding="utf-8-sig")
        save_confusion(cm, bundle["classes"], bundle["model_name"], RESULT_DIR / f"confusion_{model_key}.png")
        save_failure_cases(model_key, predictions, images, RESULT_DIR / f"failures_{model_key}.png")
        metrics_rows.append(metrics)
        curves[model_key] = curve
        print(
            f"{model_key}: 闭集={metrics['closed_set_accuracy']:.4f}, "
            f"开集={metrics['open_set_accuracy']:.4f}, "
            f"陌生人误放行={metrics['false_accept_rate']:.4f}, "
            f"阈值={metrics['threshold']:.3f}",
            flush=True,
        )

    if with_cnn:
        print("[可选] 训练 PyTorch 小型 CNN……", flush=True)
        from src.cnn import load_cnn_bundle, save_cnn_bundle, save_training_curve, train_cnn_bundle
        start = time.perf_counter()
        bundle, curve, history = train_cnn_bundle(
            split.x_train,
            split.y_train,
            split.x_val,
            split.y_val,
            split.x_unknown_val,
        )
        metrics, predictions, cm = evaluate_sklearn_bundle(
            bundle,
            split.x_test,
            split.y_test,
            split.x_unknown_test,
            split.test_indices,
            split.unknown_test_indices,
        )
        metrics["training_and_evaluation_seconds"] = time.perf_counter() - start
        save_cnn_bundle(bundle, MODEL_DIR / "small_cnn.pt")
        history.to_csv(RESULT_DIR / "cnn_training_history.csv", index=False, encoding="utf-8-sig")
        save_training_curve(history, RESULT_DIR / "cnn_training_curve.png")
        predictions.to_csv(RESULT_DIR / "predictions_small_cnn.csv", index=False, encoding="utf-8-sig")
        curve.to_csv(RESULT_DIR / "threshold_curve_small_cnn.csv", index=False, encoding="utf-8-sig")
        save_confusion(cm, bundle["classes"], bundle["model_name"], RESULT_DIR / "confusion_small_cnn.png")
        save_failure_cases("small_cnn", predictions, images, RESULT_DIR / "failures_small_cnn.png")
        metrics_rows.append(metrics)
        curves["small_cnn"] = curve
        print(
            f"small_cnn: 闭集={metrics['closed_set_accuracy']:.4f}, "
            f"开集={metrics['open_set_accuracy']:.4f}, "
            f"陌生人误放行={metrics['false_accept_rate']:.4f}, "
            f"阈值={metrics['threshold']:.3f}",
            flush=True,
        )

    print("[3/4] 汇总实验图表与结果……", flush=True)
    metrics_frame = pd.DataFrame(metrics_rows)
    metrics_frame.to_csv(RESULT_DIR / "metrics.csv", index=False, encoding="utf-8-sig")
    save_model_comparison(metrics_frame, RESULT_DIR / "model_comparison.png")
    save_threshold_curves(curves, RESULT_DIR / "threshold_curves.png")
    metrics_frame["selection_score"] = (
        metrics_frame["open_set_accuracy"]
        - metrics_frame["false_accept_rate"]
        - metrics_frame["wrong_identity_accept_rate"]
    )
    best = metrics_frame.sort_values(["selection_score", "open_set_accuracy"], ascending=False).iloc[0]
    DEFAULT_MODEL_FILE.write_text(json.dumps({
        "model_key": best["model_key"],
        "model_file": f"{best['model_key']}.pt" if best["model_key"] == "small_cnn" else f"{best['model_key']}.joblib",
        "selection_rule": "open_set_accuracy - false_accept_rate - wrong_identity_accept_rate",
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    registry = create_baseline_registry(split.enrolled_identities)
    save_registry(registry, BASELINE_REGISTRY)
    if not CURRENT_REGISTRY.exists():
        save_registry(registry, CURRENT_REGISTRY)

    summary = {
        "dataset": split_manifest(split),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "scikit_learn": sklearn.__version__,
        },
        "best_model": best["model_key"],
        "metrics": metrics_rows,
        "notes": [
            "陌生人身份从未参与分类器、PCA、阈值或类别中心训练。",
            "阈值仅由验证集选择，测试集只用于最终评估。",
            "所有显示姓名均为虚构模拟住户名，不是公开数据人物的真实身份。",
        ],
    }
    (RESULT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("[4/4] 完成。", flush=True)
    print(f"默认模型：{best['model_key']}（{MODEL_NAMES[best['model_key']]}）", flush=True)
    print(f"结果目录：{RESULT_DIR}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="训练模拟宿舍门禁模型")
    parser.add_argument("--with-cnn", action="store_true", help="额外训练第四组 PyTorch CNN")
    arguments = parser.parse_args()
    main(with_cnn=arguments.with_cnn)
