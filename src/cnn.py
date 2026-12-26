"""实验五风格的轻量 PyTorch CNN：真实训练、最佳权重恢复与特征拒识。"""
import copy
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .config import MODEL_NAMES, RANDOM_SEED
from .engine import _class_centroids, _cosine_matrix, tune_threshold


class SmallFaceCNN(nn.Module):
    """三层卷积提取人脸特征，倒数第二层向量同时用于余弦相似度。"""

    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.embedding = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),
            nn.Dropout(0.30),
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        features = self.features(x)
        embedding = self.embedding(features)
        logits = self.classifier(embedding)
        return logits, embedding


def _runtime_model(bundle):
    if "_runtime_model" not in bundle:
        model = SmallFaceCNN(num_classes=len(bundle["classes"]))
        model.load_state_dict(bundle["state_dict"])
        model.eval()
        bundle["_runtime_model"] = model
    return bundle["_runtime_model"]


def _tensor(images):
    array = np.asarray(images, dtype=np.float32)
    if array.ndim == 2:
        array = array[None, ...]
    return torch.from_numpy(array[:, None, :, :])


def predict_cnn(bundle, images):
    model = _runtime_model(bundle)
    with torch.no_grad():
        logits, embeddings = model(_tensor(images))
        probabilities = torch.softmax(logits, dim=1).numpy()
        features = embeddings.numpy()
    predicted = np.asarray(bundle["classes"])[probabilities.argmax(axis=1)]
    similarities = _cosine_matrix(features, bundle["centroids"])
    classes = np.asarray(bundle["classes"])
    positions = np.searchsorted(classes, predicted)
    similarity = similarities[np.arange(len(predicted)), positions]
    return {
        "predicted": predicted.astype(np.int64),
        "confidence": probabilities.max(axis=1),
        "similarity": similarity,
        "accepted": similarity >= float(bundle["threshold"]),
        "similarity_matrix": similarities,
    }


def _evaluate_epoch(model, loader, criterion):
    model.eval()
    total_loss, total_correct, total = 0.0, 0, 0
    with torch.no_grad():
        for x_batch, y_batch in loader:
            logits, _ = model(x_batch)
            loss = criterion(logits, y_batch)
            total_loss += float(loss) * len(x_batch)
            total_correct += int((logits.argmax(dim=1) == y_batch).sum())
            total += len(x_batch)
    return total_loss / total, total_correct / total


def train_cnn_bundle(
    x_train, y_train, x_val, y_val, x_unknown_val,
    epochs=30, batch_size=16, learning_rate=1e-3, patience=7,
):
    """CPU 可复现训练；早停只看已知住户验证集，不接触测试集。"""
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    classes = np.unique(y_train)
    class_to_index = {int(label): index for index, label in enumerate(classes)}
    train_targets = np.asarray([class_to_index[int(label)] for label in y_train], dtype=np.int64)
    val_targets = np.asarray([class_to_index[int(label)] for label in y_val], dtype=np.int64)
    train_dataset = TensorDataset(_tensor(x_train), torch.from_numpy(train_targets))
    val_dataset = TensorDataset(_tensor(x_val), torch.from_numpy(val_targets))
    generator = torch.Generator().manual_seed(RANDOM_SEED)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, generator=generator, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    model = SmallFaceCNN(num_classes=len(classes))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    best_state = copy.deepcopy(model.state_dict())
    best_val_accuracy = -1.0
    stale_epochs = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        for x_batch, y_batch in train_loader:
            # 公开人脸基本对称，水平翻转是实验五中的轻量数据增强。
            flip_mask = torch.rand(len(x_batch), generator=generator) < 0.5
            x_batch = x_batch.clone()
            x_batch[flip_mask] = torch.flip(x_batch[flip_mask], dims=[3])
            optimizer.zero_grad()
            logits, _ = model(x_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.detach()) * len(x_batch)
            train_correct += int((logits.detach().argmax(dim=1) == y_batch).sum())
            train_total += len(x_batch)
        val_loss, val_accuracy = _evaluate_epoch(model, val_loader, criterion)
        history.append({
            "epoch": epoch,
            "train_loss": train_loss / train_total,
            "train_accuracy": train_correct / train_total,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
        })
        print(
            f"CNN epoch {epoch:02d}: train_acc={train_correct / train_total:.3f}, "
            f"val_acc={val_accuracy:.3f}", flush=True,
        )
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
        if stale_epochs >= patience:
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        _, train_embedding = model(_tensor(x_train))
    train_features = train_embedding.numpy()
    centroids = _class_centroids(train_features, y_train, classes)
    bundle = {
        "kind": "small_cnn",
        "model_key": "small_cnn",
        "model_name": MODEL_NAMES["small_cnn"],
        "state_dict": {key: value.cpu() for key, value in model.state_dict().items()},
        "classes": classes,
        "centroids": centroids,
        "threshold": 0.0,
        "train_samples": int(len(x_train)),
        "registered_identities": classes.tolist(),
        "epochs_run": len(history),
        "best_val_accuracy": float(best_val_accuracy),
    }
    threshold, curve = tune_threshold(bundle, x_val, y_val, x_unknown_val)
    bundle["threshold"] = threshold
    return bundle, curve, pd.DataFrame(history)


def save_cnn_bundle(bundle, path):
    serializable = {key: value for key, value in bundle.items() if not key.startswith("_")}
    torch.save(serializable, path)


def load_cnn_bundle(path):
    bundle = torch.load(path, map_location="cpu")
    if bundle.get("kind") != "small_cnn":
        raise ValueError("模型文件不是小型 CNN 门禁模型")
    _runtime_model(bundle)
    return bundle


def save_training_curve(history, path):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(history["epoch"], history["train_loss"], label="训练损失")
    axes[0].plot(history["epoch"], history["val_loss"], label="验证损失")
    axes[0].set_title("CNN 损失曲线")
    axes[0].set_xlabel("轮次")
    axes[0].legend()
    axes[1].plot(history["epoch"], history["train_accuracy"], label="训练准确率")
    axes[1].plot(history["epoch"], history["val_accuracy"], label="验证准确率")
    axes[1].set_title("CNN 准确率曲线")
    axes[1].set_xlabel("轮次")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend()
    plt.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
