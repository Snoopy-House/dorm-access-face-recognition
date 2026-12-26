"""图像特征变换与三组传统机器学习模型配置。"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from skimage.feature import hog

from .config import RANDOM_SEED


class ImageFlattener(BaseEstimator, TransformerMixin):
    """把 (N,64,64) 图像展平为 (N,4096)，与实验四的 MNIST 处理一致。"""

    def fit(self, x, y=None):
        return self

    def transform(self, x):
        array = np.asarray(x, dtype=np.float32)
        if array.ndim == 3:
            return array.reshape(len(array), -1)
        if array.ndim == 2:
            return array
        raise ValueError(f"预期三维图像批次或二维特征矩阵，实际形状为 {array.shape}")


class HOGTransformer(BaseEstimator, TransformerMixin):
    """提取方向梯度直方图，保留人脸局部边缘和纹理信息。"""

    def __init__(self, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2)):
        self.orientations = orientations
        self.pixels_per_cell = pixels_per_cell
        self.cells_per_block = cells_per_block

    def fit(self, x, y=None):
        return self

    def transform(self, x):
        images = np.asarray(x, dtype=np.float32)
        if images.ndim == 2 and images.shape[1] == 4096:
            images = images.reshape(-1, 64, 64)
        if images.ndim != 3:
            raise ValueError(f"HOG 输入应为 (N,H,W)，实际为 {images.shape}")
        features = [
            hog(
                image,
                orientations=self.orientations,
                pixels_per_cell=self.pixels_per_cell,
                cells_per_block=self.cells_per_block,
                block_norm="L2-Hys",
                feature_vector=True,
            )
            for image in images
        ]
        return np.asarray(features, dtype=np.float32)


def build_sklearn_pipeline(model_key: str) -> Pipeline:
    """只改变特征或分类器，其余数据划分与评估口径保持一致。"""
    if model_key == "pca_knn":
        return Pipeline([
            ("flatten", ImageFlattener()),
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=0.95, svd_solver="full", whiten=True, random_state=RANDOM_SEED)),
            ("classifier", KNeighborsClassifier(n_neighbors=3, weights="distance")),
        ])
    if model_key == "pca_svm":
        return Pipeline([
            ("flatten", ImageFlattener()),
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=80, svd_solver="full", whiten=True, random_state=RANDOM_SEED)),
            ("classifier", SVC(
                C=10,
                kernel="rbf",
                gamma="scale",
                probability=True,
                class_weight="balanced",
                random_state=RANDOM_SEED,
            )),
        ])
    if model_key == "hog_logistic":
        return Pipeline([
            ("hog", HOGTransformer()),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                C=10,
                max_iter=2500,
                class_weight="balanced",
                random_state=RANDOM_SEED,
            )),
        ])
    raise KeyError(f"未知模型配置：{model_key}")
