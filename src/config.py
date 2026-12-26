"""项目路径与公共参数。"""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
MODEL_DIR = ROOT_DIR / "models"
RESULT_DIR = ROOT_DIR / "results"
DOCS_DIR = ROOT_DIR / "docs"

RANDOM_SEED = 42
IMAGE_SHAPE = (64, 64)
TRAIN_PER_IDENTITY = 6
VAL_PER_IDENTITY = 2
TEST_PER_IDENTITY = 2
UNKNOWN_VAL_IDENTITIES = 2
UNKNOWN_TEST_IDENTITIES = 3

BASELINE_REGISTRY = MODEL_DIR / "baseline_registry.json"
CURRENT_REGISTRY = MODEL_DIR / "current_registry.json"
DEFAULT_MODEL_FILE = MODEL_DIR / "default_model.json"
ACCESS_LOG_FILE = DATA_DIR / "access_logs.csv"

MODEL_NAMES = {
    "pca_knn": "PCA + KNN（k=3）",
    "pca_svm": "PCA + RBF-SVM",
    "hog_logistic": "HOG + 逻辑回归",
    "small_cnn": "小型 CNN（PyTorch）",
}


def ensure_directories() -> None:
    """创建程序运行所需的目录；已存在时不做修改。"""
    for directory in (DATA_DIR, MODEL_DIR, RESULT_DIR, DOCS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
