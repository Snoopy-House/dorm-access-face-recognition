"""自建人脸库：多人照片登记、模板训练与门禁验证。

照片只在本机解码和处理，不写入磁盘；持久化的是数值特征与模板，不是原始人脸图片。
多个人登记时，彼此的照片作为“非本人”样本参与阈值标定；只有一人时只能给出基于
本人留出照片的保守阈值，无法估计陌生人误放行率。

识别引擎有两种，建库时确定，之后不可混用：
- ``sface``：OpenCV Zoo 的 SFace 预训练人脸嵌入（128 维，推荐），先用 YuNet
  检测并对齐人脸，再提取特征；
- ``hog``：HOG + 分块 LBP 纯手工特征（1924 维），不依赖任何预训练权重，
  但跨姿态/光线的拒识稳定性较弱。

注意：SFace/YuNet 是本地预训练特征提取器，其权重来自公开人脸数据训练，
不是“自建库里存了别人的脸”；自建库中的照片特征仍只来自本人及已授权室友。
"""
from datetime import datetime
import json
import shutil
from pathlib import Path
import tempfile
from typing import Dict, Iterable, List, Tuple
import uuid

import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern

from .config import MODEL_DIR

PERSONAL_INDEX = MODEL_DIR / "personal_profiles.json"
PERSONAL_TEMPLATES = MODEL_DIR / "personal_templates.npz"
FACE_MODEL_DIR = MODEL_DIR / "face_models"
SFACE_MODEL = FACE_MODEL_DIR / "face_recognition_sface_2021dec.onnx"
YUNET_MODEL = FACE_MODEL_DIR / "face_detection_yunet_2023mar.onnx"

MIN_PHOTOS = 4
RECOMMENDED_PHOTOS = 8
DUPLICATE_SIMILARITY = 0.995
FEATURE_DIM = {"sface": 128, "hog": 1924}
FEATURE_MODES = {
    "sface": "SFace 预训练人脸嵌入（128维，推荐）",
    "hog": "HOG＋分块LBP 手工特征（1924维）",
}
FEATURE_FLOOR = {"sface": 0.36, "hog": 0.20}


def sface_available() -> bool:
    """两个模型文件都存在且大小合理时才启用 SFace 模式。"""
    try:
        return (
            SFACE_MODEL.exists()
            and SFACE_MODEL.stat().st_size > 30_000_000
            and YUNET_MODEL.exists()
            and YUNET_MODEL.stat().st_size > 100_000
        )
    except OSError:
        return False


def default_feature_mode() -> str:
    return "sface" if sface_available() else "hog"


def _ascii_model_path(path: Path) -> str:
    """OpenCV 的 ONNX 读取接口在 Windows 上打不开含中文的路径。

    项目位于“大学文件/人工智能导论作业”下，因此把模型复制到临时目录再加载。
    """
    path = Path(path)
    try:
        str(path).encode("ascii")
        return str(path)
    except UnicodeEncodeError:
        pass
    cache_dir = Path(tempfile.gettempdir()) / "dorm_face_models"
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / path.name
    if not target.exists() or target.stat().st_size != path.stat().st_size:
        shutil.copyfile(path, target)
    return str(target)


def _sface_runtime():
    """延迟加载并缓存 YuNet 检测器与 SFace 识别器。"""
    if not sface_available():
        raise FileNotFoundError(
            "未找到 SFace/YuNet 模型文件。请确认 models/face_models 下的两个 .onnx 文件完整。"
        )
    detector = cv2.FaceDetectorYN_create(_ascii_model_path(YUNET_MODEL), "", (320, 320), 0.6, 0.3, 5000)
    recognizer = cv2.FaceRecognizerSF_create(_ascii_model_path(SFACE_MODEL), "")
    return detector, recognizer


_SFACE_CACHE = {}


def _sface_models():
    if "models" not in _SFACE_CACHE:
        _SFACE_CACHE["models"] = _sface_runtime()
    return _SFACE_CACHE["models"]


def enhance_face(gray64: np.ndarray) -> np.ndarray:
    """统一光照：CLAHE 抑制过曝/欠曝对纹理特征的干扰。"""
    image = np.asarray(gray64, dtype=np.float32)
    if image.ndim != 2:
        raise ValueError(f"预期 64×64 灰度人脸，实际形状为 {image.shape}")
    if image.shape != (64, 64):
        image = cv2.resize(image, (64, 64), interpolation=cv2.INTER_AREA)
    if image.max() <= 1.0:
        image = image * 255.0
    image = np.clip(image, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(image)


def embed_face(gray64: np.ndarray) -> np.ndarray:
    """HOG 形状特征 + 分块 LBP 纹理特征，L2 归一化后用于余弦相似度。"""
    image = enhance_face(gray64)
    normalized = image.astype(np.float32) / 255.0
    hog_vector = hog(
        normalized,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    ).astype(np.float32)
    hog_vector /= np.linalg.norm(hog_vector) + 1e-8

    lbp = local_binary_pattern(image, P=8, R=1, method="uniform")
    histograms = []
    for rows in np.array_split(np.arange(64), 4):
        for cols in np.array_split(np.arange(64), 4):
            patch = lbp[np.ix_(rows, cols)]
            histogram, _ = np.histogram(patch, bins=10, range=(0, 10))
            histograms.append(histogram.astype(np.float32))
    lbp_vector = np.concatenate(histograms)
    lbp_vector /= np.linalg.norm(lbp_vector) + 1e-8

    feature = np.concatenate([hog_vector, 0.5 * lbp_vector])
    return (feature / (np.linalg.norm(feature) + 1e-8)).astype(np.float32)


def _gray64_from_image(image: np.ndarray) -> np.ndarray:
    """把上传图或已裁好的人脸统一成 64×64 灰度图。"""
    array = np.asarray(image)
    if array.ndim == 2:
        gray = array
        if gray.dtype != np.uint8:
            gray = (np.clip(gray, 0, 1) * 255).astype(np.uint8) if gray.max() <= 1.0 else gray.astype(np.uint8)
        return cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA) if gray.shape != (64, 64) else gray
    if array.ndim != 3:
        raise ValueError(f"无法识别的图像形状：{array.shape}")
    from .face import detect_single_face

    face, _, status = detect_single_face(array)
    if status != "ok":
        raise ValueError("未检测到唯一的正脸，无法提取 HOG/LBP 特征。")
    return face


def _synthetic_face_row(width: int, height: int) -> np.ndarray:
    """为 64×64 小图构造近似五官位置，供 SFace 对齐裁剪使用。"""
    points = np.array(
        [
            [width * 0.32, height * 0.42],
            [width * 0.68, height * 0.42],
            [width * 0.50, height * 0.58],
            [width * 0.38, height * 0.76],
            [width * 0.62, height * 0.76],
        ],
        dtype=np.float32,
    )
    row = np.concatenate([[0, 0, width, height], points.ravel()]).astype(np.float32)
    return row.reshape(1, -1)


def _sface_embed_small(image: np.ndarray) -> np.ndarray:
    """小尺寸输入没有检测价值，直接放大 112×112 并用近似五官对齐。"""
    _, recognizer = _sface_models()
    array = np.asarray(image)
    if array.ndim == 2:
        source = (np.clip(array, 0, 1) * 255).astype(np.uint8) if array.max() <= 1.0 else array.astype(np.uint8)
        source = cv2.resize(source, (112, 112), interpolation=cv2.INTER_CUBIC)
        bgr = cv2.cvtColor(source, cv2.COLOR_GRAY2BGR)
    else:
        bgr = cv2.resize(array, (112, 112), interpolation=cv2.INTER_CUBIC)
    aligned = recognizer.alignCrop(bgr, _synthetic_face_row(112, 112))
    feature = recognizer.feature(aligned).ravel().astype(np.float32)
    return feature / (np.linalg.norm(feature) + 1e-8)


def embed_sface(image: np.ndarray) -> np.ndarray:
    """用 YuNet 检测最大人脸，SFace 对齐后提取 128 维嵌入。"""
    detector, recognizer = _sface_models()
    array = np.asarray(image)
    if array.ndim == 2:
        return _sface_embed_small(array)
    if array.ndim != 3:
        raise ValueError(f"无法识别的图像形状：{array.shape}")
    bgr = array
    if min(bgr.shape[:2]) < 80:
        return _sface_embed_small(bgr)
    height, width = bgr.shape[:2]
    detector.setInputSize((width, height))
    _, faces = detector.detect(bgr)
    if faces is None or len(faces) == 0:
        raise ValueError("SFace 未检测到人脸，请使用光线充足、正脸清晰的照片。")
    face_row = faces[int(np.argmax(faces[:, 2] * faces[:, 3]))]
    aligned = recognizer.alignCrop(bgr, face_row)
    feature = recognizer.feature(aligned).ravel().astype(np.float32)
    return feature / (np.linalg.norm(feature) + 1e-8)


def embed_image(image: np.ndarray, feature_mode: str) -> np.ndarray:
    """按建库时确定的引擎提取特征；两种引擎维度不同，不能混用。"""
    if feature_mode == "sface":
        return embed_sface(image)
    if feature_mode == "hog":
        return embed_face(_gray64_from_image(image))
    raise ValueError(f"未知的人脸特征引擎：{feature_mode}")


def build_template(embeddings: np.ndarray) -> np.ndarray:
    template = np.mean(np.asarray(embeddings, dtype=np.float32), axis=0)
    return (template / (np.linalg.norm(template) + 1e-8)).astype(np.float32)


def remove_duplicates(embeddings: np.ndarray) -> Tuple[np.ndarray, int]:
    """去掉几乎相同的连拍照片，避免留一校准被重复样本抬高。"""
    kept = []
    for embedding in embeddings:
        if kept and max(float(np.dot(embedding, item)) for item in kept) >= DUPLICATE_SIMILARITY:
            continue
        kept.append(embedding)
    return np.asarray(kept, dtype=np.float32), len(embeddings) - len(kept)


def leave_one_out_scores(embeddings: np.ndarray) -> np.ndarray:
    scores = []
    for index in range(len(embeddings)):
        others = np.delete(embeddings, index, axis=0)
        scores.append(float(np.dot(embeddings[index], build_template(others))))
    return np.asarray(scores, dtype=np.float32)


def _round(value):
    return None if value is None else round(float(value), 6)


def calibrate_threshold(positives: np.ndarray, negatives: np.ndarray) -> Dict[str, float]:
    """在“本人留出照片”和“其他登记人照片”之间选阈值，目标为平衡准确率。"""
    positives = np.asarray(positives, dtype=np.float32)
    negatives = np.asarray(negatives, dtype=np.float32)
    values = np.sort(np.unique(np.concatenate([positives, negatives])))
    candidates = np.concatenate([[values[0] - 1e-6], (values[:-1] + values[1:]) / 2, [values[-1] + 1e-6]])

    best_threshold, best_score = float(candidates[-1]), -1.0
    records = []
    for threshold in candidates:
        tpr = float((positives >= threshold).mean())
        tnr = float((negatives < threshold).mean())
        balanced = 0.5 * (tpr + tnr)
        records.append((float(threshold), tpr, tnr, balanced))
        if balanced > best_score + 1e-9 or (abs(balanced - best_score) <= 1e-9 and threshold > best_threshold):
            best_threshold, best_score = float(threshold), balanced

    strict_candidates = [item for item in records if item[2] >= 0.99]
    strict = max(strict_candidates, key=lambda item: (item[1], item[0]))[0] if strict_candidates else float(values[-1] + 1e-6)
    loose_candidates = [item for item in records if item[1] >= 0.99]
    loose = max(loose_candidates, key=lambda item: (item[2], -item[0]))[0] if loose_candidates else float(values[0] - 1e-6)

    chosen = next(item for item in records if abs(item[0] - best_threshold) <= 1e-9)
    return {
        "threshold": _round(chosen[0]),
        "balanced_accuracy": _round(chosen[3]),
        "true_accept_rate": _round(chosen[1]),
        "true_reject_rate": _round(chosen[2]),
        "strict_threshold": _round(strict),
        "loose_threshold": _round(loose),
        "positive_min": _round(positives.min()),
        "positive_mean": _round(positives.mean()),
        "negative_max": _round(negatives.max()),
        "negative_mean": _round(negatives.mean()),
    }


def self_only_calibration(positives: np.ndarray, feature_mode: str = "hog") -> Dict[str, float]:
    """只有一位登记人时的保守阈值；无法估计陌生人误放行率。"""
    positives = np.asarray(positives, dtype=np.float32)
    floor = FEATURE_FLOOR.get(feature_mode, 0.20)
    threshold = max(floor, float(np.percentile(positives, 10)))
    strict = max(threshold, float(np.percentile(positives, 25)))
    loose = max(floor, float(np.percentile(positives, 5)))
    return {
        "threshold": _round(threshold),
        "balanced_accuracy": None,
        "true_accept_rate": _round(float((positives >= threshold).mean())),
        "true_reject_rate": None,
        "strict_threshold": _round(strict),
        "loose_threshold": _round(loose),
        "positive_min": _round(positives.min()),
        "positive_mean": _round(positives.mean()),
        "negative_max": None,
        "negative_mean": None,
    }


def load_index(index_path: Path = PERSONAL_INDEX) -> dict:
    path = Path(index_path)
    if not path.exists():
        return {"version": 3, "feature_mode": None, "profiles": {}}
    index = json.loads(path.read_text(encoding="utf-8"))
    index.setdefault("version", 2)
    index.setdefault("profiles", {})
    index.setdefault("feature_mode", "hog" if index["profiles"] else None)
    return index


def library_feature_mode(index_path: Path = PERSONAL_INDEX) -> str:
    """已建库的引擎；空库返回当前默认引擎。"""
    index = load_index(index_path)
    if not index.get("profiles"):
        return default_feature_mode()
    mode = index.get("feature_mode") or "hog"
    return mode if mode in FEATURE_MODES else "hog"


def load_matrices(template_path: Path = PERSONAL_TEMPLATES) -> Dict[str, np.ndarray]:
    path = Path(template_path)
    if not path.exists():
        return {}
    with np.load(path) as archive:
        return {key: archive[key].astype(np.float32) for key in archive.files}


def load_profiles(index_path: Path = PERSONAL_INDEX) -> Dict[str, dict]:
    return load_index(index_path).get("profiles", {})


def _save(index: dict, matrices: Dict[str, np.ndarray], index_path: Path, template_path: Path) -> None:
    Path(index_path).parent.mkdir(parents=True, exist_ok=True)
    index["version"] = 3
    Path(index_path).write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(template_path, **{key: value for key, value in matrices.items()})


def _recalibrate(index: dict, matrices: Dict[str, np.ndarray]) -> None:
    mode = index.get("feature_mode") or "hog"
    for profile_id, profile in index.get("profiles", {}).items():
        embeddings = matrices.get(profile_id)
        if embeddings is None or len(embeddings) < 2:
            continue
        positives = leave_one_out_scores(embeddings)
        template = build_template(embeddings)
        negatives = [
            float(np.dot(template, other_embedding))
            for other_id, other_matrix in matrices.items()
            if other_id != profile_id
            for other_embedding in other_matrix
        ]
        if negatives:
            calibration = calibrate_threshold(positives, np.asarray(negatives, dtype=np.float32))
            profile["calibration_source"] = "own_gallery"
        else:
            calibration = self_only_calibration(positives, mode)
            profile["calibration_source"] = "self_only"
        profile.update(calibration)


def enroll_person(
    name: str,
    faces: Iterable[np.ndarray],
    feature_mode: str = None,
    index_path: Path = PERSONAL_INDEX,
    template_path: Path = PERSONAL_TEMPLATES,
) -> dict:
    """把一个人的多张照片训练成模板并加入自建人脸库。

    ``faces`` 可以是原始 BGR 上传图，也可以是 64×64 灰度人脸；内部按引擎处理。
    """
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("显示名不能为空")

    index = load_index(index_path)
    existing_mode = index.get("feature_mode")
    requested = feature_mode or existing_mode or default_feature_mode()
    if requested not in FEATURE_MODES:
        raise ValueError(f"未知的人脸特征引擎：{requested}")
    if index.get("profiles") and existing_mode and requested != existing_mode:
        raise ValueError(
            f"当前库已用「{FEATURE_MODES[existing_mode]}」建库，不能混用「{FEATURE_MODES[requested]}」。"
            "如需换引擎，请先删除全部模板后重新登记。"
        )
    if not index.get("profiles"):
        index["feature_mode"] = requested
    elif not existing_mode:
        index["feature_mode"] = requested

    embeddings = np.asarray([embed_image(face, requested) for face in faces], dtype=np.float32)
    if len(embeddings) < MIN_PHOTOS:
        raise ValueError(f"至少需要 {MIN_PHOTOS} 张有效单人照片，当前只有 {len(embeddings)} 张")
    embeddings, removed = remove_duplicates(embeddings)
    if len(embeddings) < MIN_PHOTOS:
        raise ValueError("去除重复照片后数量不足，请补拍不同角度或光线的照片")

    matrices = load_matrices(template_path)
    if any(profile["name"] == clean_name for profile in index.get("profiles", {}).values()):
        raise ValueError("该显示名已存在，请换一个名字")

    profile_id = uuid.uuid4().hex[:10]
    matrices[profile_id] = embeddings
    index.setdefault("profiles", {})[profile_id] = {
        "id": profile_id,
        "name": clean_name,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "n_photos": int(len(embeddings)),
        "duplicates_removed": int(removed),
        "feature": FEATURE_MODES[requested],
    }
    _recalibrate(index, matrices)
    _save(index, matrices, index_path, template_path)
    return index["profiles"][profile_id]


def recalibrate(index_path: Path = PERSONAL_INDEX, template_path: Path = PERSONAL_TEMPLATES) -> Dict[str, dict]:
    index = load_index(index_path)
    matrices = load_matrices(template_path)
    _recalibrate(index, matrices)
    _save(index, matrices, index_path, template_path)
    return index.get("profiles", {})


def delete_profile(profile_id: str, index_path: Path = PERSONAL_INDEX, template_path: Path = PERSONAL_TEMPLATES) -> None:
    index = load_index(index_path)
    matrices = load_matrices(template_path)
    index.get("profiles", {}).pop(profile_id, None)
    matrices.pop(profile_id, None)
    if not index.get("profiles"):
        index["feature_mode"] = None
    _recalibrate(index, matrices)
    _save(index, matrices, index_path, template_path)


def update_profile_threshold(profile_id: str, threshold: float, index_path: Path = PERSONAL_INDEX) -> dict:
    index = load_index(index_path)
    if profile_id not in index.get("profiles", {}):
        raise KeyError("模板不存在")
    index["profiles"][profile_id]["threshold"] = round(float(threshold), 6)
    index["profiles"][profile_id]["threshold_adjusted_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    Path(index_path).write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    return index["profiles"][profile_id]


def verify_face(image: np.ndarray, index_path: Path = PERSONAL_INDEX, template_path: Path = PERSONAL_TEMPLATES) -> dict:
    """返回最相似的个人模板与放行结论；没有模板时给出明确错误。"""
    index = load_index(index_path)
    matrices = load_matrices(template_path)
    if not index.get("profiles") or not matrices:
        raise ValueError("自建人脸库还是空的，请先登记本人照片")

    mode = index.get("feature_mode") or "hog"
    embedding = embed_image(image, mode)
    scores = {profile_id: float(np.dot(embedding, build_template(matrix))) for profile_id, matrix in matrices.items()}
    ordered = sorted(scores.items(), key=lambda item: -item[1])
    best_id, best_score = ordered[0]
    profile = index["profiles"][best_id]
    threshold = float(profile.get("threshold", 0.0))
    second_id, second_score = ordered[1] if len(ordered) > 1 else (None, None)
    ambiguous = bool(second_id is not None and best_score - second_score < 0.05)
    return {
        "accepted": best_score >= threshold,
        "profile_id": best_id,
        "name": profile["name"],
        "similarity": round(best_score, 6),
        "threshold": round(threshold, 6),
        "margin": round(best_score - threshold, 6),
        "second_name": index["profiles"][second_id]["name"] if second_id else None,
        "second_similarity": round(second_score, 6) if second_score is not None else None,
        "ambiguous": ambiguous,
        "scores": {index["profiles"][key]["name"]: round(value, 6) for key, value in ordered},
        "n_profiles": len(matrices),
        "feature_mode": mode,
        "feature_label": FEATURE_MODES.get(mode, mode),
    }
