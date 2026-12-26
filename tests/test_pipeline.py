"""后端最小回归测试：先运行 python train.py，再运行 python -m unittest discover -s tests -v。"""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import MODEL_DIR
from src.data import load_face_data, make_split
from src.engine import load_sklearn_bundle, recognize_one, save_sklearn_bundle
from src.features import HOGTransformer
from src.face import detect_single_face
from src.storage import load_registry, save_registry
import src.registration as registration
import src.storage as storage


class DoorAccessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.images, cls.targets = load_face_data(download_if_missing=False)
        cls.split = make_split(cls.images, cls.targets)

    def test_split_has_no_identity_or_image_leakage(self):
        split = self.split
        self.assertEqual(len(split.x_train), 210)
        self.assertEqual(len(split.x_val), 70)
        self.assertEqual(len(split.x_test), 70)
        self.assertEqual(len(split.x_unknown_val), 20)
        self.assertEqual(len(split.x_unknown_test), 30)
        known = set(split.enrolled_identities.tolist())
        unknown = set(split.unknown_val_identities.tolist()) | set(split.unknown_test_identities.tolist())
        self.assertTrue(known.isdisjoint(unknown))
        all_indices = np.concatenate([
            split.train_indices, split.val_indices, split.test_indices,
            split.unknown_val_indices, split.unknown_test_indices,
        ])
        self.assertEqual(len(np.unique(all_indices)), 400)

    def test_hog_feature_shape_and_finiteness(self):
        features = HOGTransformer().transform(self.images[:3])
        self.assertEqual(features.shape[0], 3)
        self.assertGreater(features.shape[1], 100)
        self.assertTrue(np.isfinite(features).all())

    def test_saved_models_predict_from_image_content(self):
        for key in ("pca_knn", "pca_svm", "hog_logistic"):
            path = MODEL_DIR / f"{key}.joblib"
            self.assertTrue(path.exists(), f"缺少模型 {path}，请先训练")
            bundle = load_sklearn_bundle(path)
            result = recognize_one(bundle, self.split.x_test[0])
            self.assertIn(result["label"], bundle["classes"].tolist())
            self.assertIsInstance(result["accepted"], bool)
            self.assertTrue(np.isfinite(result["similarity"]))
            self.assertTrue(np.isfinite(result["confidence"]))

    def test_model_serialization_round_trip(self):
        bundle = load_sklearn_bundle(MODEL_DIR / "pca_knn.joblib")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bundle.joblib"
            save_sklearn_bundle(bundle, path)
            restored = load_sklearn_bundle(path)
            original = recognize_one(bundle, self.split.x_test[0])
            loaded = recognize_one(restored, self.split.x_test[0])
            self.assertEqual(original, loaded)
    def test_face_detection_branches_with_public_data(self):
        one = (self.images[3] * 255).astype(np.uint8)
        one = cv2.copyMakeBorder(one, 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=210)
        one = cv2.resize(one, (384, 384))
        two = np.concatenate([one, one], axis=1)
        blank = np.full((384, 384, 3), 255, np.uint8)
        face, _, single_status = detect_single_face(cv2.cvtColor(one, cv2.COLOR_GRAY2BGR))
        _, _, blank_status = detect_single_face(blank)
        _, _, multiple_status = detect_single_face(cv2.cvtColor(two, cv2.COLOR_GRAY2BGR))
        self.assertEqual(single_status, "ok")
        self.assertEqual(face.shape, (64, 64))
        self.assertEqual(blank_status, "no_face")
        self.assertEqual(multiple_status, "multiple_faces")

    def test_registration_retrains_in_temporary_directory(self):
        baseline = load_registry(prefer_current=False)
        original = (
            registration.MODEL_DIR,
            registration.CURRENT_REGISTRY,
            storage.CURRENT_REGISTRY,
            storage.BASELINE_REGISTRY,
        )
        with tempfile.TemporaryDirectory() as directory:
            temporary_registry = Path(directory) / "current_registry.json"
            save_registry(baseline, temporary_registry)
            try:
                registration.MODEL_DIR = Path(directory)
                registration.CURRENT_REGISTRY = temporary_registry
                storage.CURRENT_REGISTRY = temporary_registry
                storage.BASELINE_REGISTRY = temporary_registry
                target = int(self.split.unknown_test_identities[0])
                bundle, updated = registration.register_dataset_identity(
                    "pca_knn", target, "临时测试住户"
                )
                self.assertEqual(len(bundle["classes"]), len(baseline["residents"]) + 1)
                self.assertEqual(bundle["train_samples"], 216)
                self.assertIn(str(target), updated["residents"])
                self.assertTrue((Path(directory) / "current_pca_knn.joblib").exists())
            finally:
                (
                    registration.MODEL_DIR,
                    registration.CURRENT_REGISTRY,
                    storage.CURRENT_REGISTRY,
                    storage.BASELINE_REGISTRY,
                ) = original


if __name__ == "__main__":
    unittest.main()
