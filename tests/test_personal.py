"""自建人脸库回归测试：建库、验证、多人重标定、引擎锁定。"""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import load_face_data
from src.personal import (
    delete_profile,
    enroll_person,
    library_feature_mode,
    load_index,
    load_profiles,
    sface_available,
    verify_face,
)


class PersonalLibraryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.images, cls.targets = load_face_data(download_if_missing=False)

    def _photos(self, identity, start=0, count=6):
        indices = np.flatnonzero(self.targets == identity)
        return [self.images[i] for i in indices[start:start + count]]

    def _paths(self, directory):
        return Path(directory) / "profiles.json", Path(directory) / "templates.npz"

    @unittest.skipUnless(sface_available(), "SFace/YuNet 模型文件不完整")
    def test_sface_library_roundtrip_and_cross_calibration(self):
        with tempfile.TemporaryDirectory() as directory:
            index_path, template_path = self._paths(directory)
            first = enroll_person("本人", self._photos(0), feature_mode="sface",
                                  index_path=index_path, template_path=template_path)
            self.assertGreaterEqual(first["n_photos"], 4)
            self.assertIn("SFace", first["feature"])
            self.assertEqual(library_feature_mode(index_path), "sface")
            self.assertGreaterEqual(first["threshold"], 0.36)

            own = verify_face(self.images[np.flatnonzero(self.targets == 0)[6]],
                              index_path=index_path, template_path=template_path)
            stranger = verify_face(self.images[np.flatnonzero(self.targets == 1)[6]],
                                   index_path=index_path, template_path=template_path)
            self.assertEqual(own["feature_mode"], "sface")
            self.assertEqual(own["name"], "本人")
            self.assertGreater(own["similarity"], stranger["similarity"])
            self.assertEqual(own["n_profiles"], 1)

            enroll_person("室友A", self._photos(1), feature_mode="sface",
                          index_path=index_path, template_path=template_path)
            profiles = load_profiles(index_path)
            self.assertEqual(len(profiles), 2)
            for profile in profiles.values():
                self.assertEqual(profile["calibration_source"], "own_gallery")
                self.assertIsNotNone(profile["negative_max"])

            again = verify_face(self.images[np.flatnonzero(self.targets == 1)[6]],
                                index_path=index_path, template_path=template_path)
            self.assertEqual(again["name"], "室友A")

            with self.assertRaises(ValueError):
                enroll_person("第三人", self._photos(2), feature_mode="hog",
                              index_path=index_path, template_path=template_path)

            delete_profile(again["profile_id"], index_path=index_path, template_path=template_path)
            index = load_index(index_path)
            self.assertEqual(len(index["profiles"]), 1)
            self.assertEqual(index["feature_mode"], "sface")

    def test_hog_library_mechanics_and_engine_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            index_path, template_path = self._paths(directory)
            profile = enroll_person("本人", self._photos(3), feature_mode="hog",
                                    index_path=index_path, template_path=template_path)
            self.assertEqual(library_feature_mode(index_path), "hog")
            self.assertIn("HOG", profile["feature"])

            result = verify_face(self.images[np.flatnonzero(self.targets == 3)[6]],
                                 index_path=index_path, template_path=template_path)
            self.assertEqual(result["feature_mode"], "hog")
            self.assertIn(result["name"], {"本人"})

            if sface_available():
                with self.assertRaises(ValueError):
                    enroll_person("室友B", self._photos(4), feature_mode="sface",
                                  index_path=index_path, template_path=template_path)

    def test_duplicate_name_and_min_photos(self):
        with tempfile.TemporaryDirectory() as directory:
            index_path, template_path = self._paths(directory)
            enroll_person("本人", self._photos(5), feature_mode="hog",
                          index_path=index_path, template_path=template_path)
            with self.assertRaises(ValueError):
                enroll_person("本人", self._photos(6), feature_mode="hog",
                              index_path=index_path, template_path=template_path)
            with self.assertRaises(ValueError):
                enroll_person("照片太少", self._photos(7, 0, 2), feature_mode="hog",
                              index_path=index_path, template_path=template_path)


if __name__ == "__main__":
    unittest.main()
