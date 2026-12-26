"""桌面版纯函数与页面配置回归测试（不创建窗口）。"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import desktop_app as da  # noqa: E402


class DesktopHelpersTest(unittest.TestCase):
    def test_uid_and_pct_formatting(self):
        self.assertEqual(da.uid(None), "—")
        self.assertEqual(da.uid(0.34567), "0.346")
        self.assertEqual(da.pct(0.5), "50.0%")
        self.assertEqual(da.pct(None), "—")

    def test_default_model_key_in_available_models(self):
        self.assertIn(da.default_model_key(), da.MODEL_KEYS)
        self.assertIn("hog_logistic", da.MODEL_KEYS)

    def test_pages_for_both_sources(self):
        public_pages = da.DoorApp.pages_for(da.SOURCE_PUBLIC)
        personal_pages = da.DoorApp.pages_for(da.SOURCE_PERSONAL)
        self.assertEqual(len(public_pages), 5)
        self.assertEqual(len(personal_pages), 5)
        self.assertEqual(public_pages[0], da.PAGE_HOME)
        self.assertEqual(personal_pages[0], da.PAGE_HOME)
        for page in ("识别记录", "系统说明"):
            self.assertIn(page, public_pages)
            self.assertIn(page, personal_pages)
        for page in ("公开数据住户登记", "模型对比"):
            self.assertIn(page, public_pages)
        for page in ("自建人脸库", "阈值与统计"):
            self.assertIn(page, personal_pages)

    def test_about_text_states_boundaries(self):
        self.assertIn("活体检测", da.ABOUT_TEXT)
        self.assertIn("不保存原始照片", da.ABOUT_TEXT)
        self.assertIn("自建人脸库", da.ABOUT_TEXT)
        self.assertIn("公开数据实验库", da.ABOUT_TEXT)


if __name__ == "__main__":
    unittest.main()