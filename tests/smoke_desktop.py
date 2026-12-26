"""桌面版页面冒烟检查：逐个身份库、逐个页面构建，确认不抛异常。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import desktop_app as da  # noqa: E402


def main() -> int:
    app = da.DoorApp()
    app.withdraw()
    try:
        for source in (da.SOURCE_PUBLIC, da.SOURCE_PERSONAL):
            app.source_var.set(source)
            app._on_source_change()
            app.update_idletasks()
            for page in app.pages_for(source):
                app.page_var.set(page)
                app.render_page()
                app.update_idletasks()
                # 页面异常会被 render_page 捕获并以“页面加载出错”标签显示
                for child in app.body.winfo_children():
                    try:
                        text = child.cget("text")
                    except Exception:
                        text = ""
                    if isinstance(text, str) and "页面加载出错" in text:
                        print(f"FAILED: {source} / {page}: {text}")
                        return 1
        print("DESKTOP_SMOKE_OK")
        return 0
    finally:
        app.destroy()


if __name__ == "__main__":
    raise SystemExit(main())