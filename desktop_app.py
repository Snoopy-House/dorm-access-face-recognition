"""基于人脸识别的模拟宿舍门禁系统 —— 独立桌面版（Tkinter）。

不依赖浏览器或 Streamlit，双击“启动门禁系统.bat”即可打开本机窗口程序。
同一套界面通过左侧“身份库”切换：
1. 公开数据实验库：Olivetti 公开人脸 + 四组课程实验模型；
2. 自建人脸库：只使用本人/已授权室友上传的照片训练个人模板。
后端逻辑全部复用 src/ 下的同一套模块。
"""
import ctypes
import json
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageTk

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter import font as tkfont

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import DEFAULT_MODEL_FILE, MODEL_NAMES, RESULT_DIR  # noqa: E402
from src.data import load_face_data, make_split  # noqa: E402
from src.engine import recognize_one  # noqa: E402
from src.face import decode_image, detect_single_face  # noqa: E402
from src.personal import (  # noqa: E402
    FEATURE_MODES,
    MIN_PHOTOS,
    RECOMMENDED_PHOTOS,
    default_feature_mode,
    delete_profile,
    enroll_person,
    library_feature_mode,
    load_profiles,
    sface_available,
    update_profile_threshold,
    verify_face,
)
from src.registration import (  # noqa: E402
    active_model_path,
    load_active_sklearn_bundle,
    register_dataset_identity,
)
from src.storage import append_access_log, load_registry, read_access_logs  # noqa: E402

SOURCE_PUBLIC = "公开数据实验库"
SOURCE_PERSONAL = "自建人脸库"
PAGE_HOME = "门禁识别"
PAGE_PERSONAL_DB = "自建人脸库"
PAGE_STATS = "阈值与统计"

MODEL_KEYS = ["pca_knn", "pca_svm", "hog_logistic"]
if (ROOT_DIR / "models" / "small_cnn.pt").exists():
    MODEL_KEYS.append("small_cnn")

CALIBRATION_LABELS = {
    "own_gallery": "多人交叉标定",
    "self_only": "仅本人留出（保守）",
}

ENGINE_SHORT = {
    "sface": "SFace 预训练嵌入",
    "hog": "HOG＋LBP 手工特征",
}

BG = "#f2f4f7"
CARD_BG = "#ffffff"
TEXT = "#101828"
MUTED = "#667085"
GREEN_BG, GREEN_FG = "#dcfce7", "#166534"
RED_BG, RED_FG = "#fee4e2", "#b42318"
AMBER_BG, AMBER_FG = "#fef3c7", "#92400e"
BLUE_BG, BLUE_FG = "#e0f2fe", "#075985"

ABOUT_TEXT = """两种身份库，同一套门禁流程

1. 公开数据实验库
   训练数据：Olivetti Faces 公开学术人脸（AT&T Database of Faces，AT&T Laboratories Cambridge，1992–1994），40 人×10 张 64×64 灰度图，仅用于课程教学与模型对比，35 个虚构模拟住户。
   识别方式：四组课程实验模型（PCA+KNN、PCA+SVM、HOG+逻辑回归、CNN）。
   适用场景：复现实验、模型对比、课程答辩。
   使用要求：按来源页要求注明 AT&T Laboratories Cambridge 出处；详见 docs/数据来源与授权说明.md。

2. 自建人脸库
   训练数据：仅本人/已授权室友上传的照片。
   识别方式：SFace 预训练嵌入（默认）或 HOG＋LBP 个人模板 + 余弦相似度 + 阈值。
   适用场景：用自己真实照片演示门禁。

公开实验库处理链路
   输入图像 → 灰度化/人脸检测 → HOG 或 PCA 特征 → 已训练分类器 → 与类别中心计算余弦相似度 → 阈值判断 → 允许/拒绝进入 → 追加文本日志。

自建库处理链路（SFace 模式）
   多张本人照片 → YuNet 检测最大人脸 → SFace 对齐裁剪为 112×112 → 128 维嵌入 → 个人模板中心 → 本人留出与其他人照片标定阈值 → 识别时取最相似模板 → 允许/拒绝进入。

自建库处理链路（HOG 模式）
   多张本人照片 → 逐张 Haar 人脸检测 → CLAHE 光照归一 → HOG＋分块 LBP 特征 → 个人模板中心 → 标定阈值 → 识别。

识别引擎必须二选一
   SFace 模式使用 OpenCV Zoo 的本地预训练权重（YuNet + SFace），跨光线/姿态更稳；
   HOG 模式不加载任何预训练权重，适合“完全零外部权重”的要求，但拒识稳定性较弱。
   同一个库不能混用两种特征，换引擎要先删除全部模板。

隐私与用途
   公开实验库使用 Olivetti Faces（AT&T Laboratories Cambridge）公开学术研究数据，仅用于课程非商业教学，界面住户名均为虚构，不代表数据人物真实身份。
   自建库照片只在本机内存中处理，磁盘只保存数值特征与模板，不保存原始照片；删除模板即删除对应特征。
   上传他人照片必须取得本人明确同意。

边界
   本系统没有活体检测，不能抵御照片翻拍、视频回放或面具攻击；
   SFace 模式对跨姿态/光线更稳，但仍不是安防级人脸识别；HOG 模式稳定性更弱。
   阈值与误放行率是本地实验估计，不是安全认证结论，不能用于真实宿舍安防或身份核验。
   本系统仅作软件模拟，不连接真实门锁。
"""


def enable_dpi_awareness() -> None:
    """Windows 高分屏下让 Tk 使用物理像素，字体与图片更清晰。"""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def default_model_key() -> str:
    if DEFAULT_MODEL_FILE.exists():
        try:
            key = json.loads(DEFAULT_MODEL_FILE.read_text(encoding="utf-8"))["model_key"]
            if key in MODEL_KEYS:
                return key
        except (json.JSONDecodeError, KeyError, OSError):
            pass
    return "pca_svm"


def uid(value) -> str:
    """显示用：None → —，浮点保留 3 位。"""
    if value is None:
        return "—"
    try:
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return str(value)


def pct(value) -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value):.1%}"
    except (TypeError, ValueError):
        return str(value)


def gray64_to_photo(gray: np.ndarray, size: int = 160) -> ImageTk.PhotoImage:
    array = np.asarray(gray, dtype=np.float32)
    if array.size == 0:
        array = np.zeros((64, 64), dtype=np.float32)
    if array.max() <= 1.0:
        array = array * 255.0
    image = Image.fromarray(np.clip(array, 0, 255).astype(np.uint8), mode="L")
    image = image.resize((size, size), Image.NEAREST)
    return ImageTk.PhotoImage(image)


class ScrollableFrame(ttk.Frame):
    """带垂直滚动条的页面容器。"""

    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)
        self.canvas = tk.Canvas(self, highlightthickness=0, background=BG)
        self.vbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.vbar.set)
        self.vbar.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.inner = ttk.Frame(self.canvas, style="TFrame")
        self.window_id = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.inner.bind(
            "<Configure>",
            lambda _event: self.canvas.configure(scrollregion=self.canvas.bbox("all")),
        )
        self.canvas.bind(
            "<Configure>",
            lambda event: self.canvas.itemconfigure(self.window_id, width=event.width),
        )
        self.canvas.bind("<Enter>", self._bind_wheel)
        self.canvas.bind("<Leave>", self._unbind_wheel)

    def _bind_wheel(self, _event=None):
        self.canvas.bind_all("<MouseWheel>", self._on_wheel)

    def _unbind_wheel(self, _event=None):
        self.canvas.unbind_all("<MouseWheel>")

    def _on_wheel(self, event):
        try:
            self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        except tk.TclError:
            pass


class DoorApp(tk.Tk):
    def __init__(self):
        enable_dpi_awareness()
        super().__init__()
        self.title("基于人脸识别的模拟宿舍门禁系统")
        self.geometry("1360x840")
        self.minsize(1120, 700)
        self.configure(background=BG)

        self.ui_font = self._pick_font()
        self._configure_style()

        self._face_cache = None
        self._bundles = {}
        self._photos = []
        self._public_upload = None
        self._personal_upload = None
        self._enroll_valid = []
        self._enroll_total = 0
        self._enroll_engine = None

        try:
            profiles = load_profiles()
        except Exception:
            profiles = {}
        self.source_var = tk.StringVar(value=SOURCE_PERSONAL if profiles else SOURCE_PUBLIC)
        self.page_var = tk.StringVar(value=PAGE_HOME)
        self.model_var = tk.StringVar(value=default_model_key())

        self._build_layout()
        self._rebuild_page_buttons()
        self._sync_source_widgets()
        self.render_page()

        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------------------------------------------------------ 基础设置
    def _pick_font(self) -> str:
        families = set(tkfont.families())
        for candidate in ("Microsoft YaHei UI", "Microsoft YaHei", "微软雅黑", "SimHei", "SimSun"):
            if candidate in families:
                return candidate
        return "TkDefaultFont"

    def _configure_style(self):
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        font = self.ui_font
        style.configure(".", font=(font, 10))
        style.configure("TFrame", background=BG)
        style.configure("Card.TFrame", background=CARD_BG)
        style.configure("TLabel", background=BG, foreground=TEXT)
        style.configure("Muted.TLabel", background=BG, foreground=MUTED)
        style.configure("TButton", font=(font, 10), padding=(10, 5))
        style.configure("Accent.TButton", font=(font, 10, "bold"), padding=(12, 6))
        style.configure("TLabelframe", background=BG)
        style.configure("TLabelframe.Label", background=BG, foreground="#344054", font=(font, 10, "bold"))
        style.configure("Treeview", rowheight=28, font=(font, -14), fieldbackground=CARD_BG)
        style.configure("Treeview.Heading", font=(font, -14, "bold"))
        style.configure("TNotebook", background=BG)
        style.configure("TNotebook.Tab", font=(font, 10), padding=(12, 6))
        style.configure("TCheckbutton", background=BG, font=(font, 10))
        style.configure("TRadiobutton", background=BG, font=(font, 10))
        style.configure("TEntry", font=(font, 10))

    def _build_layout(self):
        self.sidebar = tk.Frame(self, width=236, bg=CARD_BG, highlightthickness=0)
        self.sidebar.pack(side="left", fill="y")
        self.sidebar.pack_propagate(False)

        tk.Label(self.sidebar, text="模拟宿舍门禁", bg=CARD_BG, fg=TEXT, font=(self.ui_font, 15, "bold")).pack(anchor="w", padx=16, pady=(18, 0))
        tk.Label(self.sidebar, text="人工智能导论大作业", bg=CARD_BG, fg=MUTED, font=(self.ui_font, 9)).pack(anchor="w", padx=16, pady=(2, 10))
        ttk.Separator(self.sidebar, orient="horizontal").pack(fill="x", padx=12, pady=6)

        tk.Label(self.sidebar, text="身份库（数据来源）", bg=CARD_BG, fg="#344054", font=(self.ui_font, 9, "bold")).pack(anchor="w", padx=16, pady=(4, 2))
        for text in (SOURCE_PUBLIC, SOURCE_PERSONAL):
            tk.Radiobutton(
                self.sidebar, text=text, variable=self.source_var, value=text,
                command=self._on_source_change, bg=CARD_BG, activebackground=CARD_BG,
                anchor="w", font=(self.ui_font, 10), highlightthickness=0, cursor="hand2",
            ).pack(fill="x", padx=10, pady=1)

        self.model_frame = tk.Frame(self.sidebar, bg=CARD_BG)
        tk.Label(self.model_frame, text="当前识别模型", bg=CARD_BG, fg="#344054", font=(self.ui_font, 9, "bold")).pack(anchor="w", padx=6, pady=(6, 2))
        self.model_combo = ttk.Combobox(
            self.model_frame, state="readonly",
            values=[MODEL_NAMES[key] for key in MODEL_KEYS],
            font=(self.ui_font, 9),
        )
        self.model_combo.set(MODEL_NAMES.get(self.model_var.get(), ""))
        self.model_combo.bind("<<ComboboxSelected>>", self._on_model_change)
        self.model_combo.pack(fill="x", padx=6)

        self._pages_separator = ttk.Separator(self.sidebar, orient="horizontal")
        self._pages_separator.pack(fill="x", padx=12, pady=8)
        tk.Label(self.sidebar, text="页面", bg=CARD_BG, fg="#344054", font=(self.ui_font, 9, "bold")).pack(anchor="w", padx=16, pady=(2, 2))
        self.page_frame = tk.Frame(self.sidebar, bg=CARD_BG)
        self.page_frame.pack(fill="x", padx=4)

        ttk.Separator(self.sidebar, orient="horizontal").pack(fill="x", padx=12, pady=10)
        self.status_label_1 = tk.Label(self.sidebar, text="", bg=CARD_BG, fg=TEXT, font=(self.ui_font, 10, "bold"), justify="left", wraplength=205, anchor="w")
        self.status_label_1.pack(anchor="w", padx=16, pady=(0, 2))
        self.status_label_2 = tk.Label(self.sidebar, text="", bg=CARD_BG, fg=MUTED, font=(self.ui_font, 9), justify="left", wraplength=205, anchor="w")
        self.status_label_2.pack(anchor="w", padx=16)
        tk.Label(self.sidebar, text="本地桌面版 · 不联网\n不连接真实门锁", bg=CARD_BG, fg=MUTED, font=(self.ui_font, 8), justify="left").pack(side="bottom", anchor="w", padx=16, pady=12)

        self.scroll = ScrollableFrame(self)
        self.scroll.pack(side="left", fill="both", expand=True)
        self.body = self.scroll.inner

    # ------------------------------------------------------------------ 数据与缓存
    def get_face_data(self):
        if self._face_cache is None:
            images, targets = load_face_data(download_if_missing=False)
            self._face_cache = (images, targets, make_split(images, targets))
        return self._face_cache

    def get_bundle(self, model_key: str):
        try:
            path = active_model_path(model_key)
            stamp = path.stat().st_mtime
            cached = self._bundles.get(model_key)
            if cached and cached[0] == stamp:
                return cached[1]
            if model_key == "small_cnn":
                from src.cnn import load_cnn_bundle
                bundle = load_cnn_bundle(path)
            else:
                bundle = load_active_sklearn_bundle(model_key)
            self._bundles[model_key] = (stamp, bundle)
            return bundle
        except (FileNotFoundError, ModuleNotFoundError, KeyError, ValueError):
            return None

    # ------------------------------------------------------------------ 侧边栏逻辑
    @staticmethod
    def pages_for(source: str):
        if source == SOURCE_PUBLIC:
            return ["门禁识别", "公开数据住户登记", "识别记录", "模型对比", "系统说明"]
        return ["门禁识别", "自建人脸库", "识别记录", "阈值与统计", "系统说明"]

    def _rebuild_page_buttons(self):
        for child in self.page_frame.winfo_children():
            child.destroy()
        pages = self.pages_for(self.source_var.get())
        if self.page_var.get() not in pages:
            self.page_var.set(pages[0])
        for page in pages:
            tk.Radiobutton(
                self.page_frame, text=page, variable=self.page_var, value=page,
                command=self._on_page_change, bg=CARD_BG, activebackground=CARD_BG,
                anchor="w", font=(self.ui_font, 10), highlightthickness=0, cursor="hand2",
            ).pack(fill="x", padx=8, pady=1)

    def _sync_source_widgets(self):
        if self.source_var.get() == SOURCE_PUBLIC:
            self.model_frame.pack(fill="x", padx=10, pady=(6, 0), before=self._pages_separator)
        else:
            self.model_frame.pack_forget()

    def _on_source_change(self):
        self.page_var.set(PAGE_HOME)
        self._rebuild_page_buttons()
        self._sync_source_widgets()
        self.render_page()

    def _on_page_change(self):
        self.render_page()

    def _on_model_change(self, _event=None):
        display = self.model_combo.get()
        for key, name in MODEL_NAMES.items():
            if name == display:
                self.model_var.set(key)
                break
        self.render_page()

    def _refresh_status(self):
        if self.source_var.get() == SOURCE_PUBLIC:
            bundle = self.get_bundle(self.model_var.get())
            if bundle is None:
                self.status_label_1.config(text="公开数据实验模型未就绪")
                self.status_label_2.config(text="请先运行 train.py")
            else:
                path = active_model_path(self.model_var.get())
                suffix = "（登记后重训）" if path.name.startswith("current_") else "（基线模型）"
                self.status_label_1.config(text=f"已登记类别：{len(bundle['classes'])}")
                self.status_label_2.config(text=f"当前拒识阈值：{bundle['threshold']:.3f}\n{suffix}")
        else:
            profiles = load_profiles()
            self.status_label_1.config(text=f"自建库人数：{len(profiles)}")
            if profiles:
                mode = library_feature_mode()
                self.status_label_2.config(text="识别引擎：" + ENGINE_SHORT.get(mode, mode))
            else:
                self.status_label_2.config(text="待选引擎：" + ENGINE_SHORT.get(default_feature_mode(), default_feature_mode()))

    # ------------------------------------------------------------------ 页面渲染
    def _clear_body(self):
        for child in self.body.winfo_children():
            child.destroy()
        self._photos = []
        self._public_upload = None
        self._personal_upload = None
        self._enroll_valid = []
        self._enroll_total = 0
        self._enroll_engine = None
        self._public_result_holder = None
        self._personal_result_holder = None
        self.scroll.canvas.yview_moveto(0)

    def render_page(self):
        self._clear_body()
        source = self.source_var.get()
        page = self.page_var.get()
        try:
            if source == SOURCE_PUBLIC:
                if page == "门禁识别":
                    self._build_public_recognition()
                elif page == "公开数据住户登记":
                    self._build_registration()
                elif page == "识别记录":
                    self._build_logs()
                elif page == "模型对比":
                    self._build_experiments()
                else:
                    self._build_about()
            else:
                if page == "门禁识别":
                    self._build_personal_recognition()
                elif page == "自建人脸库":
                    self._build_personal_database()
                elif page == "识别记录":
                    self._build_logs()
                elif page == "阈值与统计":
                    self._build_personal_stats()
                else:
                    self._build_about()
        except Exception as exc:  # 页面异常不崩溃，显示错误详情
            traceback.print_exc()
            ttk.Label(self.body, text=f"页面加载出错：{exc}", foreground=RED_FG).pack(anchor="w", padx=24, pady=24)
        self._refresh_status()

    def _page_title(self, title: str, subtitle: str = ""):
        header = ttk.Frame(self.body)
        header.pack(fill="x", padx=24, pady=(20, 6))
        ttk.Label(header, text=title, font=(self.ui_font, 18, "bold"), foreground=TEXT).pack(anchor="w")
        if subtitle:
            ttk.Label(header, text=subtitle, style="Muted.TLabel", wraplength=900, justify="left").pack(anchor="w", pady=(4, 0))
        return header

    def _banner(self, parent, text: str, kind: str = "green"):
        colors = {
            "green": (GREEN_BG, GREEN_FG),
            "red": (RED_BG, RED_FG),
            "amber": (AMBER_BG, AMBER_FG),
            "blue": (BLUE_BG, BLUE_FG),
        }
        bg, fg = colors[kind]
        label = tk.Label(parent, text=text, bg=bg, fg=fg, font=(self.ui_font, 13, "bold"), anchor="w", justify="left", padx=14, pady=10, wraplength=880)
        label.pack(fill="x", pady=(6, 6))
        return label

    def _metric_row(self, parent, items):
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=4)
        for idx, (label, value) in enumerate(items):
            row.columnconfigure(idx, weight=1)
            card = tk.Frame(row, bg=CARD_BG, highlightbackground="#d0d5dd", highlightthickness=1)
            card.grid(row=0, column=idx, padx=4, sticky="nsew")
            tk.Label(card, text=label, bg=CARD_BG, fg=MUTED, font=(self.ui_font, 9)).pack(anchor="w", padx=12, pady=(8, 0))
            tk.Label(card, text=str(value), bg=CARD_BG, fg=TEXT, font=(self.ui_font, 14, "bold")).pack(anchor="w", padx=12, pady=(0, 10))
        return row

    def _make_table(self, parent, columns, height=12, stretch=True):
        frame = ttk.Frame(parent)
        frame.pack(fill="both", expand=True)
        keys = [col[0] for col in columns]
        tree = ttk.Treeview(frame, columns=keys, show="headings", height=height)
        for key, title, width, anchor in columns:
            tree.heading(key, text=title)
            tree.column(key, width=width, minwidth=width, anchor=anchor, stretch=stretch)
        ybar = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        xbar = ttk.Scrollbar(frame, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=ybar.set, xscrollcommand=xbar.set)
        tree.grid(row=0, column=0, sticky="nsew")
        ybar.grid(row=0, column=1, sticky="ns")
        xbar.grid(row=1, column=0, sticky="ew")
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        return tree

    def _image_label(self, parent, pil_image, max_w, max_h):
        image = pil_image.copy()
        image.thumbnail((max_w, max_h), Image.LANCZOS)
        photo = ImageTk.PhotoImage(image)
        self._photos.append(photo)
        label = tk.Label(parent, image=photo, bg=BG, bd=0)
        label.image = photo
        return label

    def _show_pil_file(self, parent, path: Path, max_w, max_h):
        if not path.exists():
            ttk.Label(parent, text=f"缺少图片：{path.name}").pack(anchor="w")
            return
        with Image.open(path) as opened:
            image = opened.convert("RGB")
        label = self._image_label(parent, image, max_w, max_h)
        label.pack(anchor="w", pady=4)

    # ------------------------------------------------------------------ 公开库：门禁识别
    def _build_public_recognition(self):
        self._page_title("门禁识别", "输入公开数据测试样本，或上传/拍摄一张已获得授权的人脸照片。系统仅作软件模拟，不连接真实门锁。")
        model_key = self.model_var.get()
        bundle = self.get_bundle(model_key)
        if bundle is None:
            self._banner(self.body, "公开数据实验模型尚未准备好，请先运行：python train.py --with-cnn", "red")
            return

        notebook = ttk.Notebook(self.body)
        notebook.pack(fill="x", padx=24, pady=(4, 6))
        tab_demo = ttk.Frame(notebook, padding=12)
        tab_upload = ttk.Frame(notebook, padding=12)
        notebook.add(tab_demo, text="公开数据测试样本")
        notebook.add(tab_upload, text="上传照片 / 摄像头")

        result_holder = ttk.Frame(self.body)
        result_holder.pack(fill="x", padx=24, pady=(6, 24))
        self._public_result_holder = result_holder

        # ---- 公开样本
        images, targets, split = self.get_face_data()
        group_var = tk.StringVar(value="已登记住户测试集")
        row = ttk.Frame(tab_demo)
        row.pack(fill="x", pady=(0, 6))
        ttk.Label(row, text="样本类型：").pack(side="left")
        for text in ("已登记住户测试集", "原陌生人测试身份"):
            ttk.Radiobutton(row, text=text, variable=group_var, value=text,
                            command=lambda: refresh_samples()).pack(side="left", padx=6)
        combo_row = ttk.Frame(tab_demo)
        combo_row.pack(fill="x", pady=4)
        ttk.Label(combo_row, text="选择测试图片：").pack(side="left")
        sample_combo = ttk.Combobox(combo_row, state="readonly", width=44)
        sample_combo.pack(side="left", padx=6)
        preview_frame = ttk.Frame(tab_demo)
        preview_frame.pack(anchor="w", pady=6)
        state = {"indices": []}

        def draw_preview():
            for child in preview_frame.winfo_children():
                child.destroy()
            if not state["indices"] or sample_combo.current() < 0:
                return
            idx = state["indices"][sample_combo.current()]
            photo = gray64_to_photo(images[idx], 160)
            self._photos.append(photo)
            tk.Label(preview_frame, image=photo, bg=BG).pack(side="left")
            ttk.Label(preview_frame, text="64×64 灰度人脸\n（公开研究数据）", style="Muted.TLabel", justify="left").pack(side="left", padx=12, anchor="n")

        def run_sample():
            if not state["indices"] or sample_combo.current() < 0:
                return
            idx = state["indices"][sample_combo.current()]
            self._run_public_recognition(images[idx], "公开数据演示", result_holder, model_key)

        def refresh_samples():
            group = group_var.get()
            indices = list(split.test_indices if group == "已登记住户测试集" else split.unknown_test_indices)
            state["indices"] = indices
            sample_combo["values"] = [f"样本 {i}｜公开数据编号 {int(targets[i])}" for i in indices]
            if indices:
                sample_combo.current(0)
            draw_preview()

        sample_combo.bind("<<ComboboxSelected>>", lambda _e: draw_preview())
        refresh_samples()
        ttk.Button(tab_demo, text="执行识别", style="Accent.TButton", command=run_sample).pack(anchor="w", pady=(4, 0))

        # ---- 上传/摄像头
        upload_row = ttk.Frame(tab_upload)
        upload_row.pack(fill="x", pady=(0, 6))
        upload_info = ttk.Label(tab_upload, text="尚未选择图片。", style="Muted.TLabel")
        upload_preview = ttk.Frame(tab_upload)
        upload_preview.pack(anchor="w", pady=4)

        def show_upload():
            for child in upload_preview.winfo_children():
                child.destroy()
            data = self._public_upload
            if data is None:
                return
            status = data["status"]
            annotated = data["annotated"]
            photo = self._image_label(upload_preview, Image.fromarray(annotated), 360, 360)
            photo.pack(side="left", anchor="n")
            if status == "ok":
                face_photo = gray64_to_photo(data["face"], 160)
                self._photos.append(face_photo)
                tk.Label(upload_preview, image=face_photo, bg=BG).pack(side="left", anchor="n", padx=14)
                ttk.Label(upload_preview, text="送入模型的\n64×64 灰度人脸", style="Muted.TLabel", justify="left").pack(side="left", anchor="n")
                upload_info.config(text="检测到单人正脸，可执行识别。")
            elif status == "no_face":
                upload_info.config(text="未检测到人脸，请使用光线充足、正脸清晰的照片。")
            else:
                upload_info.config(text="检测到多张人脸。门禁一次只允许一名访客，请改用单人照片。")

        def load_bgr(bgr):
            face, annotated, status = detect_single_face(bgr)
            self._public_upload = {"bgr": bgr, "face": face, "annotated": annotated, "status": status}
            self._photos = [p for p in self._photos]
            show_upload()

        def pick_file():
            path = filedialog.askopenfilename(title="选择 JPG/PNG 照片", filetypes=[("图片文件", "*.jpg *.jpeg *.png *.JPG *.JPEG *.PNG")])
            if not path:
                return
            try:
                load_bgr(decode_image(Path(path).read_bytes()))
            except ValueError as exc:
                messagebox.showerror("无法读取图片", str(exc))

        def take_photo():
            bgr = capture_from_camera(self)
            if bgr is not None:
                load_bgr(bgr)

        def run_upload():
            data = self._public_upload
            if data is None:
                messagebox.showwarning("还没有照片", "请先选择照片或拍摄一张人脸照片。")
                return
            if data["status"] != "ok":
                messagebox.showwarning("无法识别", "照片中没有唯一的单人正脸，请更换照片。")
                return
            self._run_public_recognition(data["face"], "上传/摄像头", result_holder, model_key)

        ttk.Button(upload_row, text="选择照片...", command=pick_file).pack(side="left")
        ttk.Button(upload_row, text="用摄像头拍摄", command=take_photo).pack(side="left", padx=6)
        upload_info.pack(anchor="w")
        ttk.Button(tab_upload, text="执行识别", style="Accent.TButton", command=run_upload).pack(anchor="w", pady=(6, 0))

    def _run_public_recognition(self, face64, source_text, holder, model_key):
        bundle = self.get_bundle(model_key)
        if bundle is None:
            messagebox.showerror("模型未就绪", "公开数据实验模型尚未准备好。")
            return
        start = time.perf_counter()
        result = recognize_one(bundle, face64)
        elapsed = (time.perf_counter() - start) * 1000
        registry = load_registry(prefer_current=True)
        resident = registry["residents"].get(str(result["label"]), {}).get("display_name", "未登记身份")
        append_access_log({
            "source": source_text,
            "model": MODEL_NAMES[model_key],
            "decision": "允许进入" if result["accepted"] else "拒绝进入",
            "resident": resident if result["accepted"] else "",
            "predicted_label": result["label"],
            "similarity": round(result["similarity"], 6),
            "threshold": round(result["threshold"], 6),
            "confidence": round(result["confidence"], 6),
            "inference_ms": round(elapsed, 3),
        })
        for child in holder.winfo_children():
            child.destroy()
        if result["accepted"]:
            self._banner(holder, f"允许进入：{resident}", "green")
        else:
            self._banner(holder, "拒绝进入：相似度低于当前模型的拒识阈值", "red")
        self._metric_row(holder, [
            ("预测类别编号", result["label"]),
            ("类别置信度", f"{result['confidence']:.3f}"),
            ("余弦相似度", f"{result['similarity']:.3f}"),
            ("拒识阈值", f"{result['threshold']:.3f}"),
        ])
        ttk.Label(holder, text=f"本次单张识别耗时：{elapsed:.2f} ms（含界面调用开销）", style="Muted.TLabel").pack(anchor="w", pady=(2, 0))

    # ------------------------------------------------------------------ 公开库：住户登记
    def _build_registration(self):
        self._page_title("公开数据住户登记", "从预留的公开数据陌生人身份中选择一人，指定虚构显示名。登记后系统会加入其训练图像、重新拟合当前模型并更新类别中心。")
        model_key = self.model_var.get()
        if model_key == "small_cnn":
            self._banner(self.body, "CNN 模型不参与在线增量登记，请在左侧切换到一个传统机器学习模型。", "blue")
            return
        images, targets, split = self.get_face_data()
        registry = load_registry(prefer_current=True)
        registered = {int(value["dataset_target"]) for value in registry["residents"].values()}
        candidates = [int(i) for i in split.unknown_test_identities if int(i) not in registered]

        container = ttk.Frame(self.body)
        container.pack(fill="both", expand=True, padx=24, pady=(4, 20))
        left = ttk.Frame(container)
        left.pack(side="left", fill="both", expand=True, padx=(0, 14))
        right = ttk.Frame(container)
        right.pack(side="left", fill="both", expand=True)

        ttk.Label(left, text="当前名册", font=(self.ui_font, 11, "bold")).pack(anchor="w", pady=(0, 4))
        roster = self._make_table(left, [
            ("id", "类别编号", 90, "center"),
            ("name", "显示名（虚构）", 220, "w"),
        ], height=18)
        for key, value in sorted(registry["residents"].items(), key=lambda item: int(item[0])):
            roster.insert("", "end", values=(int(key), value["display_name"]))

        ttk.Label(right, text="登记新住户", font=(self.ui_font, 11, "bold")).pack(anchor="w", pady=(0, 4))
        if not candidates:
            ttk.Label(right, text="三个预留的模拟访客均已完成登记。").pack(anchor="w")
            return
        ttk.Label(right, text="待登记公开数据身份").pack(anchor="w")
        cand_combo = ttk.Combobox(right, state="readonly", values=[f"公开数据编号 {i}" for i in candidates], width=30)
        cand_combo.current(0)
        cand_combo.pack(anchor="w", pady=(2, 8))
        thumbs = ttk.Frame(right)
        thumbs.pack(anchor="w")
        name_entry = ttk.Entry(right, width=32)
        name_entry.insert(0, f"新模拟住户 {len(candidates)}")

        def draw_thumbs():
            for child in thumbs.winfo_children():
                child.destroy()
            identity = candidates[cand_combo.current()]
            indices = np.flatnonzero(targets == identity)[:4]
            for rank, idx in enumerate(indices):
                photo = gray64_to_photo(images[idx], 104)
                self._photos.append(photo)
                cell = ttk.Frame(thumbs)
                cell.pack(side="left", padx=(0, 8))
                tk.Label(cell, image=photo, bg=BG).pack()
                ttk.Label(cell, text=f"登记素材 {rank + 1}", style="Muted.TLabel").pack()

        cand_combo.bind("<<ComboboxSelected>>", lambda _e: draw_thumbs())
        draw_thumbs()

        ttk.Label(right, text="虚构显示名").pack(anchor="w", pady=(10, 2))
        name_entry.pack(anchor="w", pady=(0, 4))
        ttk.Label(right, text="登记后：6 张用于训练、2 张用于验证；独立陌生人验证身份仍不参与训练。", style="Muted.TLabel", wraplength=420, justify="left").pack(anchor="w", pady=(0, 8))

        def do_register():
            name = name_entry.get().strip()
            if not name:
                messagebox.showerror("缺少显示名", "请先填写虚构显示名。")
                return
            identity = candidates[cand_combo.current()]
            try:
                self.config(cursor="watch")
                self.update_idletasks()
                new_bundle, _ = register_dataset_identity(model_key, identity, name)
            except (ValueError, FileNotFoundError) as exc:
                messagebox.showerror("登记失败", str(exc))
                return
            finally:
                self.config(cursor="")
            self._bundles.pop(model_key, None)
            messagebox.showinfo("登记完成", f"登记完成：{name}\n当前类别数 {len(new_bundle['classes'])}，新阈值 {new_bundle['threshold']:.3f}。")
            self.render_page()

        ttk.Button(right, text="登记并重新训练", style="Accent.TButton", command=do_register).pack(anchor="w")

    # ------------------------------------------------------------------ 识别记录（两种身份库共用）
    def _build_logs(self):
        self._page_title("识别记录", "仅追加时间、输入来源、模型、结果、显示名和数值指标，不保存人脸图片。")
        logs = read_access_logs()
        toolbar = ttk.Frame(self.body)
        toolbar.pack(fill="x", padx=24, pady=(4, 6))
        ttk.Label(toolbar, text="按结果筛选：").pack(side="left")
        filter_var = tk.StringVar(value="全部")
        filter_combo = ttk.Combobox(toolbar, state="readonly", width=10, values=["全部", "允许进入", "拒绝进入"], textvariable=filter_var)
        filter_combo.pack(side="left", padx=(0, 10))

        columns = [
            ("time", "时间", 148, "w"),
            ("source", "来源", 130, "w"),
            ("model", "模型", 230, "w"),
            ("decision", "结果", 74, "center"),
            ("resident", "显示名", 104, "w"),
            ("predicted_label", "预测编号/ID", 92, "center"),
            ("similarity", "相似度", 54, "e"),
            ("threshold", "阈值", 46, "e"),
            ("confidence", "置信度/余量", 90, "e"),
            ("inference_ms", "耗时ms", 64, "e"),
        ]
        holder = ttk.Frame(self.body)
        holder.pack(fill="both", expand=True, padx=24, pady=(0, 10))

        def filtered_frame():
            if logs.empty:
                return logs
            selected = filter_var.get()
            data = logs if selected == "全部" else logs[logs["decision"] == selected]
            return data.sort_values("time", ascending=False)

        def fill_table():
            for child in holder.winfo_children():
                child.destroy()
            data = filtered_frame()
            if data.empty:
                ttk.Label(holder, text="还没有识别记录。请先在“门禁识别”页面执行一次识别。", style="Muted.TLabel").pack(anchor="w")
                return
            tree = self._make_table(holder, columns, height=20)
            for _, row in data.iterrows():
                model_text = str(row.get("model", ""))
                resident_text = row.get("resident", "")
                resident_text = "" if pd.isna(resident_text) else str(resident_text)
                model_text = model_text if len(model_text) <= 15 else model_text[:14] + "…"
                resident_text = resident_text if len(resident_text) <= 9 else resident_text[:8] + "…"
                tree.insert("", "end", values=(
                    str(row.get("time", ""))[:19].replace("T", " "),
                    row.get("source", ""), model_text, row.get("decision", ""),
                    resident_text,
                    row.get("predicted_label", ""), uid(row.get("similarity")), uid(row.get("threshold")),
                    uid(row.get("confidence")), f"{float(row.get('inference_ms', 0)):.2f}" if pd.notna(row.get("inference_ms")) else "",
                ))

        def export_csv():
            data = filtered_frame()
            if data.empty:
                messagebox.showinfo("没有记录", "当前筛选结果为空，没有可导出的记录。")
                return
            path = filedialog.asksaveasfilename(title="导出识别记录", defaultextension=".csv", initialfile="门禁识别记录.csv", filetypes=[("CSV 文件", "*.csv")])
            if not path:
                return
            data.to_csv(path, index=False, encoding="utf-8-sig")
            messagebox.showinfo("导出完成", f"已导出 {len(data)} 条记录到：\n{path}")

        filter_combo.bind("<<ComboboxSelected>>", lambda _e: fill_table())
        ttk.Button(toolbar, text="刷新", command=fill_table).pack(side="left", padx=(0, 6))
        ttk.Button(toolbar, text="导出当前筛选结果 CSV", command=export_csv).pack(side="left")
        ttk.Label(self.body, text="日志仅包含文本和数值，不保存上传的人脸图像。自建人脸库的“置信度/余量”字段记录的是相似度余量。", style="Muted.TLabel").pack(anchor="w", padx=24)
        fill_table()

    # ------------------------------------------------------------------ 公开库：模型对比
    def _build_experiments(self):
        self._page_title("模型训练与对比实验", "以下数值来自本地真实训练后保存的 results/metrics.csv，不是写死的预期值。")
        metrics_path = RESULT_DIR / "metrics.csv"
        if not metrics_path.exists():
            self._banner(self.body, "尚未找到实验结果，请先运行 python train.py。", "red")
            return
        metrics = pd.read_csv(metrics_path)
        columns = [
            ("model_name", "模型", 160, "w"),
            ("closed_set_accuracy", "闭集准确率", 88, "e"),
            ("macro_f1", "宏F1", 56, "e"),
            ("open_set_accuracy", "开集门禁准确率", 112, "e"),
            ("false_accept_rate", "陌生人误放行率", 112, "e"),
            ("false_reject_rate", "住户拒识率", 84, "e"),
            ("wrong_identity_accept_rate", "错误身份放行率", 112, "e"),
            ("threshold", "阈值", 50, "e"),
            ("inference_ms_per_image", "批量均时ms/张", 112, "e"),
        ]
        holder = ttk.Frame(self.body)
        holder.pack(fill="x", padx=24, pady=(4, 4))
        tree = self._make_table(holder, columns, height=min(len(metrics) + 1, 8), stretch=False)
        for _, row in metrics.iterrows():
            values = [row.get("model_name", "")]
            for key in ("closed_set_accuracy", "macro_f1", "open_set_accuracy", "false_accept_rate",
                        "false_reject_rate", "wrong_identity_accept_rate", "threshold", "inference_ms_per_image"):
                try:
                    values.append(f"{float(row[key]):.4f}")
                except (KeyError, TypeError, ValueError):
                    values.append("—")
            tree.insert("", "end", values=values)

        ttk.Label(self.body, text="指标口径：闭集准确率只看已知身份分类；开集门禁准确率同时要求“住户身份正确且放行、陌生人被拒绝”。阈值由验证集选取，不由测试集反推。",
                  style="Muted.TLabel", wraplength=900, justify="left").pack(anchor="w", padx=24, pady=(0, 6))

        notebook = ttk.Notebook(self.body)
        notebook.pack(fill="both", expand=True, padx=24, pady=(4, 20))
        for title, filename in (("模型对比图", "model_comparison.png"), ("阈值曲线", "threshold_curves.png")):
            tab = ttk.Frame(notebook, padding=8)
            notebook.add(tab, text=title)
            self._show_pil_file(tab, RESULT_DIR / filename, 900, 520)

        fail_tab = ttk.Frame(notebook, padding=8)
        notebook.add(fail_tab, text="失败案例")
        failure_files = sorted(RESULT_DIR.glob("failures_*.png"))
        if not failure_files:
            ttk.Label(fail_tab, text="没有失败案例图。").pack(anchor="w")
        else:
            row = ttk.Frame(fail_tab)
            row.pack(fill="x", pady=(0, 4))
            ttk.Label(row, text="选择模型：").pack(side="left")
            combo = ttk.Combobox(row, state="readonly", width=30,
                                 values=[p.stem.replace("failures_", "") for p in failure_files])
            combo.current(0)
            combo.pack(side="left", padx=6)
            image_holder = ttk.Frame(fail_tab)
            image_holder.pack(anchor="w")

            def show_failure():
                for child in image_holder.winfo_children():
                    child.destroy()
                self._show_pil_file(image_holder, failure_files[combo.current()], 900, 520)

            combo.bind("<<ComboboxSelected>>", lambda _e: show_failure())
            show_failure()

    # ------------------------------------------------------------------ 系统说明
    def _build_about(self):
        self._page_title("系统说明与边界")
        text = tk.Text(self.body, wrap="word", font=(self.ui_font, 10), bg=CARD_BG, fg=TEXT,
                       relief="flat", padx=18, pady=14, height=30, highlightthickness=1, highlightbackground="#d0d5dd")
        text.pack(fill="both", expand=True, padx=24, pady=(4, 24))
        text.insert("1.0", ABOUT_TEXT)
        text.configure(state="disabled")

    # ------------------------------------------------------------------ 自建库：门禁识别
    def _build_personal_recognition(self):
        self._page_title("门禁识别", "用自建人脸库中的模板判断是否放行。照片只在本机内存中处理，不保存原图。")
        profiles = load_profiles()
        if not profiles:
            self._banner(self.body, "自建人脸库还是空的。请先到「自建人脸库」页面登记本人照片。", "amber")
            ttk.Button(self.body, text="去登记本人照片", style="Accent.TButton",
                       command=lambda: self._goto_page(PAGE_PERSONAL_DB)).pack(anchor="w", padx=24)
            return
        mode = library_feature_mode()
        ttk.Label(self.body, text="识别引擎：" + FEATURE_MODES.get(mode, mode)).pack(anchor="w", padx=24, pady=(0, 2))
        ttk.Label(self.body, text="已登记：" + "、".join(p["name"] for p in profiles.values()), style="Muted.TLabel").pack(anchor="w", padx=24)

        toolbar = ttk.Frame(self.body)
        toolbar.pack(fill="x", padx=24, pady=(10, 4))
        info_label = ttk.Label(self.body, text="尚未选择图片。", style="Muted.TLabel")
        preview = ttk.Frame(self.body)
        preview.pack(anchor="w", padx=24, pady=6)
        result_holder = ttk.Frame(self.body)
        result_holder.pack(fill="x", padx=24, pady=(6, 24))
        self._personal_result_holder = result_holder

        def show_preview():
            for child in preview.winfo_children():
                child.destroy()
            data = self._personal_upload
            if data is None:
                return
            status = data["status"]
            self._image_label(preview, Image.fromarray(data["annotated"]), 360, 360).pack(side="left", anchor="n")
            if status == "ok":
                face_photo = gray64_to_photo(data["face"], 160)
                self._photos.append(face_photo)
                tk.Label(preview, image=face_photo, bg=BG).pack(side="left", anchor="n", padx=14)
                caption = "送入 HOG 模板的\n64×64 灰度人脸" if mode == "hog" else "检测到的单人正脸\n（SFace 识别时按五官对齐）"
                ttk.Label(preview, text=caption, style="Muted.TLabel", justify="left").pack(side="left", anchor="n")
                info_label.config(text="检测到单人正脸，可执行识别。")
            elif status == "no_face":
                info_label.config(text="未检测到人脸，请使用光线充足、正脸清晰的照片。")
            else:
                info_label.config(text="检测到多张人脸。门禁一次只允许一人，请改用单人照片。")

        def load_bgr(bgr):
            face, annotated, status = detect_single_face(bgr)
            self._personal_upload = {"bgr": bgr, "face": face, "annotated": annotated, "status": status}
            show_preview()

        def pick_file():
            path = filedialog.askopenfilename(title="选择 JPG/PNG 照片", filetypes=[("图片文件", "*.jpg *.jpeg *.png *.JPG *.JPEG *.PNG")])
            if not path:
                return
            try:
                load_bgr(decode_image(Path(path).read_bytes()))
            except ValueError as exc:
                messagebox.showerror("无法读取图片", str(exc))

        def take_photo():
            bgr = capture_from_camera(self)
            if bgr is not None:
                load_bgr(bgr)

        def run_personal():
            data = self._personal_upload
            if data is None:
                messagebox.showwarning("还没有照片", "请先选择照片或拍摄一张人脸照片。")
                return
            if data["status"] != "ok":
                messagebox.showwarning("无法识别", "照片中没有唯一的单人正脸，请更换照片。")
                return
            start = time.perf_counter()
            try:
                result = verify_face(data["bgr"])
            except (ValueError, FileNotFoundError) as exc:
                messagebox.showerror("识别失败", str(exc))
                return
            elapsed = (time.perf_counter() - start) * 1000
            self._show_personal_result(result_holder, result, elapsed)
            append_access_log({
                "source": "本人照片/摄像头",
                "model": f"自建人脸库（{result['feature_label']}）",
                "decision": "允许进入" if result["accepted"] else "拒绝进入",
                "resident": result["name"] if result["accepted"] else "",
                "predicted_label": result["profile_id"],
                "similarity": result["similarity"],
                "threshold": result["threshold"],
                "confidence": result["margin"],
                "inference_ms": round(elapsed, 3),
            })

        ttk.Button(toolbar, text="选择照片...", command=pick_file).pack(side="left")
        ttk.Button(toolbar, text="用摄像头拍摄", command=take_photo).pack(side="left", padx=6)
        info_label.pack(anchor="w", padx=24)
        ttk.Button(self.body, text="执行识别", style="Accent.TButton", command=run_personal).pack(anchor="w", padx=24, pady=(4, 0))

    def _show_personal_result(self, holder, result, elapsed):
        for child in holder.winfo_children():
            child.destroy()
        if result["accepted"]:
            self._banner(holder, f"允许进入：{result['name']}", "green")
        else:
            self._banner(
                holder,
                f"拒绝进入：最相似的是「{result['name']}」，相似度 {result['similarity']:.3f} 低于其阈值 {result['threshold']:.3f}",
                "red",
            )
        self._metric_row(holder, [
            ("匹配对象", result["name"]),
            ("余弦相似度", f"{result['similarity']:.3f}"),
            ("该人阈值", f"{result['threshold']:.3f}"),
            ("高于/低于阈值", f"{result['margin']:+.3f}"),
        ])
        if result["ambiguous"]:
            self._banner(
                holder,
                f"与「{result['second_name']}」的相似度也达到 {result['second_similarity']:.3f}，差距小于 0.05；建议补拍更清晰、正脸的照片或调整阈值。",
                "amber",
            )
        if result["n_profiles"] > 1:
            ttk.Label(holder, text="本次与各登记人的相似度", style="Muted.TLabel").pack(anchor="w", pady=(6, 2))
            table_holder = ttk.Frame(holder)
            table_holder.pack(fill="x")
            tree = self._make_table(table_holder, [
                ("name", "登记人", 220, "w"),
                ("score", "相似度", 120, "e"),
            ], height=min(len(result["scores"]) + 1, 8))
            for name, score in result["scores"].items():
                tree.insert("", "end", values=(name, f"{score:.3f}"))
        ttk.Label(holder, text=f"本次识别耗时：{elapsed:.2f} ms（含界面调用开销）", style="Muted.TLabel").pack(anchor="w", pady=(6, 0))

    def _goto_page(self, page: str):
        self.page_var.set(page)
        self.render_page()

    # ------------------------------------------------------------------ 自建库：登记与训练
    def _build_personal_database(self):
        self._page_title(
            "自建人脸库",
            "上传同一个人的多张照片，系统会提取人脸特征、训练个人模板并标定放行阈值。原始照片不落盘，只保存数值特征模板。",
        )
        profiles = load_profiles()
        locked = library_feature_mode() if profiles else None
        if locked:
            mode = locked
            self._banner(self.body, f"识别引擎已锁定为：{FEATURE_MODES[mode]}。更换引擎需先删除全部模板后重新建库。", "blue")
        else:
            options = ["sface", "hog"] if sface_available() else ["hog"]
            mode = options[0]
            self._enroll_engine = tk.StringVar(value=mode)
            engine_frame = ttk.Frame(self.body)
            engine_frame.pack(fill="x", padx=24, pady=(0, 4))
            ttk.Label(engine_frame, text="识别引擎：", font=(self.ui_font, 10, "bold")).pack(anchor="w")
            for key in options:
                ttk.Radiobutton(engine_frame, text=FEATURE_MODES[key], variable=self._enroll_engine, value=key).pack(anchor="w")
            tip = "SFace/YuNet 模型文件已找到，将在本机加载；不联网、不上传照片。" if mode == "sface" else "纯手工特征模式：不加载任何预训练权重，但陌生人误放行风险更高。"
            ttk.Label(self.body, text=tip, style="Muted.TLabel").pack(anchor="w", padx=24, pady=(0, 6))

        advice = (
            f"拍摄建议：每人至少 {MIN_PHOTOS} 张，建议 {RECOMMENDED_PHOTOS}–15 张，正脸、光线均匀、不同角度和表情各拍几张。\n"
            "一张照片只能有一个人；多人合影、背景人脸会被拒绝录入。\n"
            "登记第二个人后，系统会用彼此照片作为“非本人”样本重新标定阈值，此时才能估计陌生人误放行率。\n"
            f"只有一个人时，阈值只能按本人留出照片的相似度下限保守设置，误放行率无法估计，可到「{PAGE_STATS}」页手动调保守。"
        )
        ttk.Label(self.body, text=advice, style="Muted.TLabel", justify="left", wraplength=900).pack(anchor="w", padx=24, pady=(0, 8))

        ttk.Label(self.body, text="这个人的显示名（例如：本人 / 室友 A）").pack(anchor="w", padx=24)
        name_entry = ttk.Entry(self.body, width=36)
        name_entry.pack(anchor="w", padx=24, pady=(2, 8))

        upload_row = ttk.Frame(self.body)
        upload_row.pack(fill="x", padx=24, pady=(0, 4))
        enroll_info = ttk.Label(self.body, text=f"还没有选择照片。至少需要 {MIN_PHOTOS} 张同一个人的有效单人照片。", style="Muted.TLabel")
        thumbs = ttk.Frame(self.body)
        thumbs.pack(anchor="w", padx=24, pady=6)

        def pick_photos():
            paths = filedialog.askopenfilenames(
                title=f"选择同一个人的多张照片（至少 {MIN_PHOTOS} 张）",
                filetypes=[("图片文件", "*.jpg *.jpeg *.png *.JPG *.JPEG *.PNG")],
            )
            if not paths:
                return
            for child in thumbs.winfo_children():
                child.destroy()
            self._enroll_valid = []
            self._enroll_total = len(paths)
            self.config(cursor="watch")
            self.update_idletasks()
            try:
                for index, path in enumerate(paths):
                    name = Path(path).name
                    try:
                        bgr = decode_image(Path(path).read_bytes())
                        face, annotated, status = detect_single_face(bgr)
                    except ValueError:
                        status, annotated = "error", None
                    if status == "ok":
                        self._enroll_valid.append(bgr)
                        caption = f"{name}｜可用"
                        rgb = annotated
                    elif status == "no_face":
                        caption = f"{name}｜未检测到人脸"
                        rgb = annotated
                    elif status == "multiple_faces":
                        caption = f"{name}｜多人，已跳过"
                        rgb = annotated
                    else:
                        caption = f"{name}｜无法解码"
                        rgb = np.full((120, 160, 3), 235, dtype=np.uint8)
                    cell = ttk.Frame(thumbs)
                    cell.grid(row=index // 4, column=index % 4, padx=(0, 10), pady=4, sticky="n")
                    self._image_label(cell, Image.fromarray(rgb), 170, 170).pack()
                    ttk.Label(cell, text=caption, style="Muted.TLabel", wraplength=170, justify="left").pack(anchor="w")
            finally:
                self.config(cursor="")
            enroll_info.config(text=f"有效单人照片：{len(self._enroll_valid)} / {self._enroll_total} 张。至少需要 {MIN_PHOTOS} 张才能训练。")

        def do_train():
            nonlocal mode
            name = name_entry.get().strip()
            current_mode = locked if locked else self._enroll_engine.get()
            if not name:
                messagebox.showerror("缺少显示名", "请先填写这个人的显示名。")
                return
            if len(self._enroll_valid) < MIN_PHOTOS:
                messagebox.showerror("照片不足", f"有效照片不足：当前 {len(self._enroll_valid)} 张，至少需要 {MIN_PHOTOS} 张。")
                return
            try:
                self.config(cursor="watch")
                self.update_idletasks()
                result = enroll_person(name, self._enroll_valid, feature_mode=current_mode)
            except ValueError as exc:
                messagebox.showerror("训练失败", str(exc))
                return
            finally:
                self.config(cursor="")
            summary = (
                f"已加入「{result['name']}」：\n使用 {result['n_photos']} 张有效照片，去除重复 {result['duplicates_removed']} 张，\n"
                f"引擎：{FEATURE_MODES[current_mode]}\n阈值：{result['threshold']:.3f}"
            )
            if result["calibration_source"] == "self_only":
                messagebox.showwarning(
                    "已加入（仅本人留出）",
                    summary + "\n\n当前人脸库只有这一个人，阈值按本人留出照片保守设置，无法估计陌生人误放行率。加入第二位已授权室友后可自动做交叉标定。",
                )
            else:
                messagebox.showinfo(
                    "已加入（多人交叉标定）",
                    summary + f"\n\n本人留出通过率 {result['true_accept_rate']:.1%}，其他登记人拒识率 {result['true_reject_rate']:.1%}\n"
                              f"正样本均值 {result['positive_mean']:.3f}，负样本最高 {result['negative_max']:.3f}",
                )
            self.render_page()

        ttk.Button(upload_row, text="选择照片（可多选）...", command=pick_photos).pack(side="left")
        ttk.Button(upload_row, text="训练并加入人脸库", style="Accent.TButton", command=do_train).pack(side="left", padx=8)
        enroll_info.pack(anchor="w", padx=24)

        self._build_profile_table(title="已登记的人")

    def _build_profile_table(self, title: str):
        profiles = load_profiles()
        ttk.Label(self.body, text=title, font=(self.ui_font, 12, "bold")).pack(anchor="w", padx=24, pady=(14, 4))
        if not profiles:
            ttk.Label(self.body, text="还没有登记任何人。", style="Muted.TLabel").pack(anchor="w", padx=24)
            return
        columns = [
            ("name", "姓名", 90, "w"),
            ("photos", "有效照片", 72, "center"),
            ("engine", "识别引擎", 265, "w"),
            ("threshold", "阈值", 50, "e"),
            ("calibration", "标定方式", 142, "w"),
            ("created", "登记时间", 150, "w"),
        ]
        holder = ttk.Frame(self.body)
        holder.pack(fill="x", padx=24, pady=(0, 4))
        tree = self._make_table(holder, columns, height=min(len(profiles) + 1, 9))
        for profile in profiles.values():
            tree.insert("", "end", values=(
                profile["name"], profile.get("n_photos", 0), profile.get("feature", "—"),
                uid(profile.get("threshold")), CALIBRATION_LABELS.get(profile.get("calibration_source"), "—"),
                profile.get("created_at", "")[:19].replace("T", " "),
            ))

        delete_row = ttk.Frame(self.body)
        delete_row.pack(fill="x", padx=24, pady=(8, 4))
        ttk.Label(delete_row, text="选择要删除的人：").pack(side="left")
        ids = list(profiles.keys())
        name_combo = ttk.Combobox(delete_row, state="readonly", width=26, values=[profiles[pid]["name"] for pid in ids])
        name_combo.current(0)
        name_combo.pack(side="left", padx=6)
        confirm_var = tk.IntVar(value=0)
        confirm_row = ttk.Frame(self.body)
        confirm_row.pack(fill="x", padx=24)
        ttk.Checkbutton(confirm_row, text="我确认删除该模板（系统本来就不保存原始照片）", variable=confirm_var).pack(side="left")

        def do_delete():
            if not confirm_var.get():
                messagebox.showerror("尚未确认", "请先勾选确认。")
                return
            profile_id = ids[name_combo.current()]
            display_name = profiles[profile_id]["name"]
            delete_profile(profile_id)
            messagebox.showinfo("已删除", f"已删除「{display_name}」的模板，并用剩余登记人重新标定阈值。")
            self.render_page()

        ttk.Button(self.body, text="删除该模板", command=do_delete).pack(anchor="w", padx=24, pady=(6, 24))

    # ------------------------------------------------------------------ 自建库：阈值与统计
    def _build_personal_stats(self):
        self._page_title("自建人脸库统计与阈值")
        profiles = load_profiles()
        if not profiles:
            self._banner(self.body, "还没有登记任何人。请先到「自建人脸库」页面训练模板。", "amber")
            return
        columns = [
            ("name", "姓名", 80, "w"),
            ("engine", "识别引擎", 150, "w"),
            ("photos", "照片数", 64, "center"),
            ("pos_mean", "正样本均值", 84, "e"),
            ("pos_min", "正样本最低", 84, "e"),
            ("neg_max", "负样本最高", 84, "e"),
            ("threshold", "当前阈值", 66, "e"),
            ("tar", "留出通过率", 84, "e"),
            ("trr", "他人拒识率", 84, "e"),
            ("calibration", "标定方式", 140, "w"),
        ]
        holder = ttk.Frame(self.body)
        holder.pack(fill="x", padx=24, pady=(4, 4))
        tree = self._make_table(holder, columns, height=min(len(profiles) + 1, 9), stretch=False)
        for profile in profiles.values():
            feature = profile.get("feature", "—")
            engine_text = ENGINE_SHORT.get(feature, feature)
            tree.insert("", "end", values=(
                profile["name"], engine_text, profile.get("n_photos", 0),
                uid(profile.get("positive_mean")), uid(profile.get("positive_min")), uid(profile.get("negative_max")),
                uid(profile.get("threshold")), pct(profile.get("true_accept_rate")), pct(profile.get("true_reject_rate")),
                CALIBRATION_LABELS.get(profile.get("calibration_source"), "—"),
            ))
        ttk.Label(
            self.body,
            text="正样本：本人每张照片与其余照片模板的相似度（留一法）；负样本：其他登记人照片与本模板的相似度。只有一人时负样本为空，相关指标显示为 —。",
            style="Muted.TLabel", wraplength=920, justify="left",
        ).pack(anchor="w", padx=24, pady=(0, 10))

        ttk.Label(self.body, text="调整某人的放行阈值", font=(self.ui_font, 11, "bold")).pack(anchor="w", padx=24, pady=(6, 4))
        ids = list(profiles.keys())
        row = ttk.Frame(self.body)
        row.pack(fill="x", padx=24, pady=(0, 4))
        ttk.Label(row, text="选择登记人：").pack(side="left")
        combo = ttk.Combobox(row, state="readonly", width=26, values=[profiles[pid]["name"] for pid in ids])
        combo.current(0)
        combo.pack(side="left", padx=6)

        initial = float(profiles[ids[0]].get("threshold") or 0.30)
        initial = min(max(initial, 0.05), 0.95)
        scale_var = tk.DoubleVar(value=round(initial, 2))
        value_label = ttk.Label(self.body, text=f"当前设置：{scale_var.get():.2f}", font=(self.ui_font, 10, "bold"))
        scale = ttk.Scale(self.body, from_=0.05, to=0.95, orient="horizontal", length=420, variable=scale_var,
                          command=lambda _v: value_label.config(text=f"当前设置：{scale_var.get():.2f}"))
        scale.pack(anchor="w", padx=24, pady=(4, 0))
        value_label.pack(anchor="w", padx=24)
        ttk.Label(self.body, text="阈值越高越安全，但本人也可能被拒；阈值越低越好进，但陌生人更容易混入。", style="Muted.TLabel").pack(anchor="w", padx=24, pady=(2, 6))

        def on_person_change(_event=None):
            profile = profiles[ids[combo.current()]]
            value = min(max(float(profile.get("threshold") or 0.30), 0.05), 0.95)
            scale_var.set(round(value, 2))
            value_label.config(text=f"当前设置：{scale_var.get():.2f}")

        combo.bind("<<ComboboxSelected>>", on_person_change)

        def save_threshold():
            profile_id = ids[combo.current()]
            threshold = round(float(scale_var.get()), 2)
            update_profile_threshold(profile_id, threshold)
            messagebox.showinfo("已保存", f"已把「{profiles[profile_id]['name']}」的阈值改为 {threshold:.2f}。")
            self.render_page()

        ttk.Button(self.body, text="保存该阈值", style="Accent.TButton", command=save_threshold).pack(anchor="w", padx=24, pady=(4, 24))

    # ------------------------------------------------------------------ 关闭
    def _on_close(self):
        self.destroy()


def capture_from_camera(parent):
    """打开本机摄像头抓拍一张照片；没有摄像头时返回 None。"""
    backend = cv2.CAP_DSHOW if hasattr(cv2, "CAP_DSHOW") else 0
    cap = cv2.VideoCapture(0, backend)
    if not cap.isOpened():
        cap.release()
        messagebox.showwarning("摄像头不可用", "没有检测到可用摄像头，或摄像头被其他程序占用。请改用“选择照片”。", parent=parent)
        return None
    result = {"bgr": None}
    top = tk.Toplevel(parent)
    top.title("摄像头拍摄")
    top.transient(parent)
    top.resizable(False, False)
    preview = tk.Label(top, width=480, height=360, bg="#111827")
    preview.pack(padx=10, pady=10)
    state = {"running": True, "last": None}

    def update():
        if not state["running"]:
            return
        ok, frame = cap.read()
        if ok and frame is not None:
            frame = cv2.flip(frame, 1)
            state["last"] = frame
            rgb = cv2.cvtColor(cv2.resize(frame, (480, 360)), cv2.COLOR_BGR2RGB)
            image = ImageTk.PhotoImage(Image.fromarray(rgb))
            preview.configure(image=image)
            preview.image = image
        top.after(30, update)

    def close():
        state["running"] = False
        try:
            cap.release()
        except Exception:
            pass
        try:
            top.grab_release()
        except tk.TclError:
            pass
        top.destroy()

    def shoot():
        if state["last"] is not None:
            result["bgr"] = state["last"].copy()
        close()

    buttons = ttk.Frame(top)
    buttons.pack(pady=(0, 10))
    ttk.Button(buttons, text="拍照", style="Accent.TButton", command=shoot).pack(side="left", padx=6)
    ttk.Button(buttons, text="取消", command=close).pack(side="left", padx=6)
    top.protocol("WM_DELETE_WINDOW", close)
    try:
        top.grab_set()
    except tk.TclError:
        pass
    update()
    parent.wait_window(top)
    return result["bgr"]


def main():
    enable_dpi_awareness()
    app = DoorApp()
    app.mainloop()


if __name__ == "__main__":
    main()