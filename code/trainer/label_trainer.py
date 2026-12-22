# label_trainer.py
# 视觉标准化管理系统 - 标注与训练（纯 Python 训练端）。
# 功能：采集图片 → 标注目标（YOLO 格式）→ 训练模型（子进程调用 train_backend.py /
# ultralytics）→ 验证效果（onnx 推理画框）→ 一键部署到识别端 common/models。
# 依赖：tkinter / Pillow（标准库 + ultralytics 环境自带）；训练另需 ultralytics。
# 运行：python label_trainer.py（或 output/windows/trainer/启动训练器.bat）
import json
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, font as tkfont, messagebox, ttk
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageTk

from ltcore.config import (CONSOLIDATE_PROMPT, DEFAULT_AI_PROMPT,
                           DEFAULT_KEYFRAME_THR, DEFAULT_LLM_BASE,
                           DEFAULT_LLM_MODEL, DEFAULT_WORKERS, IMG_EXTS,
                           IMG_PATTERNS, INVENTORY_PROMPT, LOCATE_PROMPT, MAX_WORKERS,
                           NO_WINDOW, TRACK_TUNING_BOUNDS, TRACK_TUNING_DEFAULTS,
                           UNLIMITED, normalize_track_cfg)
from ltcore.db import Database, LlmConfigStore, ProjectStore
from ltcore.keyframes import select_keyframes_for_project, split_images_by_source
from ltcore.llm import (_crop_rect, _padded_rect, annotate_batch, build_manifest,
                        detect_boxes, llm_chat, manifest_frame_boxes, prompt_signature)
from ltcore.llm_v2 import (annotate_v2, archive_manual_crops, build_hierarchy,
                           normalize_kind, pipeline_signature_v2)
from ltcore.media import (MATERIAL_TEMPLATE_NAME, ONTOLOGY_COLUMNS,
                          copy_photos_with_policy,
                          img_display_name, label_path, probe_video, read_classes,
                          read_label_file, read_material_entries, root_of,
                          scan_flat_images, scan_project_images, smart_extract_frames,
                          video_frames_dir, win_short_path, write_classes,
                          write_data_yaml, write_label_file, write_material_template)
from ltcore.paths import TrainerPaths, find_runtime_root, is_project_dir, safe_dir_name
from ltcore.projects import ProjectService

HERE = Path(__file__).resolve().parent
BACKEND = HERE / "train_backend.py"

# ---- 主题调色板：暗色（默认）/ 亮色，标题栏右上角一键切换并持久化 ----
# 每个角色一套色值；界面所有颜色都从这些模块级变量读取，切换主题时同步更新。
THEME_DARK = {
    "BG": "#0e1014",
    "PANEL": "#161a22",
    "FIELD": "#1f2530",
    "BORDER": "#2a3240",
    "TEXT": "#e8ecf2",
    "DIM": "#8792a2",
    "GREEN": "#34d399",
    "GREEN_DIM": "#123a2d",
    "YELLOW": "#fbbf24",
    "ORANGE": "#fb923c",      # 未指定物料的标注框
    "CANVAS_BG": "#0b0d12",   # 画布底色
    "DEEP": "#0c0f14",        # 日志栏 / 目录预览底色
    "LOG_FG": "#9aa7b8",
    "LOG_TS": "#4a7c68",      # 日志时间戳
    "MUTED": "#4a5568",       # 面包屑箭头等弱提示
    "ON_GREEN": "#052b1f",    # 绿色底上的文字
    "BTN_DISABLED_BG": "#1a202a",
    "BTN_PRESSED_BG": "#2a3342",
    "BTN_ACTIVE_BG": "#293244",
    "BTN_DISABLED_FG": "#4d5867",
    "PRIMARY_DISABLED_BG": "#1b2a26",
    "PRIMARY_DISABLED_FG": "#5b6a64",
    "PRIMARY_PRESSED_BG": "#22b57d",
    "PRIMARY_ACTIVE_BG": "#4ade9f",
    "MODE_ON_PRESSED_BG": "#17503d",
    "SCROLL_BG": "#2a3342",
    "SCROLL_ACTIVE_BG": "#3a4558",
    "SCROLL_ARROW": "#6b7688",
}
THEME_LIGHT = {
    "BG": "#eef1f5",
    "PANEL": "#ffffff",
    "FIELD": "#edf1f7",
    "BORDER": "#d3dbe6",
    "TEXT": "#1f2937",
    "DIM": "#64748b",
    "GREEN": "#0b8f63",
    "GREEN_DIM": "#d9f3e9",
    "YELLOW": "#d97706",
    "ORANGE": "#ea580c",
    "CANVAS_BG": "#e6ebf1",
    "DEEP": "#f6f8fb",
    "LOG_FG": "#334155",
    "LOG_TS": "#0f766e",
    "MUTED": "#94a3b8",
    "ON_GREEN": "#ffffff",
    "BTN_DISABLED_BG": "#e9edf3",
    "BTN_PRESSED_BG": "#cbd5e1",
    "BTN_ACTIVE_BG": "#dfe6ef",
    "BTN_DISABLED_FG": "#a3aebd",
    "PRIMARY_DISABLED_BG": "#c9e5d9",
    "PRIMARY_DISABLED_FG": "#8fb3a6",
    "PRIMARY_PRESSED_BG": "#097a54",
    "PRIMARY_ACTIVE_BG": "#0e9f6e",
    "MODE_ON_PRESSED_BG": "#bfe8d4",
    "SCROLL_BG": "#cbd5e1",
    "SCROLL_ACTIVE_BG": "#94a3b8",
    "SCROLL_ARROW": "#64748b",
}
THEMES = {"dark": THEME_DARK, "light": THEME_LIGHT}
_CURRENT_THEME = "dark"

BG = PANEL = FIELD = BORDER = TEXT = DIM = ""
GREEN = GREEN_DIM = YELLOW = ORANGE = CANVAS_BG = DEEP = ""
LOG_FG = LOG_TS = MUTED = ON_GREEN = ""


def apply_theme_globals(mode):
    """把指定主题写入模块级颜色变量（新建控件、画布重绘即刻生效）。"""
    global BG, PANEL, FIELD, BORDER, TEXT, DIM, GREEN, GREEN_DIM, YELLOW, ORANGE
    global CANVAS_BG, DEEP, LOG_FG, LOG_TS, MUTED, ON_GREEN, _CURRENT_THEME
    mode = "light" if mode == "light" else "dark"
    _CURRENT_THEME = mode
    pal = THEMES[mode]
    BG = pal["BG"]
    PANEL = pal["PANEL"]
    FIELD = pal["FIELD"]
    BORDER = pal["BORDER"]
    TEXT = pal["TEXT"]
    DIM = pal["DIM"]
    GREEN = pal["GREEN"]
    GREEN_DIM = pal["GREEN_DIM"]
    YELLOW = pal["YELLOW"]
    ORANGE = pal["ORANGE"]
    CANVAS_BG = pal["CANVAS_BG"]
    DEEP = pal["DEEP"]
    LOG_FG = pal["LOG_FG"]
    LOG_TS = pal["LOG_TS"]
    MUTED = pal["MUTED"]
    ON_GREEN = pal["ON_GREEN"]
    return pal


_THEME_FG_ROLES = ("TEXT", "DIM", "GREEN", "YELLOW", "ORANGE", "LOG_FG", "LOG_TS",
                   "MUTED", "ON_GREEN")


def theme_color_map(old_mode, new_mode, fg=False):
    """旧主题颜色 → 新主题颜色（小写）映射，用于把已创建的 Tk 控件就地换肤。
    亮色主题里 PANEL 与 ON_GREEN 同为白色：前景选项优先按文字色角色映射（ON_GREEN），
    背景选项优先按背景色角色映射（PANEL），避免切回暗色时混淆。"""
    old = THEMES.get(old_mode, THEME_DARK)
    new = THEMES.get(new_mode, THEME_DARK)
    order = _THEME_FG_ROLES if fg else tuple(k for k in old if k not in _THEME_FG_ROLES)
    out = {}
    for k in order:
        if k in old and k in new:
            out.setdefault(str(old[k]).lower(), str(new[k]).lower())
    for k, v in old.items():
        if k in new:
            out.setdefault(str(v).lower(), str(new[k]).lower())
    return out


apply_theme_globals("dark")

# 示意图轮播自动切换间隔（毫秒）
REF_CYCLE_MS = 2600


# 256 色物料色卡（16 进制色值）：在感知均匀的 OKLCH 色彩空间按 16 个色系 × 16 档明度等距采样，
# 每个色系内由浅到深均匀渐变；色系按 红→朱橙→琥珀→黄→黄绿→绿→翠绿→青绿→青→天蓝→蓝→靛蓝→蓝紫→紫→品红→玫红 归类。
# 排列时相邻色系首尾明度反向衔接（蛇形），256 色首尾相连形成连续均匀渐变；编号超过 256 时循环使用。
_COLOR_FAMILIES = {
    "red": ("#fdc9c1", "#fdbdb3", "#fcb1a5", "#fca597", "#fc9889", "#fc8a7a", "#fb7b6b", "#fb6b5a",
             "#fb5849", "#fa4234", "#f92019", "#ec1e17", "#df1c15", "#d21913", "#c51711", "#b9150f"),
    "vermilion": ("#fdccaf", "#fdc09d", "#fcb48a", "#fca876", "#fc9c60", "#fb8e46", "#fb8022", "#f07a1d",
             "#e5741b", "#da6e19", "#ce6817", "#c36215", "#b85c13", "#ad5611", "#a35010", "#984b0e"),
    "amber": ("#fdcf91", "#fdc475", "#fcb855", "#fcad25", "#f2a523", "#e79e21", "#dd971f", "#d3901d",
             "#c9891b", "#bf8219", "#b57b17", "#ab7415", "#a16d14", "#986612", "#8e6010", "#85590e"),
    "yellow": ("#f9d62b", "#efce29", "#e6c627", "#ddbe25", "#d3b623", "#caae21", "#c1a61f", "#b89e1d",
             "#af961b", "#a78f19", "#9e8718", "#958016", "#8d7814", "#847112", "#7c6a10", "#74630e"),
    "lime": ("#cae82c", "#c3df2a", "#bbd728", "#b3ce26", "#acc524", "#a4bd22", "#9db420", "#95ac1e",
             "#8ea41c", "#879b1a", "#809318", "#788b16", "#718314", "#6a7b12", "#647310", "#5d6b0f"),
    "green": ("#64fd50", "#45f72a", "#42ee28", "#3fe426", "#3cdb24", "#39d122", "#36c820", "#33bf1e",
             "#30b51c", "#2dac1a", "#2aa318", "#279a16", "#259214", "#228913", "#1f8011", "#1c780f"),
    "emerald": ("#32fbb8", "#30f2b0", "#2ee8a9", "#2bdfa2", "#29d69c", "#27cc95", "#25c38e", "#23ba87",
             "#20b180", "#1ea87a", "#1ca073", "#1a976d", "#188e66", "#168660", "#147d5a", "#127553"),
    "teal": ("#32f6e7", "#30edde", "#2ee4d5", "#2bdacd", "#29d1c4", "#27c8bb", "#25bfb3", "#22b6ab",
             "#20aea2", "#1ea59a", "#1c9c92", "#1a948a", "#188b82", "#16837a", "#147a72", "#12726b"),
    "cyan": ("#7aebfd", "#4be6fd", "#2ddff6", "#2bd6ec", "#29cde3", "#26c4d9", "#24bbcf", "#22b2c6",
             "#20aabc", "#1ea1b3", "#1c99a9", "#1a90a0", "#188897", "#15808e", "#137885", "#11707c"),
    "sky": ("#aae0fd", "#96dafd", "#81d3fc", "#69ccfc", "#4cc5fb", "#26befa", "#23b5ef", "#21ade4",
             "#1fa5d9", "#1d9cce", "#1b94c4", "#198cb9", "#1784af", "#157ca4", "#13749a", "#116c90"),
    "blue": ("#bedafd", "#b0d2fd", "#a2cbfc", "#94c3fc", "#85bafc", "#76b2fb", "#67aafb", "#56a2fa",
             "#4599fa", "#2f90fa", "#1887f6", "#1680e9", "#1578dc", "#1371cf", "#116ac3", "#0f63b6"),
    "indigo": ("#cdd5fd", "#c3ccfd", "#b9c3fc", "#afbafc", "#a5b1fc", "#9ba8fb", "#919efb", "#8895fa",
             "#7f8bfa", "#7681fa", "#6d76f9", "#656bf9", "#5e5ff8", "#5752f8", "#5143f8", "#4c30f7"),
    "violet": ("#ddcffd", "#d6c4fd", "#cfbafc", "#c8affc", "#c2a5fc", "#bc9afb", "#b58efb", "#af83fa",
             "#a977fa", "#a36afa", "#9e5cf9", "#984df9", "#933af9", "#8e20f8", "#861aea", "#7d18db"),
    "purple": ("#f5c3fd", "#f2b6fd", "#f0a9fc", "#ee9bfc", "#eb8cfc", "#e87cfb", "#e66bfb", "#e358fa",
             "#e040fa", "#db22f7", "#d020eb", "#c51ede", "#ba1bd2", "#af19c6", "#a417ba", "#9915ae"),
    "magenta": ("#fdc4e4", "#fdb6df", "#fca9da", "#fc9ad5", "#fc8bd0", "#fc7acb", "#fb67c6", "#fb51c2",
             "#fb33be", "#f321b6", "#e61ead", "#da1ca3", "#ce1a9a", "#c21891", "#b61688", "#aa137f"),
    "rose": ("#fdc7d1", "#fdbbc7", "#fcaebd", "#fca0b3", "#fc93aa", "#fc84a0", "#fb7496", "#fb628c",
             "#fb4e82", "#fa3278", "#f31f71", "#e61d6a", "#d91a64", "#cc185e", "#c01657", "#b31451"),
}
_COLOR_FAMILY_ORDER = ("red", "vermilion", "amber", "yellow", "lime", "green", "emerald",
                       "teal", "cyan", "sky", "blue", "indigo", "violet", "purple",
                       "magenta", "rose")


def _build_class_palette():
    out = []
    for i, fam in enumerate(_COLOR_FAMILY_ORDER):
        vals = _COLOR_FAMILIES[fam]
        out.extend(vals if i % 2 == 0 else reversed(vals))
    return tuple(out)


CLASS_PALETTE = _build_class_palette()


def class_color(idx):
    """物料编号（0 起）→ 标注框颜色；未指定（-1）用橙色兜底。"""
    if idx is None or idx < 0:
        return ORANGE
    return CLASS_PALETTE[idx % len(CLASS_PALETTE)]


# ---- 统一绘制的矢量图标（替代靠字体字符充当图标，避免字形难看/不统一） ----
_ICON_GLYPHS = {
    "«": "chevrons_left", "‹": "chevron_left", "›": "chevron_right", "»": "chevrons_right",
    "▾": "chevron_down", "▴": "chevron_up", "◀": "prev", "▶": "next",
    "✕": "close", "★": "star", "+": "plus", "✎": "edit", "⧉": "copy",
    "⊕": "merge", "↓": "import", "↑": "export", "⌨": "keyboard",
    "↖": "select", "▭": "rect", "⬡": "polygon", "↶": "undo",
    "▤": "pane_left", "▦": "pane_mid", "▥": "pane_right",
    "☀": "sun", "☾": "moon", "≣": "tree",
}
_ICON_PHOTOS = {}


def _draw_vector_icon(d, name, color, S):
    """在 S×S 画布上按 24×24 归一化坐标绘制简洁线性图标。"""
    k = S / 24.0
    w = max(2, int(round(2.1 * k)))

    def pt(x, y):
        return (x * k, y * k)

    def line(pts, width=None):
        width = width or w
        p = [pt(x, y) for x, y in pts]
        d.line(p, fill=color, width=width, joint="curve")
        r = width / 2.0
        for x, y in (p[0], p[-1]):
            d.ellipse((x - r, y - r, x + r, y + r), fill=color)

    def rect(x1, y1, x2, y2, radius=2.0, fill=None, width=None):
        d.rounded_rectangle([x1 * k, y1 * k, x2 * k, y2 * k], radius=radius * k,
                            outline=color, width=width or w, fill=fill)

    if name == "edit":
        # 斜置铅笔：笔身 + 笔尖 + 独立笔帽（避免像锤子）
        line([(7.0, 17.0), (14.8, 9.2)], int(4.2 * k))
        d.polygon([pt(3.2, 20.8), pt(4.8, 15.8), pt(8.2, 19.2)], fill=color)
        line([(17.2, 6.8), (19.2, 4.8)], int(3.1 * k))
    elif name == "copy":
        rect(4, 4, 14.5, 14.5, 2)
        rect(9.5, 9.5, 20, 20, 2)
    elif name == "merge":
        line([(5, 6), (12, 12), (18.5, 12)])
        line([(5, 18), (12, 12)])
        line([(15.5, 8.5), (19, 12), (15.5, 15.5)])
    elif name == "close":
        line([(6, 6), (18, 18)])
        line([(18, 6), (6, 18)])
    elif name == "plus":
        line([(12, 5), (12, 19)])
        line([(5, 12), (19, 12)])
    elif name == "import":
        line([(12, 4), (12, 15)])
        line([(7, 10), (12, 15), (17, 10)])
        line([(4, 17), (4, 20), (20, 20), (20, 17)])
    elif name == "export":
        line([(12, 16), (12, 5)])
        line([(7, 10), (12, 5), (17, 10)])
        line([(4, 15), (4, 20), (20, 20), (20, 15)])
    elif name == "select":
        d.polygon([pt(5, 3), pt(5, 19), pt(9.2, 15.2), pt(12.2, 21),
                   pt(14.6, 20), pt(11.6, 14.2), pt(18, 14.2)], fill=color)
    elif name == "rect":
        rect(4, 6, 20, 18, 2)
    elif name == "polygon":
        line([(12, 4), (20, 9), (17, 19), (7, 19), (4, 9), (12, 4)])
    elif name == "undo":
        line([(8.5, 5.5), (4, 10), (8.5, 14.5)])
        line([(4, 10), (13, 10)])
        d.arc([8 * k, 10 * k, 20 * k, 20 * k], start=270, end=90, fill=color, width=w)
    elif name == "prev":
        line([(15, 5), (8, 12), (15, 19)], int(2.8 * k))
    elif name == "next":
        line([(9, 5), (16, 12), (9, 19)], int(2.8 * k))
    elif name == "chevron_left":
        line([(15, 5), (8, 12), (15, 19)])
    elif name == "chevron_right":
        line([(9, 5), (16, 12), (9, 19)])
    elif name == "chevrons_left":
        line([(13, 5), (7, 11), (13, 17)])
        line([(18, 5), (12, 11), (18, 17)])
    elif name == "chevrons_right":
        line([(6, 5), (12, 11), (6, 17)])
        line([(11, 5), (17, 11), (11, 17)])
    elif name == "chevron_down":
        line([(5, 9), (12, 16), (19, 9)])
    elif name == "chevron_up":
        line([(5, 15), (12, 8), (19, 15)])
    elif name == "star":
        pts = []
        for i in range(10):
            r = 9.2 if i % 2 == 0 else 4.2
            a = -math.pi / 2 + i * math.pi / 5
            pts.append(pt(12 + r * math.cos(a), 12.6 + r * math.sin(a)))
        d.polygon(pts, fill=color)
    elif name == "sun":
        rr = 4.2 * k
        cx, cy = 12 * k, 12 * k
        d.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), outline=color, width=w)
        for i in range(8):
            a = i * math.pi / 4
            line([(12 + 7.1 * math.cos(a), 12 + 7.1 * math.sin(a)),
                  (12 + 9.6 * math.cos(a), 12 + 9.6 * math.sin(a))], int(1.9 * k))
    elif name == "moon":
        d.ellipse([3.8 * k, 3.8 * k, 20.2 * k, 20.2 * k], fill=color)
        d.ellipse([8.8 * k, 1.6 * k, 22.4 * k, 15.2 * k], fill=(0, 0, 0, 0))
    elif name == "keyboard":
        rect(3, 6, 21, 18, 2)
        for x in (6.5, 10, 13.5, 17):
            for y in (9.2, 12.2):
                cx, cy = x * k, y * k
                rr = 0.75 * k
                d.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), fill=color)
        line([(8, 15.2), (16, 15.2)], int(1.8 * k))
    elif name == "tree":
        # 层级树：根节点 + 两个子节点（is-a 层级）
        rect(9, 3, 15, 7.5, 1.5)
        rect(3.5, 16, 9.5, 20.5, 1.5)
        rect(14.5, 16, 20.5, 20.5, 1.5)
        line([(12, 7.5), (12, 11.5)])
        line([(6.5, 16), (6.5, 11.5), (17.5, 11.5), (17.5, 16)])
    elif name in ("pane_left", "pane_mid", "pane_right"):
        rect(3, 5, 21, 19, 2)
        if name == "pane_left":
            d.rectangle([4.6 * k, 6.6 * k, 8.6 * k, 17.4 * k], fill=color)
        elif name == "pane_mid":
            d.rectangle([9.5 * k, 6.6 * k, 14.5 * k, 17.4 * k], fill=color)
        else:
            d.rectangle([15.4 * k, 6.6 * k, 19.4 * k, 17.4 * k], fill=color)


def vector_icon_photo(name, color, size, bg=None):
    """生成/复用 PIL 绘制的矢量图标 PhotoImage（4 倍超采样抗锯齿）。"""
    key = (name, color, int(size))
    img = _ICON_PHOTOS.get(key)
    if img is not None:
        return img
    S = 96
    im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    _draw_vector_icon(ImageDraw.Draw(im), name, color, S)
    im = im.resize((int(size), int(size)), Image.LANCZOS)
    img = ImageTk.PhotoImage(im)
    _ICON_PHOTOS[key] = img
    return img
FONT = ("Microsoft YaHei UI", 10)
FONT_S = ("Microsoft YaHei UI", 9)
FONT_B = ("Microsoft YaHei UI", 9, "bold")
FONT_H = ("Microsoft YaHei UI", 10, "bold")
FONT_TITLE = ("Microsoft YaHei UI", 15, "bold")


def now_hms():
    return time.strftime("%H:%M:%S")


def enable_dpi_awareness():
    """开启 DPI 感知，避免高分屏下系统把整个窗口按比例位图放大导致发虚。"""
    if os.name != "nt":
        return
    try:
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


def preferred_start_dir():
    """各选择对话框统一的兜底起始目录：桌面 → 图片 → 用户主目录。"""
    for cand in (Path.home() / "Desktop", Path.home() / "Pictures", Path.home()):
        if cand.is_dir():
            return cand
    return Path.home()


def pen_cursor_spec():
    """绘制模式（画框/画线）的笔形光标：优先同目录下 pen.cur（系统笔形光标的上下镜像），
    其次回退 Windows 系统笔形光标，最后回退 Tk 内置 pencil 光标。"""
    local = Path(__file__).resolve().parent / "pen.cur"
    if local.is_file():
        return "@" + local.as_posix()
    if os.name == "nt":
        cur_dir = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "Cursors"
        for name in ("aero_pen.cur", "pen_r.cur"):
            p = cur_dir / name
            if p.is_file():
                return "@" + p.as_posix()
    return "pencil"


class DirPickerDialog(tk.Toplevel):
    """自定义目录选择框：左侧浏览目录，右侧实时预览当前目录下的所有图片，便于判断。"""

    MAX_PREVIEW = 120

    @classmethod
    def pick(cls, parent, app, initial_dir=None, title="选择图片目录"):
        dlg = cls(parent, app, initial_dir, title)
        parent.wait_window(dlg)
        return dlg.result

    def __init__(self, parent, app, initial_dir=None, title="选择图片目录"):
        super().__init__(parent)
        self.app = app
        self.px = app._px
        px = self.px
        self.result = None
        self.cwd = None
        self._thumbs = []
        self._dir_paths = []
        self._preview_w = px(680)
        self.title(title)
        self.configure(bg=BG)
        self.withdraw()
        self.transient(parent)

        top = tk.Frame(self, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        top.pack(fill="x", padx=px(12), pady=(px(12), px(8)))
        tk.Label(top, text=title, bg=PANEL, fg=TEXT,
                 font=FONT_H).pack(side="left", padx=px(12), pady=px(8))
        app._btn(top, "转到", self._goto_typed).pack(side="right", padx=(px(6), px(12)),
                                                    pady=px(6))
        self.path_var = tk.StringVar()
        self.path_entry = tk.Entry(top, textvariable=self.path_var, bg=FIELD, fg=TEXT,
                                   insertbackground=TEXT, bd=0, relief="flat",
                                   highlightthickness=1, highlightbackground=BORDER,
                                   highlightcolor=GREEN, font=FONT_S)
        self.path_entry.pack(side="right", fill="x", expand=True, padx=px(4),
                             pady=px(8), ipady=px(4))
        self.path_entry.bind("<Return>", lambda e: (self._goto_typed(), "break")[1])
        tk.Label(top, text="路径", bg=PANEL, fg=DIM, font=FONT_S).pack(
            side="right", padx=(px(6), px(4)))

        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True, padx=px(12))
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        left = tk.Frame(body, bg=PANEL, width=px(230), highlightbackground=BORDER,
                        highlightthickness=1)
        left.grid(row=0, column=0, sticky="ns", padx=(0, px(8)))
        left.grid_propagate(False)
        left.rowconfigure(1, weight=1)
        left.columnconfigure(0, weight=1)
        drives = tk.Frame(left, bg=PANEL)
        drives.grid(row=0, column=0, sticky="ew", padx=px(8), pady=px(8))
        for d in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            if os.path.exists(f"{d}:\\"):
                app._btn(drives, d + ":", lambda dd=d: self.set_dir(dd + ":\\")).pack(
                    side="left", padx=(0, px(4)))
        self.dir_list = tk.Listbox(left, bg=FIELD, fg=TEXT, font=FONT_S, bd=0,
                                   highlightthickness=0, selectbackground=GREEN_DIM,
                                   selectforeground=GREEN, activestyle="none",
                                   exportselection=False)
        self.dir_list.grid(row=1, column=0, sticky="nsew", padx=px(8), pady=(0, px(8)))
        self.dir_list.bind("<<ListboxSelect>>", self._on_dir_select)

        right = tk.Frame(body, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        right.grid(row=0, column=1, sticky="nsew")
        right.rowconfigure(1, weight=1)
        right.columnconfigure(0, weight=1)
        head = tk.Frame(right, bg=PANEL)
        head.grid(row=0, column=0, sticky="ew", padx=px(12), pady=(px(10), px(4)))
        self.count_label = tk.Label(head, text="", bg=PANEL, fg=TEXT, font=FONT_H, anchor="w")
        self.count_label.pack(side="left")
        tk.Label(head, text="点击左侧目录切换，下方显示该目录下的所有图片", bg=PANEL, fg=DIM,
                 font=FONT_S).pack(side="right")
        wrap = tk.Frame(right, bg=DEEP)
        wrap.grid(row=1, column=0, sticky="nsew", padx=px(12), pady=(0, px(12)))
        wrap.rowconfigure(0, weight=1)
        wrap.columnconfigure(0, weight=1)
        self.preview = tk.Canvas(wrap, bg=DEEP, highlightthickness=0, bd=0)
        self.preview.grid(row=0, column=0, sticky="nsew")
        sb = ttk.Scrollbar(wrap, style="Slim.Vertical.TScrollbar", command=self.preview.yview)
        sb.grid(row=0, column=1, sticky="ns")
        self.preview.configure(yscrollcommand=sb.set)
        self.preview.bind("<MouseWheel>",
                          lambda e: self.preview.yview_scroll(int(-e.delta / 120), "units"))

        bottom = tk.Frame(self, bg=BG)
        bottom.pack(fill="x", padx=px(12), pady=px(12))
        app._btn(bottom, "选择当前目录", self._choose, green=True).pack(side="right")
        app._btn(bottom, "取消", self._cancel).pack(side="right", padx=(0, px(8)))
        self.bind("<Escape>", lambda e: self._cancel())

        w, h = px(980), px(640)
        self.update_idletasks()
        pw, ph = max(parent.winfo_width(), 1), max(parent.winfo_height(), 1)
        x = max(0, parent.winfo_rootx() + (pw - w) // 2)
        y = max(0, parent.winfo_rooty() + (ph - h) // 2)
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        x = min(x, max(0, sw - w))
        y = min(y, max(0, sh - h))
        self.geometry(f"{w}x{h}+{x}+{y}")
        self.minsize(px(820), px(540))

        start = None
        if initial_dir and Path(initial_dir).is_dir():
            start = Path(initial_dir)
        else:
            start = preferred_start_dir()
        self.set_dir(start)
        self.deiconify()
        self.grab_set()
        self.focus_set()
        self.protocol("WM_DELETE_WINDOW", self._cancel)

    def _on_dir_select(self, _e=None):
        sel = self.dir_list.curselection()
        if not sel:
            return
        i = sel[0]
        if 0 <= i < len(self._dir_paths):
            self.set_dir(self._dir_paths[i])

    def _goto_typed(self):
        s = self.path_var.get().strip().strip('"')
        if not s:
            return
        try:
            s = os.path.expandvars(os.path.expanduser(s))
            p = Path(s)
            if p.is_file():
                p = p.parent
            if p.is_dir():
                self.set_dir(p)
                return
        except Exception:
            pass
        messagebox.showwarning("目录不存在", f"找不到目录：\n{s}", parent=self)
        self.path_var.set(str(self.cwd) if self.cwd else "")
        self.path_entry.focus_set()
        self.path_entry.select_range(0, "end")

    def set_dir(self, d):
        p = Path(d)
        if not p.is_dir():
            return
        self.cwd = p
        self.path_var.set(str(p))
        self.dir_list.delete(0, "end")
        self._dir_paths = []
        if p.parent != p:
            self._dir_paths.append(p.parent)
            self.dir_list.insert("end", "..  上一级")
        try:
            subs = sorted((x for x in p.iterdir() if x.is_dir()),
                          key=lambda x: x.name.lower())
        except OSError:
            subs = []
        for s in subs:
            self._dir_paths.append(s)
            self.dir_list.insert("end", "    " + s.name)
        self._load_preview(p)

    def _load_preview(self, p):
        self._thumbs = []
        self.preview.delete("all")
        px = self.px
        try:
            files = sorted(x for x in p.iterdir()
                           if x.is_file() and x.suffix.lower() in IMG_EXTS)
        except OSError:
            files = []
        n = len(files)
        self.count_label.configure(text=f"共 {n} 张图片")
        if n == 0:
            self.preview.configure(scrollregion=(0, 0, 1, 1))
            self.preview.create_text(px(8), px(12), anchor="nw", fill=DIM, font=FONT_S,
                                     text="该目录下没有图片")
            return
        cell_w, cell_h = px(152), px(132)
        thumb_w, thumb_h = px(132), px(96)
        pad = px(8)
        cols = max(1, (self._preview_w - pad * 2) // cell_w)
        shown = files[:self.MAX_PREVIEW]
        for i, fp in enumerate(shown):
            r, c = divmod(i, cols)
            cx = pad + c * cell_w
            cy = pad + r * cell_h
            try:
                im = Image.open(fp).convert("RGB")
                im.thumbnail((thumb_w, thumb_h), Image.LANCZOS)
                ph = ImageTk.PhotoImage(im)
                self._thumbs.append(ph)
                self.preview.create_image(cx + cell_w // 2, cy + thumb_h // 2, image=ph)
            except Exception:
                self.preview.create_text(cx + cell_w // 2, cy + thumb_h // 2,
                                         text="无法预览", fill=DIM, font=FONT_S)
            name = fp.name
            if len(name) > 18:
                name = name[:8] + "…" + name[-8:]
            self.preview.create_text(cx + cell_w // 2, cy + thumb_h + px(6), anchor="n",
                                     text=name, fill=DIM, font=FONT_S)
        rows = (len(shown) + cols - 1) // cols
        height = rows * cell_h + pad * 2
        self.preview.configure(scrollregion=(0, 0, self._preview_w, max(height, px(240))))
        if n > self.MAX_PREVIEW:
            self.count_label.configure(text=f"共 {n} 张图片（仅预览前 {self.MAX_PREVIEW} 张）")

    def _choose(self):
        if self.cwd is not None:
            self.result = str(self.cwd)
        self.destroy()

    def _cancel(self):
        self.result = None
        self.destroy()


class VideoFrameDialog(tk.Toplevel):
    """选择视频后设置抽帧频率：每秒 N 帧 / 每 N 秒 1 帧 / 逐帧。"""

    @classmethod
    def pick(cls, parent, app, video_path, project_root):
        info = probe_video(video_path)
        if info is None:
            messagebox.showerror("无法读取视频",
                                 "打不开该视频文件，请确认格式为 mp4 / avi / mov / mkv 等常见格式。",
                                 parent=parent)
            return None
        dlg = cls(parent, app, video_path, info, project_root)
        parent.wait_window(dlg)
        return dlg.result

    def __init__(self, parent, app, video_path, info, project_root):
        super().__init__(parent)
        video_path = Path(video_path)
        self.px = app._px
        px = self.px
        self.result = None
        self.video = video_path
        self.info = info
        self.dest = video_frames_dir(video_path, project_root)
        self.title("选择视频抽帧方式（推荐全部帧）")
        self.configure(bg=BG)
        self.transient(parent)
        self.resizable(False, False)

        fps = info["fps"]
        total = info["total"]
        dur = f"{int(total / fps) // 60:02d}:{int(total / fps) % 60:02d}" if fps > 0 and total > 0 else "未知"
        tk.Label(self, text=video_path.name, bg=BG, fg=TEXT, font=FONT_TITLE).pack(
            anchor="w", padx=px(18), pady=(px(14), px(2)))
        meta = f"{info['w']}×{info['h']}   ·   {fps:.2f} fps   ·   总帧数 {total}   ·   时长 {dur}"
        tk.Label(self, text=meta, bg=BG, fg=DIM, font=FONT_S).pack(anchor="w", padx=px(18))

        card = tk.Frame(self, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        card.pack(fill="x", padx=px(18), pady=(px(12), px(8)))
        tk.Label(card, text="抽取方式", bg=PANEL, fg=TEXT,
                 font=FONT_H).pack(anchor="w", padx=px(12), pady=(px(10), px(6)))
        # 默认「全部帧（逐帧，不抽帧）」：自动标注要跨帧把同一件物品串起来、再铺回每一帧，
        # 抽帧会跳帧，移动中的物品容易断链/漏标，因此推荐全帧；等间隔抽帧保留给做预览/小样本时用。
        self.mode_var = tk.IntVar(value=3)
        self.fps_var = tk.StringVar(value="1")
        self.sec_var = tk.StringVar(value="1")
        r3 = tk.Frame(card, bg=PANEL)
        r3.pack(fill="x", padx=px(12), pady=px(3))
        tk.Radiobutton(r3, text="全部帧（逐帧，不抽帧，推荐）", variable=self.mode_var, value=3,
                       bg=PANEL, fg=TEXT, activebackground=PANEL, activeforeground=TEXT,
                       selectcolor=FIELD, highlightthickness=0, bd=0, font=FONT_S,
                       command=self._update).pack(side="left")
        tk.Label(r3, text="（自动标注需要连续帧串物品，跳帧会影响效果）", bg=PANEL, fg=DIM,
                 font=FONT_S).pack(side="left", padx=px(8))
        r1 = tk.Frame(card, bg=PANEL)
        r1.pack(fill="x", padx=px(12), pady=px(3))
        tk.Radiobutton(r1, text="每秒抽取", variable=self.mode_var, value=1,
                       bg=PANEL, fg=TEXT, activebackground=PANEL, activeforeground=TEXT,
                       selectcolor=FIELD, highlightthickness=0, bd=0, font=FONT_S,
                       command=self._update).pack(side="left")
        self.fps_entry = tk.Entry(r1, textvariable=self.fps_var, width=6, justify="center",
                                  bg=FIELD, fg=TEXT, insertbackground=TEXT, bd=0,
                                  relief="flat", highlightthickness=1,
                                  highlightbackground=BORDER, highlightcolor=GREEN,
                                  font=FONT_S)
        self.fps_entry.pack(side="left", padx=px(6))
        self.fps_entry.bind("<KeyRelease>", lambda e: self._pick(1))
        self.fps_entry.bind("<FocusIn>", lambda e: self._pick(1))
        tk.Label(r1, text="帧", bg=PANEL, fg=DIM, font=FONT_S).pack(side="left")
        tk.Label(r1, text="（1 = 每秒 1 帧，可填小数）", bg=PANEL, fg=DIM,
                 font=FONT_S).pack(side="left", padx=px(8))
        r2 = tk.Frame(card, bg=PANEL)
        r2.pack(fill="x", padx=px(12), pady=(px(3), px(10)))
        tk.Radiobutton(r2, text="每隔", variable=self.mode_var, value=2,
                       bg=PANEL, fg=TEXT, activebackground=PANEL, activeforeground=TEXT,
                       selectcolor=FIELD, highlightthickness=0, bd=0, font=FONT_S,
                       command=self._update).pack(side="left")
        self.sec_entry = tk.Entry(r2, textvariable=self.sec_var, width=6, justify="center",
                                  bg=FIELD, fg=TEXT, insertbackground=TEXT, bd=0,
                                  relief="flat", highlightthickness=1,
                                  highlightbackground=BORDER, highlightcolor=GREEN,
                                  font=FONT_S)
        self.sec_entry.pack(side="left", padx=px(6))
        self.sec_entry.bind("<KeyRelease>", lambda e: self._pick(2))
        self.sec_entry.bind("<FocusIn>", lambda e: self._pick(2))
        tk.Label(r2, text="秒抽取 1 帧", bg=PANEL, fg=DIM, font=FONT_S).pack(side="left")

        self.est_label = tk.Label(self, text="", bg=BG, fg=GREEN, font=FONT_B, anchor="w")
        self.est_label.pack(fill="x", padx=px(18), pady=(px(4), px(2)))
        out_txt = str(self.dest)
        tk.Label(self, text="输出目录：" + out_txt, bg=BG, fg=DIM, font=FONT_S,
                 anchor="w", justify="left", wraplength=px(560)).pack(fill="x", padx=px(18))

        bottom = tk.Frame(self, bg=BG)
        bottom.pack(fill="x", padx=px(18), pady=px(14))
        app._btn(bottom, "开始抽取", self._ok, green=True).pack(side="right")
        app._btn(bottom, "取消", self._cancel).pack(side="right", padx=(0, px(8)))

        self.bind("<Escape>", lambda e: self._cancel())
        self.bind("<Return>", lambda e: self._ok())

        self.update_idletasks()
        w = max(px(620), self.winfo_reqwidth())
        h = self.winfo_reqheight()
        pw, ph = max(parent.winfo_width(), 1), max(parent.winfo_height(), 1)
        x = max(0, parent.winfo_rootx() + (pw - w) // 2)
        y = max(0, parent.winfo_rooty() + (ph - h) // 2)
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        x = min(x, max(0, sw - w))
        y = min(y, max(0, sh - h))
        self.geometry(f"{w}x{h}+{x}+{y}")
        self._update()
        self.grab_set()
        self.focus_set()
        self.protocol("WM_DELETE_WINDOW", self._cancel)

    def _pick(self, v):
        if self.mode_var.get() != v:
            self.mode_var.set(v)
            self._update()

    def _params(self):
        """返回 (step, desc)；输入非法返回 None。"""
        fps, total = self.info["fps"], self.info["total"]
        mode = self.mode_var.get()
        # 智能抽帧已停用（注释保留）：
        # if mode == 0:
        #     return 0, "智能抽帧（变化驱动 + 稳定态优先）"
        if mode == 0:
            mode = 1  # 兼容旧值：不再提供智能抽帧，回退为每秒抽取
        try:
            if mode == 1:
                v = float(self.fps_var.get())
                if v <= 0:
                    raise ValueError
                step = max(1, int(round(fps / v))) if fps > 0 else 1
                desc = f"每秒抽 {v:g} 帧"
            elif mode == 2:
                sec = float(self.sec_var.get())
                if sec <= 0:
                    raise ValueError
                step = max(1, int(round(fps * sec))) if fps > 0 else 1
                desc = f"每 {sec:g} 秒抽 1 帧"
            else:
                step = 1
                desc = "全部帧（逐帧）"
        except ValueError:
            return None
        return step, desc

    def _update(self):
        p = self._params()
        if p is None:
            self.est_label.configure(text="请输入大于 0 的数字", fg=YELLOW)
            return
        step, desc = p
        fps, total = self.info["fps"], self.info["total"]
        # 智能抽帧已停用（注释保留）：
        # if step == 0:
        #     self.est_label.configure(
        #         text="将扫描全部帧，只保留每个稳定状态最清晰的一帧（数量随内容变化）",
        #         fg=GREEN)
        #     return
        if fps <= 0:
            self.est_label.configure(text="无法读取视频帧率，将按逐帧抽取", fg=YELLOW)
            return
        est = (total + step - 1) // step if total > 0 else 0
        real = fps / step
        if step > 1:
            txt = (f"预计抽取约 {est} 帧（约 {real:.2f} 帧/秒）——抽帧会跳帧，跨帧串物品和漏标检查会变差，"
                   "建议选「全部帧」")
            self.est_label.configure(text=txt, fg=YELLOW)
            return
        txt = f"将抽取全部 {total} 帧（{real:.2f} 帧/秒，全帧不跳帧）"
        self.est_label.configure(text=txt, fg=YELLOW if est > 1000 else GREEN)

    def _ok(self):
        p = self._params()
        if p is None:
            messagebox.showwarning("频率无效", "请输入大于 0 的数字。", parent=self)
            return
        step, desc = p
        self.result = {"step": step, "desc": desc, "dest": str(self.dest),
                       "fps": float(self.info.get("fps", 0) or 0)}
        self.destroy()

    def _cancel(self):
        self.result = None
        self.destroy()


class ProjectDialog(tk.Toplevel):
    """项目管理：列出 output/projects 下已有项目，支持新增、选择打开、重命名、删除。"""

    @classmethod
    def open(cls, parent, app):
        dlg = cls(parent, app)
        parent.wait_window(dlg)
        return dlg.result

    def __init__(self, parent, app):
        super().__init__(parent)
        self.app = app
        self.px = app._px
        px = self.px
        self.result = None
        self.root_dir = self.app.paths.projects_root
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.title("项目管理")
        self.configure(bg=BG)
        self.transient(parent)
        self.resizable(False, False)

        tk.Label(self, text="项目管理", bg=BG, fg=TEXT, font=FONT_H).pack(
            anchor="w", padx=px(16), pady=(px(14), px(2)))
        tk.Label(self, text=f"项目根目录：{self.root_dir}", bg=BG, fg=DIM, font=FONT_S,
                 wraplength=px(440), justify="left").pack(anchor="w", padx=px(16))

        nrow = tk.Frame(self, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        nrow.pack(fill="x", padx=px(16), pady=(px(12), px(8)))
        tk.Label(nrow, text="新建项目", bg=PANEL, fg=TEXT, font=FONT_H).pack(
            anchor="w", padx=px(12), pady=(px(8), px(4)))
        r = tk.Frame(nrow, bg=PANEL)
        r.pack(fill="x", padx=px(12), pady=(0, px(8)))
        self.name_var = tk.StringVar(value="")
        self.name_entry = tk.Entry(r, textvariable=self.name_var, bg=FIELD, fg=TEXT,
                                   insertbackground=TEXT, bd=0, relief="flat",
                                   highlightthickness=1, highlightbackground=BORDER,
                                   highlightcolor=GREEN, font=FONT_S)
        self.name_entry.pack(side="left", fill="x", expand=True, ipady=px(4))
        self.name_entry.bind("<Return>", lambda e: self._create())
        app._btn(r, "创建并打开", self._create, green=True).pack(side="left", padx=(px(6), 0))
        tk.Label(nrow, text="项目以 8 位 UUID 区分（作为文件夹名），项目名可重复，仅作显示用途。",
                 bg=PANEL, fg=DIM, font=FONT_S).pack(anchor="w", padx=px(12), pady=(0, px(8)))

        lrow = tk.Frame(self, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        lrow.pack(fill="both", expand=True, padx=px(16), pady=(0, px(10)))
        head = tk.Frame(lrow, bg=PANEL)
        head.pack(fill="x", padx=px(12), pady=(px(8), px(4)))
        tk.Label(head, text="已有项目", bg=PANEL, fg=TEXT, font=FONT_H).pack(side="left")
        self.show_archived = tk.BooleanVar(value=False)
        DarkCheck(head, text="显示已归档", variable=self.show_archived,
                  command=self._refresh, padx=px(8), pady=px(2)).pack(
            side="left", padx=(px(10), 0))
        self.count_label = tk.Label(head, text="", bg=PANEL, fg=DIM, font=FONT_S)
        self.count_label.pack(side="right")
        lf = tk.Frame(lrow, bg=FIELD)
        lf.pack(fill="both", expand=True, padx=px(12), pady=(0, px(10)))
        sb = ttk.Scrollbar(lf, style="Slim.Vertical.TScrollbar")
        sb.pack(side="right", fill="y")
        self.listbox = tk.Listbox(lf, bg=FIELD, fg=TEXT, font=FONT_S, bd=0,
                                  highlightthickness=0, selectbackground=GREEN_DIM,
                                  selectforeground=GREEN, activestyle="none",
                                  exportselection=False, height=8, yscrollcommand=sb.set)
        self.listbox.pack(side="left", fill="both", expand=True)
        sb.config(command=self.listbox.yview)
        self.listbox.bind("<Double-Button-1>", lambda e: self._open_selected())
        ops = tk.Frame(lrow, bg=PANEL)
        ops.pack(fill="x", padx=px(12), pady=(0, px(4)))
        app._btn(ops, "重命名", self._rename_selected,
                 style="Small.TButton").pack(side="left")
        app._btn(ops, "归档", self._archive_selected,
                 style="Small.TButton").pack(side="left", padx=(px(6), 0))
        app._btn(ops, "恢复归档", self._restore_selected,
                 style="Small.TButton").pack(side="left", padx=(px(6), 0))
        app._btn(ops, "删除项目", self._delete_selected,
                 style="Small.TButton").pack(side="left", padx=(px(6), 0))
        tk.Label(lrow, text="归档移入 _archive 可随时恢复；删除会移除全部图片、标注和训练产物",
                 bg=PANEL, fg=DIM, font=FONT_S).pack(anchor="w", padx=px(12), pady=(0, px(8)))
        self._paths = []
        self._archived = []
        self._names = []
        self._refresh()

        bottom = tk.Frame(self, bg=BG)
        bottom.pack(fill="x", padx=px(16), pady=px(12))
        app._btn(bottom, "打开选中项目", self._open_selected, green=True).pack(side="right")
        app._btn(bottom, "取消", self._cancel).pack(side="right", padx=(0, px(8)))
        self.bind("<Escape>", lambda e: self._cancel())

        self.update_idletasks()
        w = max(px(500), self.winfo_reqwidth())
        h = self.winfo_reqheight()
        pw, ph = max(parent.winfo_width(), 1), max(parent.winfo_height(), 1)
        x = max(0, parent.winfo_rootx() + (pw - w) // 2)
        y = max(0, parent.winfo_rooty() + (ph - h) // 2)
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        x = min(x, max(0, sw - w))
        y = min(y, max(0, sh - h))
        self.geometry(f"{w}x{h}+{x}+{y}")
        self.grab_set()
        self.focus_set()
        self.name_entry.focus_set()
        self.protocol("WM_DELETE_WINDOW", self._cancel)

    def _refresh(self):
        self.listbox.delete(0, "end")
        self._paths = []
        self._archived = []
        self._names = []
        self.app.sync_projects()
        rows = self.app.projects.list_projects()
        shown = 0
        for r in rows:
            if r["archived"] and not self.show_archived.get():
                continue
            p = r["path"]
            self._paths.append(p)
            self._archived.append(r["archived"])
            self._names.append(r["name"])
            txt = f"{r['name']}（{p.name}）" + \
                  (f"    创建于 {r['created']}" if r["created"] else "")
            if r["archived"]:
                txt = "［已归档］" + txt + \
                      (f"    归档于 {r['archived_at']}" if r["archived_at"] else "")
            self.listbox.insert("end", txt)
            if r["archived"]:
                self.listbox.itemconfigure(shown, foreground=DIM)
            shown += 1
        total = len(rows)
        arc_n = sum(1 for r in rows if r["archived"])
        self.count_label.configure(text=f"{total - arc_n} 个项目" +
                                        (f"，{arc_n} 个已归档" if arc_n else ""))
        if self._paths:
            self.listbox.selection_set(0)

    def _create(self):
        name = self.name_var.get().strip()
        if not name:
            messagebox.showwarning("请输入项目名称", "请先填写新项目名称。", parent=self)
            self.name_entry.focus_set()
            return
        try:
            d = self.app.create_project(name)  # 项目名可重复，内部以 UUID 区分
        except Exception as e:
            messagebox.showerror("创建失败", f"创建项目失败：{e}", parent=self)
            return
        self.result = d
        self.destroy()

    def _open_selected(self):
        sel = self.listbox.curselection()
        if not sel:
            messagebox.showinfo("未选择项目", "请先在列表中选择一个项目。", parent=self)
            return
        if self._archived[sel[0]]:
            messagebox.showinfo("项目已归档", "请先「恢复归档」后再打开该项目。", parent=self)
            return
        p = self._paths[sel[0]]
        try:
            self.app.load_directory(p)
        except Exception as e:
            messagebox.showerror("打开失败", f"打开项目失败：{e}", parent=self)
            return
        self.result = p
        self.destroy()

    def _selected_path(self):
        sel = self.listbox.curselection()
        if not sel:
            messagebox.showinfo("未选择项目", "请先在列表中选择一个项目。", parent=self)
            return None
        return self._paths[sel[0]]

    def _selected_archived(self):
        sel = self.listbox.curselection()
        return bool(sel) and self._archived[sel[0]]

    def _archive_selected(self):
        p = self._selected_path()
        if p is None:
            return
        if self._selected_archived():
            messagebox.showinfo("已归档", "该项目已在归档中。", parent=self)
            return
        try:
            self.app.archive_project(p)
        except Exception as e:
            messagebox.showerror("归档失败", f"归档项目失败：{e}", parent=self)
            return
        self._refresh()

    def _restore_selected(self):
        p = self._selected_path()
        if p is None:
            return
        if not self._selected_archived():
            messagebox.showinfo("未归档", "该项目未归档，无需恢复。", parent=self)
            return
        try:
            self.app.restore_project(p.name)
        except Exception as e:
            messagebox.showerror("恢复失败", f"恢复归档失败：{e}", parent=self)
            return
        self._refresh()

    def _ask_name(self, title, initial=""):
        """小型名称输入对话框，返回输入的名称或 None。"""
        px = self.px
        win = tk.Toplevel(self)
        win.title(title)
        win.configure(bg=PANEL)
        win.transient(self)
        win.resizable(False, False)
        result = {"name": None}
        tk.Label(win, text=title, bg=PANEL, fg=TEXT, font=FONT_H).pack(
            anchor="w", padx=px(16), pady=(px(12), px(6)))
        var = tk.StringVar(value=initial)
        entry = tk.Entry(win, textvariable=var, width=32, bg=FIELD, fg=TEXT,
                         insertbackground=TEXT, bd=0, relief="flat", highlightthickness=1,
                         highlightbackground=BORDER, highlightcolor=GREEN, font=FONT_S)
        entry.pack(fill="x", padx=px(16), ipady=px(4))

        def ok():
            result["name"] = var.get().strip()
            win.destroy()

        entry.bind("<Return>", lambda e: ok())
        row = tk.Frame(win, bg=PANEL)
        row.pack(fill="x", padx=px(16), pady=px(12))
        self.app._btn(row, "确定", ok, green=True).pack(side="right")
        self.app._btn(row, "取消", win.destroy).pack(side="right", padx=(0, px(8)))
        win.bind("<Escape>", lambda e: win.destroy())
        win.update_idletasks()
        w = max(px(340), win.winfo_reqwidth())
        h = win.winfo_reqheight()
        x = max(0, self.winfo_rootx() + (self.winfo_width() - w) // 2)
        y = max(0, self.winfo_rooty() + (self.winfo_height() - h) // 2)
        win.geometry(f"{w}x{h}+{x}+{y}")
        win.grab_set()
        entry.focus_set()
        entry.select_range(0, "end")
        win.protocol("WM_DELETE_WINDOW", win.destroy)
        self.wait_window(win)
        return result["name"] or None

    def _rename_selected(self):
        p = self._selected_path()
        if p is None:
            return
        old_name = self._names[self.listbox.curselection()[0]]
        name = self._ask_name("重命名项目", old_name)
        if not name or name == old_name:
            return
        try:
            self.app.rename_project(p, name)
        except Exception as e:
            messagebox.showerror("重命名失败", f"重命名项目失败：{e}", parent=self)
            return
        self._refresh()

    def _delete_selected(self):
        p = self._selected_path()
        if p is None:
            return
        current = (self.app.project_root is not None
                   and Path(self.app.project_root) == p)
        tip = "该项目当前已打开，删除后将回到未选择项目状态。\n" if current else ""
        disp = self._names[self.listbox.curselection()[0]]
        if not messagebox.askyesno(
                "删除项目",
                f"{tip}确定永久删除项目「{disp}」（{p.name}）？\n"
                f"项目内全部图片、标注和训练产物都会被删除，不可恢复。\n{p}",
                parent=self):
            return
        try:
            self.app.delete_project(p)
        except Exception as e:
            messagebox.showerror("删除失败", f"删除项目失败：{e}", parent=self)
            return
        self._refresh()

    def _cancel(self):
        self.result = None
        self.destroy()


class DarkCombo(tk.Frame):
    """深色可输入下拉框：tk.Entry + 深色下拉列表，替代浅色 ttk.Combobox。
    支持输入文字实时模糊筛选（子串/按序字符/多关键词），↑/↓ 选择、Enter 确认。
    兼容所用 API：configure(values/state)、cget(state)、bind、focus_set、
    selection_range、icursor；选中下拉项时触发 <<ComboboxSelected>>。"""

    def __init__(self, parent, textvariable=None, width=12):
        super().__init__(parent, bg=PANEL)
        self._state = "normal"
        self._values = []
        self._popup = None
        self._popup_lb = None
        self._shown = []
        self._hl = -1
        self._focus_job = None
        self._prog = False
        self._trace_q = None
        self.var = textvariable or tk.StringVar()
        # disabledbackground：Entry/Button 禁用态默认用系统浅色，必须显式指定
        self.entry = tk.Entry(self, textvariable=self.var, bg=FIELD, fg=TEXT,
                              disabledbackground=FIELD, disabledforeground=DIM,
                              insertbackground=TEXT, bd=0, relief="flat",
                              highlightthickness=1, highlightbackground=BORDER,
                              highlightcolor=GREEN, font=FONT_S, width=width)
        self.entry.pack(side="left", fill="x", expand=True, ipady=4)
        sz = max(12, int(round(14 * self.winfo_fpixels("1i") / 96.0)))
        self._icon_on = vector_icon_photo("chevron_down", TEXT, sz)
        self._icon_off = vector_icon_photo("chevron_down", DIM, sz)
        self.btn = tk.Button(self, image=self._icon_on, bg=FIELD, bd=0, relief="flat",
                             activebackground=GREEN_DIM, highlightthickness=0,
                             command=self._open, cursor="hand2", takefocus=0,
                             padx=4, pady=0)
        self.btn.pack(side="right", fill="y")
        # 监听变量变化：中文输入法提交、粘贴等不一定产生常规按键事件，用 trace 兜底
        self.var.trace_add("write", self._on_var_write)
        self.entry.bind("<KeyRelease>", self._on_key_release, add="+")
        self.entry.bind("<Down>", self._on_down, add="+")
        self.entry.bind("<Up>", self._on_up, add="+")
        self.entry.bind("<Return>", self._on_return, add="+")
        self.entry.bind("<Escape>", self._on_escape, add="+")
        self.entry.bind("<FocusOut>", self._on_focus_out, add="+")
        try:
            self.winfo_toplevel().bind("<ButtonPress-1>", self._on_root_click, add="+")
        except tk.TclError:
            pass

    def configure(self, **kw):
        if "values" in kw:
            self._values = [str(v) for v in kw.pop("values")]
            self._close_popup()
        if "state" in kw:
            self._state = kw.pop("state")
            st = "disabled" if self._state == "disabled" else "normal"
            self.entry.configure(state=st)
            self.btn.configure(state=st, image=self._icon_off if st == "disabled" else self._icon_on)
            if self._state == "disabled":
                self._close_popup()
        if kw:
            super().configure(**kw)

    def cget(self, key):
        if key == "state":
            return self._state
        return super().cget(key)

    def bind(self, seq, fn, add=None):
        self.entry.bind(seq, fn, add="+")

    def set_value(self, value):
        """程序设置文本（不触发筛选弹窗）。"""
        self._prog = True
        self._trace_q = None
        try:
            self.var.set(value)
        finally:
            self._prog = False

    def focus_set(self):
        self.entry.focus_set()

    def selection_range(self, a, b):
        self.entry.selection_range(a, b)

    def icursor(self, i):
        self.entry.icursor(i)

    # ---- 模糊匹配 ----
    @staticmethod
    def _subseq(q, n):
        """q 的字符按顺序出现在 n 中（允许中间隔字），返回首字符位置；不匹配返回 None。"""
        it, first = 0, -1
        for ch in q:
            p = n.find(ch, it)
            if p < 0:
                return None
            if first < 0:
                first = p
            it = p + 1
        return first

    @classmethod
    def _fuzzy_score(cls, query, name):
        q = query.strip().lower()
        if not q:
            return (0, 0)
        n = name.lower()
        if n == q:
            return (0, 0)
        if n.startswith(q):
            return (1, 0)
        idx = n.find(q)
        if idx >= 0:
            return (2, idx)
        tokens = [t for t in q.split() if t]
        if len(tokens) > 1:
            if all(t in n or cls._subseq(t, n) is not None for t in tokens):
                return (3, 0)
            return None
        pos = cls._subseq(tokens[0], n)
        if pos is not None:
            return (4, pos)
        return None

    def _filter_values(self, query):
        q = (query or "").strip()
        if not q:
            return list(self._values)
        scored = []
        for i, v in enumerate(self._values):
            sc = self._fuzzy_score(q, v)
            if sc is not None:
                scored.append((sc[0], sc[1], len(v), i, v))
        scored.sort()
        return [x[4] for x in scored]

    # ---- 下拉弹窗 ----
    def _ensure_popup(self):
        if self._popup is not None:
            try:
                if self._popup.winfo_exists():
                    return
            except tk.TclError:
                pass
        top = tk.Toplevel(self)
        top.overrideredirect(True)
        top.configure(bg=BORDER)
        try:
            top.attributes("-topmost", True)
        except tk.TclError:
            pass
        lb = tk.Listbox(top, bg=FIELD, fg=TEXT, font=FONT_S, bd=0, highlightthickness=0,
                        selectbackground=GREEN_DIM, selectforeground=GREEN,
                        activestyle="none", takefocus=0, exportselection=False)
        lb.pack(fill="both", expand=True, padx=1, pady=1)
        lb.bind("<ButtonPress-1>", self._on_lb_click)
        lb.bind("<MouseWheel>",
                lambda e: (lb.yview_scroll(int(-e.delta / 120), "units"), "break")[1])
        self._popup = top
        self._popup_lb = lb

    def _close_popup(self):
        if self._popup is not None:
            try:
                self._popup.destroy()
            except tk.TclError:
                pass
        self._popup = None
        self._popup_lb = None
        self._shown = []
        self._hl = -1

    def _highlight(self, i):
        lb = self._popup_lb
        if lb is None or not self._shown:
            return
        i = max(0, min(len(self._shown) - 1, i))
        self._hl = i
        lb.selection_clear(0, "end")
        lb.selection_set(i)
        lb.activate(i)
        lb.see(i)

    def _show_popup(self, query="", show_all=False):
        if self._state == "disabled":
            return
        vals = list(self._values) if show_all else self._filter_values(query)
        if not vals:
            self._close_popup()
            return
        self._ensure_popup()
        lb = self._popup_lb
        self._shown = vals
        lb.delete(0, "end")
        for v in vals:
            lb.insert("end", v)
        cur = self.var.get().strip()
        if show_all and cur in vals:
            self._hl = vals.index(cur)
        else:
            self._hl = 0
        self._highlight(self._hl)
        top = self._popup
        row_h = max(18, tkfont.Font(font=FONT_S).metrics("linespace") + 2)
        h = min(row_h * len(vals) + 4, row_h * 10 + 4)
        w = max(self.winfo_width(), 180)
        x = self.entry.winfo_rootx()
        y = self.entry.winfo_rooty() + self.entry.winfo_height()
        sw, sh = top.winfo_screenwidth(), top.winfo_screenheight()
        x = max(0, min(x, sw - w - 4))
        if y + h > sh:
            y = max(0, self.entry.winfo_rooty() - h)
        top.geometry(f"{w}x{h}+{x}+{y}")
        top.lift()

    def _pick(self, i):
        if not (0 <= i < len(self._shown)):
            return
        val = self._shown[i]
        self.set_value(val)
        self._close_popup()
        self.entry.icursor("end")
        try:
            self.entry.event_generate("<<ComboboxSelected>>")
        except tk.TclError:
            pass

    def _open(self):
        if self._state == "disabled" or not self._values:
            return
        self._show_popup("", show_all=True)
        self.entry.focus_set()

    # ---- 事件 ----
    def _on_lb_click(self, e):
        lb = self._popup_lb
        if lb is not None:
            idx = lb.nearest(e.y)
            if 0 <= idx < len(self._shown):
                self._pick(idx)
        return "break"

    def _on_root_click(self, e):
        if self._popup is None:
            return
        try:
            w = e.widget
            if w is self.entry or w is self.btn or str(w).startswith(str(self._popup)):
                return
        except Exception:
            pass
        self._close_popup()

    def _on_var_write(self, *_a):
        """输入框内容变化（含中文输入法提交、粘贴）时实时模糊筛选。"""
        if self._prog or self._state == "disabled":
            return
        try:
            focused = self.focus_get() is self.entry
        except Exception:
            focused = False
        if not focused:
            return
        q = self.var.get().strip()
        if q == self._trace_q:
            return
        self._trace_q = q
        self._show_popup(q, show_all=False)

    def _on_key_release(self, e):
        if self._state == "disabled":
            return
        if e.keysym in ("Up", "Down", "Left", "Right", "Home", "End", "Return", "Escape",
                        "Tab", "Shift_L", "Shift_R", "Control_L", "Control_R", "Alt_L",
                        "Alt_R", "Caps_Lock", "Win_L", "Win_R"):
            return
        self._show_popup(self.var.get().strip(), show_all=False)

    def _on_down(self, e=None):
        if self._state == "disabled":
            return "break"
        if self._popup is None:
            self._show_popup("", show_all=True)
        elif self._shown:
            self._highlight(self._hl + 1)
        return "break"

    def _on_up(self, e=None):
        if self._state == "disabled":
            return "break"
        if self._popup is None:
            self._show_popup("", show_all=True)
        elif self._shown:
            self._highlight(self._hl - 1)
        return "break"

    def _on_return(self, e=None):
        if self._popup is not None and self._shown:
            i = self._hl if 0 <= self._hl < len(self._shown) else 0
            self._pick(i)
        return None

    def _on_escape(self, e=None):
        if self._popup is not None:
            self._close_popup()
            return "break"
        return None

    def _on_focus_out(self, e=None):
        try:
            self._focus_job = self.after(150, self._check_focus)
        except tk.TclError:
            pass

    def _check_focus(self):
        self._focus_job = None
        if self._popup is None:
            return
        try:
            fw = self.focus_get()
        except Exception:
            fw = None
        if fw is not None and (fw is self.entry or fw is self.btn
                               or str(fw).startswith(str(self._popup))):
            return
        self._close_popup()


class DarkCheck(tk.Button):
    """深色开关：tk.Button + ☑/☐ 前缀，替代 Windows 下颜色不可靠的 tk.Checkbutton。
    绑定 BooleanVar，选中=FIELD 填充、未选=PANEL；兼容 configure(state=…)。"""

    def __init__(self, parent, text="", variable=None, command=None, **kw):
        self._var = variable if variable is not None else tk.BooleanVar()
        self._text = text
        self._command = command
        super().__init__(parent, bg=PANEL, fg=DIM, bd=0, relief="flat",
                         disabledforeground=DIM,
                         activebackground=GREEN_DIM, activeforeground=GREEN,
                         font=FONT_S, anchor="w", command=self._toggle, **kw)
        self._var.trace_add("write", lambda *a: self._sync())
        self._sync()

    def _sync(self):
        on = bool(self._var.get())
        # 用 ●/○（雅黑可渲染），避免 ☑/☐ 缺字形显示为白块
        self.configure(text=("● " if on else "○ ") + self._text,
                       bg=FIELD if on else PANEL,
                       fg=GREEN if on else DIM)

    def _toggle(self):
        self._var.set(not bool(self._var.get()))
        if self._command:
            self._command()


class VersionDialog(tk.Toplevel):
    """标注版本管理：存当前为快照、导出标准 YOLO 数据集、恢复、重命名、删除。"""

    @classmethod
    def open(cls, parent, app):
        dlg = cls(parent, app)
        parent.wait_window(dlg)

    def __init__(self, parent, app):
        super().__init__(parent)
        self.app = app
        self.px = app._px
        px = self.px
        self.project = app.project_root
        self.title("标注版本管理")
        self.configure(bg=BG)
        self.transient(parent)
        self.resizable(False, False)
        tk.Label(self, text="标注版本管理", bg=BG, fg=TEXT, font=FONT_H).pack(
            anchor="w", padx=px(16), pady=(px(14), px(2)))
        tk.Label(self, text="版本是项目标注的不可变快照（标注+物料清单）；训练完成后会自动生成含模型的版本，"
                            "可下载该版本的 ONNX 模型，也可导出标准 YOLO 数据集。",
                 bg=BG, fg=DIM, font=FONT_S, wraplength=px(520), justify="left").pack(
            anchor="w", padx=px(16))

        nrow = tk.Frame(self, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        nrow.pack(fill="x", padx=px(16), pady=(px(12), px(8)))
        r = tk.Frame(nrow, bg=PANEL)
        r.pack(fill="x", padx=px(12), pady=px(8))
        app._btn(r, "存当前为新版本", self._save_current, green=True).pack(side="left")
        tk.Label(r, text="把当前全部标注与物料清单固化为快照", bg=PANEL, fg=DIM,
                 font=FONT_S).pack(side="left", padx=(px(8), 0))

        lrow = tk.Frame(self, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        lrow.pack(fill="both", expand=True, padx=px(16), pady=(0, px(10)))
        head = tk.Frame(lrow, bg=PANEL)
        head.pack(fill="x", padx=px(12), pady=(px(8), px(4)))
        tk.Label(head, text="已有版本", bg=PANEL, fg=TEXT, font=FONT_H).pack(side="left")
        self.count_label = tk.Label(head, text="", bg=PANEL, fg=DIM, font=FONT_S)
        self.count_label.pack(side="right")
        lf = tk.Frame(lrow, bg=FIELD)
        lf.pack(fill="both", expand=True, padx=px(12), pady=(0, px(10)))
        sb = ttk.Scrollbar(lf, style="Slim.Vertical.TScrollbar")
        sb.pack(side="right", fill="y")
        self.listbox = tk.Listbox(lf, bg=FIELD, fg=TEXT, font=FONT_S, bd=0,
                                  highlightthickness=0, selectbackground=GREEN_DIM,
                                  selectforeground=GREEN, activestyle="none",
                                  exportselection=False, height=8, yscrollcommand=sb.set)
        self.listbox.pack(side="left", fill="both", expand=True)
        sb.config(command=self.listbox.yview)
        ops = tk.Frame(lrow, bg=PANEL)
        ops.pack(fill="x", padx=px(12), pady=(0, px(2)))
        app._btn(ops, "导出完整数据集", self._export_full,
                 style="Small.TButton").pack(side="left")
        app._btn(ops, "仅导出标注", self._export_labels,
                 style="Small.TButton").pack(side="left", padx=(px(6), 0))
        self.dl_btn = app._btn(ops, "下载模型", self._download_model,
                               style="Small.TButton")
        self.dl_btn.pack(side="left", padx=(px(6), 0))
        self.dl_btn.configure(state="disabled")
        app._btn(ops, "恢复此版本", self._restore,
                 style="Small.TButton").pack(side="left", padx=(px(6), 0))
        ops2 = tk.Frame(lrow, bg=PANEL)
        ops2.pack(fill="x", padx=px(12), pady=(0, px(4)))
        app._btn(ops2, "重命名", self._rename,
                 style="Small.TButton").pack(side="left")
        app._btn(ops2, "删除", self._delete,
                 style="Small.TButton").pack(side="left", padx=(px(6), 0))
        self.model_status = tk.Label(lrow, text="选中版本后显示模型状态（有模型 / 无模型）",
                                     bg=PANEL, fg=DIM, font=FONT_S, anchor="w",
                                     wraplength=px(540), justify="left")
        self.model_status.pack(fill="x", padx=px(12), pady=(0, px(2)))
        tk.Label(lrow, text="训练完成的版本带 ONNX 模型，可点「下载模型」保存；恢复会覆盖当前标注"
                            "（恢复前自动备份当前状态）。",
                 bg=PANEL, fg=DIM, font=FONT_S).pack(anchor="w", padx=px(12), pady=(0, px(8)))
        self.listbox.bind("<<ListboxSelect>>", self._on_select_version)
        self._vids = []
        self._refresh()

        bottom = tk.Frame(self, bg=BG)
        bottom.pack(fill="x", padx=px(16), pady=px(12))
        app._btn(bottom, "关闭", self.destroy).pack(side="right")
        self.bind("<Escape>", lambda e: self.destroy())
        self.update_idletasks()
        w = max(px(520), self.winfo_reqwidth())
        h = self.winfo_reqheight()
        pw, ph = max(parent.winfo_width(), 1), max(parent.winfo_height(), 1)
        x = max(0, parent.winfo_rootx() + (pw - w) // 2)
        y = max(0, parent.winfo_rooty() + (ph - h) // 2)
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        self.geometry(f"{w}x{h}+{min(x, max(0, sw - w))}+{min(y, max(0, sh - h))}")
        self.grab_set()
        self.focus_set()

    def _ask(self, title, prompt, initial=""):
        """深色主题输入框（替代系统浅色 simpledialog），返回字符串或 None。"""
        px = self.px
        win = tk.Toplevel(self)
        win.title(title)
        win.configure(bg=BG)
        win.transient(self)
        win.resizable(False, False)
        tk.Label(win, text=prompt, bg=BG, fg=TEXT, font=FONT_S).pack(
            anchor="w", padx=px(16), pady=(px(14), px(6)))
        var = tk.StringVar(value=initial)
        e = tk.Entry(win, textvariable=var, bg=FIELD, fg=TEXT, insertbackground=TEXT,
                     bd=0, relief="flat", highlightthickness=1,
                     highlightbackground=BORDER, highlightcolor=GREEN, font=FONT_S)
        e.pack(fill="x", padx=px(16), ipady=px(4))
        row = tk.Frame(win, bg=BG)
        row.pack(fill="x", padx=px(16), pady=px(12))
        result = {"v": None}

        def ok():
            result["v"] = var.get()
            win.destroy()

        self.app._btn(row, "确定", ok, green=True).pack(side="right")
        self.app._btn(row, "取消", win.destroy).pack(side="right", padx=(0, px(8)))
        e.bind("<Return>", lambda ev: ok())
        win.bind("<Escape>", lambda ev: win.destroy())
        win.update_idletasks()
        w = max(px(360), win.winfo_reqwidth())
        h = win.winfo_reqheight()
        x = max(0, self.winfo_rootx() + (self.winfo_width() - w) // 2)
        y = max(0, self.winfo_rooty() + (self.winfo_height() - h) // 2)
        win.geometry(f"{w}x{h}+{x}+{y}")
        win.grab_set()
        e.focus_set()
        e.select_range(0, "end")
        self.wait_window(win)
        return result["v"]

    def _refresh(self):
        self.listbox.delete(0, "end")
        rows = self.app.projects.list_versions(self.project)
        self._vids = [r["id"] for r in rows]
        self._versions = {r["id"]: r for r in rows}
        for r in rows:
            mtxt = "有模型" if r.get("model_path") else "无模型"
            self.listbox.insert("end", f"v{r['id']}  {r['name']}  ·  "
                                f"{r['image_count']}图/{r['box_count']}框/{r['class_count']}类"
                                f"  ·  {mtxt}")
        self.count_label.configure(text=f"共 {len(rows)} 个版本")
        self._on_select_version()

    def _on_select_version(self, _e=None):
        """选中版本时提示该版本有没有模型，并联动「下载模型」按钮可用状态。"""
        sel = self.listbox.curselection()
        row = None
        if sel:
            vid = self._vids[sel[0]]
            row = getattr(self, "_versions", {}).get(vid)
        if row is None:
            self.model_status.configure(text="选中版本后显示模型状态（有模型 / 无模型）", fg=DIM)
            if hasattr(self, "dl_btn"):
                self.dl_btn.configure(state="disabled")
            return
        has_model = bool(row.get("model_path"))
        if hasattr(self, "dl_btn"):
            self.dl_btn.configure(state="normal" if has_model else "disabled")
        note = f" ｜ 备注：{row['note']}" if row.get("note") else ""
        if has_model:
            self.model_status.configure(
                text=f"v{row['id']}：有模型（{Path(row['model_path']).name}），可点「下载模型」保存"
                     + note,
                fg=GREEN)
        else:
            self.model_status.configure(
                text=f"v{row['id']}：无模型（仅标注与物料清单快照，不能下载模型）" + note, fg=DIM)

    def _selected_vid(self):
        sel = self.listbox.curselection()
        if not sel:
            messagebox.showwarning("未选择版本", "请先在列表中选中一个版本。", parent=self)
            return None
        return self._vids[sel[0]]

    def _busy_guard(self):
        if self.app._ai_busy:
            messagebox.showwarning("AI 任务进行中", "请等待 AI 标注完成后再操作版本。", parent=self)
            return True
        return False

    def _save_current(self):
        if self._busy_guard():
            return
        if not self.app.images:
            messagebox.showwarning("无图片", "当前项目没有图片，无需保存版本。", parent=self)
            return
        name = self._ask("新版本", "版本名称：", time.strftime("版本 %Y-%m-%d %H:%M"))
        if not name:
            return
        note = self._ask("新版本", "备注（可空）：") or ""
        vid = self.app.projects.create_version(self.project, self.app.images,
                                               self.app.classes, self.app.material_descs,
                                               name.strip(), note.strip())
        self.app.log(f"已保存标注版本 v{vid}：{name.strip()}")
        self._refresh()

    def _export(self, include_images):
        vid = self._selected_vid()
        if vid is None:
            return
        rows = self.app.projects.list_versions(self.project)
        name = next((r["name"] for r in rows if r["id"] == vid), f"version_{vid}")
        dest = filedialog.asksaveasfilename(parent=self, title="导出 YOLO 数据集",
                                            defaultextension=".zip", initialfile=f"{name}.zip",
                                            filetypes=[("ZIP 压缩包", "*.zip")])
        if not dest:
            return
        try:
            res = self.app.projects.export_version(self.project, vid, dest,
                                                   include_images=include_images)
        except Exception as e:
            messagebox.showerror("导出失败", str(e), parent=self)
            return
        mode = "完整数据集" if include_images else "仅标注"
        msg = f"已导出{mode}：{dest}\n标注 {res['labels']} 个"
        if include_images:
            msg += f"，图片 {res['exported']} 张"
            if res["missing"]:
                msg += f"（{res['missing']} 张图已不存在，跳过）"
        self.app.log(msg.replace("\n", " "))
        messagebox.showinfo("导出完成", msg, parent=self)

    def _export_full(self):
        self._export(True)

    def _export_labels(self):
        self._export(False)

    def _download_model(self):
        """下载选中版本归档的 ONNX 模型到用户指定位置。"""
        vid = self._selected_vid()
        if vid is None:
            return
        src = self.app.projects.get_version_model(self.project, vid)
        if src is None:
            messagebox.showwarning(
                "该版本无模型",
                f"版本 v{vid} 没有关联模型。\n只有训练完成后自动生成的版本（列表标「有模型」）带模型。",
                parent=self)
            return
        rows = self.app.projects.list_versions(self.project)
        row = next((r for r in rows if r["id"] == vid), None)
        safe = re.sub(r'[\\/:*?"<>|]+', "_", (row["name"] if row else "")).strip()
        init_name = f"{safe or f'version_{vid}'}.onnx"
        dest = filedialog.asksaveasfilename(parent=self, title="下载该版本的模型",
                                            defaultextension=".onnx", initialfile=init_name,
                                            filetypes=[("ONNX 模型", "*.onnx")])
        if not dest:
            return
        try:
            self.app.projects.export_version_model(self.project, vid, dest)
        except Exception as e:
            messagebox.showerror("下载失败", str(e), parent=self)
            return
        self.app.log(f"已下载版本 v{vid} 的模型：{dest}")
        messagebox.showinfo("下载完成", f"已保存该版本的模型：\n{dest}", parent=self)

    def _restore(self):
        vid = self._selected_vid()
        if vid is None or self._busy_guard():
            return
        if not messagebox.askyesno("恢复版本",
                                   f"用版本 v{vid} 覆盖当前标注与物料清单？\n恢复前会自动备份当前状态。",
                                   parent=self):
            return
        self.app.projects.create_version(self.project, self.app.images, self.app.classes,
                                         self.app.material_descs,
                                         time.strftime("恢复前备份 %H:%M:%S"), "自动备份")
        try:
            classes, descs = self.app.projects.restore_version(self.project, vid)
        except Exception as e:
            messagebox.showerror("恢复失败", str(e), parent=self)
            return
        self.app.classes = classes
        self.app.material_descs = descs
        self.app.load_directory(self.project)
        model = self.app.projects.get_version_model(self.project, vid)
        if model is not None:
            self.app.onnx_path = str(model)
            self.app._vmodel.clear()
            self.app._refresh_verify_bar()
            self.app.log(f"已恢复版本 v{vid} 关联模型：{model.name}")
        self.app.log(f"已恢复标注版本 v{vid}（{len(classes)} 类物料）")
        self._refresh()

    def _rename(self):
        vid = self._selected_vid()
        if vid is None:
            return
        name = self._ask("重命名版本", "版本名称：")
        if not name:
            return
        note = self._ask("重命名版本", "备注（可空）：") or ""
        self.app.projects.rename_version(self.project, vid, name.strip(), note.strip())
        self._refresh()

    def _delete(self):
        vid = self._selected_vid()
        if vid is None or self._busy_guard():
            return
        if not messagebox.askyesno("删除版本", f"删除版本 v{vid}？此操作不可撤销。", parent=self):
            return
        self.app.projects.delete_version(self.project, vid)
        self.app.log(f"已删除标注版本 v{vid}")
        self._refresh()


class App:
    def __init__(self, root):
        self.root = root
        root.title("视觉标准化管理系统 - 标注与训练")
        self.scale = max(1.0, root.winfo_fpixels("1i") / 96.0)
        px = self._px
        w, h = px(1330), px(860)
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        w = min(w, max(px(900), sw - px(20)))
        h = min(h, max(px(600), sh - px(60)))
        root.geometry(f"{w}x{h}+{max(0, (sw - w) // 2)}+{max(0, (sh - h) // 2)}")
        root.minsize(px(1120), px(760))
        root.configure(bg=BG)
        root.option_add("*Font", FONT)

        self.image_dir = None
        self.dataset_root = None
        self.project_root = None
        self.images = []
        self.cur = -1
        self.pil = None
        self.photo = None
        self.disp = (0, 0, 0, 0)  # ox, oy, dw, dh
        self.boxes = []  # [cls, nx, ny, nw, nh]
        self.sel_box = -1
        self.classes = []
        self.material_descs = {}  # 物料名 → 说明（与 self.classes 同源，统一物料清单）
        self.material_metas = {}  # 物料名 → 本体元数据（本质属性 kind/material/form/structure/function）
        self.sel_class = 0
        self.counts = []
        self.unlabeled = 0
        self.dirty = False
        self.mode = "select"
        self.drag = None
        self._cls_drag = None  # 物料列表拖动排序状态
        self._undo = []       # 当前图片的标注撤销栈
        self.poly = []        # 闭合线顶点（归一化坐标）
        self.poly_hover = None
        self.verify = False
        self.onnx_path = None
        self.verify_boxes = []
        self.track_hl = []      # 轨迹浏览高亮：当前帧内该轨迹成员框（归一化 x,y,w,h）
        self.verify_busy = False
        self._vmodel = {}
        self.cfg = {"epochs": 100, "imgsz": 640, "batch": 16,
                    "model": "yolo11n.pt", "device": "auto"}
        self.train_proc = None
        self._train_model_exported = False
        self.train_stage = "等待开始训练..."
        self._no_class_tip = False
        self._sash = None
        self._pen_cursor = pen_cursor_spec()
        self._tip_job = None
        self._tip_win = None
        self._marquee = {}       # 列表跑马灯状态：key → {full, trunc, active, off, avail}
        self._marquee_job = None
        self._fit_job = None
        self._fit_key = None
        self._vext = None
        self._ai_busy = False
        self._ai_mode = ""
        self._ai_cancel = threading.Event()
        self.ai_manifest = None
        self.ai_flow_v2 = os.environ.get("AISOP_AI_FLOW", "").strip().lower() != "v1"
        # 批量标注幻灯片：哪张完成就切到哪张展示（队列匀速播放 + 扫描入场动画）
        self._slide_queue = []
        self._slide_job = None
        self._slide_fx_job = None
        self._slide_playing = False
        self._slide_reveal = None
        self._batch_done_n = 0
        self._batch_total = 0
        # 大项目（上千张图）列表/标注状态缓存：避免每次刷新都重读上千个标注文件或重建整张列表
        self._annot_cache = {}
        self._label_boxes_cache = {}
        self._refreshing_list = False
        self._img_pos = {}
        # 核心服务（持久化 / 项目生命周期），界面层只持有引用与展示状态
        self.paths = TrainerPaths.default()
        self.db = Database(self.paths.db_path())
        self.llm_store = LlmConfigStore(self.db)
        self.project_store = ProjectStore(self.db)
        self.projects = ProjectService(self.paths, self.project_store)
        try:
            self.llm_cfg = self.llm_store.load()
        except Exception:
            self.llm_cfg = {"base_url": DEFAULT_LLM_BASE, "model": DEFAULT_LLM_MODEL,
                            "api_key": "", "prompt": DEFAULT_AI_PROMPT,
                            "inventory_prompt": INVENTORY_PROMPT,
                            "consolidate_prompt": CONSOLIDATE_PROMPT,
                            "locate_prompt": LOCATE_PROMPT,
                            "workers": DEFAULT_WORKERS,
                            "manifest_cap": UNLIMITED,
                            "keyframe_thr": DEFAULT_KEYFRAME_THR,
                            "anchor_sec": 0.25}
        self.ai_workers = int(self.llm_cfg.get("workers", DEFAULT_WORKERS))
        self.q = queue.Queue()

        try:
            saved_theme = self.project_store.get_app_state("ui_theme") or "dark"
        except Exception:
            saved_theme = "dark"
        apply_theme_globals(saved_theme)
        self.root.configure(bg=BG)  # 按已保存主题设置窗口底色（之前漏设，重启后底色仍是黑）

        self._build_style()
        self._build_ui()
        self._sync_theme_btn()
        self.set_mode("select")  # 默认选择模式：浏览/选中/移动/改物料，不误画框
        self._restore_last_project()
        self.log("系统就绪")
        self.log("请通过「项目管理」新建或打开项目")
        threading.Thread(target=self._cuda_check, daemon=True).start()
        root.after(100, self._poll)
        root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ---- 界面 ----
    def _px(self, v):
        s = getattr(self, "scale", 1.0)
        return int(round(v * s))

    def _build_style(self):
        st = ttk.Style(self.root)
        px = self._px
        pal = THEMES.get(_CURRENT_THEME, THEME_DARK)
        dis_bg, press_bg, act_bg = (
            pal["BTN_DISABLED_BG"], pal["BTN_PRESSED_BG"], pal["BTN_ACTIVE_BG"])
        dis_fg = pal["BTN_DISABLED_FG"]
        if st.theme_use() != "clam":
            st.theme_use("clam")
        st.configure("TButton", background=FIELD, foreground=TEXT, bordercolor=BORDER,
                     lightcolor=FIELD, darkcolor=FIELD, focuscolor=FIELD,
                     relief="flat", padding=(px(12), px(6)), font=FONT_S, anchor="center")
        st.map("TButton",
               background=[("disabled", dis_bg), ("pressed", press_bg), ("active", act_bg)],
               foreground=[("disabled", dis_fg)],
               bordercolor=[("disabled", BORDER)],
               lightcolor=[("pressed", press_bg), ("active", act_bg)],
               darkcolor=[("pressed", press_bg), ("active", act_bg)])
        st.configure("Primary.TButton", background=GREEN, foreground=pal["ON_GREEN"],
                     bordercolor=GREEN, lightcolor=GREEN, darkcolor=GREEN, font=FONT_B)
        st.map("Primary.TButton",
               background=[("disabled", pal["PRIMARY_DISABLED_BG"]),
                           ("pressed", pal["PRIMARY_PRESSED_BG"]),
                           ("active", pal["PRIMARY_ACTIVE_BG"])],
               foreground=[("disabled", pal["PRIMARY_DISABLED_FG"])],
               bordercolor=[("disabled", pal["PRIMARY_DISABLED_BG"])],
               lightcolor=[("pressed", pal["PRIMARY_PRESSED_BG"]),
                           ("active", pal["PRIMARY_ACTIVE_BG"])],
               darkcolor=[("pressed", pal["PRIMARY_PRESSED_BG"]),
                          ("active", pal["PRIMARY_ACTIVE_BG"])])
        st.configure("Small.TButton", padding=(px(6), px(2)), font=FONT_S)
        # 图标按钮：统一小内边距 + 符号字体，配合悬停提示使用
        st.configure("Icon.TButton", background=FIELD, foreground=TEXT, bordercolor=BORDER,
                     lightcolor=FIELD, darkcolor=FIELD, focuscolor=FIELD,
                     relief="flat", padding=(px(2), px(2)),
                     font=("Segoe UI Symbol", 10), anchor="center")
        st.map("Icon.TButton",
               background=[("disabled", dis_bg), ("pressed", press_bg), ("active", act_bg)],
               foreground=[("disabled", dis_fg)],
               bordercolor=[("disabled", BORDER)],
               lightcolor=[("pressed", press_bg), ("active", act_bg)],
               darkcolor=[("pressed", press_bg), ("active", act_bg)])
        # 模式按钮用小内边距：右栏窄，三个按钮并排时不能用默认大 padding，否则挤出面板
        st.configure("Mode.TButton", background=FIELD, foreground=TEXT, bordercolor=BORDER,
                     padding=(px(4), px(5)))
        st.configure("ModeOn.TButton", background=GREEN_DIM, foreground=GREEN,
                     bordercolor=GREEN, lightcolor=GREEN_DIM, darkcolor=GREEN_DIM, font=FONT_B,
                     padding=(px(4), px(5)))
        st.map("ModeOn.TButton",
               background=[("pressed", pal["MODE_ON_PRESSED_BG"]),
                           ("active", pal["MODE_ON_PRESSED_BG"])],
               lightcolor=[("pressed", pal["MODE_ON_PRESSED_BG"]),
                           ("active", pal["MODE_ON_PRESSED_BG"])],
               darkcolor=[("pressed", pal["MODE_ON_PRESSED_BG"]),
                          ("active", pal["MODE_ON_PRESSED_BG"])])
        st.configure("TProgressbar", background=GREEN, troughcolor=FIELD,
                     bordercolor=PANEL, lightcolor=GREEN, darkcolor=GREEN,
                     thickness=px(6))
        st.configure("Slim.Vertical.TScrollbar", background=pal["SCROLL_BG"],
                     troughcolor=PANEL, bordercolor=PANEL,
                     lightcolor=pal["SCROLL_BG"], darkcolor=pal["SCROLL_BG"],
                     arrowcolor=pal["SCROLL_ARROW"], gripcount=0, arrowsize=px(12))
        st.map("Slim.Vertical.TScrollbar", background=[("active", pal["SCROLL_ACTIVE_BG"])])
        st.configure("TScale", background=PANEL, troughcolor=FIELD,
                     bordercolor=FIELD, lightcolor=GREEN, darkcolor=GREEN)
        # 物料树（品类 → 物料）：与列表同底色，选中绿底绿字
        st.configure("Cls.Treeview", background=FIELD, foreground=TEXT,
                     fieldbackground=FIELD, font=FONT_S, rowheight=px(22),
                     borderwidth=0)
        st.map("Cls.Treeview", background=[("selected", GREEN_DIM)],
               foreground=[("selected", GREEN)])

    def _btn(self, parent, text, cmd, green=False, style=None, **kw):
        kw.setdefault("cursor", "hand2")
        b = ttk.Button(parent, text=text, command=cmd,
                       style=style or ("Primary.TButton" if green else "TButton"), **kw)
        return b

    # ---- 图标按钮 + 悬停提示（隐藏功能统一做成图标入口） ----
    def _attach_tip(self, widget, text):
        if not text:
            return widget
        widget.bind("<Enter>", lambda e, w=widget, t=text: self._tip_schedule(w, t), add="+")
        widget.bind("<Leave>", lambda e: self._tip_hide(), add="+")
        widget.bind("<ButtonPress-1>", lambda e: self._tip_hide(), add="+")
        return widget


    def _icon_size_for(self, style):
        if style in ("Mode.TButton", "ModeOn.TButton"):
            return self._px(17)
        if style == "Small.TButton":
            return self._px(13)
        return self._px(15)

    def _icon_color_for(self, glyph, style):
        name = _ICON_GLYPHS.get(glyph, glyph)
        if style == "ModeOn.TButton":
            return GREEN
        if name in ("star", "sun"):
            return YELLOW
        return TEXT

    def _apply_icon_btn(self, btn, glyph=None, style=None):
        """把按钮显示切换为统一绘制的矢量图标，并按样式/状态着色（不依赖字体字符）。"""
        if glyph is not None:
            btn._icon_glyph = glyph
        if style is not None:
            btn._icon_style = style
            btn.configure(style=style)
        g = getattr(btn, "_icon_glyph", "")
        st = getattr(btn, "_icon_style", "Icon.TButton")
        name = _ICON_GLYPHS.get(g, g)
        photo = vector_icon_photo(name, self._icon_color_for(g, st), self._icon_size_for(st))
        btn._icon_img = photo
        btn.configure(image=photo)
        return btn

    def _set_icon_btn(self, btn, glyph=None, style=None):
        return self._apply_icon_btn(btn, glyph=glyph, style=style)

    def _icon_btn(self, parent, glyph, cmd, tip="", style="Icon.TButton", **kw):
        kw.setdefault("cursor", "hand2")
        if "text" in kw:
            kw.setdefault("compound", "left")
        b = ttk.Button(parent, command=cmd, style=style, **kw)
        self._attach_tip(b, tip)
        self._apply_icon_btn(b, glyph=glyph, style=style)
        return b

    # ---- 主题切换（暗色 / 亮色） ----
    def _walk_widgets(self, start):
        yield start
        try:
            kids = start.winfo_children()
        except tk.TclError:
            return
        for ch in kids:
            yield from self._walk_widgets(ch)

    def _retheme_widget_tree(self, widget, cmap_bg, cmap_fg):
        """把已创建控件上的旧主题色就地映射为新主题色（含文本标签与列表项）。"""
        fg_opts = {"foreground", "activeforeground", "disabledforeground",
                   "selectforeground", "inactiveforeground"}
        opts = ("background", "foreground", "highlightbackground", "highlightcolor",
                "insertbackground", "selectbackground", "selectforeground",
                "activebackground", "activeforeground", "disabledbackground",
                "disabledforeground", "readonlybackground", "troughcolor",
                "selectcolor", "inactivebackground", "inactiveforeground")
        changes = {}
        for opt in opts:
            try:
                cur = widget.cget(opt)
            except tk.TclError:
                continue
            if isinstance(cur, str):
                cmap = cmap_fg if opt in fg_opts else cmap_bg
                new = cmap.get(cur.strip().lower())
                if new and new != cur.strip().lower():
                    changes[opt] = new
        if changes:
            try:
                widget.configure(**changes)
            except tk.TclError:
                pass
        if isinstance(widget, tk.Text):
            for tag in widget.tag_names():
                upd = {}
                for opt in ("foreground", "background"):
                    try:
                        cur = widget.tag_cget(tag, opt)
                    except tk.TclError:
                        continue
                    cmap = cmap_fg if opt == "foreground" else cmap_bg
                    new = cmap.get(str(cur).strip().lower())
                    if new:
                        upd[opt] = new
                if upd:
                    try:
                        widget.tag_configure(tag, **upd)
                    except tk.TclError:
                        pass
        elif isinstance(widget, tk.Listbox):
            for i in range(widget.size()):
                upd = {}
                for opt in ("foreground", "background"):
                    try:
                        cur = widget.itemcget(i, opt)
                    except tk.TclError:
                        continue
                    cmap = cmap_fg if opt == "foreground" else cmap_bg
                    new = cmap.get(str(cur).strip().lower())
                    if new:
                        upd[opt] = new
                if upd:
                    try:
                        widget.itemconfigure(i, **upd)
                    except tk.TclError:
                        pass
        try:
            children = widget.winfo_children()
        except tk.TclError:
            children = []
        for ch in children:
            self._retheme_widget_tree(ch, cmap_bg, cmap_fg)

    def _refresh_icon_buttons(self):
        """主题切换后按新配色重绘所有矢量图标按钮。"""
        for w in self._walk_widgets(self.root):
            if hasattr(w, "_icon_glyph"):
                try:
                    self._apply_icon_btn(w)
                except tk.TclError:
                    pass

    def _sync_theme_btn(self):
        btn = getattr(self, "theme_btn", None)
        if btn is not None:
            self._set_icon_btn(btn, glyph="sun" if _CURRENT_THEME == "dark" else "moon")

    def toggle_theme(self):
        """在暗色 / 亮色主题间切换：重配 ttk 样式、就地换肤全部控件、重绘图标与画布。"""
        old = _CURRENT_THEME
        new = "light" if old == "dark" else "dark"
        cmap_bg = theme_color_map(old, new, fg=False)
        cmap_fg = theme_color_map(old, new, fg=True)
        apply_theme_globals(new)
        self._build_style()
        self._retheme_widget_tree(self.root, cmap_bg, cmap_fg)
        self._sync_theme_btn()
        self._refresh_icon_buttons()
        self._refresh_chips()
        self._redraw()
        self._refresh_class_ref()  # 示意图轮播的圆角底与按钮图标按新主题重绘
        try:
            self.project_store.set_app_state("ui_theme", new)
        except Exception:
            pass
        self.log("已切换为" + ("亮色主题" if new == "light" else "暗色主题"))

    def _tip_schedule(self, widget, text):
        self._tip_hide()
        try:
            self._tip_job = self.root.after(450, lambda: self._tip_show(widget, text))
        except tk.TclError:
            self._tip_job = None

    def _tip_show(self, widget, text):
        try:
            if not widget.winfo_exists():
                return
            x = widget.winfo_rootx() + self._px(4)
            y = widget.winfo_rooty() + widget.winfo_height() + self._px(4)
        except tk.TclError:
            return
        try:
            if self._tip_win is None or not self._tip_win.winfo_exists():
                tw = tk.Toplevel(self.root)
                tw.overrideredirect(True)
                tw.configure(bg=BORDER)
                self._tip_win = tw
                self._tip_label = tk.Label(tw, text=text, bg=CANVAS_BG, fg=TEXT,
                                           font=FONT_S, padx=self._px(8), pady=self._px(4),
                                           justify="left", wraplength=self._px(320))
                self._tip_label.pack(padx=1, pady=1)
            self._tip_label.configure(text=text)
            self._tip_win.update_idletasks()
            sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
            ww, wh = self._tip_win.winfo_reqwidth(), self._tip_win.winfo_reqheight()
            x = min(x, max(0, sw - ww - 4))
            y = min(y, max(0, sh - wh - 4))
            self._tip_win.geometry(f"+{x}+{y}")
            self._tip_win.deiconify()
            self._tip_win.lift()
        except tk.TclError:
            pass

    def _tip_hide(self):
        if self._tip_job is not None:
            try:
                self.root.after_cancel(self._tip_job)
            except Exception:
                pass
            self._tip_job = None
        if self._tip_win is not None:
            try:
                self._tip_win.destroy()
            except tk.TclError:
                pass
            self._tip_win = None

    def _card(self, parent, **kw):
        return tk.Frame(parent, bg=PANEL, highlightbackground=BORDER,
                        highlightthickness=1, **kw)

    def _header(self, parent, text, on_hide=None, hide_text="«"):
        px = self._px
        row = tk.Frame(parent, bg=PANEL)
        row.pack(fill="x", padx=px(12), pady=(px(10), px(5)))
        tk.Frame(row, bg=GREEN, width=px(3), height=px(14)).pack(side="left", padx=(0, px(8)))
        tk.Label(row, text=text, bg=PANEL, fg=TEXT, font=FONT_H, anchor="w").pack(side="left")
        if on_hide is not None:
            self._icon_btn(row, hide_text, on_hide, "隐藏该栏（可在底部图标恢复显示）"
                           ).pack(side="right")
        return row

    def _build_restore_bar(self, parent):
        # 侧栏收起后，这里会出现对应的「显示xxx」按钮，点一下即可恢复
        self.restore_bar = tk.Frame(parent, bg=BG)
        self.restore_bar.pack(side="right", padx=(self._px(4), 0))

    def _show_pane(self, key):
        self._set_pane_visible(key, True)

    def _refresh_restore_bar(self):
        px = self._px
        bar = getattr(self, "restore_bar", None)
        if bar is None:
            return
        for w in bar.winfo_children():
            w.destroy()
        for key, glyph, tip in [("images", "▤", "显示图片栏"),
                                ("materials", "▦", "显示物料栏"),
                                ("ops", "▥", "显示标注操作栏")]:
            if not getattr(self, "_pane_visible", {}).get(key, True):
                self._icon_btn(bar, glyph, lambda k=key: self._show_pane(k), tip,
                               style="Small.TButton").pack(side="right", padx=(px(4), 0))

    def _hide_pane(self, key):
        self._set_pane_visible(key, False)

    def _set_pane_visible(self, key, show):
        if not hasattr(self, "_pane_visible"):
            return
        if self._pane_visible.get(key) == bool(show):
            return
        px = self._px
        w = self._panes.get(key)
        if w is None:
            return
        if show:
            opts = {"stretch": "never",
                    "minsize": px(210 if key == "ops" else (130 if key == "materials" else 140))}
            if key in self._pane_widths:
                opts["width"] = self._pane_widths[key]
            ref = None
            order = self._pane_order
            for k in order[order.index(key) + 1:]:
                if k == "main" or self._pane_visible.get(k):
                    ref = self._panes[k]
                    break
            if ref is not None:
                self.hpaned.add(w, before=ref, **opts)
            else:
                self.hpaned.add(w, **opts)
            self._pane_visible[key] = True
        else:
            try:
                self._pane_widths[key] = max(px(120), w.winfo_width())
            except tk.TclError:
                pass
            self.hpaned.forget(w)
            self._pane_visible[key] = False
        self._refresh_restore_bar()

    def _divider(self, parent):
        tk.Frame(parent, bg=BORDER, height=1).pack(fill="x", padx=self._px(12),
                                                    pady=(self._px(8), 0))

    # ---- 分隔条拖动：只移动一条指示线，松手后才真正重排（避免拖动时反复重绘文字/图片） ----
    def _setup_sash_drag(self, paned, orient):
        paned.bind("<ButtonPress-1>",
                   lambda e, p=paned, o=orient: self._sash_press(e, p, o), add="+")
        paned.bind("<B1-Motion>",
                   lambda e, p=paned, o=orient: self._sash_drag(e, p, o), add="+")
        paned.bind("<ButtonRelease-1>",
                   lambda e, p=paned, o=orient: self._sash_release(e, p, o), add="+")

    def _cursor_guard(self, e):
        """全局光标守卫：按指针真实位置决定分隔条光标。
        指针压在分隔条上=缩放光标，其余一律默认——不依赖 <Leave>，
        避免 Windows 下子控件继承父容器缩放光标后一直不恢复。"""
        if self._sash is not None:
            return
        for paned, orient in ((self.hpaned, "h"), (self.vpaned, "v")):
            try:
                x = e.x_root - paned.winfo_rootx()
                y = e.y_root - paned.winfo_rooty()
                w, h = paned.winfo_width(), paned.winfo_height()
            except tk.TclError:
                continue
            idx = (self._sash_index_at(paned, orient, x, y)
                   if (0 <= x < w and 0 <= y < h) else None)
            cur = ("sb_h_double_arrow" if orient == "h" else "sb_v_double_arrow") \
                if idx is not None else ""
            try:
                if paned.cget("cursor") != cur:
                    paned.configure(cursor=cur)
            except tk.TclError:
                pass

    def _sash_index_at(self, paned, orient, ex, ey):
        n = len(paned.panes())
        c = ex if orient == "h" else ey
        # 只在分隔条中线附近很窄的范围内响应（缩小热区，避免鼠标还离得很远就变光标）
        tol = max(4, self._px(2))
        for i in range(n - 1):
            try:
                sx, sy = paned.sash_coord(i)
            except tk.TclError:
                continue
            pos = sx if orient == "h" else sy
            if abs(c - pos) <= tol:
                return i
        return None

    def _toggle_log(self):
        px = self._px
        if self._log_collapsed:
            self.logf.pack(side="top", fill="both", expand=True, pady=(px(8), px(6)))
            self._log_collapsed = False
            self._set_icon_btn(self.log_toggle_btn, glyph="▾")
            try:
                self.vpaned.paneconfigure(self.bottom_frame, minsize=px(56))
            except tk.TclError:
                pass
            target = getattr(self, "_log_height", px(112))
            self.root.after(30, lambda t=target: self._set_bottom_height(t))
        else:
            self._log_height = max(px(70), self.bottom_frame.winfo_height())
            self.logf.pack_forget()
            self._log_collapsed = True
            self._set_icon_btn(self.log_toggle_btn, glyph="▴")
            try:
                self.vpaned.paneconfigure(self.bottom_frame, minsize=px(24))
            except tk.TclError:
                pass
            target = self.status_row.winfo_reqheight() + px(2)
            self.root.after(30, lambda t=target: self._set_bottom_height(t))

    def _init_bottom_height(self):
        """启动时把日志栏压到默认高度；用户已手动拖过分隔条/收起过则跳过。"""
        if getattr(self, "_log_sash_moved", False) or self._log_collapsed:
            return
        self._set_bottom_height(getattr(self, "_log_height", self._px(112)))

    def _set_bottom_height(self, target):
        px = self._px
        v = self.vpaned
        sw = int(v.cget("sashwidth"))
        total = max(1, v.winfo_height())
        y = max(px(160), min(total - px(26) - sw, total - target - sw))
        try:
            v.sash_place(0, 0, y)
        except tk.TclError:
            pass

    def _sash_bounds(self, paned, orient, idx):
        n = len(paned.panes())
        total = paned.winfo_width() if orient == "h" else paned.winfo_height()
        lo, hi = self._px(120), total - self._px(180)
        if idx > 0:
            try:
                sx, sy = paned.sash_coord(idx - 1)
                prev = sx if orient == "h" else sy
                lo = max(lo, prev + self._px(100))
            except tk.TclError:
                pass
        if idx < n - 2:
            try:
                sx, sy = paned.sash_coord(idx + 1)
                nxt = sx if orient == "h" else sy
                hi = min(hi, nxt - self._px(100))
            except tk.TclError:
                pass
        return lo, max(lo, hi)

    def _sash_press(self, e, paned, orient):
        idx = self._sash_index_at(paned, orient, e.x, e.y)
        if idx is None:
            return None
        px = self._px
        if orient == "h":
            ghost = tk.Frame(paned, bg=GREEN, width=max(2, px(2)))
            ghost.place(x=e.x, y=0, relheight=1.0)
        else:
            ghost = tk.Frame(paned, bg=GREEN, height=max(2, px(2)))
            ghost.place(x=0, y=e.y, relwidth=1.0)
        ghost.lift()
        self._sash = {"paned": paned, "orient": orient, "idx": idx,
                      "ghost": ghost, "pos": e.x if orient == "h" else e.y}
        try:
            paned.configure(cursor="sb_h_double_arrow" if orient == "h" else "sb_v_double_arrow")
        except tk.TclError:
            pass
        return "break"

    def _sash_drag(self, e, paned, orient):
        s = self._sash
        if not s or s["paned"] is not paned:
            return None
        pos = e.x if orient == "h" else e.y
        lo, hi = self._sash_bounds(paned, orient, s["idx"])
        pos = max(lo, min(hi, pos))
        s["pos"] = pos
        if orient == "h":
            s["ghost"].place(x=pos)
        else:
            s["ghost"].place(y=pos)
        return "break"

    def _vsash_press(self, e):
        v = self.vpaned
        try:
            _, sy = v.sash_coord(0)
        except tk.TclError:
            return "break"
        return self._sash_press(SimpleNamespace(x=0, y=sy), v, "v")

    def _vsash_drag(self, e):
        v = self.vpaned
        ev = SimpleNamespace(x=0, y=e.y_root - v.winfo_rooty())
        return self._sash_drag(ev, v, "v")

    def _vsash_release(self, e):
        v = self.vpaned
        ev = SimpleNamespace(x=0, y=e.y_root - v.winfo_rooty())
        return self._sash_release(ev, v, "v")

    def _sash_release(self, e, paned, orient):
        s = self._sash
        if not s or s["paned"] is not paned:
            return None
        try:
            s["ghost"].destroy()
        except tk.TclError:
            pass
        idx, pos = s["idx"], s["pos"]
        self._sash = None
        if orient == "v":
            self._log_sash_moved = True  # 用户手动拖过底部栏，后续不再自动改高度
        try:
            if orient == "h":
                paned.sash_place(idx, pos, 0)
            else:
                paned.sash_place(idx, 0, pos)
        except tk.TclError:
            pass
        try:
            paned.configure(cursor="")
        except tk.TclError:
            pass
        return "break"

    def _build_ui(self):
        px = self._px
        # 顶部标题栏（可由「视图」菜单显示/隐藏）
        top = self._card(self.root)
        top.pack(fill="x", padx=px(14), pady=(px(12), px(10)))
        brand = tk.Frame(top, bg=PANEL)
        brand.pack(side="left", padx=px(14), pady=px(10))
        tk.Label(brand, text="AI", bg=GREEN, fg=ON_GREEN,
                 font=("Microsoft YaHei UI", 11, "bold"), padx=px(7), pady=px(1)).pack(side="left")
        tk.Label(brand, text="视觉标准化管理系统", bg=PANEL, fg=TEXT,
                 font=FONT_TITLE).pack(side="left", padx=(px(10), px(8)))
        tk.Label(brand, text="标注与训练", bg=PANEL, fg=DIM,
                 font=FONT_S).pack(side="left", pady=(px(4), 0))
        # 主题切换按钮放最右侧；先 pack 才会占住最右位置，步骤条排在它左边
        self.theme_btn = self._icon_btn(top, "sun" if _CURRENT_THEME == "dark" else "moon",
                                        self.toggle_theme, "切换亮色 / 暗色主题")
        self.theme_btn.pack(side="right", padx=(0, px(4)))
        steps = tk.Frame(top, bg=PANEL)
        steps.pack(side="right", padx=px(14))
        self.chips = []
        for i, name in enumerate(["采集图片", "标注目标", "训练模型", "验证效果"]):
            if i:
                tk.Label(steps, text="›", bg=PANEL, fg=MUTED,
                         font=("Microsoft YaHei UI", 11)).pack(side="left", padx=(px(5), 0))
            lb = tk.Label(steps, text=f"{i + 1}  {name}", bg=FIELD, fg=DIM,
                          font=FONT_S, padx=px(11), pady=px(4))
            lb.pack(side="left", padx=(px(5) if i else 0, 0))
            self.chips.append(lb)

        # 主区（横向可拖拽分栏） + 底部日志（纵向可拖拽分栏）
        self.vpaned = tk.PanedWindow(self.root, orient="vertical", bg=BORDER, bd=0,
                                     sashwidth=px(3), sashrelief="flat",
                                     showhandle=False, handlesize=0)
        self.vpaned.pack(fill="both", expand=True, padx=px(14), pady=(0, px(4)))
        self.hpaned = tk.PanedWindow(self.vpaned, orient="horizontal", bg=BG, bd=0,
                                     sashwidth=px(6), sashrelief="flat",
                                     showhandle=False, handlesize=0)
        self.vpaned.add(self.hpaned, stretch="always", minsize=px(280))
        self.bottom_frame = tk.Frame(self.vpaned, bg=BG)
        # 底部栏拖动手柄：整条横带都能抓，悬停变上下箭头光标，拖动时只显示指示线
        self.vsplit_handle = tk.Frame(self.bottom_frame, bg=BG, height=px(8),
                                      cursor="sb_v_double_arrow")
        self.vsplit_handle.pack(side="top", fill="x")
        self.vsplit_handle.pack_propagate(False)
        tk.Frame(self.vsplit_handle, bg=BORDER, height=1).place(
            relx=0.5, rely=0.5, anchor="center", relwidth=0.22)
        self.vsplit_handle.bind("<ButtonPress-1>", self._vsash_press)
        self.vsplit_handle.bind("<B1-Motion>", self._vsash_drag)
        self.vsplit_handle.bind("<ButtonRelease-1>", self._vsash_release)
        self._log_collapsed = False
        self._log_height = px(112)
        self.status_row = tk.Frame(self.bottom_frame, bg=PANEL,
                                   highlightbackground=BORDER, highlightthickness=1)
        self.status_row.pack(side="top", fill="x", pady=(px(2), 0))
        self.status = tk.Label(self.status_row, bg=PANEL, fg=DIM, font=FONT_S, anchor="w",
                               padx=px(10), pady=px(4))
        self.status.pack(side="left", fill="x", expand=True)
        self.log_toggle_btn = self._icon_btn(self.status_row, "▾", self._toggle_log,
                                             "收起 / 展开日志栏")
        self.log_toggle_btn.pack(side="right", padx=(0, px(6)), pady=px(1))
        logf = tk.Frame(self.bottom_frame, bg=DEEP, highlightbackground=BORDER,
                        highlightthickness=1)
        logf.pack(side="top", fill="both", expand=True, pady=(px(8), px(6)))
        self.logf = logf
        sb2 = ttk.Scrollbar(logf, style="Slim.Vertical.TScrollbar")
        sb2.pack(side="right", fill="y")
        self.log_text = tk.Text(logf, height=3, bg=DEEP, fg=LOG_FG, font=FONT_S,
                                bd=0, highlightthickness=0, state="disabled",
                                padx=px(10), pady=px(6), yscrollcommand=sb2.set)
        self.log_text.pack(fill="both", expand=True)
        sb2.config(command=self.log_text.yview)
        self.log_text.tag_configure("t", foreground=LOG_TS)
        # stretch="never"：窗口放大/最大化时多余高度给上方主区，日志栏不被拉高
        self.vpaned.add(self.bottom_frame, height=px(112), minsize=px(60), stretch="never")

        # 左栏：项目与图片列表
        left = self._card(self.hpaned, width=px(244))
        left.pack_propagate(False)
        self._header(left, "项目与图片", on_hide=lambda: self._hide_pane("images"))
        self.dir_label = tk.Label(left, text="尚未选择项目（点击「项目管理」新建或打开）",
                                  bg=PANEL, fg=DIM, font=FONT_S, wraplength=px(218),
                                  justify="left", anchor="w")
        self.dir_label.pack(fill="x", padx=px(12), pady=(0, px(8)))
        row = tk.Frame(left, bg=PANEL)
        row.pack(fill="x", padx=px(12))
        self._btn(row, "项目管理", self.manage_projects).pack(side="left", expand=True, fill="x")
        self._btn(row, "标注版本管理", self.manage_versions).pack(side="left", expand=True,
                                                           fill="x", padx=(px(6), 0))
        row = tk.Frame(left, bg=PANEL)
        row.pack(fill="x", padx=px(12), pady=(px(6), 0))
        self._btn(row, "导入视频", self.choose_video).pack(side="left", expand=True, fill="x")
        self._btn(row, "导入图片", self.import_images).pack(side="left", expand=True,
                                                           fill="x", padx=(px(6), 0))
        row = tk.Frame(left, bg=PANEL)
        row.pack(fill="x", padx=px(12), pady=(px(6), 0))
        self._btn(row, "导入文件夹", self.import_folder).pack(side="left", expand=True, fill="x")
        self._divider(left)
        lrow = tk.Frame(left, bg=PANEL)
        lrow.pack(fill="x", padx=px(12), pady=(px(6), 0))
        self.list_title = tk.Label(lrow, text="图片列表", bg=PANEL, fg=DIM,
                                   font=FONT_S, anchor="w")
        self.list_title.pack(side="left")
        self._icon_btn(lrow, "✕", self.delete_selected_images,
                       "删除选中的图片（含标注）；多选可批量删除（也可右键图片列表）"
                       ).pack(side="right")
        lf = tk.Frame(left, bg=PANEL)
        lf.pack(fill="both", expand=True, padx=px(12), pady=(px(6), px(2)))
        tk.Label(left, text="提示：Ctrl / Shift + 点击可多选图片", bg=PANEL, fg=DIM,
                 font=FONT_S, anchor="w").pack(fill="x", padx=px(12), pady=(0, px(8)))
        sb = ttk.Scrollbar(lf, style="Slim.Vertical.TScrollbar")
        sb.pack(side="right", fill="y")
        self.img_list = tk.Listbox(lf, bg=FIELD, fg=TEXT, font=FONT_S, bd=0,
                                   highlightthickness=0, selectbackground=GREEN_DIM,
                                   selectforeground=GREEN, activestyle="none",
                                   selectmode="extended",
                                   exportselection=False, yscrollcommand=sb.set)
        self.img_list.pack(fill="both", expand=True)
        sb.config(command=self.img_list.yview)
        self.img_list.bind("<<ListboxSelect>>", self._on_list_select)
        self.img_list.bind("<<ListboxSelect>>",
                           lambda e: self._sync_marquee("img", self.img_list), add="+")
        self.img_list.bind("<ButtonRelease-1>",
                           lambda e: self._sync_marquee("img", self.img_list), add="+")
        self.img_list.bind("<Configure>",
                           lambda e: self._sync_marquee("img", self.img_list), add="+")
        self.img_list.bind("<Button-1>", self._on_list_click)
        self.img_list.bind("<Control-Button-1>", self._on_list_ctrl)
        self.img_list.bind("<Shift-Button-1>", self._on_list_shift)
        self.img_list.bind("<Button-3>", self._on_img_list_menu)
        self._attach_tip(
            self.img_list,
            "图片列表：单击选中并加载；按住 Ctrl 点击可累加多选，按住 Shift 点击可连选一段；"
            "多选后点列表上方叉号按钮批量删除")

        # 物料列：独立一列，数据多时列表可滚动
        mat = self._card(self.hpaned, width=px(206))
        mat.pack_propagate(False)
        self._header(mat, "物料", on_hide=lambda: self._hide_pane("materials"))
        # 物料栏窄（~206px）：用 grid 让输入框可压缩、按钮不溢出
        row = tk.Frame(mat, bg=PANEL)
        row.pack(fill="x", padx=px(12))
        row.columnconfigure(0, weight=1)
        self.class_entry = tk.Entry(row, bg=FIELD, fg=TEXT, insertbackground=TEXT,
                                    bd=0, relief="flat", highlightthickness=1,
                                    highlightbackground=BORDER, highlightcolor=GREEN,
                                    font=FONT_S, width=8)
        self.class_entry.grid(row=0, column=0, sticky="ew", ipady=px(5))
        self.class_entry.bind("<Return>", lambda e: self.add_class())
        self._icon_btn(row, "+", self.add_class,
                       "添加物料：输入名称后点击（回车同效）").grid(
            row=0, column=1, sticky="nsew", padx=(px(4), 0))
        row = tk.Frame(mat, bg=PANEL)
        row.pack(fill="x", padx=px(12), pady=(px(6), 0))
        self.cls_count_label = tk.Label(row, text="共 0 个物料", bg=PANEL, fg=DIM,
                                        font=FONT_S, anchor="w")
        self.cls_count_label.pack(side="left")
        row = tk.Frame(mat, bg=PANEL)
        row.pack(fill="x", padx=px(12), pady=(px(6), 0))
        for c in range(7):
            row.columnconfigure(c, weight=1, uniform="maticon")
        self._icon_btn(row, "✎", self.edit_class_properties,
                       "编辑物料属性（名称/说明/品类/材质/形态/结构/用途），也可双击物料"
                       ).grid(row=0, column=0, sticky="ew")
        self._icon_btn(row, "⧉", self.copy_class,
                       "复制选中物料（生成副本并继承说明与本体属性，不复制标注框）"
                       ).grid(row=0, column=1, sticky="ew", padx=(px(2), 0))
        self._icon_btn(row, "⊕", self.merge_classes,
                       "合并选中的同物异名物料（Ctrl/Shift 多选）"
                       ).grid(row=0, column=2, sticky="ew", padx=(px(2), 0))
        self._icon_btn(row, "✕", self.delete_class,
                       "删除选中的物料及其全部标注框"
                       ).grid(row=0, column=3, sticky="ew", padx=(px(2), 0))
        self._icon_btn(row, "↓", self.import_material_list,
                       "导入物料清单（xlsx / csv / txt / json，含本体元数据）"
                       ).grid(row=0, column=4, sticky="ew", padx=(px(2), 0))
        self._icon_btn(row, "↑", self.export_material_template,
                       "导出物料清单模板（含本体元数据）"
                       ).grid(row=0, column=5, sticky="ew", padx=(px(2), 0))
        self._icon_btn(row, "≣",
                       lambda: self._show_kind_vocab_win(self.root, self._refresh_classes),
                       "品类维护（增删改合并品类词；物料列表按品类树形分组）"
                       ).grid(row=0, column=6, sticky="ew", padx=(px(2), 0))
        lf2 = tk.Frame(mat, bg=PANEL)
        lf2.pack(fill="both", expand=True, padx=px(12), pady=(px(6), px(2)))
        self.class_ref_box = tk.Frame(mat, bg=PANEL)
        self.class_ref_box.pack(fill="x", padx=px(12), pady=(0, px(4)))
        tk.Label(mat, text="提示：Ctrl / Shift 点击多选；拖动可排序，拖到其他品类可改归属",
                 bg=PANEL, fg=DIM, font=FONT_S, anchor="w", justify="left",
                 wraplength=px(176)).pack(fill="x", padx=px(12), pady=(0, px(8)))
        sb3 = ttk.Scrollbar(lf2, style="Slim.Vertical.TScrollbar")
        sb3.pack(side="right", fill="y")
        self.class_tree = ttk.Treeview(lf2, style="Cls.Treeview", show="tree",
                                       selectmode="extended", yscrollcommand=sb3.set)
        self.class_tree.column("#0", width=px(190), stretch=True)
        self.class_tree.pack(fill="both", expand=True)
        sb3.config(command=self.class_tree.yview)
        self.class_tree.bind("<<TreeviewSelect>>", self._on_class_select)
        self.class_tree.bind("<Double-Button-1>", self._on_class_dblclick)
        self.class_tree.bind("<ButtonPress-1>", self._class_drag_press, add="+")
        self.class_tree.bind("<B1-Motion>", self._class_drag_motion, add="+")
        self.class_tree.bind("<ButtonRelease-1>", self._class_drag_release, add="+")
        self._attach_tip(
            self.class_tree,
            "物料树（品类 → 物料）：单击选中，点品类节点选中整类，双击物料编辑属性；"
            "按住 Ctrl / Shift 点击可多选，"
            "多选后配合上方「合并」按钮合并同物异名物料或「删除」按钮批量删除；"
            "「复制」按钮可复制选中物料；上下拖动可调整顺序，拖到其他品类分组即改归属")

        # 中栏：验证工具条 + 画布（主区块，不可隐藏）
        mid = tk.Frame(self.hpaned, bg=BG)
        mid.rowconfigure(1, weight=1)
        mid.columnconfigure(0, weight=1)
        bar = self._card(mid)
        bar.grid(row=0, column=0, sticky="ew", pady=(0, px(8)))
        bar_row1 = tk.Frame(bar, bg=PANEL)
        bar_row1.pack(fill="x", padx=px(10), pady=(px(6), px(2)))
        self.verify_btn = self._btn(bar_row1, "验证效果", self.toggle_verify)
        self.verify_btn.pack(side="left", padx=(px(2), px(4)))
        self.model_btn = self._btn(bar_row1, "切换模型", self.pick_model)
        self._attach_tip(self.model_btn,
                         "通常自动使用最近训练生成的 onnx；仅在需要对比其他/外部模型时手动切换")
        self.model_btn.pack(side="left", padx=px(4))
        self.deploy_btn = self._btn(bar_row1, "部署到识别端", self.deploy, green=True)
        self.deploy_btn.pack(side="left", padx=px(4))
        self.model_label = tk.Label(bar_row1, text="未加载模型", bg=PANEL, fg=DIM,
                                    font=FONT_S, anchor="e")
        self.model_label.pack(side="right", padx=px(4))
        self._attach_tip(
            self.model_label,
            "验证/部署使用当前模型；系统会自动加载项目模型输出目录 runs/train/weights 下最近训练的 ONNX，"
            "点「切换模型」也会直接打开该输出目录")
        bar_row2 = tk.Frame(bar, bg=PANEL)
        bar_row2.pack(fill="x", padx=px(12), pady=(0, px(6)))
        tk.Label(bar_row2, text="置信阈值", bg=PANEL, fg=DIM, font=FONT_S).pack(side="left")
        self.conf_var = tk.IntVar(value=25)
        self.conf_scale = tk.Scale(bar_row2, from_=5, to=95, orient="horizontal",
                                   variable=self.conf_var, showvalue=0,
                                   bg=PANEL, fg=TEXT, troughcolor=FIELD,
                                   activebackground=GREEN, sliderrelief="flat",
                                   highlightthickness=0, bd=0,
                                   sliderlength=px(14), width=px(8), length=px(160),
                                   command=self._conf_changed)
        self.conf_scale.pack(side="left", padx=(px(8), px(2)))
        self.conf_val_label = tk.Label(bar_row2, text="25%", bg=PANEL, fg=TEXT,
                                       font=FONT_S, width=4, anchor="w")
        self.conf_val_label.pack(side="left")
        tk.Label(bar_row2, text="（仅用于「验证效果」时过滤低置信框）", bg=PANEL, fg=DIM,
                 font=FONT_S).pack(side="left", padx=(px(8), 0))
        canvas_wrap = tk.Frame(mid, bg=CANVAS_BG, highlightbackground=BORDER,
                               highlightthickness=1)
        canvas_wrap.grid(row=1, column=0, sticky="nsew")
        canvas_wrap.rowconfigure(0, weight=1)
        canvas_wrap.columnconfigure(0, weight=1)
        self.canvas = tk.Canvas(canvas_wrap, bg=CANVAS_BG, highlightthickness=0, bd=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", self._schedule_fit)
        self.canvas.bind("<ButtonPress-1>", self._mouse_down)
        self.canvas.bind("<B1-Motion>", self._mouse_move)
        self.canvas.bind("<Motion>", self._mouse_move)
        self.canvas.bind("<ButtonRelease-1>", self._mouse_up)
        self.canvas.bind("<Double-Button-1>", self._poly_close)
        self.canvas.bind("<Button-3>", self._poly_close)
        hint_row = tk.Frame(mid, bg=BG)
        hint_row.grid(row=2, column=0, sticky="ew", pady=(px(6), 0))
        self.hint = tk.Label(hint_row, text="", bg=BG, fg=DIM, font=FONT_S, anchor="w")
        # 先放右侧图标/恢复栏，再放提示文字：否则 expand 的提示会把右侧按钮挤成 1px
        self._build_restore_bar(hint_row)
        self._icon_btn(hint_row, "⌨", self.show_shortcuts, "快捷键与操作提示"
                       ).pack(side="right", padx=(0, px(4)))
        self.hint.pack(side="left", fill="x", expand=True)

        # 右栏：标注操作 / AI 自动标注 / 训练
        right = self._card(self.hpaned, width=px(276))
        right.pack_propagate(False)
        self._header(right, "标注操作", on_hide=lambda: self._hide_pane("ops"), hide_text="»")
        # 选中框物料：放到右栏最上方并高亮（原先藏在模式按钮下面，很难找）
        self.box_bar = tk.Frame(right, bg=FIELD, highlightbackground=BORDER,
                                highlightthickness=1)
        self.box_bar.pack(fill="x", padx=px(12), pady=(px(2), px(6)))
        self.box_bar.columnconfigure(0, weight=1)
        head = tk.Frame(self.box_bar, bg=FIELD)
        head.grid(row=0, column=0, sticky="ew", padx=px(8), pady=(px(4), 0))
        tk.Frame(head, bg=GREEN, width=px(3), height=px(14)).pack(side="left", padx=(0, px(6)))
        tk.Label(head, text="选中框物料", bg=FIELD, fg=TEXT, font=FONT_B).pack(side="left")
        self.box_class_hint = tk.Label(head, text="先选中标注框", bg=FIELD, fg=DIM,
                                       font=FONT_S)
        self.box_class_hint.pack(side="right")
        self.box_class_var = tk.StringVar()
        self.box_class_combo = DarkCombo(self.box_bar, textvariable=self.box_class_var, width=16)
        self.box_class_combo.configure(bg=FIELD)
        self.box_class_combo.grid(row=1, column=0, sticky="ew", padx=px(8), pady=(px(3), px(2)))
        self.box_class_combo.configure(state="disabled")
        self.box_class_combo.bind("<<ComboboxSelected>>", self._commit_box_class)
        self.box_class_combo.bind("<Return>", self._commit_box_class)
        self.box_class_combo.bind(
            "<FocusOut>", lambda e: self._commit_box_class(e, keep_focus=True))
        self.box_class_combo.entry.bind(
            "<FocusIn>", lambda e: self.root.after_idle(self._select_box_class_text), add="+")
        tk.Label(self.box_bar, text="输入编号/名称筛选，Enter 确认",
                 bg=FIELD, fg=DIM, font=FONT_S).grid(row=2, column=0, sticky="w",
                                                     padx=px(9), pady=(0, px(5)))
        self._attach_tip(
            self.box_class_combo.entry,
            "选中框物料：输入编号或文字可实时模糊筛选（如输入“3”或“方包”可匹配对应物料），"
            "↑/↓ 选择、Enter 确认；想新建物料名时，先按 Esc 关掉筛选再回车")
        row = tk.Frame(right, bg=PANEL)
        row.pack(fill="x", padx=px(12), pady=px(2))
        for c in range(2):
            row.columnconfigure(c, weight=1, uniform="mode")  # 2×2：两列等宽，不再三个挤一行
        self.mode_select_btn = self._icon_btn(
            row, "↖", lambda: self.set_mode("select"),
            "选择模式：点选 / 拖动 / 缩放标注框", style="Mode.TButton", text="选择")
        self.mode_select_btn.grid(row=0, column=0, sticky="ew")
        self.mode_box_btn = self._icon_btn(
            row, "▭", lambda: self.set_mode("box"),
            "矩形框模式：拖拽画矩形标注框", style="Mode.TButton", text="矩形框")
        self.mode_box_btn.grid(row=0, column=1, sticky="ew", padx=(px(6), 0))
        self.mode_poly_btn = self._icon_btn(
            row, "⬡", lambda: self.set_mode("poly"),
            "闭合线模式：逐点单击，双击 / 右键闭合", style="Mode.TButton", text="闭合线")
        self.mode_poly_btn.grid(row=1, column=0, sticky="ew", pady=(px(6), 0))
        self._icon_btn(row, "↶", self.undo, "撤销上一步标注操作（Ctrl+Z）",
                       style="Mode.TButton", text="撤销").grid(
            row=1, column=1, sticky="ew", padx=(px(6), 0), pady=(px(6), 0))
        row = tk.Frame(right, bg=PANEL)
        row.pack(fill="x", padx=px(12), pady=px(2))
        self._icon_btn(row, "◀", lambda: self.nav(-1), "上一张（快捷键 A）"
                       ).pack(side="left", expand=True, fill="x")
        self._icon_btn(row, "▶", lambda: self.nav(1), "下一张（快捷键 D）"
                       ).pack(side="left", expand=True, fill="x", padx=(px(6), 0))

        self._divider(right)
        self._header(right, "AI 自动标注")
        row = tk.Frame(right, bg=PANEL)
        row.pack(fill="x", padx=px(12), pady=px(2))
        self.ai_current_btn = self._btn(row, "标注当前图", self.ai_annotate_current)
        self.ai_current_btn.pack(side="left", expand=True, fill="x")
        self.ai_batch_btn = self._btn(row, "批量未标注", self._ai_batch_click)
        self.ai_batch_btn.pack(side="left", expand=True, fill="x", padx=(px(6), 0))
        row = tk.Frame(right, bg=PANEL)
        row.pack(fill="x", padx=px(12), pady=(px(4), px(2)))
        tk.Label(row, text="自动新增物料", bg=PANEL, fg=TEXT, font=FONT_B).pack(side="left")
        self.ai_auto_add_var = tk.BooleanVar(
            value=bool(self.llm_cfg.get("auto_add", True)))
        # 右侧开关样式按钮：明确显示「已开启 / 已关闭」，比原来的单个勾选块更直观
        self.ai_auto_add_chk = tk.Button(
            row, command=self._toggle_auto_add, bd=0, relief="flat", cursor="hand2",
            font=FONT_S, padx=px(8), pady=px(2), highlightthickness=1,
            highlightbackground=BORDER, activebackground=GREEN_DIM, activeforeground=GREEN,
            disabledforeground=DIM)
        self.ai_auto_add_chk.pack(side="right")
        self._sync_auto_add_chk()
        self.ai_auto_add_hint = tk.Label(
            right, text="开：可新增类别（自动盘点）\n关：只用现有物料清单",
            bg=PANEL, fg=DIM, font=FONT_S, wraplength=px(240), justify="left")
        self.ai_auto_add_hint.pack(anchor="w", padx=px(12), pady=(0, px(2)))
        row = tk.Frame(right, bg=PANEL)
        row.pack(fill="x", padx=px(12), pady=px(2))
        self.ai_manifest_label = tk.Label(row, text="基准: 未建立", bg=PANEL, fg=DIM,
                                          font=FONT_S, anchor="w")
        self.ai_manifest_label.pack(side="left", fill="x", expand=True)
        # 人工抽检入口：只处理低置信 / 未定类 / 本体校验 / 找框失败样本
        self.ai_review_btn = self._btn(row, "待复核 0", self.open_ai_review,
                                       style="Small.TButton")
        self.ai_review_btn.pack(side="right", padx=(px(6), 0))
        self.ai_review_btn.configure(state="disabled")
        self.ai_tracks_btn = self._btn(row, "轨迹 0", self._show_tracks_win,
                                       style="Small.TButton")
        self.ai_tracks_btn.pack(side="right", padx=(px(6), 0))
        self.ai_tracks_btn.configure(state="disabled")
        # 原「关键帧」手动标星 / 智能关键帧按钮已删除：视频帧现由「AI 看图间隔」自动取锚点帧，
        # 其余帧由本地 ViT 跟踪补齐；这里只显示当前间隔提示。
        row = tk.Frame(right, bg=PANEL)
        row.pack(fill="x", padx=px(12), pady=px(2))
        try:
            _asec = float(self.llm_cfg.get("anchor_sec", 0.25) or 0.25)
        except Exception:
            _asec = 0.25
        self.ai_anchor_label = tk.Label(
            row, text=f"AI 看图：每 {_asec:g} 秒 1 个锚点\n其余帧本地跟踪补全",
            bg=PANEL, fg=DIM, font=FONT_S, anchor="w", justify="left",
            wraplength=px(240))
        self.ai_anchor_label.pack(side="left", fill="x", expand=True)
        # 右栏宽度变化时（首次布局/拖动分栏）让提示文字按实际宽度自动换行，不再被右侧截断
        def _refit_ai_hints(_e=None):
            try:
                wl = max(px(120), right.winfo_width() - px(28))
            except tk.TclError:
                return
            for lbl in (getattr(self, "ai_auto_add_hint", None),
                        getattr(self, "ai_anchor_label", None)):
                if lbl is not None:
                    try:
                        lbl.configure(wraplength=wl)
                    except tk.TclError:
                        pass
        right.bind("<Configure>", _refit_ai_hints, add="+")
        row = tk.Frame(right, bg=PANEL)
        row.pack(fill="x", padx=px(12), pady=px(2))
        self.ai_model_label = tk.Label(row, text=f"模型: {self.llm_cfg['model']}", bg=PANEL,
                                       fg=DIM, font=FONT_S, anchor="w")
        self.ai_model_label.pack(side="left", fill="x", expand=True)
        self._btn(row, "接口设置", self.open_ai_settings).pack(side="right")
        self._refresh_manifest_label()

        self._divider(right)
        self._header(right, "模型训练")
        self.train_btn = self._btn(right, "开始训练", self.start_train, green=True)
        self.train_btn.pack(fill="x", padx=px(12), pady=px(2))
        row = tk.Frame(right, bg=PANEL)
        row.pack(fill="x", padx=px(12), pady=px(2))
        self._btn(row, "训练参数配置", self.open_cfg).pack(side="left", expand=True, fill="x")
        self.stop_btn = self._btn(row, "停止训练", self.stop_train)
        self.stop_btn.pack(side="left", expand=True, fill="x", padx=(px(6), 0))
        self.progress = ttk.Progressbar(right, maximum=100, style="TProgressbar")
        self.progress.pack(fill="x", padx=px(12), pady=(px(6), px(4)))
        self.stage_label = tk.Label(right, text=self.train_stage, bg=PANEL, fg=DIM,
                                    font=FONT_S, anchor="w", wraplength=px(250),
                                    justify="left")
        self.stage_label.pack(fill="x", padx=px(12), pady=(0, px(4)))

        # 注册到可拖拽分栏：左右三栏可伸缩、可通过「视图」菜单或标题栏按钮隐藏
        self._panes = {"images": left, "materials": mat, "main": mid, "ops": right}
        self._pane_order = ["images", "materials", "main", "ops"]
        self._pane_widths = {"images": px(244), "materials": px(206), "ops": px(276)}
        self._pane_visible = {"images": True, "materials": True,
                              "main": True, "ops": True}
        self.hpaned.add(left, width=px(244), minsize=px(140), stretch="never")
        self.hpaned.add(mat, width=px(206), minsize=px(130), stretch="never")
        self.hpaned.add(mid, minsize=px(320), stretch="always")
        self.hpaned.add(right, width=px(276), minsize=px(210), stretch="never")
        self._setup_sash_drag(self.hpaned, "h")
        self._setup_sash_drag(self.vpaned, "v")
        self.root.bind("<Motion>", self._cursor_guard, add="+")

        self.root.bind("<Control-s>", lambda e: self.save_labels())
        self.root.bind("<Control-z>", lambda e: self.undo())
        self.root.bind("<Key-a>", lambda e: self._key_nav(-1))
        self.root.bind("<Key-d>", lambda e: self._key_nav(1))
        self.root.bind("<Delete>", lambda e: self.delete_box())
        self.root.bind("<BackSpace>", lambda e: self._poly_undo())
        self.root.bind("<Escape>", lambda e: self._cancel())
        # 初始日志栏压窄：vpaned.add 的 height 会被内容请求高度顶大，
        # 等窗口映射完成后再显式设一次（两次兜底，映射早晚都能压住）
        self.root.after(60, self._init_bottom_height)
        self.root.after(300, self._init_bottom_height)
        self._refresh_verify_bar()
        self._refresh_chips()
        self._refresh_status()

    # ---- 日志 / 状态 ----
    def log(self, msg):
        self.log_text.configure(state="normal")
        self.log_text.insert("end", f"[{now_hms()}] ", "t")
        self.log_text.insert("end", msg + "\n")
        if int(self.log_text.index("end-1c").split(".")[0]) > 1000:
            self.log_text.delete("1.0", "2.0")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")
        try:
            with open(self.paths.log_path, "a", encoding="utf-8") as f:
                f.write(f"[{now_hms()}] {msg}\n")
        except OSError:
            pass

    def _refresh_status(self):
        name = (self._img_display_name(self.images[self.cur])
                if 0 <= self.cur < len(self.images) else "-")
        poly = f"  ·  闭合线顶点 {len(self.poly)}" if self.poly else ""
        self.status.configure(
            text=f"图片 {self.cur + 1}/{len(self.images)}   ·   未标注 {self.unlabeled}   ·   "
                 f"标注框 {len(self.boxes)}{poly}   ·   当前 {name}   ·   物料 {len(self.classes)}")

    def _auto_select_model(self, notify=True):
        """自动选中当前项目最近训练导出的 ONNX（系统生成，无需手动找文件）。"""
        try:
            p = self._find_latest_model()
        except Exception:
            p = None
        if p is None:
            return None
        same = bool(self.onnx_path) and Path(self.onnx_path) == p
        self.onnx_path = str(p)
        if not same:
            self._vmodel.clear()
            if notify:
                try:
                    rel = p.relative_to(self.project_root) if self.project_root else p
                except ValueError:
                    rel = p
                self.log(f"已自动选择训练生成的模型：{rel}（输出目录：{p.parent}）")
        self._refresh_verify_bar()
        return p

    def _refresh_chips(self):
        active = 0
        if not self.images:
            active = 0
        elif self.verify:
            active = 3
        elif self.train_proc is not None or self.onnx_path:
            active = 2
        else:
            active = 1
        for i, lb in enumerate(self.chips):
            on = i == active
            lb.configure(bg=GREEN if on else FIELD, fg=ON_GREEN if on else DIM,
                         font=FONT_B if on else FONT_S)

    # ---- 列表超长省略 + 选中项跑马灯 ----
    def _list_font(self):
        if not hasattr(self, "_ui_list_font"):
            self._ui_list_font = tkfont.Font(font=FONT_S)
        return self._ui_list_font

    def _list_avail_width(self, lb):
        try:
            w = lb.winfo_width()
        except tk.TclError:
            w = 0
        if w <= 1:
            w = self._px(180)
        return max(40, w - self._px(14))

    def _fit_list_text(self, text, avail):
        """文本超过可用像素宽度时截断并加 …（悬停/选中时可看全文）。"""
        font = self._list_font()
        if avail <= 0 or font.measure(text) <= avail:
            return text
        ell = "…"
        ew = font.measure(ell)
        lo, hi = 0, len(text)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if font.measure(text[:mid]) + ew <= avail:
                lo = mid
            else:
                hi = mid - 1
        return text[:lo].rstrip() + ell

    def _slice_text_for_width(self, text, start, avail):
        """跑马灯窗口：从 start 起循环取能塞进 avail 宽度的文本。"""
        font = self._list_font()
        s = text[start:] + text
        lo, hi = 0, len(s)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if font.measure(s[:mid]) <= avail:
                lo = mid
            else:
                hi = mid - 1
        return s[:max(1, lo)]

    def _replace_list_item(self, lb, idx, text):
        """替换单行文本并保留原有选中状态（Listbox 删除行会清选中）。"""
        try:
            if lb.get(idx) == text:
                return
        except tk.TclError:
            return
        fg = lb.itemcget(idx, "foreground")
        sel = list(lb.curselection())
        lb.delete(idx)
        lb.insert(idx, text)
        try:
            lb.itemconfigure(idx, foreground=fg)
        except tk.TclError:
            pass
        if sel:
            lb.selection_clear(0, "end")
            for j in sel:
                lb.selection_set(j)

    def _set_list_items(self, lb, key, texts, prefixes=None):
        """写入列表：存完整文本，未选中时按宽度截断加 …。
        prefixes 为每行固定前缀（如 ● 标注状态），选中跑马灯时前缀固定在行首。
        上千行时：行数不变只替换变化行；整表重建用批量插入，避免逐条 insert 卡顿。"""
        avail = self._list_avail_width(lb)
        texts = list(texts)
        prefix_list = list(prefixes) if prefixes is not None else [""] * len(texts)
        st = self._marquee.get(key)
        if (st is not None and len(st.get("full", [])) == len(texts)
                and lb.size() == len(texts) and st.get("avail") == avail
                and len(st.get("trunc", [])) == len(texts)):
            old_full = st["full"]
            trunc = st["trunc"]
            for i, t in enumerate(texts):
                if old_full[i] == t:
                    continue
                new_tr = self._fit_list_text(t, avail)
                trunc[i] = new_tr
                try:
                    if lb.get(i) != new_tr:
                        lb.delete(i)
                        lb.insert(i, new_tr)
                except tk.TclError:
                    pass
            st["full"] = texts
            st["prefix"] = prefix_list
            return
        trunc = [self._fit_list_text(t, avail) for t in texts]
        st = {"full": texts, "prefix": prefix_list, "trunc": trunc,
              "active": -1, "off": 0, "avail": avail, "src_idx": -1}
        self._marquee[key] = st
        lb.delete(0, "end")
        chunk = 300  # 分批一次塞多行，比拼 1700 次 insert 快得多
        for i in range(0, len(trunc), chunk):
            lb.insert("end", *trunc[i:i + chunk])

    def _rewrite_list_rows(self, lb, rows):
        """按最新截断文本整表重写（保留原有选中项）；窗口宽度变化后所有行长度保持一致。"""
        try:
            sel = list(lb.curselection())
        except tk.TclError:
            return
        lb.delete(0, "end")
        chunk = 300
        for i in range(0, len(rows), chunk):
            lb.insert("end", *rows[i:i + chunk])
        if sel:
            lb.selection_clear(0, "end")
            for j in sel:
                if j < len(rows):
                    lb.selection_set(j)

    def _sync_marquee(self, key, lb):
        """同步列表选中态到跑马灯：仅单选且超长时滚动展示全文。"""
        st = self._marquee.get(key)
        if st is None:
            return
        self._refreshing_list = True
        try:
            sel = list(lb.curselection())
            new_idx = sel[0] if len(sel) == 1 else -1
            old_idx = st.get("active", -1)
            if old_idx >= 0 and old_idx != new_idx and old_idx < len(st["trunc"]):
                if old_idx < lb.size():
                    self._replace_list_item(lb, old_idx, st["trunc"][old_idx])
            st["active"] = new_idx
            st["off"] = 0
            st["src_idx"] = -1
            # 列表实际宽度变化（首次布局/拖动分栏）时重算并整表重写，避免只有点过的那行长度不一样
            new_avail = self._list_avail_width(lb)
            if st.get("avail") != new_avail or len(st.get("trunc", [])) != len(st["full"]):
                st["avail"] = new_avail
                st["trunc"] = [self._fit_list_text(t, new_avail) for t in st["full"]]
                self._rewrite_list_rows(lb, st["trunc"])
                sel = list(lb.curselection())
                new_idx = sel[0] if len(sel) == 1 else -1
                st["active"] = new_idx
            if 0 <= new_idx < len(st["full"]):
                if self._list_font().measure(st["full"][new_idx]) <= st["avail"]:
                    if new_idx < lb.size():
                        self._replace_list_item(lb, new_idx, st["full"][new_idx])
                else:
                    self._ensure_marquee_tick()
        finally:
            self._refreshing_list = False

    def _ensure_marquee_tick(self):
        if getattr(self, "_marquee_job", None) is None:
            try:
                self._marquee_job = self.root.after(120, self._marquee_tick)
            except tk.TclError:
                self._marquee_job = None

    def _marquee_tick(self):
        """跑马灯动画：每次左移一个字，循环展示；不超长的选中项不滚动。"""
        self._marquee_job = None
        more = False
        for key, attr in (("img", "img_list"),):
            lb = getattr(self, attr, None)
            st = self._marquee.get(key)
            if lb is None or st is None:
                continue
            idx = st.get("active", -1)
            if not (0 <= idx < len(st["full"])) or idx >= lb.size():
                st["active"] = -1
                continue
            sel = list(lb.curselection())
            if len(sel) != 1 or sel[0] != idx:
                self._sync_marquee(key, lb)
                st = self._marquee.get(key) or {}
                idx = st.get("active", -1)
                if not (0 <= idx < len(st.get("full", []))):
                    continue
            avail = self._list_avail_width(lb)
            if avail != st.get("avail"):
                st["avail"] = avail
                st["trunc"] = [self._fit_list_text(t, avail) for t in st["full"]]
                self._rewrite_list_rows(lb, st["trunc"])
            full = st["full"][idx]
            if self._list_font().measure(full) <= avail:
                self._replace_list_item(lb, idx, full)
                continue
            prefixes = st.get("prefix") or []
            pref = prefixes[idx] if idx < len(prefixes) else ""
            name = full[len(pref):] if pref and full.startswith(pref) else full
            scroll_avail = max(self._px(40), avail - self._list_font().measure(pref))
            loop = name + "   "
            if st.get("src_idx") != idx:
                st["src_idx"] = idx
                st["off"] = 0
            off = st.get("off", 0)
            self._replace_list_item(
                lb, idx, pref + self._slice_text_for_width(loop, off, scroll_avail))
            off += 1
            if off >= len(loop):
                off = 0
            st["off"] = off
            more = True
        if more:
            self._ensure_marquee_tick()

    def _refresh_list(self):
        fulls, colors, prefixes = [], [], []
        for p in self.images:
            annotated = self._label_annotated(p)
            dot = "●" if annotated else "○"
            pref = f"{dot}  "
            prefixes.append(pref)
            fulls.append(pref + self._img_display_name(p))
            colors.append(GREEN if annotated else DIM)
        self._refreshing_list = True
        try:
            self._set_list_items(self.img_list, "img", fulls, prefixes)
            st = self._marquee.get("img") or {}
            prev_colors = st.get("colors") or []
            for i, fg in enumerate(colors):
                if i < len(prev_colors) and prev_colors[i] == fg:
                    continue  # 只改颜色变了的行
                try:
                    self.img_list.itemconfigure(i, foreground=fg)
                except tk.TclError:
                    pass
            st["colors"] = colors
            if 0 <= self.cur < len(self.images):
                self.img_list.selection_clear(0, "end")
                self.img_list.selection_set(self.cur)
                self.img_list.see(self.cur)
            self._sync_marquee("img", self.img_list)
        finally:
            self._refreshing_list = False
        self.list_title.configure(text=f"图片列表 {len(self.images)} 张")

    def _refresh_classes(self):
        if getattr(self, "_cls_drag", None) and self._cls_drag.get("active"):
            return  # 拖动预览中不重建，避免打乱拖动状态
        tree = self.class_tree
        pid = self._project_id()
        kinds = self.project_store.kind_vocab(pid) if pid else None
        open_state = {iid: bool(tree.item(iid, "open")) for iid in tree.get_children()}
        sel_idx = self._tree_sel_indices()
        tree.delete(*tree.get_children())
        groups = {}
        for i, c in enumerate(self.classes):
            k = normalize_kind((self.material_metas.get(c) or {}).get("kind", ""), c, kinds)
            groups.setdefault(k, []).append(i)
        order = sorted(k for k in groups if k != "其他")
        if "其他" in groups:
            order.append("其他")
        tree.tag_configure("kindnode", foreground=DIM)
        for k in order:
            idxs = groups[k]
            kid = tree.insert("", "end", iid=f"kind:{k}", text=f"{k}（{len(idxs)}）",
                              open=open_state.get(f"kind:{k}", True), tags=("kindnode",))
            for i in idxs:
                n = self.counts[i] if i < len(self.counts) else 0
                tree.insert(kid, "end", iid=str(i),
                            text=f"{i + 1:>2}  {self.classes[i]}    {n}", tags=(f"cls{i}",))
                tree.tag_configure(f"cls{i}", foreground=class_color(i))
        keep = [str(i) for i in sel_idx if 0 <= i < len(self.classes)]
        if not keep and 0 <= self.sel_class < len(self.classes):
            keep = [str(self.sel_class)]
        if keep:
            tree.selection_set(keep)
            tree.see(keep[0])
        if hasattr(self, "cls_count_label"):
            self.cls_count_label.configure(text=f"共 {len(self.classes)} 个物料")
        self._refresh_class_ref()

    def _class_ref_path(self, name):
        """物料参考图路径：优先本轮 v2 结果 refs，其次项目 material_refs 目录存图。"""
        if not name or self.project_root is None:
            return None
        relp = ((self.ai_manifest or {}).get("refs") or {}).get(name)
        if relp:
            p = Path(self.project_root) / relp
            if p.exists():
                return p
        p = Path(self.project_root) / "material_refs" / (safe_dir_name(name) + ".jpg")
        return p if p.exists() else None

    def _even_sample(self, items, limit):
        """按原顺序均匀抽取至多 limit 项（跨时间线取样，避免连续帧重复）。"""
        n = len(items)
        if limit <= 0 or n <= limit:
            return list(items)
        step = (n - 1) / float(limit - 1) if limit > 1 else 0
        picked, used = [], set()
        for k in range(limit):
            j = int(round(k * step))
            while j in used and j + 1 < n:
                j += 1
            while j in used and j - 1 >= 0:
                j -= 1
            used.add(j)
            picked.append(items[j])
        return [items[j] for j in sorted(used)]

    def _material_samples(self, name, limit=None):
        """收集某物料的示例裁剪图（从原图按标注框裁出，保持原比例），带缓存：
        limit=None 返回全部（轮播显示全）；limit=N 时均匀取 N 张。
        返回 [{"img": 图片索引或 None, "box": 框或 None, "crop": PIL图}]。"""
        ci = self.classes.index(name) if name in self.classes else -1
        cnt = self.counts[ci] if 0 <= ci < len(self.counts) else -1
        cache = getattr(self, "_sample_cache", None)
        if cache is None:
            cache = self._sample_cache = {}
        key = (name, id(self.ai_manifest), id(self.images), cnt, limit,
               getattr(self, "_ref_hidden_epoch", 0), str(self.project_root or ""))
        if cache.get("_key") == key:
            return cache["_samples"]
        samples = self._collect_material_samples(name, limit)
        hidden = set(self._hidden_refs(name))
        if hidden:
            samples = [s for s in samples if self._sample_key(s) not in hidden]
        cache.clear()
        cache["_key"] = key
        cache["_samples"] = samples
        return samples

    def _collect_material_samples(self, name, limit=None):
        """示例来源：优先 v2 轨迹视图存档 crops（快，可全量返回供轮播）；
        轨迹缺失时按当前标注从原图均匀现裁（默认最多 12 张）；最后兜底历史参考图单张。"""
        out, seen = [], set()
        man = self.ai_manifest or {}
        fmap = None
        for tr in (man.get("tracks") or []):
            if tr.get("class") != name:
                continue
            for v in (tr.get("views") or []):
                cp = v.get("crop")
                if not cp or self.project_root is None:
                    continue
                p = Path(self.project_root) / str(cp).replace("\\", os.sep)
                key = str(p).lower()
                if key in seen or not p.exists():
                    continue
                try:
                    with Image.open(p) as src:
                        crop = src.convert("RGB")
                except Exception:
                    continue
                if crop.width < 2 or crop.height < 2:
                    continue
                seen.add(key)
                img_idx, box = None, None
                if fmap is None:
                    fmap = {}
                    for k, im_path in enumerate(self.images):
                        fmap[self._img_display_name(im_path).replace("\\", "/")] = k
                fr = str(v.get("frame") or "").replace("\\", "/")
                if fr in fmap:
                    img_idx = fmap[fr]
                    bx = v.get("box")
                    if bx and len(bx) >= 4 and name in self.classes:
                        box = [self.classes.index(name)] + [float(x) for x in bx[:4]]
                out.append({"img": img_idx, "box": box, "crop": crop,
                            "path": str(cp)})
        if out:
            return self._even_sample(out, limit) if limit else out
        if name not in self.classes:
            return []
        ci = self.classes.index(name)
        hits = []
        for i, p in enumerate(self.images):
            best = None
            for b in self._label_boxes(p):
                if int(b[0]) == ci and (best is None or b[3] * b[4] > best[3] * best[4]):
                    best = b
            if best is not None:
                hits.append((i, [int(best[0])] + [float(x) for x in best[1:5]]))
        for i, b in (self._even_sample(hits, limit) if limit else hits):
            out.append({"img": i, "box": b, "crop": None})
        if not out:
            refp = self._class_ref_path(name)
            if refp is not None:
                try:
                    with Image.open(refp) as src:
                        out.append({"img": None, "box": None,
                                    "ref": Path(refp).name,
                                    "crop": src.convert("RGB")})
                except Exception:
                    pass
        return self._even_sample(out, limit) if (limit and out) else out

    def _fit_crop_photo(self, crop, box_w, box_h, radius=None):
        """把示例裁剪等比缩放（小图可放大看清）后居中放进圆角单元格，返回 PhotoImage：
        圆角与细边按 2 倍超采样绘制（抗锯齿），角部与面板底色融合；只等比缩放不拉伸。"""
        box_w, box_h = max(8, int(box_w)), max(8, int(box_h))
        rad = self._px(7) if radius is None else int(radius)
        bg = ImageColor.getrgb(PANEL)
        edge = ImageColor.getrgb(BORDER)
        cell_bg = ImageColor.getrgb(DEEP)
        cw, ch = crop.size
        s = min(box_w / float(max(1, cw)), box_h / float(max(1, ch)))
        ss = 2
        W, H = box_w * ss, box_h * ss
        nw, nh = max(1, int(round(cw * s * ss))), max(1, int(round(ch * s * ss)))
        im = crop.resize((nw, nh), Image.LANCZOS)
        cell = Image.new("RGBA", (W, H), cell_bg + (255,))
        cell.paste(im, ((W - nw) // 2, (H - nh) // 2))
        mask = Image.new("L", (W, H), 0)
        R = max(0, min(rad * ss, W // 2, H // 2))
        ImageDraw.Draw(mask).rounded_rectangle([0, 0, W - 1, H - 1], radius=R, fill=255)
        out = Image.new("RGBA", (W, H), bg + (0,))
        out.paste(cell, (0, 0), mask)
        bw = ss * 2
        ImageDraw.Draw(out).rounded_rectangle(
            [bw // 2, bw // 2, W - 1 - bw // 2, H - 1 - bw // 2],
            radius=R, outline=edge + (255,), width=bw)
        flat = Image.new("RGB", (W, H), bg)
        flat.paste(out, (0, 0), out)
        return ImageTk.PhotoImage(flat.resize((box_w, box_h), Image.LANCZOS))

    def _ref_arrow_photo(self, side, hover, size):
        """圆形翻页按钮图标（PIL 超采样抗锯齿；按主题/尺寸缓存）。"""
        key = (side, bool(hover), int(size), _CURRENT_THEME)
        cache = getattr(self, "_ref_arrow_cache", None)
        if cache is None:
            cache = self._ref_arrow_cache = {}
        ph = cache.get(key)
        if ph is not None:
            return ph
        pal = THEMES.get(_CURRENT_THEME, THEME_DARK)
        fill = ImageColor.getrgb(pal["BTN_ACTIVE_BG"] if hover else pal["FIELD"])
        ring = ImageColor.getrgb(pal["GREEN"] if hover else pal["BORDER"])
        fg = ImageColor.getrgb(pal["TEXT"])
        size = max(8, int(size))
        S = size * 4
        im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        ring_w = max(2, int(round(S * 0.055)))
        d.ellipse([ring_w // 2, ring_w // 2, S - 1 - ring_w // 2, S - 1 - ring_w // 2],
                  fill=fill + (255,), outline=ring + (255,), width=ring_w)
        cx, cy = S / 2.0, S / 2.0
        hw, hh = S * 0.085, S * 0.16
        lw = max(2, int(round(S * 0.075)))
        if side == "left":
            pts = [(cx + hw, cy - hh), (cx - hw, cy), (cx + hw, cy + hh)]
        else:
            pts = [(cx - hw, cy - hh), (cx + hw, cy), (cx - hw, cy + hh)]
        d.line(pts, fill=fg + (255,), width=lw, joint="curve")
        r = lw / 2.0
        for p in (pts[0], pts[-1]):
            d.ellipse((p[0] - r, p[1] - r, p[0] + r, p[1] + r), fill=fg + (255,))
        im = im.resize((size, size), Image.LANCZOS)
        bg = ImageColor.getrgb(PANEL)
        flat = Image.new("RGB", (size, size), bg)
        flat.paste(im, (0, 0), im)
        ph = ImageTk.PhotoImage(flat)
        cache[key] = ph
        return ph

    def _sample_key(self, sample):
        """示意图样本的稳定标识（用于隐藏记录；不含会随拖拽重排变化的物料索引）"""
        if sample.get("path"):
            return "C|" + str(sample["path"]).replace("\\", "/").lower()
        if sample.get("img") is not None and sample.get("box"):
            try:
                nm = self._img_display_name(self.images[sample["img"]])
            except Exception:
                nm = f"#{sample['img']}"
            b = sample["box"]
            return "L|" + str(nm).replace("\\", "/").lower() + "|" + ",".join(
                f"{float(v):.4f}" for v in b[1:5])
        if sample.get("ref"):
            return "R|" + str(sample["ref"]).lower()
        return ""

    def _hidden_refs(self, name=None):
        """读取项目内“已从示意图移除”的隐藏记录（sample_hidden.json，按物料名分组）。"""
        root = str(self.project_root or "")
        cache = getattr(self, "_hidden_ref_cache", None)
        if cache is None or cache.get("root") != root:
            data = {}
            if root:
                p = Path(root) / "sample_hidden.json"
                if p.is_file():
                    try:
                        obj = json.loads(p.read_text("utf-8"))
                        if isinstance(obj, dict):
                            data = {str(k): [str(x) for x in v]
                                    for k, v in obj.items() if isinstance(v, list)}
                    except Exception:
                        data = {}
            cache = self._hidden_ref_cache = {"root": root, "data": data}
        data = cache["data"]
        return data if name is None else data.get(str(name), [])

    def _save_hidden_refs(self):
        root = str(self.project_root or "")
        if not root:
            return
        try:
            (Path(root) / "sample_hidden.json").write_text(
                json.dumps(self._hidden_refs(), ensure_ascii=False, indent=1),
                encoding="utf-8")
        except Exception as e:
            self.log(f"示意图移除记录保存失败：{e}")

    def _hide_ref_sample(self, name, sample):
        """把某张示意图加入隐藏记录（只从示意图移除，不删标注框/原图/裁剪存档）。"""
        key = self._sample_key(sample)
        if not key:
            return False
        data = self._hidden_refs()
        cur = data.setdefault(str(name), [])
        if key not in cur:
            cur.append(key)
        self._ref_hidden_epoch = getattr(self, "_ref_hidden_epoch", 0) + 1
        self._save_hidden_refs()
        return True

    def _delete_ref_sample(self, sample):
        """物料面板轮播：移除当前示意图，重建轮播并停在原位置（删最后一张则停新末位）。"""
        sel = self._tree_sel_indices()
        idx = sel[0] if sel else self.sel_class
        if not (0 <= idx < len(self.classes)):
            return False
        name = self.classes[idx]
        ctl = getattr(self, "_ref_ctl", None)
        pos = ctl["state"]["i"] if ctl else 0
        if not self._hide_ref_sample(name, sample):
            return False
        self._refresh_class_ref()
        ctl2 = getattr(self, "_ref_ctl", None)
        if ctl2 is not None and ctl2["samples"]:
            ctl2["show"](min(pos, len(ctl2["samples"]) - 1))
        self.log(f"已从示意图移除「{name}」的一张示例（标注框与原图未动）")
        return True

    def _build_ref_carousel(self, parent, samples, cw, ch, on_open=None,
                            anchor="w", tip=None, autoplay=True, on_delete=None):
        """圆角单元格 + 圆形翻页按钮 + 居中计数的示意图轮播（Canvas 绘制）。
        返回控制字典 {canvas, state, show, step, cancel, samples}；首张加载失败返回 None。"""
        px = self._px
        n = len(samples)
        has_nav = n > 1
        ctrl_h = px(30) if has_nav else 0
        cv = tk.Canvas(parent, width=cw, height=ch + ctrl_h, bg=PANEL,
                       highlightthickness=0, bd=0)
        cv.pack(anchor=anchor)
        state = {"i": 0, "job": None, "photo": None}

        def load(k):
            try:
                crop = self._sample_crop(samples[k])
                if crop is None:
                    return None
                return self._fit_crop_photo(crop, cw, ch)
            except Exception:
                return None

        first = None
        for k in range(n):
            first = load(k)
            if first is not None:
                state["i"] = k
                break
        if first is None:
            return None
        state["photo"] = first
        img_item = cv.create_image(0, 0, anchor="nw", image=first, tags=("img",))
        if on_open is not None:
            cv.configure(cursor="hand2")
            cv.tag_bind("img", "<Button-1>", lambda e: on_open(samples[state["i"]]))

        def show(k):
            k %= n
            photo = load(k)
            if photo is None:
                return
            state["i"] = k
            state["photo"] = photo
            try:
                if not cv.winfo_exists():
                    return
                cv.itemconfigure(img_item, image=photo)
                if has_nav:
                    cv.itemconfigure("cnt", text=f"{k + 1} / {n}")
            except tk.TclError:
                pass

        def step(d):
            if n > 1:
                show(state["i"] + d)

        if has_nav:
            cy = ch + px(15)
            asz = px(22)
            cv.create_text(cw // 2, cy, text=f"{state['i'] + 1} / {n}",
                           fill=DIM, font=FONT_B, tags=("cnt",))

            def arrow(side, x, delta):
                tag = "ar_" + side
                item = cv.create_image(x, cy, image=self._ref_arrow_photo(side, False, asz),
                                       tags=(tag,))

                def hover(on, _e=None, it=item, s=side):
                    try:
                        cv.itemconfigure(it, image=self._ref_arrow_photo(s, on, asz))
                        if on_open is None:
                            cv.configure(cursor="hand2" if on else "")
                    except tk.TclError:
                        pass

                cv.tag_bind(tag, "<Enter>", lambda e, _h=hover: _h(True))
                cv.tag_bind(tag, "<Leave>", lambda e, _h=hover: _h(False))
                cv.tag_bind(tag, "<Button-1>", lambda e, dd=delta: step(dd))

            arrow("left", px(11) + asz // 2, -1)
            arrow("right", cw - px(11) - asz // 2, 1)

        if on_delete is not None and n >= 1:
            ds = px(19) if cw < px(180) else px(22)
            d_cx = cw - px(6) - ds // 2
            d_cy = px(6) + ds // 2
            pal = THEMES.get(_CURRENT_THEME, THEME_DARK)

            def dhover(on, _e=None):
                try:
                    if on:
                        cv.itemconfigure("refdel_bg", fill="#e5484d", outline="#e5484d")
                        cv.itemconfigure("refdel_fg", fill="#ffffff")
                        cv.configure(cursor="hand2")
                    else:
                        cv.itemconfigure("refdel_bg", fill=pal["DEEP"], outline=pal["BORDER"])
                        cv.itemconfigure("refdel_fg", fill=pal["DIM"])
                        if on_open is None:
                            cv.configure(cursor="")
                except tk.TclError:
                    pass

            cv.create_oval(d_cx - ds // 2, d_cy - ds // 2, d_cx + ds // 2, d_cy + ds // 2,
                           fill=pal["DEEP"], outline=pal["BORDER"],
                           tags=("refdel", "refdel_bg"))
            arm = ds * 0.22
            lw = max(1, int(round(px(1.6))))
            for a, b in (((-arm, -arm), (arm, arm)), ((-arm, arm), (arm, -arm))):
                cv.create_line(d_cx + a[0], d_cy + a[1], d_cx + b[0], d_cy + b[1],
                               fill=pal["DIM"], width=lw, capstyle="round",
                               tags=("refdel", "refdel_fg"))
            cv.tag_bind("refdel", "<Enter>", lambda e: dhover(True))
            cv.tag_bind("refdel", "<Leave>", lambda e: dhover(False))

            def do_del(_e=None):
                if samples:
                    s = samples[state["i"]]
                    cv.after_idle(lambda: on_delete(s))

            cv.tag_bind("refdel", "<Button-1>", do_del)

        def cancel():
            job = state.get("job")
            state["job"] = None
            if job is not None:
                try:
                    cv.after_cancel(job)
                except Exception:
                    pass

        def tick():
            state["job"] = None
            try:
                if not cv.winfo_exists():
                    return
            except tk.TclError:
                return
            show(state["i"] + 1)
            try:
                state["job"] = cv.after(REF_CYCLE_MS, tick)
            except tk.TclError:
                state["job"] = None

        if has_nav and autoplay:
            state["job"] = cv.after(REF_CYCLE_MS, tick)
        if tip:
            self._attach_tip(cv, tip)
        return {"canvas": cv, "state": state, "show": show, "step": step,
                "cancel": cancel, "samples": samples}

    def _sample_crop(self, sample):
        """取示例裁剪图（懒加载：标注兜底样本首次显示时才从原图裁，结果缓存回样本字典）。"""
        crop = sample.get("crop")
        if crop is not None:
            return crop
        i = sample.get("img")
        b = sample.get("box")
        if i is None or not (0 <= i < len(self.images)) or not b:
            return None
        with Image.open(self.images[i]) as src:
            im = src.convert("RGB")
        crop = _crop_rect(im, _padded_rect([float(x) for x in b[1:5]], 0.06))
        if crop.width < 2 or crop.height < 2:
            return None
        sample["crop"] = crop
        return crop

    def _goto_sample(self, sample):
        """点击物料示例图：跳到它所在的原图帧并选中对应标注框。"""
        idx = sample.get("img")
        if idx is None or not (0 <= idx < len(self.images)):
            return
        self.load_image(idx)
        box = sample.get("box")
        if box and len(box) >= 5:
            best, bestd = -1, 1e9
            for k, b in enumerate(self.boxes):
                if int(b[0]) != int(box[0]):
                    continue
                d = sum(abs(float(b[j]) - float(box[j])) for j in (1, 2, 3, 4))
                if d < bestd:
                    best, bestd = k, d
            if best >= 0 and bestd < 0.02:
                self.sel_box = best
                self._redraw()
        self.log(f"已跳到示例原图：{self._img_display_name(self.images[idx])}")

    def _cancel_ref_job(self):
        ctl = getattr(self, "_ref_ctl", None)
        if ctl is not None:
            ctl["cancel"]()

    def _refresh_class_ref(self):
        box = getattr(self, "class_ref_box", None)
        if box is None:
            return
        px = self._px
        sel = self._tree_sel_indices()
        idx = sel[0] if sel else self.sel_class
        name = self.classes[idx] if 0 <= idx < len(self.classes) else None
        samples = self._material_samples(name) if name else []
        sig = (name, len(samples), id(self.ai_manifest), _CURRENT_THEME,
               getattr(self, "_ref_hidden_epoch", 0))
        if getattr(self, "_ref_sig", None) == sig and getattr(self, "_ref_built", False):
            return  # 同一物料示例未变：保留轮播当前位置，不重绘不重置
        self._cancel_ref_job()
        self._ref_ctl = None
        for w in box.winfo_children():
            w.destroy()
        self._ref_sig = sig
        self._ref_built = True
        self._ref_samples = samples
        if name is None:
            tk.Label(box, text="选中物料查看示例图", bg=PANEL, fg=DIM,
                     font=FONT_S, anchor="w").pack(fill="x")
            return
        trow = tk.Frame(box, bg=PANEL)
        trow.pack(fill="x", pady=(0, px(3)))
        tk.Frame(trow, bg=GREEN, width=px(3), height=px(12)).pack(side="left", padx=(0, px(5)))
        tk.Label(trow, text="示意图", bg=PANEL, fg=TEXT, font=FONT_B).pack(side="left")
        tk.Label(trow, text=" · " + name, bg=PANEL, fg=DIM, font=FONT_S).pack(side="left")
        if not samples:
            tk.Label(box, text="暂无示例图（该物料还没有标注框）", bg=PANEL, fg=DIM,
                     font=FONT_S, anchor="w").pack(fill="x", pady=(px(2), 0))
            return
        ctl = self._build_ref_carousel(
            box, samples, px(132), px(104), on_open=self._goto_sample, anchor="w",
            on_delete=self._delete_ref_sample,
            tip="示例图轮播（从原图按标注框裁出，等比不拉伸）；左右箭头翻看，"
                "点图跳到该原图并选中框，右上角 × 移除不适合的示意图")
        if ctl is None:
            tk.Label(box, text="示例图加载失败", bg=PANEL, fg=DIM,
                     font=FONT_S, anchor="w").pack(fill="x")
            self._ref_samples = []
            return
        self._ref_ctl = ctl

    def _refresh_verify_bar(self):
        self.model_btn.configure(state="normal")
        self.deploy_btn.configure(state="normal" if self.onnx_path else "disabled")
        self.verify_btn.configure(text="退出验证" if self.verify else "验证效果")
        self.model_label.configure(
            text=Path(self.onnx_path).name if self.onnx_path else "未加载模型")

    def _model_output_dir(self):
        """当前项目的模型输出目录：优先 runs/train/weights，其次最新的 runs/*/weights。"""
        roots = []
        for base in (self.project_root, self.dataset_root):
            if base is not None and Path(base).is_dir() and Path(base) not in roots:
                roots.append(Path(base))
        for base in roots:
            tr = base / "runs" / "train" / "weights"
            if tr.is_dir():
                return tr
        for base in roots:
            r = base / "runs"
            if r.is_dir():
                try:
                    ws = sorted(r.glob("*/weights"),
                                key=lambda p: p.stat().st_mtime, reverse=True)
                    for w in ws:
                        if w.is_dir():
                            return w
                except OSError:
                    pass
                return r
        return None

    def _find_latest_model(self):
        """在当前项目的模型输出目录中自动查找最近训练导出的 ONNX 模型。"""
        out = self._model_output_dir()
        cands = []
        if out is not None and out.is_dir():
            try:
                cands = [p for p in out.glob("*.onnx") if p.is_file()]
            except OSError:
                cands = []
        if not cands:
            roots = []
            for base in (self.project_root, self.dataset_root):
                if base is not None and Path(base).is_dir() and Path(base) not in roots:
                    roots.append(Path(base))
            for base in roots:
                for pat in ("runs/**/weights/*.onnx", "runs/**/*.onnx"):
                    try:
                        for p in base.glob(pat):
                            if p.is_file():
                                cands.append(p)
                    except OSError:
                        pass
        if not cands:
            return None
        try:
            cands = sorted(set(cands),
                           key=lambda p: (p.name != "best.onnx", -p.stat().st_mtime))
        except OSError:
            return None
        return cands[0]

    def _model_pick_dir(self):
        """「切换模型」对话框起始目录：指向模型的输出目录（项目 runs/train/weights）。"""
        out = self._model_output_dir()
        if out is not None:
            return str(out)
        if self.onnx_path:
            p = Path(self.onnx_path).parent
            if p.is_dir():
                return str(p)
        return self._pick_start_dir()

    # ---- 数据集（文件层委托 ltcore.media / 项目服务） ----
    def _label_path(self, img):
        return label_path(img)

    def _label_boxes(self, p):
        """读某张图的标注（带缓存：上千张图反复统计数量时不再重复读盘）。"""
        key = str(p)
        v = self._label_boxes_cache.get(key)
        if v is None:
            v = read_label_file(self._label_path(p))
            self._label_boxes_cache[key] = v
        return v

    def _label_annotated(self, p):
        key = str(p)
        v = self._annot_cache.get(key)
        if v is None:
            try:
                lp = self._label_path(p)
                v = lp.exists() and lp.stat().st_size > 0
            except OSError:
                v = False
            self._annot_cache[key] = v
        return v

    def _set_label_cache(self, p, boxes):
        """写标注文件后同步两个缓存（是否已标 + 框列表）。"""
        key = str(p)
        self._annot_cache[key] = bool(boxes)
        self._label_boxes_cache[key] = [list(b) for b in boxes]

    def _img_index(self, p):
        """图片路径 → 列表下标（带字典缓存，避免上千张图反复线性查找）。"""
        if len(self._img_pos) != len(self.images):
            self._img_pos = {x: i for i, x in enumerate(self.images)}
        return self._img_pos.get(p)

    def _root_of(self, img):
        return root_of(img)

    def _pick_start_dir(self):
        return str(preferred_start_dir())

    @staticmethod
    def _is_project_dir(d):
        return is_project_dir(d)

    def _scan_project_images(self, d):
        return scan_project_images(d)

    def _img_display_name(self, p):
        return img_display_name(p, self.project_root)

    def create_project(self, name):
        """新建项目（界面包装）：核心创建逻辑在 ProjectService。"""
        d = self.projects.create(name)
        self.load_directory(d)
        self.log(f"已创建项目：{self.projects.display_name(d.name)}（{d.name}）→ {d}")
        return d

    def manage_projects(self):
        ProjectDialog.open(self.root, self)

    def manage_versions(self):
        if self._require_project() is None:
            return
        VersionDialog.open(self.root, self)

    def _restore_last_project(self):
        """开机自动打开上次的项目（仍存在且未删除时）。"""
        last = self.project_store.get_app_state("last_project")
        if not last:
            return
        meta = self.project_store.get(last)
        if meta is None or meta["status"] == "deleted":
            return
        p = self.paths.project_path(last, meta["status"])
        if p.is_dir():
            self.load_directory(p)

    def sync_projects(self):
        """校正项目注册表；当前打开项目被迁移（旧名称目录→UUID）时同步重载。"""
        for old, new in self.projects.sync_from_disk():
            if self.project_root is not None and Path(self.project_root) == old:
                self.load_directory(new)

    def rename_project(self, old_dir, new_name):
        """重命名项目：只改数据库显示名（可重复），UUID 目录与数据不动。"""
        old = self.projects.rename(old_dir, new_name)
        if self.project_root is not None and Path(self.project_root) == old:
            self.dir_label.configure(text=f"项目：{str(new_name).strip()}\n{old}")
        self.log(f"项目已重命名为：{str(new_name).strip()}（{old.name}）")
        return old

    def delete_project(self, d):
        """删除项目（软删除登记删除时间）；当前打开的项目同时清空界面。"""
        d = Path(d)
        self.projects.delete(d)
        if self.project_root is not None and Path(self.project_root) == d:
            self._unload_project()
        self.log(f"项目已删除：{d.name}（删除时间已登记入库）")

    def archive_project(self, d):
        """归档（UUID 目录移入 _archive，状态登记 archived）。"""
        d = Path(d)
        dest = self.projects.archive(d)
        if self.project_root is not None and Path(self.project_root) == d:
            self._unload_project()
        self.log(f"项目已归档：{d.name} → {dest}")
        return dest

    def restore_project(self, pid):
        """恢复归档（UUID 目录移回 output/projects，状态置 active）。"""
        dest = self.projects.restore(pid)
        self.log(f"归档已恢复：{pid} → {dest}")
        return dest

    def _unload_project(self):
        self.project_root = None
        self.image_dir = None
        self.dataset_root = None
        self.images = []
        self._annot_cache.clear()
        self._label_boxes_cache.clear()
        self._img_pos = {}
        self.classes = []
        self.material_descs = {}
        self.material_metas = {}
        self.counts = []
        self.unlabeled = 0
        self.cur = -1
        self.boxes = []
        self.verify_boxes = []
        self.dirty = False
        self.poly = []
        self.poly_hover = None
        self.pil = None
        self.ai_manifest = None
        self.dir_label.configure(text="尚未选择项目（点击「项目管理」新建或打开）")
        self._fit_and_redraw()
        self._refresh_list()
        self._refresh_classes()
        self._refresh_manifest_label()
        self._refresh_chips()
        self._refresh_status()

    def _require_project(self):
        if self.project_root is not None and Path(self.project_root).is_dir():
            return self.project_root
        self.log("请先通过「项目管理」新建或打开一个项目")
        self.manage_projects()
        if self.project_root is not None and Path(self.project_root).is_dir():
            return self.project_root
        return None

    def _record_import(self, kind, source, target, count, project=None):
        project = Path(project) if project else self.project_root
        if project is not None:
            self.projects.record_import(project, kind, source, target, count)

    def load_directory(self, d):
        d = Path(d)
        try:
            migrated = self.projects.migrate_label_storage()
            if migrated:
                self.log(f"已修正历史标注坐标格式：{migrated} 个标注文件"
                         "（旧版框整体偏左上问题，内部显示不变）")
        except Exception as e:
            self.log(f"标注坐标格式迁移失败：{e}")
        try:
            cleared = self.projects.migrate_keyframes_to_all()
            if cleared:
                self.log(f"已清除旧版关键帧标记 {cleared} 条（该功能已移除，视频改按间隔自动取锚点帧）")
        except Exception as e:
            self.log(f"关键帧默认全量迁移失败：{e}")
        display = None
        if self._is_project_dir(d):
            d = self.projects.open(d)  # 旧目录自动迁移为 UUID 并登记
            self.project_root = d
            self.image_dir = d / "images"
            self.dataset_root = d
            self.images = self.projects.scan_images(d)
            display = self.projects.display_name(d.name)
            mats = self.projects.load_materials(d)  # 统一物料清单（DB 为准）
            self.classes = [m["name"] for m in mats]
            self.material_descs = {m["name"]: m["descr"] for m in mats}
            self.material_metas = {m["name"]: (m.get("meta") or {}) for m in mats
                                   if m.get("meta")}
            if self.classes and read_classes(d) != self.classes:
                write_classes(d, self.classes)  # classes.txt 随数据库统一清单同步
        else:
            self.project_root = None
            self.image_dir = d
            self.dataset_root = self._root_of(d / "x.jpg")
            self.images = scan_flat_images(d)
            self.classes = read_classes(self.dataset_root)
            self.material_descs = {}
            self.material_metas = {}
        self.sel_class = 0
        self.cur = -1
        self._annot_cache.clear()
        self._label_boxes_cache.clear()
        self._img_pos = {}
        self.boxes = []
        self.verify_boxes = []
        # 自动加载当前项目最近训练导出的 ONNX（重启/换项目无需手动选模型）
        self.onnx_path = None
        self._vmodel.clear()
        self._auto_select_model(notify=True)
        self.dir_label.configure(
            text=(f"项目：{display}\n{d}" if self.project_root is not None else str(d)))
        self._load_manifest()
        self._refresh_counts()
        self._refresh_list()
        self._refresh_classes()
        if self.project_root is not None:
            self.project_store.set_app_state("last_project", Path(self.project_root).name)
        self.log(f"已加载{'项目「' + display + '」' if self.project_root is not None else '目录'}：{d}"
                 f"（{len(self.images)} 张图片，{len(self.classes)} 个物料）")
        if self.images:
            self.load_image(0)
        else:
            self.pil = None
            self._fit_and_redraw()
        self._refresh_verify_bar()
        self._refresh_chips()
        self._refresh_status()

    def _select_first_image(self, target):
        """选中 target（目录或图片文件）对应的首个图片。"""
        try:
            base = Path(target).resolve()
        except Exception:
            return
        for i, p in enumerate(self.images):
            try:
                rp = p.resolve()
                if rp == base or base in rp.parents:
                    self.load_image(i)
                    return
            except (ValueError, OSError):
                continue

    def _select_first_of(self, paths):
        want = set()
        for p in paths:
            try:
                want.add(Path(p).resolve())
            except OSError:
                pass
        for i, p in enumerate(self.images):
            try:
                if p.resolve() in want:
                    self.load_image(i)
                    return
            except OSError:
                continue

    def _ask_file_conflict(self, name):
        """重名冲突对话框（类似 Windows 资源管理器）：覆盖 / 跳过 / 追加（保留两者）。
        返回 (动作, 是否应用到本次导入的所有重名文件)；关闭窗口视为取消导入。"""
        px = self._px
        win = tk.Toplevel(self.root)
        win.title("文件已存在")
        win.configure(bg=PANEL)
        win.transient(self.root)
        win.resizable(False, False)
        result = {"action": "cancel", "all": False}
        tk.Label(win, text="目标位置已存在同名文件", bg=PANEL, fg=TEXT,
                 font=FONT_H).pack(anchor="w", padx=px(16), pady=(px(14), px(4)))
        tk.Label(win, text=name, bg=PANEL, fg=GREEN, font=FONT_B,
                 wraplength=px(420), justify="left").pack(anchor="w", padx=px(16))
        tk.Label(win, text="覆盖：替换旧图片，并删除旧图片的标注\n"
                           "跳过：保留旧文件，不导入这张\n"
                           "追加：自动改名（如 xxx_2.jpg），两张都保留",
                 bg=PANEL, fg=DIM, font=FONT_S, justify="left").pack(
            anchor="w", padx=px(16), pady=(px(8), px(4)))
        all_var = tk.BooleanVar(value=False)
        DarkCheck(win, text="对本次导入的所有重名文件执行相同操作", variable=all_var,
                  padx=px(8), pady=px(2)).pack(anchor="w", padx=px(16), pady=(px(4), px(8)))

        def pick(action):
            result["action"] = action
            result["all"] = all_var.get()
            win.destroy()

        row = tk.Frame(win, bg=PANEL)
        row.pack(fill="x", padx=px(16), pady=(0, px(14)))
        self._btn(row, "覆盖", lambda: pick("overwrite")).pack(side="left")
        self._btn(row, "跳过", lambda: pick("skip")).pack(side="left", padx=(px(8), 0))
        self._btn(row, "追加（保留两者）", lambda: pick("rename"),
                  green=True).pack(side="left", padx=(px(8), 0))
        self._btn(row, "取消导入", win.destroy).pack(side="right")
        win.bind("<Escape>", lambda e: win.destroy())
        win.update_idletasks()
        w = max(px(440), win.winfo_reqwidth())
        h = win.winfo_reqheight()
        x = max(0, self.root.winfo_rootx() + (self.root.winfo_width() - w) // 2)
        y = max(0, self.root.winfo_rooty() + (self.root.winfo_height() - h) // 2)
        win.geometry(f"{w}x{h}+{x}+{y}")
        win.grab_set()
        win.focus_set()
        win.protocol("WM_DELETE_WINDOW", win.destroy)
        self.root.wait_window(win)
        return result["action"], result["all"]

    def _copy_photos_with_conflicts(self, files, photo_dir):
        """把图片复制进 photo 目录（复制与冲突策略在 ltcore.media，本方法提供重名询问 UI）。"""
        return copy_photos_with_policy(files, photo_dir, self._ask_file_conflict)

    def import_images(self):
        project = self._require_project()
        if project is None:
            return
        files = filedialog.askopenfilenames(
            parent=self.root, title="导入图片", initialdir=self._pick_start_dir(),
            filetypes=[("图片", IMG_PATTERNS), ("所有文件", "*.*")])
        if not files:
            return
        photo_dir = project / "images" / "photo"
        res = self._copy_photos_with_conflicts(files, photo_dir)
        if res.added:
            self._record_import("images", "选择文件", photo_dir, len(res.added), project)
            self.load_directory(project)
            self._select_first_of(res.added)
            extra = f"（覆盖 {res.overwritten}）" if res.overwritten else ""
            self.log(f"已导入独立图片 {len(res.added)} 张{extra} → "
                     f"{photo_dir.relative_to(project).as_posix()}")
        else:
            self.log("未导入任何图片" + ("（已取消）" if res.cancelled else ""))
        if res.skipped:
            self.log(f"已跳过 {res.skipped} 个文件（重名跳过或格式不支持）")
        if res.cancelled:
            self.log("导入已取消，此前已复制的文件保留")
        self._refresh_status()

    def import_folder(self):
        project = self._require_project()
        if project is None:
            return
        d = DirPickerDialog.pick(self.root, self, self._pick_start_dir(),
                                 title="选择要导入的图片文件夹")
        if not d:
            return
        src_dir = Path(d)
        files = sorted(p for p in src_dir.rglob("*")
                       if p.is_file() and p.suffix.lower() in IMG_EXTS)
        if not files:
            messagebox.showwarning("导入文件夹", "该文件夹及其子文件夹内没有可导入的图片。",
                                   parent=self.root)
            self.log(f"文件夹内没有图片：{src_dir}")
            return
        photo_dir = project / "images" / "photo"
        res = self._copy_photos_with_conflicts(files, photo_dir)
        if res.added:
            self._record_import("folder", src_dir, photo_dir, len(res.added), project)
            self.load_directory(project)
            self._select_first_of(res.added)
            extra = f"（覆盖 {res.overwritten}）" if res.overwritten else ""
            self.log(f"已从文件夹提取独立图片 {len(res.added)} 张{extra} → "
                     f"images/photo（来源：{src_dir}）")
        else:
            self.log("未导入任何图片" + ("（已取消）" if res.cancelled else ""))
        if res.skipped:
            self.log(f"已跳过 {res.skipped} 张图片（重名跳过或复制失败）")
        if res.cancelled:
            self.log("导入已取消，此前已复制的文件保留")
        self._refresh_status()

    def choose_video(self):
        if self._vext is not None:
            self.log("已有抽帧任务在进行")
            return
        project = self._require_project()
        if project is None:
            return
        f = filedialog.askopenfilename(
            parent=self.root, title="选择视频", initialdir=self._pick_start_dir(),
            filetypes=[("视频文件", "*.mp4 *.avi *.mov *.mkv *.wmv *.m4v *.webm"),
                       ("所有文件", "*.*")])
        if not f:
            return
        params = VideoFrameDialog.pick(self.root, self, f, project)
        if params:
            self.extract_video_frames(f, params)

    def extract_video_frames(self, video, params):
        try:
            import cv2
        except Exception as e:
            messagebox.showerror("缺少依赖", f"视频抽帧需要 OpenCV：{e}", parent=self.root)
            return
        if self._vext is not None:
            self.log("已有抽帧任务在进行")
            return
        px = self._px
        step, desc, dest = params["step"], params["desc"], Path(params["dest"])
        dlg = tk.Toplevel(self.root)
        dlg.title("正在抽取视频帧")
        dlg.configure(bg=PANEL)
        dlg.transient(self.root)
        dlg.resizable(False, False)
        tk.Label(dlg, text=Path(video).name, bg=PANEL, fg=TEXT, font=FONT_H).pack(
            anchor="w", padx=px(16), pady=(px(14), px(2)))
        tk.Label(dlg, text=f"抽取方式：{desc}    输出目录：{dest}", bg=PANEL, fg=DIM,
                 font=FONT_S, anchor="w", justify="left", wraplength=px(520)).pack(
            fill="x", padx=px(16))
        msg = tk.Label(dlg, text="准备中…", bg=PANEL, fg=DIM, font=FONT_S, anchor="w")
        msg.pack(fill="x", padx=px(16), pady=(px(10), px(4)))
        bar = ttk.Progressbar(dlg, maximum=100, style="TProgressbar")
        bar.pack(fill="x", padx=px(16), pady=(0, px(10)))
        cancel = threading.Event()
        self._vext = {"dlg": dlg, "cancel": cancel, "bar": bar, "msg": msg,
                      "project": str(self.project_root) if self.project_root else "",
                      "video": str(video)}
        btn = self._btn(dlg, "取消", self._vext_cancel)
        btn.pack(side="right", padx=px(16), pady=(0, px(14)))
        self._vext["btn"] = btn
        dlg.update_idletasks()
        w = max(px(560), dlg.winfo_reqwidth())
        h = dlg.winfo_reqheight()
        x = max(0, self.root.winfo_rootx() + (self.root.winfo_width() - w) // 2)
        y = max(0, self.root.winfo_rooty() + (self.root.winfo_height() - h) // 2)
        dlg.geometry(f"{w}x{h}+{x}+{y}")
        dlg.protocol("WM_DELETE_WINDOW", self._vext_cancel)

        def worker():
            proj_str = self._vext["project"]
            saved = 0
            err = ""
            desc_out = desc
            # 智能抽帧已停用（注释保留，后续如需恢复取消注释并恢复对话框选项）：
            # 实测智能抽帧会丢信息、效果不如全量/等间隔抽帧，统一改为按间隔或逐帧抽取。
            # if step <= 0:
            #     try:
            #         saved, nstates = smart_extract_frames(
            #             video, dest, thr=self.llm_cfg.get("keyframe_thr"), cancel=cancel,
            #             on_progress=lambda f, s: self.q.put(("vext", (int(f * 100), 100, s))))
            #         desc_out = f"智能抽帧·覆盖 {nstates} 个稳定状态"
            #     except Exception as e:
            #         err = str(e)
            # else:
            cap = cv2.VideoCapture(win_short_path(video))
            if not cap.isOpened():
                self.q.put(("vext_done", (0, str(dest), "无法打开视频文件", False, desc, 0)))
                return
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            try:
                vid_fps = float(cap.get(cv2.CAP_PROP_FPS) or params.get("fps") or 0)
            except Exception:
                vid_fps = 0.0
            idx = 0
            step_n = max(1, int(step))
            try:
                Path(dest).mkdir(parents=True, exist_ok=True)
                while not cancel.is_set():
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if idx % step_n == 0:
                        ok_enc, buf = cv2.imencode(
                            ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                        if ok_enc:
                            saved += 1
                            (Path(dest) / f"{saved:05d}.jpg").write_bytes(buf.tobytes())
                    idx += 1
                    if idx % 15 == 0:
                        self.q.put(("vext", (idx, total, saved)))
            except Exception as e:
                err = str(e)
            finally:
                cap.release()
            # 登记抽帧方式：统一登记为等间隔/逐帧（"uniform"）
            if proj_str and saved and not err:
                try:
                    self.project_store.video_meta_set(
                        Path(proj_str).name, Path(dest).name, "uniform", saved)
                    if vid_fps > 0:
                        # 记录帧率：AI 盘点时按“约每 1 秒 1 个锚点帧”选帧，其余帧本地跟踪补齐
                        self.project_store.set_app_state(
                            f"video_fps_{Path(dest).name}", f"{vid_fps:.3f}")
                except Exception:
                    pass
            # 导入时预选关键帧已停用（注释保留）：默认全部帧都是关键帧，
            # 智能关键帧改由右侧面板按钮显式触发。
            # nkeys = 0
            # if saved and not err and proj_str:
            #     try:
            #         frames = sorted(Path(dest).glob("*.jpg"))
            #         nkeys = len(self.projects.keyframes_for_project(
            #             Path(proj_str), frames, thr=self.llm_cfg.get("keyframe_thr")))
            #     except Exception:
            #         nkeys = 0
            nkeys = 0
            self.q.put(("vext_done", (saved, str(dest), err, cancel.is_set(), desc_out, nkeys)))

        threading.Thread(target=worker, daemon=True).start()

    def _vext_cancel(self):
        if self._vext is not None:
            self._vext["cancel"].set()
            self._vext["btn"].configure(state="disabled")
            self._vext["msg"].configure(text="正在取消…")

    # ---- AI 自动标注（Qwen VL OpenAI 兼容接口） ----
    def _set_ai_ui(self):
        if self._ai_busy:
            self.ai_current_btn.configure(state="disabled")
            if self._ai_mode == "batch":
                self.ai_batch_btn.configure(text="停止批量标注", state="normal")
            else:
                self.ai_batch_btn.configure(state="disabled")
        else:
            self.ai_current_btn.configure(state="normal")
            self.ai_batch_btn.configure(text="批量未标注", state="normal")
        if hasattr(self, "ai_auto_add_chk"):
            self.ai_auto_add_chk.configure(state="disabled" if self._ai_busy else "normal")

    def open_ai_settings(self):
        px = self._px
        cfg = self.llm_cfg
        win = tk.Toplevel(self.root)
        win.title("AI 自动标注接口设置")
        win.configure(bg=PANEL)
        win.transient(self.root)
        win.resizable(False, False)
        tk.Label(win, text="大模型接口设置", bg=PANEL, fg=TEXT,
                 font=FONT_H).pack(anchor="w", padx=px(16), pady=(px(14), px(4)))
        tk.Label(win, text="配置保存在训练器目录下的 trainer.db（独立部署，不与其他系统共用），"
                           "API Key 使用 Windows DPAPI 加密存储。",
                 bg=PANEL, fg=DIM, font=FONT_S, wraplength=px(520),
                 justify="left").pack(anchor="w", padx=px(16))
        vars_ = {}
        old_key = cfg.get("api_key", "")
        mask = (old_key[:6] + "••••••••" + old_key[-4:]) if len(old_key) > 12 else ("已保存" if old_key else "")
        for key, label in [("base_url", "接口地址"), ("model", "模型名称"), ("api_key", "API Key")]:
            tk.Label(win, text=label, bg=PANEL, fg=DIM, font=FONT_S).pack(
                anchor="w", padx=px(16), pady=(px(10), px(2)))
            # API Key 以掩码象征性显示；不改掩码则沿用已保存的密钥，直接输入新值即替换
            v = tk.StringVar(value=mask if key == "api_key" else cfg.get(key, ""))
            e = tk.Entry(win, textvariable=v, width=48, bg=FIELD, fg=TEXT,
                         insertbackground=TEXT, bd=0, relief="flat", highlightthickness=1,
                         highlightbackground=BORDER, highlightcolor=GREEN, font=FONT_S)
            e.pack(fill="x", padx=px(16), ipady=px(4))
            if key == "api_key":
                e.bind("<FocusIn>", lambda ev, en=e: en.after(10, lambda: en.select_range(0, "end")))
                tip = "已保存密钥以掩码显示，直接输入新 Key 可替换" if old_key else "尚未设置 API Key，请填写"
                tk.Label(win, text=tip, bg=PANEL, fg=DIM,
                         font=FONT_S).pack(anchor="w", padx=px(16), pady=(px(2), 0))
            vars_[key] = v
        wrow = tk.Frame(win, bg=PANEL)
        wrow.pack(fill="x", padx=px(16), pady=(px(10), px(2)))
        tk.Label(wrow, text="批量并发数", bg=PANEL, fg=DIM, font=FONT_S).pack(side="left")
        workers_var = tk.IntVar(value=int(cfg.get("workers", DEFAULT_WORKERS)))
        tk.Spinbox(wrow, from_=1, to=MAX_WORKERS, textvariable=workers_var, width=4,
                   bg=FIELD, fg=TEXT, bd=0, highlightthickness=1,
                   highlightbackground=BORDER, highlightcolor=GREEN,
                   disabledbackground=PANEL, disabledforeground=DIM,
                   font=FONT_S, buttonbackground=FIELD).pack(side="left", padx=(px(8), 0))
        tk.Label(wrow, text=f"（1~{MAX_WORKERS}，越大越快，受接口限流约束）", bg=PANEL, fg=DIM,
                 font=FONT_S).pack(side="left", padx=(px(8), 0))
        # 原「盘点上限」「突变阈值」控件已随智能关键帧一起删除；视频帧由「AI 看图间隔」自动取锚点帧。
        # AI 看图间隔：视频帧多时只让 AI 隔这么久看一张锚点帧（其余帧由本地跟踪补齐）
        arow = tk.Frame(win, bg=PANEL)
        arow.pack(fill="x", padx=px(16), pady=(px(10), px(2)))
        tk.Label(arow, text="AI 看图间隔", bg=PANEL, fg=DIM, font=FONT_S).pack(side="left")
        anchor_var = tk.StringVar(value=f"{float(cfg.get('anchor_sec', 0.25)):g}")
        tk.Entry(arow, textvariable=anchor_var, width=6, justify="center",
                 bg=FIELD, fg=TEXT, insertbackground=TEXT, bd=0, relief="flat",
                 highlightthickness=1, highlightbackground=BORDER, highlightcolor=GREEN,
                 font=FONT_S).pack(side="left", padx=px(8))
        tk.Label(arow, text="秒（默认 0.25：每隔这段时间让 AI 看一张；越小越不漏、token 越多，"
                            "中间帧本地跟踪补齐）",
                 bg=PANEL, fg=DIM, font=FONT_S).pack(side="left")
        krow = tk.Frame(win, bg=PANEL)
        krow.pack(fill="x", padx=px(16), pady=(px(10), px(2)))
        tk.Label(krow, text="盘点方式", bg=PANEL, fg=DIM, font=FONT_S).pack(side="left")
        tk.Label(krow, text="视频帧按间隔取锚点交给 AI，其余帧本地跟踪补全；独立图片全部参与",
                 bg=PANEL, fg=GREEN, font=FONT_S).pack(side="left", padx=(px(8), 0))
        tk.Label(win, text="说明：本地跟踪用 ViT 跟踪模型（有 NVIDIA GPU 时自动走 CUDA 加速）；"
                           "跨帧串轨迹用外观模型 + 运动预测；阈值可在「高级参数…」里单独打开窗口调整。",
                 bg=PANEL, fg=DIM, font=FONT_S, wraplength=px(520), justify="left").pack(
            anchor="w", padx=px(16), pady=(px(2), 0))
        # 高级参数单独弹窗编辑（不撑高本对话框）
        adv_row = tk.Frame(win, bg=PANEL)
        adv_row.pack(fill="x", padx=px(16), pady=(px(10), px(2)))
        self._btn(adv_row, "高级参数…", lambda: self._open_track_advanced(win),
                  style="Small.TButton").pack(side="left")
        tk.Label(adv_row, text="跨帧续接 / 外观匹配 / 本地跟踪 / 名称归并阈值（改后下次盘点按新参数重建轨迹）",
                 bg=PANEL, fg=DIM, font=FONT_S).pack(side="left", padx=(px(8), 0))
        prow = tk.Frame(win, bg=PANEL)
        prow.pack(fill="x", padx=px(16), pady=(px(10), px(2)))
        tk.Label(prow, text="提示词", bg=PANEL, fg=DIM, font=FONT_S).pack(side="left")
        self._btn(prow, "恢复预制", lambda: _restore_prompt(),
                  style="Small.TButton").pack(side="right")
        # 四类提示词分页共用同一编辑区：找框（锚点整图）/ 精看（盘点核心）/ 同义归并 / 自由标注重命名（兜底）
        prompt_defs = [
            ("找框提示词", "locate_prompt", LOCATE_PROMPT,
             "用于锚点帧整图找框：只输出候选框与粗略名，供后续裁剪放大精看；"
             "改动后旧找框缓存自动失效，下次盘点重跑找框"),
            ("基准盘点提示词", "inventory_prompt", INVENTORY_PROMPT,
             "用于逐实例裁剪放大精看：细看外形/封装/材质/标签并给出规范名"
             "（锚点间隔与本地 ViT 跟踪为内置流程）"),
            ("同义归并提示词", "consolidate_prompt", CONSOLIDATE_PROMPT,
             "用于把多帧精看出的同物异名归并为一个规范名（外形/结构/标签不同不合并）"),
            ("标注提示词", "prompt", DEFAULT_AI_PROMPT,
             "仅在不勾选「自动新增物料」或没有基准清单时用于逐图自由命名检测；"
             "正常盘点走基准清单，不使用本提示词"),
        ]
        tabrow = tk.Frame(win, bg=PANEL)
        tabrow.pack(fill="x", padx=px(16), pady=(px(4), px(2)))
        ptxt_frame = tk.Frame(win, bg=FIELD, highlightthickness=1,
                              highlightbackground=BORDER, highlightcolor=GREEN)
        ptxt_frame.pack(fill="x", padx=px(16))
        prompt_texts = {}
        prompt_holders = {}
        prompt_tabs = {}
        hint_label = tk.Label(win, text="", bg=PANEL, fg=DIM, font=FONT_S, anchor="w")
        hint_label.pack(fill="x", padx=px(16), pady=(px(2), 0))

        def _show_prompt_tab(key):
            for k, holder in prompt_holders.items():
                if k == key:
                    holder.pack(fill="both", expand=True)
                else:
                    holder.pack_forget()
            for k, b in prompt_tabs.items():
                b.configure(style="ModeOn.TButton" if k == key else "Mode.TButton")
            hint_map = {d[1]: d[3] for d in prompt_defs}
            hint_label.configure(text=hint_map.get(key, ""))
            self._prompt_tab = key

        def _restore_prompt():
            key = getattr(self, "_prompt_tab", "prompt")
            default_txt = {d[1]: d[2] for d in prompt_defs}.get(key, DEFAULT_AI_PROMPT)
            t = prompt_texts[key]
            t.delete("1.0", "end")
            t.insert("1.0", default_txt)

        for _label, _key, _default_txt, _hint in prompt_defs:
            _b = self._btn(tabrow, _label, lambda k=_key: _show_prompt_tab(k),
                           style="Mode.TButton")
            _b.pack(side="left", padx=(0, px(6)))
            prompt_tabs[_key] = _b
            holder = tk.Frame(ptxt_frame, bg=FIELD)
            prompt_holders[_key] = holder
            t = tk.Text(holder, height=9, width=48, bg=FIELD, fg=TEXT,
                        insertbackground=TEXT, bd=0, highlightthickness=0,
                        font=FONT_S, wrap="word", padx=px(8), pady=px(6))
            sb = ttk.Scrollbar(holder, style="Slim.Vertical.TScrollbar", command=t.yview)
            t.configure(yscrollcommand=sb.set)
            sb.pack(side="right", fill="y")
            t.pack(side="left", fill="both", expand=True)
            t.insert("1.0", cfg.get(_key) or _default_txt)
            prompt_texts[_key] = t
        _show_prompt_tab("prompt")
        status = tk.Label(win, text="", bg=PANEL, fg=DIM, font=FONT_S, anchor="w",
                          wraplength=px(500), justify="left")
        status.pack(fill="x", padx=px(16), pady=(px(8), 0))

        def resolve_key():
            raw = vars_["api_key"].get().strip()
            if not raw or raw == mask or "•" in raw:
                return old_key
            return raw

        def save():
            base = vars_["base_url"].get().strip()
            model = vars_["model"].get().strip()
            key = resolve_key()
            if not base.startswith(("http://", "https://")) or not model or not key:
                messagebox.showwarning("参数不完整",
                                       "请填写以 http(s):// 开头的接口地址、模型名称和 API Key。",
                                       parent=win)
                return
            try:
                w = int(workers_var.get())
                w = max(1, min(MAX_WORKERS, w))
            except Exception:
                w = DEFAULT_WORKERS
            # 旧字段 keyframe_thr / manifest_cap 已不展示也不再被流程读取，保存时原样保留
            thr = float(self.llm_cfg.get("keyframe_thr", DEFAULT_KEYFRAME_THR) or 0)
            cap = self.llm_cfg.get("manifest_cap", UNLIMITED)
            try:
                anchor_sec = float(anchor_var.get().strip())
                if not (0.05 <= anchor_sec <= 10.0):
                    raise ValueError
            except Exception:
                messagebox.showwarning("参数无效",
                                       "AI 看图间隔请输入 0.05~10 之间的秒数（默认 0.25）。",
                                       parent=win)
                return
            try:
                self.llm_store.save(
                    base, model, key,
                    prompt_texts["prompt"].get("1.0", "end"),
                    workers=w, keyframe_thr=thr,
                    auto_add=bool(self.llm_cfg.get("auto_add", True)),
                    manifest_cap=cap,
                    inventory_prompt=prompt_texts["inventory_prompt"].get("1.0", "end"),
                    consolidate_prompt=prompt_texts["consolidate_prompt"].get("1.0", "end"),
                    anchor_sec=anchor_sec,
                    locate_prompt=prompt_texts["locate_prompt"].get("1.0", "end"))
            except Exception as e:
                messagebox.showerror("保存失败", f"配置写入数据库失败：{e}", parent=win)
                return
            self.llm_cfg = self.llm_store.load()
            self.ai_workers = int(self.llm_cfg.get("workers", DEFAULT_WORKERS))
            self.ai_model_label.configure(text=f"模型: {self.llm_cfg['model']}")
            if hasattr(self, "ai_anchor_label"):
                self.ai_anchor_label.configure(
                    text=f"AI 看图：每 {float(self.llm_cfg.get('anchor_sec', 0.25)):g} 秒 1 个锚点"
                         "\n其余帧本地跟踪补全")
            self._refresh_list()
            self.log(f"AI 接口配置已保存（Key 加密写入 SQLite，提示词/并发数={self.ai_workers} 已更新）")
            win.destroy()

        def test():
            status.configure(text="测试连接中…", fg=DIM)
            win.update_idletasks()
            cfg2 = {"base_url": vars_["base_url"].get().strip(),
                    "model": vars_["model"].get().strip(),
                    "api_key": resolve_key()}
            try:
                reply = llm_chat(cfg2, [{"role": "user", "content": "只回复两个字：正常"}],
                                 timeout=30)
                status.configure(text="连接成功，模型回复：" + reply[:40], fg=GREEN)
            except Exception as e:
                status.configure(text="连接失败：" + str(e)[:120], fg=YELLOW)

        row = tk.Frame(win, bg=PANEL)
        row.pack(fill="x", padx=px(16), pady=px(14))
        self._btn(row, "保存", save, green=True).pack(side="right")
        self._btn(row, "测试连接", test).pack(side="right", padx=(0, px(8)))
        self._btn(row, "取消", win.destroy).pack(side="right", padx=(0, px(8)))
        win.bind("<Escape>", lambda e: win.destroy())
        win.update_idletasks()
        w = max(px(560), win.winfo_reqwidth())
        h = win.winfo_reqheight()
        x = max(0, self.root.winfo_rootx() + (self.root.winfo_width() - w) // 2)
        y = max(0, self.root.winfo_rooty() + (self.root.winfo_height() - h) // 2)
        win.geometry(f"{w}x{h}+{x}+{y}")
        win.grab_set()
        win.focus_set()

    def _open_track_advanced(self, parent=None):
        """高级参数独立窗口：跨帧串轨迹 / 本地跟踪 / 名称归并阈值（单独保存，不撑高主设置框）。"""
        px = self._px
        win = tk.Toplevel(parent or self.root)
        win.title("高级参数（跨帧 / 跟踪 / 归并）")
        win.configure(bg=PANEL)
        win.transient(parent or self.root)
        win.resizable(False, False)
        tk.Label(win, text="高级参数", bg=PANEL, fg=TEXT, font=FONT_H).pack(
            anchor="w", padx=px(16), pady=(px(14), px(4)))
        tk.Label(win, text="默认值适配多数场景；改动保存后，下次盘点按新参数重建轨迹（定位/精看缓存仍会复用）。",
                 bg=PANEL, fg=DIM, font=FONT_S, wraplength=px(560), justify="left").pack(
            anchor="w", padx=px(16))
        tcfg = normalize_track_cfg((self.llm_cfg or {}).get("track_cfg"))
        adv_defs = [
            ("track_gap_sec", "跨帧续接（0=不限）", "同一轨迹最多断多少秒仍可续上；填 0 = 一直留在内存里，随时可被外观模型认回"),
            ("reid_weight", "外观权重 0~1", "配对打分中外观相似度占比，其余给位置/运动预测"),
            ("reid_match_thr", "仅外观认回阈值", "位置对不上时，外观相似度≥该值才认回同一轨迹"),
            ("iou_thr", "位置重合 IoU", "框重叠比例≥该值算位置对上（0~1）"),
            ("dist_thr", "中心位移阈值", "框中心偏移≤画面的该比例算位置对上（0~1）"),
            ("area_max", "面积比上限", "同一轨迹前后框面积最多相差几倍（1~10）"),
            ("max_box_area", "最大框面积占比", "单个候选框面积占画面比例超过多少视为整箱/背景大框丢弃（0.05~1.0）"),
            ("tracker_score_thr", "补帧置信度阈值", "ViT 本地跟踪置信度低于该值算跟丢（0~1）"),
            ("merge_sim_thr", "同名合并阈值", "同品类名称相似度≥该值自动归并（0~1）"),
        ]
        grid = tk.Frame(win, bg=PANEL)
        grid.pack(fill="x", padx=px(16), pady=(px(10), px(2)))
        tcfg_vars = {}
        for i, (tk_name, label, tip) in enumerate(adv_defs):
            cell = tk.Frame(grid, bg=PANEL)
            cell.grid(row=i // 2, column=i % 2, sticky="w", padx=(0, px(22)), pady=px(4))
            tk.Label(cell, text=label, bg=PANEL, fg=DIM, font=FONT_S, width=15,
                     anchor="w").pack(side="left")
            v = tk.StringVar(value=f"{float(tcfg.get(tk_name, TRACK_TUNING_DEFAULTS[tk_name])):g}")
            e = tk.Entry(cell, textvariable=v, width=7, justify="center", bg=FIELD, fg=TEXT,
                         insertbackground=TEXT, bd=0, relief="flat", highlightthickness=1,
                         highlightbackground=BORDER, highlightcolor=GREEN, font=FONT_S)
            e.pack(side="left", padx=(px(4), 0))
            self._attach_tip(e, tip)
            tcfg_vars[tk_name] = (v, label, tip)
        tk.Label(win,
                 text="说明：跨帧续接填 0 = 不限（所有轨迹常驻内存，隔多久都能按外观认回）；填正数 = 最多等多少秒。"
                      "长间隔认回只靠位置重合或外观相似，不会硬凑；补帧置信度调低跟得更久但更容易跟漂。",
                 bg=PANEL, fg=DIM, font=FONT_S, wraplength=px(560), justify="left").pack(
            anchor="w", padx=px(16), pady=(px(6), 0))
        status = tk.Label(win, text="", bg=PANEL, fg=YELLOW, font=FONT_S, anchor="w")
        status.pack(fill="x", padx=px(16), pady=(px(6), 0))

        def _close():
            try:
                win.grab_release()
            except Exception:
                pass
            win.destroy()
            if parent is not None:
                try:
                    parent.grab_set()
                except Exception:
                    pass

        def _reset_defaults():
            for k_, (v_, _l, _t) in tcfg_vars.items():
                v_.set(f"{float(TRACK_TUNING_DEFAULTS[k_]):g}")
            status.configure(text="已填回默认值，点「保存」生效。", fg=DIM)

        def _save():
            new_cfg = {}
            for k_, (v_, label_, tip_) in tcfg_vars.items():
                try:
                    val = float(v_.get().strip())
                except Exception:
                    messagebox.showwarning("高级参数无效",
                                           f"「{label_}」请输入数字（{tip_}）。", parent=win)
                    return
                lo, hi = TRACK_TUNING_BOUNDS[k_]
                if not (lo <= val <= hi):
                    messagebox.showwarning("高级参数无效",
                                           f"「{label_}」取值范围 {lo:g}~{hi:g}（{tip_}）。",
                                           parent=win)
                    return
                new_cfg[k_] = val
            try:
                self.llm_store.set_track_cfg(new_cfg)
            except Exception as e:
                messagebox.showerror("保存失败", f"高级参数写入数据库失败：{e}", parent=win)
                return
            self.llm_cfg = self.llm_store.load()
            self.log("高级参数已保存（跨帧/跟踪/归并阈值已更新，下次盘点按新参数重建轨迹）")
            _close()

        row = tk.Frame(win, bg=PANEL)
        row.pack(fill="x", padx=px(16), pady=(px(12), px(14)))
        self._btn(row, "保存", _save, green=True).pack(side="right")
        self._btn(row, "取消", _close).pack(side="right", padx=(0, px(8)))
        self._btn(row, "恢复默认", _reset_defaults, style="Small.TButton").pack(side="left")
        win.protocol("WM_DELETE_WINDOW", _close)
        win.bind("<Escape>", lambda e: _close())
        win.update_idletasks()
        w = max(px(600), win.winfo_reqwidth())
        h = win.winfo_reqheight()
        base = parent or self.root
        x = max(0, base.winfo_rootx() + (base.winfo_width() - w) // 2)
        y = max(0, base.winfo_rooty() + (base.winfo_height() - h) // 2)
        win.geometry(f"{w}x{h}+{x}+{y}")
        if parent is not None:
            try:
                parent.grab_release()
            except Exception:
                pass
        win.grab_set()
        win.focus_set()

    def _project_id(self):
        """基准清单归属的项目 UUID；旧式散目录不持久化清单（仅内存）。"""
        return Path(self.project_root).name if self.project_root is not None else None

    def _load_manifest(self):
        self.ai_manifest = None
        pid = self._project_id()
        if pid:
            data = self.project_store.manifest_get(pid)
            if data and data.get("names"):
                try:
                    raw_v2 = self.project_store.get_app_state(f"v2_state_{pid}")
                    if raw_v2:
                        saved_v2 = json.loads(raw_v2)
                        if (isinstance(saved_v2, dict) and saved_v2.get("v2")
                                and list(saved_v2.get("names") or []) == list(data.get("names") or [])):
                            for k in ("frames", "tracks", "dictionary", "review", "stats", "refs"):
                                if k in saved_v2:
                                    data[k] = saved_v2.get(k)
                            data["v2"] = True
                            self.ai_manifest = data
                            self._refresh_manifest_label()
                            return
                except Exception:
                    pass
                # 旧版：附上同版本盘点生成的逐帧标注框（边认边标）；版本/关键帧对不上则丢弃
                try:
                    raw = self.project_store.get_app_state(f"auto_labels_{pid}")
                    if raw:
                        saved = json.loads(raw)
                        if (saved.get("sig") == prompt_signature(self.llm_cfg)
                                and saved.get("keyframes") == list(data.get("keyframes", []))):
                            data["frames"] = saved.get("frames") or {}
                            data["refill"] = saved.get("refill") or []
                except Exception:
                    pass
                self.ai_manifest = data
        self._refresh_manifest_label()

    def _refresh_manifest_label(self):
        if not hasattr(self, "ai_manifest_label"):
            return
        if self.ai_manifest:
            n = len(self.ai_manifest.get("names", []))
            if self.ai_manifest.get("v2"):
                nr = len(self.ai_manifest.get("review") or [])
                text = f"词典: {n} 类 · 待复核 {nr}" if nr else f"词典: {n} 类"
                self.ai_manifest_label.configure(text=text, fg=GREEN)
            else:
                self.ai_manifest_label.configure(text=f"基准: {n} 类物料", fg=GREEN)
        else:
            self.ai_manifest_label.configure(text="基准: 未建立", fg=DIM)
        if hasattr(self, "ai_review_btn"):
            nr = len((self.ai_manifest or {}).get("review") or []) if self.ai_manifest else 0
            self.ai_review_btn.configure(text=f"待复核 {nr}",
                                         state="normal" if nr else "disabled")
        if hasattr(self, "ai_tracks_btn"):
            nt = len((self.ai_manifest or {}).get("tracks") or []) if self.ai_manifest else 0
            self.ai_tracks_btn.configure(text=f"轨迹 {nt}",
                                         state="normal" if nt else "disabled")

    def _persist_v2_result(self, res):
        """把 v2 结果落库：物料清单/别名 + v2_state JSON（含 track/词典/待复核）。"""
        pid = self._project_id()
        if not pid:
            return
        try:
            self.project_store.manifest_save(pid, {
                "names": list(res.get("names") or []),
                "desc": res.get("desc") or {},
                "meta": res.get("meta") or {},
                "aliases": res.get("aliases") or {},
                "keyframes": [],
            }, replace=True)
            self.project_store.set_app_state(f"v2_state_{pid}",
                                               json.dumps(res, ensure_ascii=False))
            try:
                self.project_store.set_app_state(f"v2_sig_{pid}", pipeline_signature_v2(self.llm_cfg))
            except Exception:
                pass
        except Exception as e:
            self.log(f"保存 v2 标注状态失败：{e}")

    def _project_keyframes(self, thr=None):
        """当前参与 AI 盘点的帧：独立图片全部参与；视频帧按「AI 看图间隔」自动取锚点帧，
        其余帧由本地跟踪补齐（不再有手动星标/智能关键帧）。"""
        return self._sample_ai_anchors(list(self.images))

    def _sample_ai_anchors(self, keys):
        """视频帧多时只让 AI 每隔 anchor_sec 秒（默认 0.25 秒）看 1 个锚点帧，其余帧由本地 ViT 跟踪补齐
        （token 只按锚点花，标注仍覆盖每一帧）；图片或少量帧保持全部参与。"""
        if not keys:
            return keys
        try:
            sec = float(self.llm_cfg.get("anchor_sec", 0.25) or 0.25)
        except Exception:
            sec = 0.25
        sec = max(0.05, min(10.0, sec))
        groups = {}
        for k in keys:
            groups.setdefault(str(Path(k).parent), []).append(k)
        picked = set()
        for parent, grp in groups.items():
            grp = sorted(grp)
            norm = parent.replace("\\", "/") + "/"
            if "/images/video/" not in norm or len(grp) <= 60:
                picked.update(grp)
                continue
            try:
                fps = float(self.project_store.get_app_state(
                    f"video_fps_{Path(parent).name}") or 0)
            except Exception:
                fps = 0.0
            stride = max(1, int(round((fps if fps > 0 else 25.0) * sec)))
            anchors = grp[::stride]
            if anchors and anchors[-1] != grp[-1]:
                anchors.append(grp[-1])
            picked.update(anchors)
        return [k for k in keys if k in picked]

    def _build_manifest_worker(self):
        """阶段A：关键帧盘点生成场景基准清单（核心逻辑在 ltcore.llm，本方法只负责落库与日志转发）。"""
        thr = self.llm_cfg.get("keyframe_thr")
        manifest = build_manifest(
            self.llm_cfg, self.images, self.project_root, thr=thr,
            display_name=lambda k: self._img_display_name(k),
            on_log=lambda m: self.q.put(("ai_log", m)),
            keyframes=self._project_keyframes(thr),
            cache=self.project_store)
        pid = self._project_id()
        if pid:
            sig = prompt_signature(self.llm_cfg)
            sig_key = f"manifest_sig_{pid}"
            try:
                old_sig = self.project_store.get_app_state(sig_key)
                had_manifest = self.project_store.manifest_get(pid) is not None
            except Exception:
                old_sig, had_manifest = None, False
            # 盘点/归并提示词升级或基准版本变化：旧基准已不可信，整体替换旧物料清单
            replace = bool(had_manifest and old_sig != sig)
            if replace:
                self.q.put(("ai_log", "盘点提示词/基准版本已更新：用新盘点结果整体替换旧物料清单"))
            self.project_store.manifest_save(pid, manifest, replace=replace)
            try:
                self.project_store.set_app_state(sig_key, sig)
            except Exception:
                pass
            frames = manifest.get("frames") or {}
            try:
                self.project_store.set_app_state(
                    f"auto_labels_{pid}",
                    json.dumps({"sig": sig, "keyframes": manifest.get("keyframes") or [],
                                "frames": frames,
                                "refill": manifest.get("refill") or []}, ensure_ascii=False))
            except Exception:
                pass
            merged = self.project_store.manifest_get(pid)
            if merged:
                merged["frames"] = frames
                merged["refill"] = manifest.get("refill") or []
                return merged
        return manifest

    def _sync_auto_add_chk(self):
        """刷新「自动新增物料」开关按钮的文字与配色。"""
        btn = getattr(self, "ai_auto_add_chk", None)
        var = getattr(self, "ai_auto_add_var", None)
        if btn is None or var is None:
            return
        on = bool(var.get())
        try:
            btn.configure(text="● 已开启" if on else "○ 已关闭",
                          bg=GREEN_DIM if on else FIELD,
                          fg=GREEN if on else DIM,
                          activebackground=GREEN_DIM if on else FIELD)
        except tk.TclError:
            pass

    def _toggle_auto_add(self):
        """点击开关：翻转状态并保存（任务进行中不允许切换）。"""
        if self._ai_busy:
            self.log("AI 任务进行中，稍后再切换「自动新增物料」")
            return
        self.ai_auto_add_var.set(not bool(self.ai_auto_add_var.get()))
        self._sync_auto_add_chk()
        self._on_auto_add_toggled()

    def _on_auto_add_toggled(self):
        enabled = bool(self.ai_auto_add_var.get())
        if self._ai_busy:
            self.ai_auto_add_var.set(not enabled)
            self._sync_auto_add_chk()
            self.log("AI 任务进行中，稍后再切换「自动新增物料」")
            return
        try:
            self.llm_store.set_auto_add(enabled)
            self.llm_cfg["auto_add"] = enabled
        except Exception as e:
            self.log(f"保存「自动新增物料」开关失败：{e}")
        self._sync_auto_add_chk()
        if enabled:
            if self.ai_flow_v2:
                self.log("自动新增物料：开（下次 AI 标注按新流程建立/扩展词典）")
                if not self.images:
                    self.log("尚未导入图片：导入后执行 AI 标注会建立词典")
                elif not self.llm_cfg.get("api_key"):
                    self.log("尚未配置 API Key：请先在「接口设置」中填写")
                self._set_ai_ui()
                return
            self.log("自动新增物料：开（盘点识别物料，可新增类别；视频按「AI 看图间隔」取锚点帧，其余帧本地跟踪补全）")
            if not self.images:
                self.log("尚未导入图片：导入后执行 AI 标注时会自动盘点识别物料")
            elif not self.llm_cfg.get("api_key"):
                self.log("尚未配置 API Key：请先在「接口设置」中填写，配置后再勾选或执行 AI 标注")
            else:
                self.log("勾选即刷新基准：开始盘点识别物料…")
                if self._start_manifest_build():
                    return  # _start_manifest_build 内已刷新按钮状态
        else:
            self.log("自动新增物料：关（按现有词典/物料清单标注，不新增类别）")
        self._set_ai_ui()

    def _start_manifest_build(self):
        """盘点识别物料：由「自动新增物料」开关勾选时触发，或标注前基准缺失/过期时自动调用。"""
        if self._ai_busy or not self.images:
            return False
        if not self.llm_cfg.get("api_key"):
            self.log("尚未配置 API Key，无法盘点识别物料")
            return False
        self._ai_busy = True
        self._ai_mode = "manifest"
        self._set_ai_ui()

        def worker():
            try:
                man = self._build_manifest_worker()
                self.q.put(("ai_manifest", man))
            except Exception as e:
                self.q.put(("ai_log", "基准建立失败：" + str(e)))
                self.q.put(("ai_manifest", None))

        threading.Thread(target=worker, daemon=True).start()
        return True

    def _manifest_stale(self, manifest):
        """基准是否缺失或已过期（盘点/归并提示词版本变化，或当前关键帧集合与基准记录不一致）。"""
        if not self.images:
            return False
        if not manifest or not manifest.get("names"):
            return True
        if manifest.get("v2"):
            return False
        if not isinstance(manifest.get("frames"), dict):
            return True  # 旧版基准没有逐帧标注结果，重算一次（命中缓存时很快）
        pid = self._project_id()
        if pid:
            try:
                sig_now = prompt_signature(self.llm_cfg)
                if self.project_store.get_app_state(f"manifest_sig_{pid}") != sig_now:
                    return True
            except Exception:
                pass
        try:
            thr = self.llm_cfg.get("keyframe_thr")
            keys = self._project_keyframes(thr)
            now = [self._img_display_name(k) for k in keys]
        except Exception:
            return False
        return now != list(manifest.get("keyframes", []))

    def _ai_boxes_for(self, img_path, manifest=None):
        """单图检测（核心逻辑在 ltcore.llm.detect_boxes）。"""
        return detect_boxes(self.llm_cfg, img_path, list(self.classes), manifest)

    def _apply_ai_boxes(self, named):
        """把 (类别名, x, y, w, h) 转成 YOLO 索引框。
        勾选「自动新增物料」时新类别自动加入类别表并保存；未勾选时只保留现有物料。"""
        auto_add = bool(self.ai_auto_add_var.get())
        if not auto_add:
            named = [t for t in named if t[0] in self.classes]
        added = []
        for name, *_ in named:
            if name and name not in self.classes:
                self.classes.append(name)
                self.material_descs.setdefault(name, "")
                self.material_metas.setdefault(name, {})
                self.counts.append(0)
                added.append(name)
        if added:
            self._refresh_classes()
            self._refresh_status()
            if self.dataset_root is not None:
                try:
                    self.save_classes(silent=True)
                except OSError:
                    pass
        boxes = [[self.classes.index(name), x, y, w, h] for name, x, y, w, h in named]
        return boxes, added

    def ai_annotate_current(self):
        if self._ai_busy:
            self.log("AI 标注正在进行中，请稍候")
            return
        if self.cur < 0:
            messagebox.showwarning("无法标注", "请先加载图片。", parent=self.root)
            return
        if not self.llm_cfg.get("api_key"):
            self.open_ai_settings()
            return
        if self.ai_flow_v2:
            self._ai_annotate_current_v2()
            return
        auto_add = bool(self.ai_auto_add_var.get())
        if auto_add:
            manifest = self.ai_manifest
        else:
            if not self.classes:
                messagebox.showwarning(
                    "无法标注",
                    "当前未勾选「自动新增物料」，请先添加或导入物料清单，"
                    "或勾选后由大模型自动新增物料。", parent=self.root)
                return
            manifest = {"names": list(self.classes),
                        "desc": dict(self.material_descs),
                        "meta": {k: dict(v) for k, v in self.material_metas.items() if v},
                        "aliases": {}, "keyframes": []}
        self._ai_busy = True
        self._ai_mode = "single"
        self._set_ai_ui()
        p = self.images[self.cur]
        mode_txt = "自动新增物料" if auto_add else f"按现有物料清单（{len(self.classes)} 类）"
        self.log(f"AI 标注中：{p.name}（模式：{mode_txt}，模型 {self.llm_cfg['model']}）…")

        def worker():
            t0 = time.time()
            try:
                local_manifest = manifest
                # 过期判断放后台线程，避免主线程读图卡顿
                if auto_add and self._manifest_stale(manifest):
                    self.q.put(("ai_log", "场景基准缺失或已过期，先盘点识别物料…"))
                    try:
                        local_manifest = self._build_manifest_worker()
                        self.q.put(("ai_manifest", local_manifest))
                    except Exception as e:
                        self.q.put(("ai_log", "基准建立失败，改用自由命名：" + str(e)))
                        local_manifest = None
                if auto_add and local_manifest:
                    # 边认边标：盘点阶段已为这帧生成过标注框，直接采用，不再调接口
                    pre = manifest_frame_boxes(local_manifest, self._img_display_name(p))
                    if pre is not None:
                        self.q.put(("ai_one", (p, pre, "", -1.0)))
                        return
                boxes = self._ai_boxes_for(p, local_manifest)
                self.q.put(("ai_one", (p, boxes, "", time.time() - t0)))
            except Exception as e:
                self.q.put(("ai_one", (p, None, str(e), time.time() - t0)))

        threading.Thread(target=worker, daemon=True).start()

    def _ai_annotate_current_v2(self):
        """标注当前图 · v2：单帧也走 单次找框 → 候选/词典 → 逐轨迹定类。"""
        auto_add = bool(self.ai_auto_add_var.get())
        if not auto_add and not self.classes:
            messagebox.showwarning(
                "无法标注",
                "当前未勾选「自动新增物料」，请先添加或导入物料清单，"
                "或勾选后由大模型自动新增物料。", parent=self.root)
            return
        self._ai_busy = True
        self._ai_mode = "single"
        self._set_ai_ui()
        p = self.images[self.cur]
        root = self.project_root
        disp = lambda q: img_display_name(q, root)
        class_snapshot = list(self.classes)
        desc_snapshot = dict(self.material_descs)
        meta_snapshot = {k: dict(v) for k, v in self.material_metas.items() if v}
        pid = self._project_id()
        kinds_snapshot = self.project_store.kind_vocab(pid) if pid else None
        mode_txt = "自动新增物料" if auto_add else f"按现有物料清单（{len(self.classes)} 类）"
        self.log(f"AI 标注中（v2）：{p.name}（模式：{mode_txt}，模型 {self.llm_cfg['model']}）…")

        def worker():
            t0 = time.time()
            try:
                res = annotate_v2(self.llm_cfg, [p], root, display_name=disp,
                                  existing_classes=class_snapshot,
                                  existing_desc=desc_snapshot,
                                  existing_meta=meta_snapshot,
                                  auto_add=auto_add, workers=self.ai_workers,
                                  cancel=self._ai_cancel,
                                  on_log=lambda m: self.q.put(("ai_log", m)),
                                  cache=self.project_store, pid=pid, kinds=kinds_snapshot)
                self.q.put(("ai_manifest", res))
                rel = disp(p)
                named = [tuple(b) for b in (res.get("frames") or {}).get(rel, [])]
                self.q.put(("ai_one", (p, named, "", time.time() - t0)))
            except Exception as e:
                self.q.put(("ai_one", (p, None, str(e), time.time() - t0)))
        threading.Thread(target=worker, daemon=True).start()

    def _ai_batch_click(self):
        if self._ai_busy:
            if self._ai_mode == "batch":
                self._ai_cancel.set()
                self.log("已请求停止 AI 批量标注…")
            return
        if not self.images:
            messagebox.showwarning("无法标注", "请先导入图片或打开项目。", parent=self.root)
            return
        if not self.llm_cfg.get("api_key"):
            self.open_ai_settings()
            return
        if self.ai_flow_v2:
            self._ai_batch_click_v2()
            return
        auto_add = bool(self.ai_auto_add_var.get())
        if not auto_add and not self.classes:
            messagebox.showwarning(
                "无法标注",
                "当前未勾选「自动新增物料」，且现有物料清单为空。\n"
                "请先添加/导入物料清单，或勾选「自动新增物料」后重试。", parent=self.root)
            return
        targets = []
        for p in self.images:
            lp = self._label_path(p)
            if not (lp.exists() and lp.read_text("utf-8").strip()):
                targets.append(p)
        if not targets:
            self.log("所有图片都已标注，没有需要批量标注的图片")
            return
        if auto_add:
            mode_desc = "盘点建立/刷新场景基准清单（未过期自动复用），可自动新增物料"
        else:
            mode_desc = (f"直接按现有物料清单（{len(self.classes)} 类）标注，"
                         "不盘点、不新增物料")
        if not messagebox.askyesno(
                "批量 AI 标注",
                f"将对 {len(targets)} 张未标注图片以 {self.ai_workers} 并发调用 "
                f"{self.llm_cfg['model']} 自动标注，\n{mode_desc}；"
                "期间可点「停止批量标注」中断。是否继续？",
                parent=self.root):
            return
        self._ai_busy = True
        self._ai_mode = "batch"
        self._ai_cancel.clear()
        # 幻灯片进度计数 & 清空上一轮未播完的队列
        self._stop_slides()
        self._batch_done_n = 0
        self._batch_total = len(targets)
        self._set_ai_ui()
        mode_tag = "自动新增物料" if auto_add else f"现有清单（{len(self.classes)} 类）"
        self.log(f"开始 AI 批量标注：共 {len(targets)} 张未标注图片，{self.ai_workers} 并发"
                 f"（模型 {self.llm_cfg['model']}，模式：{mode_tag}）")

        classes_snapshot = list(self.classes)
        initial_manifest = (self.ai_manifest if auto_add
                            else {"names": list(self.classes),
                                  "desc": dict(self.material_descs),
                                  "meta": {k: dict(v) for k, v in self.material_metas.items()
                                           if v},
                                  "aliases": {}, "keyframes": []})

        def worker():
            manifest = initial_manifest
            try:
                # 过期判断放后台线程，避免主线程读图卡顿
                if auto_add and self._manifest_stale(manifest):
                    self.q.put(("ai_log", "场景基准缺失或已过期，先盘点识别物料…"))
                    try:
                        manifest = self._build_manifest_worker()
                        self.q.put(("ai_manifest", manifest))
                    except Exception as e:
                        self.q.put(("ai_log", "基准建立失败，改用自由命名：" + str(e)))
                        manifest = None
                direct_done, rest = 0, list(targets)
                if auto_add and manifest:
                    # 边认边标：盘点阶段已有结果的帧直接落盘；定位漏掉的帧走闭集检测补标
                    direct = []
                    rest = []
                    for p in targets:
                        fb = manifest_frame_boxes(manifest, self._img_display_name(p))
                        if fb is not None:
                            direct.append((p, fb))
                        else:
                            rest.append(p)
                    if direct:
                        self.q.put(("ai_log", f"边认边标：{len(direct)} 张直接采用盘点结果，"
                                              f"{len(rest)} 张补标"))
                        for p, fb in direct:
                            if self._ai_cancel.is_set():
                                break
                            self.q.put(("ai_save", (p, fb, -1.0)))
                            direct_done += 1
                if self._ai_cancel.is_set():
                    s_ok, s_tot, s_can, s_time = 0, len(rest), True, 0.0
                else:
                    s_ok, s_tot, s_can, s_time = annotate_batch(
                        self.llm_cfg, rest, classes_snapshot, manifest, self.ai_workers,
                        cancel=self._ai_cancel,
                        on_saved=lambda p, boxes, dt: self.q.put(("ai_save", (p, boxes, dt))),
                        on_error=lambda p, err, dt: self.q.put(
                            ("ai_log", f"AI 标注失败 {p.name}（耗时 {dt:.1f} 秒）：{err}")))
                summary = (s_ok + direct_done, len(targets), s_can, s_time)
            except Exception as e:
                # 兜底：异常也必须发 done，否则 _ai_busy 不复位、按钮永久置灰
                self.q.put(("ai_log", f"批量标注异常中断：{e}"))
                summary = (0, len(targets), True, 0.0)
            self.q.put(("ai_batch_done", summary))

        threading.Thread(target=worker, daemon=True).start()

    def _ai_batch_click_v2(self):
        """批量未标注 · 新流程（单次全帧找框+属性初判+切图 → 短轨 → 词典 → 逐轨迹定类）。"""
        auto_add = bool(self.ai_auto_add_var.get())
        if not auto_add and not self.classes:
            messagebox.showwarning(
                "无法标注",
                "当前未勾选「自动新增物料」，且现有物料清单为空。\n"
                "请先添加/导入物料清单，或勾选「自动新增物料」后重试。", parent=self.root)
            return
        targets = []
        for p in self.images:
            lp = self._label_path(p)
            if not (lp.exists() and lp.read_text("utf-8").strip()):
                targets.append(p)
        if not targets:
            self.log("所有图片都已标注，没有需要批量标注的图片")
            return
        if auto_add:
            mode_desc = "新流程：全帧找框 → 轨迹一致性 → 词典 → 逐轨迹定类（自动扩展词典）"
        else:
            mode_desc = f"新流程：按现有词典（{len(self.classes)} 类）定类，不新增类别"
        if not messagebox.askyesno(
                "批量 AI 标注（新流程）",
                f"将对 {len(targets)} 张未标注图片用新流程自动标注"
                f"（{self.llm_cfg['model']}，{self.ai_workers} 并发）。\n{mode_desc}。\n"
                "新流程会读取全部图片做前后帧上下文，但只写入上述未标注图片；"
                "期间可点「停止批量标注」中断。是否继续？",
                parent=self.root):
            return
        self._ai_busy = True
        self._ai_mode = "batch"
        self._ai_cancel.clear()
        self._stop_slides()
        self._batch_done_n = 0
        self._batch_total = len(targets)
        self._set_ai_ui()
        self.log(f"开始 AI 批量标注 v2：{len(targets)} 张未标注图片，全帧上下文 {len(self.images)} 张，"
                 f"{self.ai_workers} 并发（模型 {self.llm_cfg['model']}）")
        images_snapshot = list(self.images)
        root = self.project_root
        disp = lambda q: img_display_name(q, root)
        classes_snapshot = list(self.classes)
        desc_snapshot = dict(self.material_descs)
        meta_snapshot = {k: dict(v) for k, v in self.material_metas.items() if v}
        pid = self._project_id()
        kinds_snapshot = self.project_store.kind_vocab(pid) if pid else None
        workers = self.ai_workers
        progress = {}

        def worker():
            t0 = time.time()
            try:
                res = annotate_v2(self.llm_cfg, images_snapshot, root, display_name=disp,
                                  existing_classes=classes_snapshot,
                                  existing_desc=desc_snapshot,
                                  existing_meta=meta_snapshot,
                                  auto_add=auto_add, workers=workers,
                                  cancel=self._ai_cancel,
                                  on_log=lambda m: self.q.put(("ai_log", m)),
                                  cache=self.project_store, pid=pid, progress=progress,
                                  kinds=kinds_snapshot)
                self.q.put(("ai_v2_result", (res, list(targets), time.time() - t0)))
            except Exception as e:
                elapsed = time.time() - t0
                cancelled = self._ai_cancel.is_set()
                # 记下中断时的阶段/进度；跑过的找框与重认结果在项目缓存里，重新点击可接着复用。
                saved_progress = dict(progress or {})
                saved_progress.update({"finished": False, "cancelled": bool(cancelled),
                                       "updated": time.time()})
                try:
                    self.project_store.set_app_state("v2_progress_" + str(pid),
                                                     json.dumps(saved_progress, ensure_ascii=False))
                except Exception:
                    pass
                stage_text = ""
                if progress:
                    stage_text = "中断时进度：%s %s/%s。已保存进度；重新点击「批量标注」会复用已完成的找框/重认结果继续。" % (
                        progress.get("label") or progress.get("stage") or "",
                        progress.get("done", "?"), progress.get("total", "?"))
                    if progress.get("detail"):
                        stage_text += " " + str(progress.get("detail"))
                if cancelled:
                    self.q.put(("ai_log", "已停止 AI 批量标注（原标注未变）。" + stage_text))
                else:
                    self.q.put(("ai_log", "批量标注异常中断：" + str(e) + (("；" + stage_text) if stage_text else "")))
                self.q.put(("ai_batch_done", (0, len(targets), cancelled, elapsed)))
        threading.Thread(target=worker, daemon=True).start()

    def _apply_v2_batch_result(self, res, targets, elapsed):
        """把 v2 批量结果同步到 UI 并写入 targets 的 YOLO 标签。"""
        self.ai_manifest = res
        self._refresh_manifest_label()
        new_names = [n for n in (res.get("names") or []) if n]
        descs = res.get("desc") or {}
        metas = res.get("meta") or {}
        self.classes = list(new_names)
        self.material_descs = {n: (descs.get(n, "") or "") for n in new_names}
        self.material_metas = {n: dict(metas.get(n) or {}) for n in new_names if metas.get(n)}
        self.sel_class = 0 if new_names else -1
        self._persist_v2_result(res)
        if self.dataset_root is not None:
            try:
                self.save_classes(silent=True)
            except Exception:
                pass
        idx = {n: i for i, n in enumerate(self.classes)}
        frames = res.get("frames") or {}
        n_written = 0
        for p in targets:
            rel = self._img_display_name(p)
            raw = frames.get(rel) or []
            boxes = []
            for item in raw:
                if not isinstance(item, (list, tuple)) or len(item) != 5:
                    continue
                nm = str(item[0])
                if nm not in idx:
                    continue
                try:
                    x, y, w, h = [float(v) for v in item[1:]]
                except Exception:
                    continue
                boxes.append([idx[nm], x, y, w, h])
            write_label_file(self._label_path(p), boxes)
            self._set_label_cache(p, boxes)
            n_written += 1
        self._refresh_counts()
        self._refresh_classes()
        self._refresh_list()
        self._refresh_status()
        st = res.get("stats") or {}
        self.log("新流程完成：写入 %d 张未标注图片（找框 %s 帧，轨迹 %s 条，"
                 "缺口补回 %s 框，词典 %s 类，待复核 %s 条）" % (
                     n_written, st.get("detect_calls", "-"), st.get("tracks", "-"),
                     st.get("gap_filled", 0),
                     st.get("classes", len(new_names)), st.get("review", 0)))
        for r in (res.get("review") or [])[:10]:
            reasons = "、".join(str(x) for x in (r.get("reasons") or []))
            self.log("待复核 track %s：%s" % (r.get("track_id"), reasons))
        if 0 <= self.cur < len(self.images) and self.images[self.cur] in targets:
            self.dirty = False
            self.load_image(self.cur)
        return n_written

    # ---- 人工抽检：只处理低置信 / 未定类 / 本体校验 / 找框失败样本 ----
    def _review_frame_map(self):
        return {self._img_display_name(p): p for p in self.images}

    def _review_crop_photo(self, fmap, rel, box, height=150, max_width=640):
        """按相对帧名 + 归一化框裁出缩略图（深色背景居中，限宽防撑破布局）。失败返回 None。"""
        p = fmap.get(rel)
        if p is None or not box:
            return None
        try:
            with Image.open(p) as src:
                im = src.convert("RGB")
            crop = _crop_rect(im, _padded_rect(box, 0.05))
            w, h = crop.size
            scale = min(height / max(1, h), max_width / max(1, w))
            nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
            crop = crop.resize((nw, nh), Image.LANCZOS)
            canvas = Image.new("RGB", (max(nw, 120), height), (24, 28, 34))
            canvas.paste(crop, ((canvas.width - nw) // 2, (height - nh) // 2))
            return ImageTk.PhotoImage(canvas)
        except Exception:
            return None

    def _rebuild_frame_boxes(self, res, rel):
        """从 tracks 重建某帧的全部框 [类名,x,y,w,h]（合并/改类后保持一致）。"""
        out = []
        for tr in res.get("tracks") or []:
            cls = tr.get("class")
            if not cls:
                continue
            for m in tr.get("members") or []:
                if m.get("frame") == rel:
                    out.append([cls] + list(m.get("box") or []))
        return out

    def _rewrite_review_labels(self, res, rels):
        """把受影响帧的标签按当前 tracks 重写落盘（只动这些帧，不碰其它手工标注）。"""
        fmap = self._review_frame_map()
        idx = {n: i for i, n in enumerate(self.classes)}
        for rel in rels:
            p = fmap.get(rel)
            if p is None:
                continue
            boxes = []
            for item in self._rebuild_frame_boxes(res, rel):
                if len(item) != 5 or item[0] not in idx:
                    continue
                boxes.append([idx[item[0]]] + [float(v) for v in item[1:]])
            res.setdefault("frames", {})[rel] = self._rebuild_frame_boxes(res, rel)
            write_label_file(self._label_path(p), boxes)
            self._set_label_cache(p, boxes)

    def _record_human_decision(self, res, item, decision, cls=None):
        fb = res.setdefault("feedback", {})
        fb.setdefault("human_decisions", []).append(
            {"track_id": item.get("track_id"), "decision": decision,
             "class": cls, "ts": time.time()})

    def _apply_review_decision(self, res, item, decision, cls=None):
        """应用一条人工判定：assign=定类 / ignore=忽略。
        返回受影响的帧相对名集合（用于重写标签）。"""
        tracks = {tr.get("track_id"): tr for tr in res.get("tracks") or []}
        affected = set()
        tid = item.get("track_id")
        if decision == "assign":
            tr = tracks.get(tid)
            if tr is not None and cls:
                tr["class"] = cls
                tr["review"] = []
                for m in tr.get("members") or []:
                    affected.add(m.get("frame"))
        # ignore：不改框，仅消除复核标记
        if decision == "ignore":
            tr = tracks.get(tid)
            if tr is not None:
                tr["review"] = []
        # 从 review 列表移除该条
        rv = res.get("review") or []
        res["review"] = [r for r in rv if r is not item]
        self._record_human_decision(res, item, decision, cls)
        return affected

    def open_ai_review(self):
        res = self.ai_manifest
        if not res or not res.get("review"):
            messagebox.showinfo("人工抽检", "当前没有待复核样本。", parent=self.root)
            return
        px = self._px
        win = tk.Toplevel(self.root)
        win.title("人工抽检 · 低置信与未定类复核")
        win.configure(bg=PANEL)
        win.transient(self.root)
        win.geometry(f"{px(720)}x{px(560)}")
        tk.Label(win, text="人工抽检（只处理低置信 / 未定类 / 本体校验 / 找框失败）",
                 bg=PANEL, fg=TEXT, font=FONT_H).pack(anchor="w", padx=px(14), pady=(px(12), px(2)))
        tk.Label(win, text="「定类为」把该轨迹归入所选物料并重写受影响帧；「忽略」仅消除复核标记。",
                 bg=PANEL, fg=DIM, font=FONT_S, wraplength=px(680), justify="left").pack(
            anchor="w", padx=px(14))
        body = tk.Frame(win, bg=PANEL)
        body.pack(fill="both", expand=True, padx=px(14), pady=px(8))
        canvas = tk.Canvas(body, bg=PANEL, highlightthickness=0)
        sb = ttk.Scrollbar(body, style="Slim.Vertical.TScrollbar", command=canvas.yview)
        inner = tk.Frame(canvas, bg=PANEL)
        inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        win_id = canvas.create_window((0, 0), window=inner, anchor="nw")
        # 内容宽度锁定为画布宽：宽裁剪图不再把卡片撑出可视区（否则右侧被裁且无横向滚动）
        canvas.bind("<Configure>", lambda e: (canvas.itemconfigure(win_id, width=e.width),
                                              canvas.configure(scrollregion=canvas.bbox("all"))))
        canvas.configure(yscrollcommand=sb.set)
        canvas.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        canvas.bind_all("<MouseWheel>", lambda e: canvas.yview_scroll(int(-e.delta / 120), "units"))
        self._review_photos = []
        fmap = self._review_frame_map()

        def crop_label(parent, rel, box):
            ph = self._review_crop_photo(fmap, rel, box)
            if ph is None:
                tk.Label(parent, text="（无视图）", bg=PANEL, fg=DIM, font=FONT_S).pack()
                return
            self._review_photos.append(ph)
            tk.Label(parent, image=ph, bg=PANEL).pack()

        def conclude(res_, item, decision, cls=None):
            affected = self._apply_review_decision(res_, item, decision, cls)
            if affected is None:
                return
            if affected:
                self._rewrite_review_labels(res_, affected)
            self._persist_v2_result(res_)
            self._refresh_counts()
            self._refresh_classes()
            self._refresh_list()
            self._refresh_status()
            self._refresh_manifest_label()
            render()

        def render():
            for w in inner.winfo_children():
                w.destroy()
            self._review_photos = []
            items = res.get("review") or []
            if not items:
                tk.Label(inner, text="全部复核完成 ✓", bg=PANEL, fg=GREEN,
                         font=FONT_B).pack(pady=px(20))
                return
            for item in items:
                card = tk.Frame(inner, bg=FIELD, highlightthickness=1,
                                highlightbackground=BORDER)
                card.pack(fill="x", pady=px(6))
                kind = item.get("kind")
                reasons = "、".join(str(x) for x in (item.get("reasons") or []))
                title = (f"物料 {item.get('name')} · 本体校验" if kind == "ontology"
                         else f"轨迹 {item.get('track_id')}")
                tk.Label(card, text=f"{title} · {reasons}",
                         bg=FIELD, fg=YELLOW, font=FONT_B, anchor="w",
                         wraplength=px(660), justify="left").pack(
                    fill="x", padx=px(10), pady=(px(8), px(4)))
                if kind == "ontology":
                    btns = tk.Frame(card, bg=FIELD)
                    btns.pack(fill="x", padx=px(10), pady=px(8))
                    self._btn(btns, "忽略", lambda it=item: conclude(res, it, "ignore"),
                              style="Small.TButton").pack(side="left")
                elif kind == "failed_frame":
                    tk.Label(card, text=f"帧 {item.get('frame')} 找框失败，需人工补标",
                             bg=FIELD, fg=DIM, font=FONT_S, anchor="w").pack(
                        fill="x", padx=px(10))
                    btns = tk.Frame(card, bg=FIELD)
                    btns.pack(fill="x", padx=px(10), pady=px(8))
                    def goto(it=item):
                        rel = it.get("frame")
                        for i, p in enumerate(self.images):
                            if self._img_display_name(p) == rel:
                                self.load_image(i)
                                win.destroy()
                                return
                    self._btn(btns, "去标注", goto, style="Small.TButton").pack(side="left")
                    self._btn(btns, "忽略", lambda it=item: conclude(res, it, "ignore"),
                              style="Small.TButton").pack(side="left", padx=(px(6), 0))
                else:
                    v = (item.get("views") or [{}])[0]
                    crop_label(card, v.get("frame"), v.get("box"))
                    btns = tk.Frame(card, bg=FIELD)
                    btns.pack(fill="x", padx=px(10), pady=px(8))
                    tk.Label(btns, text="定类为", bg=FIELD, fg=DIM, font=FONT_S).pack(side="left")
                    cvar = tk.StringVar(value=self.classes[0] if self.classes else "")
                    cb = ttk.Combobox(btns, textvariable=cvar, values=list(self.classes),
                                      width=18, state="readonly", font=FONT_S)
                    cb.pack(side="left", padx=px(6))
                    self._btn(btns, "确定", lambda it=item, cv=cvar: conclude(
                        res, it, "assign", cv.get()), green=True,
                        style="Small.TButton").pack(side="left")
                    self._btn(btns, "忽略", lambda it=item: conclude(res, it, "ignore"),
                              style="Small.TButton").pack(side="left", padx=(px(6), 0))
        render()
        win.bind("<Escape>", lambda e: win.destroy())
        win.bind("<Destroy>", lambda e: canvas.unbind_all("<MouseWheel>"))
        win.focus_set()

    def _show_kind_vocab_win(self, parent, on_change):
        """品类维护：项目品类词表增删改合并；在用物料按归一品类同步改归并持久化。"""
        px = self._px
        pid = self._project_id()
        if not pid:
            messagebox.showinfo("品类维护", "品类词表按项目隔离，请先打开项目。", parent=parent)
            return
        win = tk.Toplevel(parent)
        win.title("品类维护")
        win.configure(bg=PANEL)
        win.geometry(f"{px(420)}x{px(480)}")
        win.transient(parent)
        tk.Label(win, text="品类词表（物料列表按品类树形分组；删/改/合并时在用物料同步改归）",
                 bg=PANEL, fg=DIM, font=FONT_S, wraplength=px(380),
                 justify="left").pack(anchor="w", padx=px(10), pady=(px(10), px(6)))
        lb = tk.Listbox(win, selectmode="extended", bg=FIELD, fg=TEXT, font=FONT_S,
                        bd=0, highlightthickness=1, highlightbackground=BORDER,
                        selectbackground=GREEN_DIM, selectforeground=GREEN,
                        activestyle="none")
        lb.pack(fill="both", expand=True, padx=px(10))
        bar = tk.Frame(win, bg=PANEL)
        bar.pack(fill="x", padx=px(10), pady=px(10))

        def vocab():
            return self.project_store.kind_vocab(pid)

        def counts(words):
            cnt = {w: 0 for w in words}
            for n in self.classes:
                k = normalize_kind((self.material_metas.get(n) or {}).get("kind", ""),
                                   n, words)
                if k in cnt:
                    cnt[k] += 1
            return cnt

        def refresh():
            words = vocab()
            cnt = counts(words)
            lb.delete(0, "end")
            for w in words:
                lb.insert("end", f"{w}（{cnt.get(w, 0)} 类）")
            on_change()

        def selected():
            words = vocab()
            return [words[i] for i in lb.curselection()]

        def ask(title, prompt, initial=""):
            dlg = tk.Toplevel(win)
            dlg.title(title)
            dlg.configure(bg=PANEL)
            dlg.transient(win)
            dlg.resizable(False, False)
            tk.Label(dlg, text=prompt, bg=PANEL, fg=TEXT, font=FONT_S,
                     wraplength=px(320), justify="left").pack(
                anchor="w", padx=px(16), pady=(px(12), px(6)))
            var = tk.StringVar(value=initial)
            e = tk.Entry(dlg, textvariable=var, width=24, bg=FIELD, fg=TEXT,
                         insertbackground=TEXT, bd=0, relief="flat", highlightthickness=1,
                         highlightbackground=BORDER, highlightcolor=GREEN, font=FONT_S)
            e.pack(fill="x", padx=px(16), ipady=px(4))
            row = tk.Frame(dlg, bg=PANEL)
            row.pack(fill="x", padx=px(16), pady=px(12))
            res = {"v": None}

            def ok():
                res["v"] = var.get().strip()
                dlg.destroy()
            self._btn(row, "确定", ok, green=True).pack(side="right")
            self._btn(row, "取消", dlg.destroy).pack(side="right", padx=(0, px(8)))
            e.bind("<Return>", lambda ev: ok())
            dlg.bind("<Escape>", lambda ev: dlg.destroy())
            dlg.grab_set()
            e.focus_set()
            win.wait_window(dlg)
            return res["v"] or None

        def reassign(mapping, old_words):
            changed = False
            for n in self.classes:
                meta = self.material_metas.setdefault(n, {})
                k = normalize_kind(meta.get("kind", ""), n, old_words)
                if k in mapping and meta.get("kind") != mapping[k]:
                    meta["kind"] = mapping[k]
                    changed = True
            if changed:
                self.save_classes(silent=True)

        def check_len(w):
            if not 2 <= len(w) <= 4:
                messagebox.showwarning("品类维护", "品类词须为 2~4 字。", parent=win)
                return False
            return True

        def add():
            w = ask("新增品类", "品类词（2~4 字通用上位词）：")
            if not w or not check_len(w):
                return
            if self.project_store.kind_vocab_add(pid, w):
                self.log(f"品类词表新增：{w}")
                refresh()

        def rename():
            sel = selected()
            if len(sel) != 1:
                messagebox.showinfo("改名", "请选中一个品类词。", parent=win)
                return
            old = sel[0]
            if old == "其他":
                messagebox.showinfo("改名", "「其他」是兜底桶，不能改名。", parent=win)
                return
            new = ask("品类改名", f"「{old}」改名为：", old)
            if not new or new == old or not check_len(new):
                return
            old_words = vocab()
            if self.project_store.kind_vocab_rename(pid, old, new):
                reassign({old: new}, old_words)
                self.log(f"品类改名：{old} → {new}")
                refresh()

        def remove():
            sel = selected()
            if "其他" in sel:
                messagebox.showinfo("删除", "「其他」是兜底桶不能删除，其余选中词将删除。",
                                    parent=win)
                sel = [w for w in sel if w != "其他"]
            if not sel:
                return
            n_used = sum(counts(vocab()).get(w, 0) for w in sel)
            msg = f"删除品类词：{'、'.join(sel)}？"
            if n_used:
                msg += f"\n{n_used} 个在用物料将改归「其他」。"
            if not messagebox.askyesno("删除品类", msg, parent=win):
                return
            old_words = vocab()
            for w in sel:
                self.project_store.kind_vocab_remove(pid, w)
            reassign({w: "其他" for w in sel}, old_words)
            self.log(f"品类词表删除：{'、'.join(sel)}")
            refresh()

        def merge():
            sel = selected()
            if not sel:
                messagebox.showinfo("合并", "请选中要合并的品类词（可多选）。", parent=win)
                return
            target = ask("合并品类", f"将「{'、'.join(sel)}」合并到哪个品类词？", sel[0])
            if not target or not check_len(target):
                return
            old_words = vocab()
            if self.project_store.kind_vocab_merge(pid, sel, target):
                reassign({w: target for w in sel if w != target}, old_words)
                self.log(f"品类合并：{'、'.join(sel)} → {target}")
                refresh()

        for txt, fn in (("新增", add), ("改名", rename), ("删除", remove), ("合并", merge)):
            self._btn(bar, txt, fn, style="Small.TButton").pack(side="left", padx=(0, px(6)))
        refresh()
        win.bind("<Escape>", lambda e: win.destroy())

    def _show_tracks_win(self):
        """轨迹浏览：全部短轨列表（类/框数/帧范围/复核），选中看最佳视角与成员裁剪，
        双击或「跳到首帧并高亮」定位到对应帧并在画布高亮该轨迹成员框。"""
        px = self._px
        tracks = (self.ai_manifest or {}).get("tracks") or []
        if not tracks:
            messagebox.showinfo("轨迹", "暂无轨迹数据，先跑一次 AI 批量标注。", parent=self.root)
            return
        by_id = {str(tr.get("track_id")): tr for tr in tracks}
        fmap = self._review_frame_map()
        win = tk.Toplevel(self.root)
        win.title("轨迹浏览")
        win.configure(bg=PANEL)
        win.geometry(f"{px(900)}x{px(560)}")
        top = tk.Frame(win, bg=PANEL)
        top.pack(fill="x", padx=px(10), pady=(px(10), px(4)))
        tk.Label(top, text="筛选", bg=PANEL, fg=DIM, font=FONT_S).pack(side="left")
        fvar = tk.StringVar(value="全部")
        cb = ttk.Combobox(top, textvariable=fvar, state="readonly", width=18,
                          values=["全部", "待复核"] + list(self.classes), font=FONT_S)
        cb.pack(side="left", padx=px(6))
        cnt_var = tk.StringVar()
        tk.Label(top, textvariable=cnt_var, bg=PANEL, fg=DIM, font=FONT_S).pack(
            side="left", padx=px(8))
        tk.Label(top, text="双击行：跳到首帧并高亮成员框", bg=PANEL, fg=DIM,
                 font=FONT_S).pack(side="right")
        body = tk.Frame(win, bg=PANEL)
        body.pack(fill="both", expand=True, padx=px(10), pady=px(6))
        left = tk.Frame(body, bg=PANEL)
        left.pack(side="left", fill="both", expand=True)
        st = ttk.Style(win)
        st.configure("Tracks.Treeview", background=FIELD, foreground=TEXT,
                     fieldbackground=FIELD, font=FONT_S, rowheight=px(22))
        st.map("Tracks.Treeview", background=[("selected", GREEN_DIM)],
               foreground=[("selected", GREEN)])
        tree = ttk.Treeview(left, columns=("cls", "n", "span", "rev"), show="headings",
                            selectmode="browse", style="Tracks.Treeview")
        for c, t, w in (("cls", "类", 130), ("n", "框数", 50),
                        ("span", "帧范围", 180), ("rev", "复核", 150)):
            tree.heading(c, text=t)
            tree.column(c, width=px(w), anchor="w")
        tsb = ttk.Scrollbar(left, orient="vertical", command=tree.yview,
                            style="Slim.Vertical.TScrollbar")
        tree.configure(yscrollcommand=tsb.set)
        tsb.pack(side="right", fill="y")
        tree.pack(side="left", fill="both", expand=True)
        right = tk.Frame(body, bg=PANEL, width=px(360))
        right.pack(side="right", fill="both", padx=(px(10), 0))
        right.pack_propagate(False)
        info_var = tk.StringVar(value="选中一条轨迹")
        tk.Label(right, textvariable=info_var, bg=PANEL, fg=TEXT, font=FONT_S,
                 wraplength=px(340), justify="left").pack(anchor="w")
        preview = tk.Label(right, bg=FIELD, fg=DIM, font=FONT_S, text="（无视图）")
        preview.pack(fill="x", pady=px(6))
        tk.Label(right, text="成员裁剪（点击跳帧）", bg=PANEL, fg=DIM,
                 font=FONT_S).pack(anchor="w")
        strip = tk.Frame(right, bg=PANEL)
        strip.pack(fill="both", expand=True)
        btns = tk.Frame(right, bg=PANEL)
        btns.pack(fill="x", pady=px(8))
        self._track_photos = []

        def jump(rel, tr):
            for i, p in enumerate(self.images):
                if self._img_display_name(p) == rel:
                    self.load_image(i)
                    self.track_hl = [list(m["box"]) for m in tr.get("members") or []
                                     if m.get("frame") == rel]
                    self._redraw()
                    return

        def show(tr):
            self._track_photos = []
            for w in strip.winfo_children():
                w.destroy()
            members = tr.get("members") or []
            rev = "、".join(tr.get("review") or []) or "无"
            info_var.set(f"轨迹 {tr.get('track_id')} · {tr.get('class') or '未定类'}"
                         f" · {len(members)} 框\n复核：{rev}")
            v = (tr.get("views") or [{}])[0]
            ph = self._review_crop_photo(fmap, v.get("frame"), v.get("box"), height=px(140))
            if ph is None:
                preview.configure(image="", text="（无视图）")
            else:
                self._track_photos.append(ph)
                preview.configure(image=ph, text="")
            for i, m in enumerate(members[:12]):
                mph = self._review_crop_photo(fmap, m.get("frame"), m.get("box"), height=px(64))
                if mph is None:
                    continue
                self._track_photos.append(mph)
                b = tk.Button(strip, image=mph, bg=FIELD, bd=0, relief="flat",
                              activebackground=GREEN_DIM, cursor="hand2",
                              command=lambda r=m.get("frame"), t=tr: jump(r, t))
                b.grid(row=i // 3, column=i % 3, padx=px(3), pady=px(3))
            if len(members) > 12:
                tk.Label(strip, text=f"…共{len(members)}框", bg=PANEL, fg=DIM,
                         font=FONT_S).grid(row=4, column=0, sticky="w", padx=px(3))

        def refresh():
            tree.delete(*tree.get_children())
            f = fvar.get()
            n = 0
            for tr in tracks:
                cls = tr.get("class") or "未定类"
                rev = tr.get("review") or []
                if f == "待复核" and not rev:
                    continue
                if f not in ("全部", "待复核") and cls != f:
                    continue
                members = tr.get("members") or []
                fr = [Path(str(m.get("frame") or "")).name for m in members]
                span = (fr[0] + " … " + fr[-1]) if fr else "-"
                tree.insert("", "end", iid=str(tr.get("track_id")),
                            values=(cls, len(members), span, "、".join(rev) or "—"))
                n += 1
            cnt_var.set(f"{n} 条轨迹")

        def sel(_e=None):
            it = tree.focus()
            if it and it in by_id:
                show(by_id[it])

        def locate(_e=None):
            tr = by_id.get(tree.focus())
            if tr and tr.get("members"):
                jump(tr["members"][0].get("frame"), tr)

        self._btn(btns, "跳到首帧并高亮", locate, green=True,
                  style="Small.TButton").pack(side="left")
        tree.bind("<<TreeviewSelect>>", sel)
        tree.bind("<Double-Button-1>", locate)
        cb.bind("<<ComboboxSelected>>", lambda e: refresh())
        refresh()
        kids = tree.get_children()
        if kids:
            tree.focus(kids[0])
            tree.selection_set(kids[0])
            sel()

        def close():
            self.track_hl = []
            self._redraw()
            win.destroy()
        win.bind("<Escape>", lambda e: close())
        win.protocol("WM_DELETE_WINDOW", close)

    def _refresh_counts(self):
        self.counts = [0] * len(self.classes)
        self.unlabeled = 0
        for p in self.images:
            boxes = self._label_boxes(p)
            for b in boxes:
                c = b[0]
                if 0 <= c < len(self.counts):
                    self.counts[c] += 1
            if not boxes:
                self.unlabeled += 1
            self._annot_cache[str(p)] = bool(boxes)

    def load_image(self, idx):
        # 手动切图时停掉未播完的幻灯片动画与队列，不抢用户的浏览
        self._stop_slides()
        if self.dirty:
            self.save_labels(silent=True)
        self.cur = idx
        self._fit_key = None
        self.pil = Image.open(self.images[idx]).convert("RGB")
        self.boxes = read_label_file(self._label_path(self.images[idx]))
        self.sel_box = -1
        self.dirty = False
        self.verify_boxes = []
        self.track_hl = []
        self._undo = []
        self.poly = []
        self.poly_hover = None
        self._fit_and_redraw()
        self._sync_img_list_selection()
        self._refresh_status()
        if self.verify and self.onnx_path:
            self.run_verify()

    def _sync_img_list_selection(self):
        """只同步图片列表的选中项与滚动位置，不重建整张列表（上千张图切换不卡）。"""
        if not (0 <= self.cur < len(self.images)):
            return
        self._refreshing_list = True
        try:
            if list(self.img_list.curselection()) != [self.cur]:
                self.img_list.selection_clear(0, "end")
                self.img_list.selection_set(self.cur)
            self.img_list.see(self.cur)
            self._sync_marquee("img", self.img_list)
        except tk.TclError:
            pass
        finally:
            self._refreshing_list = False

    # ---- 批量标注幻灯片：哪张完成就切到哪张展示 + 扫描入场动画 ----
    def _queue_slide(self, p, boxes):
        """把刚标注完的图片放进幻灯片队列；队首播放时按节拍依次切换。"""
        idx = self._img_index(p)
        if idx is None:
            self._refresh_list()
            return
        self._slide_queue.append((idx, p, [list(b) for b in boxes]))
        if not self._slide_playing:
            self._slide_playing = True
            self._next_slide()

    def _next_slide(self):
        self._slide_job = None
        if not self._slide_queue:
            self._slide_playing = False
            if len(self.images) > 300:
                self._refresh_list()  # 大项目连播时列表只在播完后统一刷新一次
            if self.verify and self.onnx_path:
                self.run_verify()
            return
        idx, p, boxes = self._slide_queue.pop(0)
        if not (0 <= idx < len(self.images) and self.images[idx] == p):
            self._next_slide()
            return
        self._show_slide(idx, boxes)
        # 一次涌入多张时按短节拍翻页（像幻灯片）；零散完成时留足完整动画时间；
        # 全帧项目（上千帧）队列很长时用快速连翻（25ms/张），避免放好几分钟
        if len(self.images) > 300 and len(self._slide_queue) >= 8:
            delay = 25
        elif len(self._slide_queue) >= 4:
            delay = 120
        else:
            delay = 240
        self._slide_job = self.root.after(delay, self._next_slide)

    def _cancel_slide_fx(self):
        job = getattr(self, "_slide_fx_job", None)
        if job is not None:
            try:
                self.root.after_cancel(job)
            except Exception:
                pass
            self._slide_fx_job = None
        self._slide_reveal = None

    def _stop_slides(self):
        """停止幻灯片播放（手动切图/开始新任务时调用），清队列与未播完动画。"""
        self._slide_queue.clear()
        self._slide_playing = False
        job = getattr(self, "_slide_job", None)
        if job is not None:
            try:
                self.root.after_cancel(job)
            except Exception:
                pass
            self._slide_job = None
        self._cancel_slide_fx()
        try:
            self.canvas.delete("slidefx")
        except tk.TclError:
            pass

    def _show_slide(self, idx, boxes):
        """切换到刚标注完的图片，并播放“扫描识别”入场动画。"""
        self._cancel_slide_fx()
        try:
            self.canvas.delete("slidefx")
        except tk.TclError:
            pass
        if self.dirty:
            self.save_labels(silent=True)
        self.cur = idx
        self._fit_key = None
        self.pil = Image.open(self.images[idx]).convert("RGB")
        self.boxes = [list(b) for b in boxes]
        self.sel_box = -1
        self.dirty = False
        self.verify_boxes = []
        self._undo = []
        self.poly = []
        self.poly_hover = None
        self._slide_reveal = (len(self.boxes), 0)
        self._fit_and_redraw()
        big = len(self.images) > 300
        if big:
            # 上千帧项目不能每翻一页都重建整个列表（会卡死），只移动选中项；播完队尾统一刷新
            try:
                self.img_list.selection_clear(0, "end")
                self.img_list.selection_set(idx)
                self.img_list.see(idx)
            except tk.TclError:
                pass
        else:
            self._refresh_list()
        self._refresh_status()
        if big and len(self._slide_queue) >= 8:
            # 队列很长：跳过扫描动画，只快速翻页 + HUD 进度牌
            self._slide_reveal = None
            self._redraw()
            self._draw_slide_chip(self.images[idx], len(self.boxes))
        else:
            self._play_slide_fx(self.images[idx], len(self.boxes))

    def _play_slide_fx(self, p, n_boxes):
        """入场动画：扫描线自上而下扫过图片，标注框随扫描进度逐个显现；
        扫完后在左上角显示 HUD 进度牌（第几张 / 共几张 / 文件名 / 框数）。"""
        steps, interval = 8, 14
        ox, oy, dw, dh = self.disp
        if dw <= 0:
            self._slide_reveal = None
            self._redraw()
            return
        lw = max(2, self._px(2))

        def draw(step):
            self._slide_fx_job = None
            if step >= steps:
                self._slide_reveal = None
                self._redraw()
                self._draw_slide_chip(p, n_boxes)
                return
            frac = (step + 1) / float(steps)
            shown = 0 if n_boxes <= 0 else max(1, int(round(n_boxes * frac)))
            self._slide_reveal = (n_boxes, shown)
            self._redraw()
            y = oy + dh * frac
            c = self.canvas
            try:
                c.create_line(ox, y, ox + dw, y, fill=GREEN_DIM, width=lw * 4,
                              tags="slidefx")
                c.create_line(ox, y, ox + dw, y, fill=GREEN, width=lw, tags="slidefx")
            except tk.TclError:
                return
            self._slide_fx_job = self.root.after(interval, lambda: draw(step + 1))

        draw(0)

    def _draw_slide_chip(self, p, n_boxes):
        """画布左上角的 HUD 进度牌（下次重绘或切换图片时自动消失）。"""
        try:
            ox, oy, dw, dh = self.disp
            if dw <= 0:
                return
            done = getattr(self, "_batch_done_n", 0)
            total = getattr(self, "_batch_total", 0)
            head = f"AI 标注完成  {done}/{total}" if total else "AI 标注完成"
            text = f"{head}    {p.name}    {n_boxes} 个框"
            c = self.canvas
            c.delete("slidefx")
            tid = c.create_text(ox + self._px(18), oy + self._px(16), anchor="nw",
                                text=text, fill=TEXT, font=FONT_H, tags="slidefx")
            bb = c.bbox(tid)
            if not bb:
                return
            pad_x, pad_y = self._px(11), self._px(7)
            rid = c.create_rectangle(bb[0] - pad_x, bb[1] - pad_y,
                                     bb[2] + pad_x, bb[3] + pad_y,
                                     fill=DEEP, outline=GREEN, width=1, tags="slidefx")
            c.tag_lower(rid, tid)
            c.create_rectangle(bb[0] - pad_x, bb[1] - pad_y,
                               bb[0] - pad_x + max(2, self._px(3)), bb[3] + pad_y,
                               fill=GREEN, outline="", tags="slidefx")
            c.tag_raise(tid)
        except tk.TclError:
            pass

    def nav(self, delta):
        if not self.images:
            return
        self.load_image(max(0, min(len(self.images) - 1, self.cur + delta)))

    def _key_nav(self, delta):
        if isinstance(self.root.focus_get(), tk.Entry):
            return
        self.nav(delta)

    def _on_list_select(self, _e):
        if self._refreshing_list:
            return  # 程序刷新列表时忽略选中事件，避免递归触发加载
        sel = self.img_list.curselection()
        # 多选时保留选择（供批量删除），不触发加载/刷新折叠选区
        if len(sel) == 1 and sel[0] != self.cur:
            self.load_image(sel[0])

    def _on_list_ctrl(self, e):
        """Ctrl+点击：累加/取消单个选中，不折叠已有多选。"""
        idx = self.img_list.nearest(e.y)
        if not (0 <= idx < len(self.images)):
            return "break"
        if idx in self.img_list.curselection():
            self.img_list.selection_clear(idx)
        else:
            self.img_list.selection_set(idx)
        self._img_anchor = idx
        return "break"

    def _on_list_shift(self, e):
        """Shift+点击：从上次锚点连选一段，不依赖 Tk 原生 anchor（会被刷新重置）。"""
        idx = self.img_list.nearest(e.y)
        if not (0 <= idx < len(self.images)):
            return "break"
        lo, hi = sorted((getattr(self, "_img_anchor", 0), idx))
        self.img_list.selection_clear(0, "end")
        self.img_list.selection_set(lo, hi)
        return "break"

    def _on_list_click(self, e):
        """普通点击：记录多选锚点，选图交给 Listbox 原生行为；Shift/Ctrl 组合点击交还原生多选。"""
        if e.state & 0x0001 or e.state & 0x0004:  # Shift / Control
            return None
        idx = self.img_list.nearest(e.y)
        if 0 <= idx < len(self.images):
            self._img_anchor = idx
        return None

    def _on_img_list_menu(self, e):
        if not self.images:
            return
        idx = self.img_list.nearest(e.y)
        if not (0 <= idx < len(self.images)):
            return
        sel = list(self.img_list.curselection())
        if idx not in sel:
            self.img_list.selection_clear(0, "end")
            self.img_list.selection_set(idx)
            sel = [idx]
        menu = tk.Menu(self.img_list, tearoff=0, bg=FIELD, fg=TEXT,
                       activebackground=GREEN_DIM, activeforeground=GREEN,
                       font=FONT_S, bd=0)
        if len(sel) > 1:
            menu.add_command(label=f"批量删除选中 {len(sel)} 张（含标注）",
                             command=lambda: self.delete_images(list(sel)))
        menu.add_command(label="删除该图片（含标注）",
                         command=lambda: self.delete_image(idx))
        try:
            menu.tk_popup(e.x_root, e.y_root)
        finally:
            menu.grab_release()

    def _delete_images_now(self, idxs):
        """批量删除图片+标注并只刷新一次界面（逐张删逐张刷 UI 在上千张时会卡死）。
        返回 (实际删除张数, 是否有图片参与过 AI 基准清单)。"""
        idx_set = {i for i in idxs if 0 <= i < len(self.images)}
        if not idx_set:
            return 0, False
        if self.dirty and self.cur not in idx_set:
            self.save_labels(silent=True)  # 保留当前图未保存的修改
        deleted = [(i, self.images[i]) for i in sorted(idx_set)]
        key_set = set((self.ai_manifest or {}).get("keyframes") or [])
        was_key = False
        stop = None
        if self.project_root is not None:
            stop = {self.project_root / "images" / "photo",
                    self.project_root / "images" / "video"}
        dirs = set()
        n = 0
        for _i, p in deleted:
            if self._img_display_name(p) in key_set:
                was_key = True
            lp = self._label_path(p)
            try:
                p.unlink()
            except OSError as e:
                self.log(f"删除图片失败：{e}")
                continue
            n += 1
            try:
                if lp.exists():
                    lp.unlink()
            except OSError:
                pass
            self._annot_cache.pop(str(p), None)
            self._label_boxes_cache.pop(str(p), None)
            if stop is not None:
                d = p.parent
                while d not in stop and d.is_dir():
                    dirs.add(d)
                    d = d.parent
        # 一次性从列表里过滤掉被删项（不逐个 pop，避免上千张时 O(n²) 平移）
        self.images = [p for i, p in enumerate(self.images) if i not in idx_set]
        self._img_pos = {}
        for d in sorted(dirs, key=lambda x: len(x.parts), reverse=True):
            try:
                if d.is_dir() and not any(d.iterdir()):
                    d.rmdir()  # 清理删空的来源子目录
            except OSError:
                pass
        first = min(idx_set)
        self.cur = -1
        self.dirty = False
        self.boxes = []
        self.pil = None
        self._refresh_counts()
        self._refresh_classes()
        self._refresh_list()
        if self.images:
            self.load_image(min(first, len(self.images) - 1))
        else:
            self._fit_and_redraw()
            self._refresh_status()
        return n, was_key

    def delete_image(self, idx):
        if not (0 <= idx < len(self.images)):
            return
        disp = self._img_display_name(self.images[idx])
        if not messagebox.askyesno(
                "删除图片", f"删除该图片及其标注？\n{disp}", parent=self.root):
            return
        n, was_key = self._delete_images_now([idx])
        if not n:
            return
        self.log(f"已删除图片：{disp}（含标注）")
        if was_key:
            self.log("该图参与过 AI 基准清单；下次 AI 标注时会自动发现变化并重新盘点物料")

    def delete_images(self, idxs):
        """批量删除选中图片（含标注），一次确认；一次性删文件并只刷新一次界面。"""
        idxs = sorted({i for i in idxs if 0 <= i < len(self.images)})
        if not idxs:
            return
        if not messagebox.askyesno(
                "批量删除图片", f"删除选中的 {len(idxs)} 张图片及其标注？",
                parent=self.root):
            return
        n, was_key = self._delete_images_now(idxs)
        self.log(f"已批量删除 {n} 张图片（含标注）")
        if was_key:
            self.log("部分图片参与过 AI 基准清单；下次 AI 标注时会自动发现变化并重新盘点物料")

    def delete_selected_images(self):
        """图标入口：删除选中的图片（多选=批量删除）；未选中时删除当前图。"""
        sel = list(self.img_list.curselection())
        if len(sel) > 1:
            self.delete_images(sel)
        elif len(sel) == 1:
            self.delete_image(sel[0])
        elif 0 <= self.cur < len(self.images):
            self.delete_image(self.cur)
        else:
            self.log("请先选中要删除的图片")

    def show_shortcuts(self):
        """快捷键与操作提示窗（键盘图标入口）。"""
        px = self._px
        win = tk.Toplevel(self.root)
        win.title("快捷键与操作提示")
        win.configure(bg=PANEL)
        win.transient(self.root)
        win.resizable(False, False)
        body = tk.Frame(win, bg=PANEL)
        body.pack(fill="both", expand=True, padx=px(16), pady=px(14))
        tk.Label(body, text="快捷键与操作提示", bg=PANEL, fg=TEXT,
                 font=FONT_H).pack(anchor="w", pady=(0, px(4)))
        groups = [
            ("编辑与标注", [("A / D", "上一张 / 下一张图片"),
                            ("Ctrl + Z", "撤销当前图上的上一步标注"),
                            ("Delete", "删除选中的标注框"),
                            ("Backspace", "闭合线模式：退回上一个顶点"),
                            ("双击 / 右键", "闭合线模式：闭合当前闭合线"),
                            ("Esc", "取消绘制 / 关闭弹窗"),
                            ("Ctrl + S", "立即保存（系统本身已自动保存）")]),
            ("图片列表", [("点击行首 ★", "标记 / 取消关键帧"),
                          ("星形按钮", "标记 / 取消选中图片的关键帧"),
                          ("叉号按钮", "删除选中图片（多选为批量删除）"),
                          ("右键图片列表", "删除该图 / 批量删除选中"),
                          ("Ctrl / Shift + 点击", "多选图片")]),
            ("物料", [("Ctrl / Shift + 点击", "多选物料（用于合并或批量删除）"),
                      ("上下拖动物料", "调整物料顺序（编号、颜色与标注索引自动同步）"),
                      ("铅笔按钮 / 双击物料", "编辑物料名称、说明与本体属性"),
                      ("复制按钮", "复制选中物料（继承说明与本体属性，不复制标注框）"),
                      ("合并按钮", "合并选中的同物异名物料"),
                      ("叉号按钮", "删除选中物料及其标注"),
                      ("导入 / 导出按钮", "导入物料清单 / 导出模板")]),
        ]
        for title, rows in groups:
            tk.Label(body, text=title, bg=PANEL, fg=GREEN, font=FONT_B,
                     anchor="w").pack(fill="x", pady=(px(6), px(2)))
            grid = tk.Frame(body, bg=PANEL)
            grid.pack(fill="x")
            grid.columnconfigure(0, minsize=px(160))
            for r, (k, d) in enumerate(rows):
                tk.Label(grid, text=k, bg=PANEL, fg=TEXT, font=FONT_S,
                         anchor="w").grid(row=r, column=0, sticky="w", pady=px(1))
                tk.Label(grid, text=d, bg=PANEL, fg=DIM, font=FONT_S,
                         anchor="w").grid(row=r, column=1, sticky="w", pady=px(1),
                                          padx=(px(12), 0))
        row = tk.Frame(body, bg=PANEL)
        row.pack(fill="x", pady=(px(12), 0))
        self._btn(row, "关闭", win.destroy).pack(side="right")
        win.bind("<Escape>", lambda e: win.destroy())
        win.update_idletasks()
        w = max(px(480), win.winfo_reqwidth())
        h = win.winfo_reqheight()
        x = max(0, self.root.winfo_rootx() + (self.root.winfo_width() - w) // 2)
        y = max(0, self.root.winfo_rooty() + (self.root.winfo_height() - h) // 2)
        win.geometry(f"{w}x{h}+{x}+{y}")
        win.grab_set()
        win.focus_set()

    # ---- 标注 ----
    def set_mode(self, m):
        self.mode = m
        self.drag = None
        self.poly = []
        self.poly_hover = None
        if m != "select":
            # 绘制模式不显示/不响应旧框的移动缩放手柄，避免挡住在已有框内部画堆叠框
            self.sel_box = -1
        self._set_icon_btn(self.mode_select_btn,
                           style="ModeOn.TButton" if m == "select" else "Mode.TButton")
        self._set_icon_btn(self.mode_poly_btn,
                           style="ModeOn.TButton" if m == "poly" else "Mode.TButton")
        self._set_icon_btn(self.mode_box_btn,
                           style="ModeOn.TButton" if m == "box" else "Mode.TButton")
        self.hint.configure(text={
            "select": "选择模式：点框选中，拖动移动，拖角缩放，×/Delete 删除，可在「选中框物料」改物料；画新框请切到「矩形框/闭合线」",
            "poly": "闭合线：左键逐点加（可在已有框内部/重叠处画堆叠框），双击/右键/点起点闭合；移动/缩放请切回「选择」",
            "box": "矩形框：左键拖拽绘制（可在已有框内部/重叠处画堆叠框）；画完填「选中框物料」；移动/缩放请切回「选择」",
        }.get(m, ""))
        try:
            self.canvas.configure(cursor="arrow" if m == "select" else self._pen_cursor)
        except tk.TclError:
            pass
        self._redraw()

    def _ensure_class(self):
        # 允许先画框后填物料：无物料时画框记为未指定（cls=-1），画后再指定/新建物料
        return True

    def _norm(self, x, y):
        ox, oy, dw, dh = self.disp
        if dw <= 0 or dh <= 0:
            return None
        nx, ny = (x - ox) / dw, (y - oy) / dh
        if not (0 <= nx <= 1 and 0 <= ny <= 1):
            return None
        return nx, ny

    def _norm_clamped(self, x, y):
        ox, oy, dw, dh = self.disp
        if dw <= 0 or dh <= 0:
            return None
        return max(0.0, min(1.0, (x - ox) / dw)), max(0.0, min(1.0, (y - oy) / dh))

    def _handle_points(self, i):
        """选中框的 8 个缩放手柄（画布坐标）：0左上 1上 2右上 3右 4右下 5下 6左下 7左。"""
        c, x, y, w, h = self.boxes[i]
        ox, oy, dw, dh = self.disp
        l, t = ox + x * dw, oy + y * dh
        r, b = ox + (x + w) * dw, oy + (y + h) * dh
        mx, my = (l + r) / 2.0, (t + b) / 2.0
        return [(l, t), (mx, t), (r, t), (r, my), (r, b), (mx, b), (l, b), (l, my)]

    def _badge_geom(self, i):
        """选中框右上角的 × 删除按钮：(cx, cy, r) 画布坐标。"""
        pts = self._handle_points(i)
        return pts[2][0], pts[2][1], max(6, self._px(8))

    def _hit_handle(self, ex, ey):
        if not (0 <= self.sel_box < len(self.boxes)):
            return None
        tol = max(5, self._px(7))
        for hi, (hx, hy) in enumerate(self._handle_points(self.sel_box)):
            if abs(ex - hx) <= tol and abs(ey - hy) <= tol:
                return hi
        return None

    def _hit_badge(self, ex, ey):
        if not (0 <= self.sel_box < len(self.boxes)):
            return False
        cx, cy, r = self._badge_geom(self.sel_box)
        return (ex - cx) ** 2 + (ey - cy) ** 2 <= (r + 3) ** 2

    def _hit_box(self, n):
        for i in range(len(self.boxes) - 1, -1, -1):
            c, x, y, w, h = self.boxes[i]
            if x <= n[0] <= x + w and y <= n[1] <= y + h:
                return i
        return -1

    def _push_undo(self, snapshot=None):
        snap = snapshot if snapshot is not None else [list(b) for b in self.boxes]
        self._undo.append(snap)
        if len(self._undo) > 60:
            self._undo.pop(0)

    def undo(self):
        if isinstance(self.root.focus_get(), tk.Entry):
            return
        if not self._undo:
            self.log("没有可撤销的标注操作")
            return
        self.boxes = [list(b) for b in self._undo.pop()]
        self.sel_box = -1
        self.drag = None
        self.poly = []
        self.poly_hover = None
        self.dirty = True
        self._redraw()
        self._refresh_status()
        self.log("已撤销上一步标注操作")

    def _update_cursor(self, x, y):
        if self.mode in ("box", "poly"):
            # 绘制模式：画布上用笔形光标，不显示移动/缩放手柄光标（允许在任何位置起笔）
            n = self._norm(x, y)
            cur = self._pen_cursor if n is not None else "arrow"
        elif self._hit_badge(x, y):
            cur = "hand2"
        else:
            hi = self._hit_handle(x, y)
            if hi is not None:
                cur = ["size_nw_se", "size_ns", "size_ne_sw", "size_we",
                       "size_nw_se", "size_ns", "size_ne_sw", "size_we"][hi]
            else:
                n = self._norm(x, y)
                over_box = n is not None and self._hit_box(n) >= 0
                cur = "fleur" if over_box else "arrow"
        try:
            self.canvas.configure(cursor=cur)
        except tk.TclError:
            pass

    def _mouse_down(self, e):
        if self.verify or self.pil is None:
            return
        # 进行中的闭合线：继续加点 / 点回起点闭合
        if self.mode == "poly" and self.poly:
            n = self._norm(e.x, e.y)
            if n is None:
                return
            ox, oy, dw, dh = self.disp
            lx, ly = self.poly[-1]
            if abs(n[0] - lx) * dw <= 2 and abs(n[1] - ly) * dh <= 2:
                return
            fx, fy = self.poly[0]
            if len(self.poly) >= 3 and abs(n[0] - fx) * dw <= 10 and abs(n[1] - fy) * dh <= 10:
                self._poly_close()
                return
            self.poly.append(n)
            self.poly_hover = n
            self._redraw()
            self._refresh_status()
            return
        n = self._norm(e.x, e.y)
        # 0) 绘制模式：优先画新框，可在已有框内部/重叠处画堆叠框（不选中/移动/缩放旧框）
        if self.mode in ("box", "poly"):
            if n is None:
                self.sel_box = -1
                self._redraw()
                return
            if not self._ensure_class():
                self._redraw()
                return
            if self.mode == "poly":
                if not self.poly:
                    self.sel_box = -1
                self.poly.append(n)
                self.poly_hover = n
                self._redraw()
                self._refresh_status()
            else:
                self.sel_box = -1
                self.drag = {"kind": "draw", "x0": n[0], "y0": n[1], "x1": n[0], "y1": n[1]}
            return
        # 以下为选择模式：可操作已有框（删除/缩放/选中移动）
        # 1) 点中选中框右上角 × → 删除
        if self._hit_badge(e.x, e.y):
            self.delete_box()
            return
        # 2) 拖拽选中框的 8 个缩放手柄 → 缩放
        hi = self._hit_handle(e.x, e.y)
        if hi is not None:
            self.drag = {"kind": "resize", "handle": hi, "started": False,
                         "box": list(self.boxes[self.sel_box]),
                         "before": [list(b) for b in self.boxes]}
            return
        if n is None:
            self.sel_box = -1
            self._redraw()
            return
        # 3) 点已有框：选中并可拖动
        hit = self._hit_box(n)
        if hit >= 0:
            self.sel_box = hit
            c, x, y, w, h = self.boxes[hit]
            self.drag = {"kind": "move", "dx": n[0] - x, "dy": n[1] - y,
                         "started": False, "before": [list(b) for b in self.boxes]}
            self._redraw()
            return
        # 选择模式空白处：只取消选中，不画新框
        self.sel_box = -1
        self._redraw()

    def _mouse_move(self, e):
        if self.mode == "poly" and self.poly:
            self.poly_hover = self._norm_clamped(e.x, e.y)
            self._redraw()
            return
        if not self.drag:
            self._update_cursor(e.x, e.y)
            return
        n = self._norm_clamped(e.x, e.y)
        if n is None:
            return
        kind = self.drag["kind"]
        if kind == "draw":
            self.drag["x1"], self.drag["y1"] = n[0], n[1]
        elif kind == "resize":
            if not self.drag["started"]:
                self.drag["started"] = True
                self._push_undo(self.drag["before"])
            x0, y0, w0, h0 = self.drag["box"][1], self.drag["box"][2], self.drag["box"][3], self.drag["box"][4]
            l, t, r, b = x0, y0, x0 + w0, y0 + h0
            hi = self.drag["handle"]
            if hi in (0, 6, 7):
                l = n[0]
            elif hi in (2, 3, 4):
                r = n[0]
            if hi in (0, 1, 2):
                t = n[1]
            elif hi in (4, 5, 6):
                b = n[1]
            if r - l < 0.005:
                if hi in (0, 6, 7):
                    l = r - 0.005
                else:
                    r = l + 0.005
            if b - t < 0.005:
                if hi in (0, 1, 2):
                    t = b - 0.005
                else:
                    b = t + 0.005
            l, r = max(0.0, min(1.0, l)), max(0.0, min(1.0, r))
            t, b = max(0.0, min(1.0, t)), max(0.0, min(1.0, b))
            bx = self.boxes[self.sel_box]
            bx[1], bx[2], bx[3], bx[4] = l, t, max(0.005, r - l), max(0.005, b - t)
            self.dirty = True
        else:  # move
            if not self.drag["started"]:
                self.drag["started"] = True
                self._push_undo(self.drag["before"])
            b = self.boxes[self.sel_box]
            b[1] = max(0.0, min(1.0 - b[3], n[0] - self.drag["dx"]))
            b[2] = max(0.0, min(1.0 - b[4], n[1] - self.drag["dy"]))
            self.dirty = True
        self._redraw()

    def _mouse_up(self, _e):
        if not self.drag:
            return
        unassigned = False
        if self.drag["kind"] == "draw":
            x0, y0 = self.drag["x0"], self.drag["y0"]
            x1, y1 = self.drag["x1"], self.drag["y1"]
            x, y = min(x0, x1), min(y0, y1)
            w, h = abs(x1 - x0), abs(y1 - y0)
            if w > 0.005 and h > 0.005:
                self._push_undo()
                cls = self.sel_class if self.classes else -1
                self.boxes.append([cls, x, y, w, h])
                self.sel_box = len(self.boxes) - 1
                self.dirty = True
                unassigned = cls < 0
        self.drag = None
        self._redraw()
        self._refresh_status()
        if unassigned:
            self._focus_box_class()

    def _poly_close(self, _e=None):
        if self.mode != "poly" or not self.poly:
            return
        if len(self.poly) < 3:
            self.log("闭合线至少需要 3 个顶点")
            return
        xs = [p[0] for p in self.poly]
        ys = [p[1] for p in self.poly]
        x, y = min(xs), min(ys)
        w, h = max(xs) - x, max(ys) - y
        unassigned = False
        if w > 0.005 and h > 0.005:
            self._push_undo()
            cls = self.sel_class if self.classes else -1
            self.boxes.append([cls, x, y, w, h])
            self.sel_box = len(self.boxes) - 1
            self.dirty = True
            unassigned = cls < 0
        self.poly = []
        self.poly_hover = None
        self._redraw()
        self._refresh_status()
        if unassigned:
            self._focus_box_class()

    def _poly_undo(self, _e=None):
        if isinstance(self.root.focus_get(), tk.Entry):
            return
        if self.poly:
            self.poly.pop()
            if not self.poly:
                self.poly_hover = None
            self._redraw()
            self._refresh_status()

    def _cancel(self):
        if self.poly:
            self.poly = []
            self.poly_hover = None
            self._redraw()
            return
        self.drag = None
        self.sel_box = -1
        self._redraw()

    def delete_box(self):
        if 0 <= self.sel_box < len(self.boxes):
            self._push_undo()
            self.boxes.pop(self.sel_box)
            self.sel_box = -1
            self.dirty = True
            self._redraw()
            self._refresh_status()

    def _class_display(self, i):
        """物料在列表/下拉/画布上的统一显示：编号 + 名称。"""
        if 0 <= i < len(self.classes):
            return f"{i + 1}  {self.classes[i]}"
        return ""

    def _class_display_values(self):
        return [self._class_display(i) for i in range(len(self.classes))]

    def _resolve_class_input(self, raw):
        """把「编号  名称」显示串、纯编号或物料名解析为物料清单中的名称；新名称原样返回。"""
        s = (raw or "").strip()
        if not s:
            return ""
        for i, c in enumerate(self.classes):
            if s == self._class_display(i):
                return c
        if s in self.classes:
            return s
        m = re.match(r"^(\d+)\s+(.+)$", s)
        if m:
            idx = int(m.group(1)) - 1
            if 0 <= idx < len(self.classes) and m.group(2).strip() == self.classes[idx]:
                return self.classes[idx]
        if s.isdigit():
            idx = int(s) - 1
            if 0 <= idx < len(self.classes):
                return self.classes[idx]
        return s

    def _refresh_box_class(self):
        """同步「选中框物料」下拉框：选中框时启用并显示其类别（带编号），否则禁用。"""
        active = not self.verify and 0 <= self.sel_box < len(self.boxes)
        cls = self.boxes[self.sel_box][0] if active else None
        sig = (self.sel_box, tuple(self.classes), cls, self.verify)
        if getattr(self, "_box_class_sig", None) == sig:
            return
        self._box_class_sig = sig
        self.box_class_combo.configure(values=self._class_display_values())
        if cls is not None:
            self.box_class_combo.set_value(
                self._class_display(cls) if 0 <= cls < len(self.classes) else "")
            self.box_class_combo.configure(state="normal")  # 可下拉选，也可输入编号/名称筛选或新建
            if hasattr(self, "box_bar"):
                self.box_bar.configure(highlightbackground=GREEN)
                self.box_class_hint.configure(text=f"已选中 #{self.sel_box + 1}", fg=GREEN)
        else:
            self.box_class_combo.set_value("")
            self.box_class_combo.configure(state="disabled")
            if hasattr(self, "box_bar"):
                self.box_bar.configure(highlightbackground=BORDER)
                self.box_class_hint.configure(text="先选中标注框", fg=DIM)

    def _focus_box_class(self):
        """画完未指定框后把焦点交给「选中框物料」，便于立即填写物料名。"""
        self.box_class_combo.focus_set()
        self.box_class_combo.selection_range(0, "end")
        self.box_class_combo.icursor("end")

    def _select_box_class_text(self):
        """点进输入框时全选现有文本，直接输入即可替换成搜索关键词。"""
        try:
            if self.box_class_combo.cget("state") == "normal":
                self.box_class_combo.entry.selection_range(0, "end")
                self.box_class_combo.entry.icursor("end")
        except tk.TclError:
            pass

    def _commit_box_class(self, _e=None, keep_focus=False):
        """提交「选中框物料」：选现有物料或输入新名（自动新建），赋给选中框并即时保存。
        回车/点选提交后焦点移回画布，避免焦点留在输入框里继续打字误改物料。"""
        if self.verify or not (0 <= self.sel_box < len(self.boxes)):
            return
        name = self._resolve_class_input(self.box_class_var.get())
        if not name:
            return
        if name not in self.classes:
            self.classes.append(name)
            self.material_descs.setdefault(name, "")
            self.material_metas.setdefault(name, {})
            self.counts.append(0)
            self.save_classes(silent=True)
            self._refresh_classes()
            self.log(f"新建物料：{name}")
        new = self.classes.index(name)
        old = self.boxes[self.sel_box][0]
        if new == old:
            self.box_class_combo.set_value(self._class_display(new))
            if not keep_focus:
                self._leave_box_selector_focus()
            return
        self._push_undo()
        self.boxes[self.sel_box][0] = new
        old_name = self.classes[old] if 0 <= old < len(self.classes) else "未指定"
        self.box_class_combo.set_value(self._class_display(new))
        self.save_labels(silent=True)
        self._redraw()
        self.log(f"框物料已设：{old_name} → {name}（编号 {new + 1}）")
        if not keep_focus:
            self._leave_box_selector_focus()

    def _leave_box_selector_focus(self):
        """把焦点从「选中框物料」移回画布，恢复键盘快捷键并防止误输入。"""
        def _go():
            try:
                if self.canvas.winfo_exists():
                    self.canvas.focus_set()
            except tk.TclError:
                pass
        try:
            self.root.after_idle(_go)
        except tk.TclError:
            pass

    def save_labels(self, silent=False):
        if self.cur < 0:
            return
        # 未指定物料的框兜底归入「未命名物料」，保证 YOLO 标签类别索引合法、不丢框
        if any(b[0] < 0 for b in self.boxes):
            ph = "未命名物料"
            if ph not in self.classes:
                self.classes.append(ph)
                self.material_descs.setdefault(ph, "")
                self.material_metas.setdefault(ph, {})
                self.counts.append(0)
                self.save_classes(silent=True)
            idx = self.classes.index(ph)
            n = sum(1 for b in self.boxes if b[0] < 0)
            for b in self.boxes:
                if b[0] < 0:
                    b[0] = idx
            if not silent:
                self.log(f"{n} 个框未指定物料，已暂归「{ph}」（点框后可在「选中框物料」改）")
        lp = self._label_path(self.images[self.cur])
        write_label_file(lp, self.boxes)
        # 手工框同样切图存档：物料清单对人工补框也有图像依据；缺参考图的类顺手补上
        try:
            ents = [(self.classes[b[0]], b[1:5]) for b in self.boxes
                    if 0 <= b[0] < len(self.classes)]
            nc, nr = archive_manual_crops(self.project_root, self.images[self.cur], ents)
            if nc and not silent:
                self.log(f"手工框切图存档：{nc} 张" + (f"，补参考图 {nr} 类" if nr else ""))
        except Exception:
            pass
        self._set_label_cache(self.images[self.cur], self.boxes)
        self.dirty = False
        self._refresh_counts()
        self._refresh_list()
        self._refresh_classes()
        self._refresh_status()
        if not silent:
            self.log(f"已保存标注：{lp.name}（{len(self.boxes)} 框）")

    # ---- 类别 ----
    def _prune_unused_kinds(self):
        """物料删除/合并后，清理品类词表里已无物料使用的词（「其他」保留）。"""
        pid = self._project_id()
        if not pid:
            return []
        try:
            words = self.project_store.kind_vocab(pid)
            used = {"其他"}
            for c in self.classes:
                k = normalize_kind((self.material_metas.get(c) or {}).get("kind", ""), c, words)
                used.add(k)
            gone = self.project_store.kind_vocab_prune(pid, used)
            if gone:
                self.log(f"品类词表清理（无物料使用）：{'、'.join(gone)}")
            return gone
        except Exception as e:
            self.log(f"品类词表清理失败：{e}")
            return []

    def _purge_material_artifacts(self, removed_names):
        """物料删除/合并后清理其派生内容：示例隐藏记录、参考图、crops 切图与 v2 状态。"""
        removed = {str(n) for n in (removed_names or []) if n}
        pid = self._project_id()
        if not removed or not pid or self.project_root is None:
            return
        root = Path(self.project_root)
        keep = [c for c in self.classes if c not in removed]
        n_ref = n_crop = 0
        # 1) sample_hidden.json：只保留剩余物料的隐藏记录
        try:
            hidden = self._hidden_refs()
            gone = [n for n in list(hidden) if n not in keep]
            if gone:
                for n in gone:
                    hidden.pop(n, None)
                self._save_hidden_refs()
        except Exception as e:
            self.log(f"清理示例隐藏记录失败：{e}")
        # 2) material_refs：只保留仍存在物料对应的参考图
        ref_dir = root / "material_refs"
        if ref_dir.is_dir():
            allowed = {safe_dir_name(c) + ".jpg" for c in keep}
            for p in ref_dir.glob("*.jpg"):
                if p.name in allowed:
                    continue
                try:
                    p.unlink()
                    n_ref += 1
                except OSError:
                    pass
        # 3) v2_state：裁剪掉被删物料的轨迹/词典/待复核等，用剩余轨迹重算 crops 白名单
        st = None
        try:
            raw = self.project_store.get_app_state(f"v2_state_{pid}")
            if raw:
                st = json.loads(raw)
        except Exception:
            st = None
        if not isinstance(st, dict):
            st = None
        refs = set()
        if st is not None:
            refs = self._prune_v2_state(pid, st, removed, keep)
        elif not keep:
            refs = set()
        # 4) crops：删除不再被任何保留轨迹/待复核视图引用的切图（含历史孤儿）
        crop_dir = root / "crops"
        if crop_dir.is_dir() and (st is not None or not keep):
            for p in crop_dir.iterdir():
                if not p.is_file():
                    continue
                if ("crops/" + p.name) in refs:
                    continue
                try:
                    p.unlink()
                    n_crop += 1
                except OSError:
                    pass
        self._ref_hidden_epoch = getattr(self, "_ref_hidden_epoch", 0) + 1
        if n_ref or n_crop:
            self.log(f"已清理物料派生文件：参考图 {n_ref} 张，切图 {n_crop} 张")

    def _prune_v2_state(self, pid, st, removed, keep):
        """按剩余物料裁剪 v2_state 并落库，返回仍被保留视图引用的 crops 相对路径集合。"""
        def _keep_map(d):
            if not isinstance(d, dict):
                return {}
            return {k: v for k, v in d.items() if k in keep}

        st["v2"] = True
        st["names"] = list(keep)
        st["desc"] = _keep_map(st.get("desc"))
        meta = _keep_map(st.get("meta"))
        st["meta"] = meta
        st["refs"] = _keep_map(st.get("refs"))
        st["aliases"] = ({a: c for a, c in st["aliases"].items() if a in keep and c in keep}
                         if isinstance(st.get("aliases"), dict) else {})
        st["dictionary"] = [d for d in (st.get("dictionary") or [])
                            if isinstance(d, dict) and d.get("name") in keep]
        tracks = ([t for t in (st.get("tracks") or [])
                   if isinstance(t, dict) and t.get("class") not in removed] if keep else [])
        st["tracks"] = tracks
        kept_ids = {t.get("track_id") for t in tracks if t.get("track_id") is not None}
        frames = {}
        if keep:
            for fr, items in (st.get("frames") or {}).items():
                if isinstance(items, list):
                    frames[fr] = [it for it in items
                                  if isinstance(it, (list, tuple)) and it and it[0] not in removed]
        st["frames"] = frames
        review = []
        if keep:
            for r in (st.get("review") or []):
                if not isinstance(r, dict):
                    continue
                if r.get("kind") == "ontology":
                    if r.get("name") in removed:
                        continue
                elif r.get("track_id") is not None and r.get("track_id") not in kept_ids:
                    continue
                review.append(r)
        st["review"] = review
        stats = dict(st.get("stats") or {})
        stats["classes"] = len(keep)
        stats["tracks"] = len(tracks)
        stats["review"] = len(review)
        st["stats"] = stats
        kinds = st.get("kinds")
        try:
            vocab = self.project_store.kind_vocab(pid)
            if vocab:
                kinds = list(vocab)
        except Exception:
            pass
        st["kinds"] = kinds or []
        st["hierarchy"] = build_hierarchy(keep, meta, st["kinds"])
        try:
            if keep:
                self.project_store.set_app_state(
                    f"v2_state_{pid}", json.dumps(st, ensure_ascii=False))
            else:
                deleter = getattr(self.project_store, "delete_app_state", None)
                if deleter:
                    deleter(f"v2_state_{pid}")
                    deleter(f"v2_sig_{pid}")
                else:
                    empty = {"v2": True, "names": [], "desc": {}, "meta": {}, "aliases": {},
                             "refs": {}, "frames": {}, "tracks": [], "dictionary": [],
                             "review": [], "stats": {}, "keyframes": [], "kinds": [],
                             "kinds_new": [],
                             "hierarchy": {"parent": {}, "groups": {}, "ungrouped": []}}
                    self.project_store.set_app_state(
                        f"v2_state_{pid}", json.dumps(empty, ensure_ascii=False))
        except Exception as e:
            self.log(f"清理 v2 标注状态失败：{e}")
        refs = set()
        for t in tracks:
            for v in (t.get("views") or []):
                if isinstance(v, dict) and v.get("crop"):
                    refs.add(str(v["crop"]).replace("\\", "/"))
        for r in review:
            for v in (r.get("views") or []):
                if isinstance(v, dict) and v.get("crop"):
                    refs.add(str(v["crop"]).replace("\\", "/"))
        return refs

    def _remember_kind(self, word):
        """属性窗里输入的品类词若不在项目词表，自动并入词表（成为独立分组）；返回原词。"""
        w = (word or "").strip()
        if not w or w == "其他":
            return w
        pid = self._project_id()
        if not pid:
            return w
        try:
            if w not in self.project_store.kind_vocab(pid) and \
                    self.project_store.kind_vocab_add(pid, w):
                self.log(f"品类词表新增：{w}")
        except Exception as e:
            self.log(f"品类词表写入失败：{e}")
        return w

    def add_class(self):
        name = self.class_entry.get().strip()
        if not name:
            self.log("请先输入物料名再点「添加」")
            self.class_entry.focus_set()
            return
        if name in self.classes:
            self.log(f"物料已存在：{name}")
            return
        val = self._ask_material_props(name, "", {}, is_new=True)
        if not val:
            return
        new_name, desc, meta = val
        new_name = new_name.strip()
        if not new_name:
            return
        if new_name in self.classes:
            messagebox.showwarning("名称重复", f"物料「{new_name}」已存在，请使用另一个名称。",
                                   parent=self.root)
            return
        if meta.get("kind"):
            meta["kind"] = self._remember_kind(meta["kind"])
        self.classes.append(new_name)
        self.material_descs[new_name] = desc
        self.material_metas[new_name] = meta if meta else {}
        self.counts.append(0)
        self.sel_class = len(self.classes) - 1
        self.class_entry.delete(0, "end")
        self._refresh_classes()
        self._refresh_status()
        self.save_classes(silent=True)
        if self.project_root is not None:
            self._load_manifest()
        kind_txt = f"（品类:{meta['kind']}）" if meta.get("kind") else ""
        self.log(f"已新增物料：{new_name}{kind_txt}")

    def _tree_sel_indices(self):
        """树选中项 → 物料索引：叶节点直接取索引，品类节点展开为其全部子物料。"""
        out = []
        for iid in self.class_tree.selection():
            if iid.startswith("kind:"):
                out.extend(int(c) for c in self.class_tree.get_children(iid))
            else:
                out.append(int(iid))
        return sorted(set(out))

    def _on_class_select(self, _e):
        if getattr(self, "_cls_drag", None) and self._cls_drag.get("active"):
            return
        sel = self._tree_sel_indices()
        if sel:
            self.sel_class = sel[0]
        self._refresh_class_ref()

    def _on_class_dblclick(self, e):
        """双击物料叶节点：打开该物料的属性编辑窗口；双击品类节点保持默认开合。"""
        iid = self.class_tree.identify_row(e.y)
        if iid and not iid.startswith("kind:"):
            idx = int(iid)
            if 0 <= idx < len(self.classes):
                self.sel_class = idx
                self.edit_class_properties(idx)

    # ---- 物料拖动（同品类内排序；跨品类改归属） ----
    def _class_drag_press(self, e):
        """按下物料叶节点：记录起点；带 Ctrl/Shift 的多选操作与品类节点不进入拖动。"""
        self._cls_drag = None
        tree = self.class_tree
        if not self.classes:
            return None
        iid = tree.identify_row(e.y)
        if not iid or iid.startswith("kind:"):
            return None
        if e.state & 0x0001 or e.state & 0x0004:  # Shift / Ctrl
            return None
        self._cls_drag = {"iid": iid, "idx": int(iid), "y_root": e.y_root,
                          "active": False, "moved": False}
        return None

    def _class_drag_motion(self, e):
        """拖动叶节点：同品类内移动=排序；拖到其他品类或其叶子上=改归属（层级）并定位。"""
        d = self._cls_drag
        if not d:
            return None
        tree = self.class_tree
        if not d["active"]:
            if abs(e.y_root - d["y_root"]) < self._px(5):
                return None
            sel = tree.selection()
            if len(sel) != 1 or sel[0] != d["iid"]:
                self._cls_drag = None
                return None
            d["active"] = True
            tree.configure(cursor="fleur")
        h = tree.winfo_height()
        edge = self._px(16)
        if e.y < edge:
            tree.yview_scroll(-1, "units")
        elif e.y > h - edge:
            tree.yview_scroll(1, "units")
        iid = d["iid"]
        target = tree.identify_row(e.y)
        if not target or target == iid:
            return "break"
        if target.startswith("kind:"):
            if target != tree.parent(iid):
                tree.move(iid, target, "end")
                d["moved"] = True
            return "break"
        tparent = tree.parent(target)
        if not tparent:
            return "break"
        if tparent == tree.parent(iid):
            if tree.index(target) != tree.index(iid):
                tree.move(iid, tparent, tree.index(target))
                d["moved"] = True
        else:
            tree.move(iid, tparent, tree.index(target))
            d["moved"] = True
        return "break"

    def _class_drag_release(self, e):
        d = self._cls_drag
        self._cls_drag = None
        if not d:
            return None
        tree = self.class_tree
        try:
            tree.configure(cursor="")
        except tk.TclError:
            pass
        if not d.get("active"):
            return None
        if not d.get("moved"):
            self._refresh_classes()
            return "break"
        pid = self._project_id()
        kinds = self.project_store.kind_vocab(pid) if pid else None
        rekind = []
        for kid in tree.get_children():
            word = kid.split(":", 1)[1]
            for c in tree.get_children(kid):
                idx = int(c)
                name = self.classes[idx]
                meta = self.material_metas.setdefault(name, {})
                if normalize_kind(meta.get("kind", ""), name, kinds) != word:
                    meta["kind"] = word
                    rekind.append(f"{name}→{word}")
        order = [int(c) for kid in tree.get_children()
                 for c in tree.get_children(kid)]
        moved = self.reorder_classes(order, select_old=d["idx"])
        if not moved:
            if rekind:
                self.save_classes(silent=True)
                if self.project_root is not None:
                    self._load_manifest()
            self._refresh_classes()
            self._refresh_status()
        if rekind:
            self.log("已调整物料层级：" + "、".join(rekind))
        return "break"

    def reorder_classes(self, order, select_old=None):
        """按拖动后的顺序（新位置→旧索引）重排物料：同步改写全部标注的类别索引并保存。"""
        n = len(self.classes)
        if sorted(order) != list(range(n)) or list(order) == list(range(n)):
            return False
        if self.dirty:
            self.save_labels(silent=True)
        old_names = list(self.classes)
        new_index = {old: new for new, old in enumerate(order)}
        changed_boxes = 0
        for p in self.images:
            lp = self._label_path(p)
            if not lp.exists():
                continue
            lines, changed = [], False
            for ln in lp.read_text("utf-8").splitlines():
                f = ln.split()
                if len(f) < 5:
                    continue
                c = int(float(f[0]))
                nc = new_index.get(c, c)
                if nc != c:
                    changed = True
                    changed_boxes += 1
                f[0] = str(nc)
                lines.append(" ".join(f))
            if changed:
                lp.write_text("".join(k + "\n" for k in lines), "utf-8")
        self.boxes = [[new_index.get(b[0], b[0]), *b[1:]] for b in self.boxes]
        self._undo = [[[new_index.get(b[0], b[0]), *b[1:]] for b in snap]
                      for snap in self._undo]
        sel_name = old_names[self.sel_class] if 0 <= self.sel_class < n else None
        self.classes = [old_names[i] for i in order]
        self.material_descs = {c: self.material_descs.get(c, "") for c in self.classes}
        self.material_metas = {c: dict(self.material_metas.get(c) or {})
                               for c in self.classes}
        if select_old is not None and select_old in new_index:
            self.sel_class = new_index[select_old]
        elif sel_name in self.classes:
            self.sel_class = self.classes.index(sel_name)
        else:
            self.sel_class = max(0, min(self.sel_class, n - 1))
        self.sel_box = -1
        self._refresh_counts()
        self._refresh_classes()
        self._redraw()
        self._refresh_status()
        self.save_classes(silent=True)
        if self.project_root is not None:
            self._load_manifest()
        moved = self.classes[self.sel_class] if self.classes else ""
        self.log(f"已调整物料顺序：{moved} → 第 {self.sel_class + 1} 位"
                 f"（同步改写标注框 {changed_boxes} 个）")
        return True

    def copy_class(self, idx=None):
        """复制选中物料：生成新条目并继承说明与本体属性，不复制标注框。"""
        if idx is None:
            sel = self._tree_sel_indices()
            if not sel:
                self.log("请先在物料列表中选中一个物料，再点复制按钮")
                return
            idx = sel[0]
        if not (0 <= idx < len(self.classes)):
            return
        orig = self.classes[idx]
        base = f"{orig}_副本"
        new = base
        k = 2
        while new in self.classes:
            new = f"{base}{k}"
            k += 1
        self.classes.append(new)
        self.material_descs[new] = self.material_descs.get(orig, "")
        self.material_metas[new] = dict(self.material_metas.get(orig) or {})
        self.counts.append(0)
        self.sel_class = len(self.classes) - 1
        self.save_classes(silent=True)
        self._refresh_classes()
        self._refresh_box_class()
        self.log(f"已复制物料：{orig} → {new}（编号 {self.sel_class + 1}，"
                 f"已继承说明与属性，未复制标注框；可双击改名）")

    def edit_class_properties(self, idx=None):
        """编辑物料属性：名称、说明及本体本质属性（品类/材质/形态/结构/用途）。"""
        if idx is None:
            sel = self._tree_sel_indices()
            if len(sel) != 1:
                self.log("请先在物料列表中选中一个物料，再点「属性」编辑（也可双击物料）")
                return
            idx = sel[0]
        if not (0 <= idx < len(self.classes)):
            return
        old_name = self.classes[idx]
        cur_meta = dict(self.material_metas.get(old_name) or {})
        cur_desc = self.material_descs.get(old_name, "")
        val = self._ask_material_props(old_name, cur_desc, cur_meta,
                                       ref_path=self._class_ref_path(old_name))
        if not val:
            return
        new_name, desc, meta = val
        if meta.get("kind"):
            meta["kind"] = self._remember_kind(meta["kind"])
        if new_name != old_name:
            if new_name in self.classes:
                messagebox.showwarning("名称重复", f"物料「{new_name}」已存在，请使用另一个名称。",
                                       parent=self.root)
                return
            self.classes[idx] = new_name
            self.material_descs.pop(old_name, None)
            self.material_metas.pop(old_name, None)
            if self.project_root is not None:
                try:
                    pid = self._project_id()
                    if pid:
                        self.project_store.rename_alias_canonical(pid, old_name, new_name)
                except Exception:
                    pass
        self.material_descs[new_name] = desc
        if meta:
            self.material_metas[new_name] = meta
        else:
            self.material_metas.pop(new_name, None)
        self.save_classes(silent=True)
        self._refresh_classes()
        self._refresh_status()
        if self.project_root is not None:
            self._load_manifest()  # 物料描述/元数据变化后刷新基准视图
        meta_txt = "，".join(f"{zh}:{meta[k]}" for k, zh in ONTOLOGY_COLUMNS if meta.get(k))
        renamed = f"（{old_name} → {new_name}）" if new_name != old_name else ""
        self.log(f"已更新物料属性：{new_name}{renamed}"
                 + (f"（{meta_txt}）" if meta_txt else "（未填本体属性）"))

    def _ask_material_props(self, name, desc, meta, ref_path=None, is_new=False):
        """物料属性编辑窗（is_new=True 为新增物料）：返回 (名称, 说明, 元数据dict) 或 None。"""
        px = self._px
        win = tk.Toplevel(self.root)
        win.title("新增物料" if is_new else "物料属性")
        win.configure(bg=PANEL)
        win.transient(self.root)
        win.resizable(False, False)
        preview_wrap = tk.Frame(win, bg=PANEL)
        preview_wrap.pack(fill="x")
        self._mat_props_ctl = None

        def build_preview(items, focus_idx=0):
            old = getattr(self, "_mat_props_ctl", None)
            if old is not None:
                try:
                    old["cancel"]()
                except Exception:
                    pass
            self._mat_props_ctl = None
            for w in preview_wrap.winfo_children():
                w.destroy()
            if not items:
                if not is_new:
                    tk.Label(preview_wrap, text="暂无示例图（该物料还没有标注框）",
                             bg=PANEL, fg=DIM, font=FONT_S, anchor="w").pack(
                        fill="x", padx=px(16), pady=(px(12), 0))
                return
            top_row = tk.Frame(preview_wrap, bg=PANEL)
            top_row.pack(fill="x", padx=px(16), pady=(px(12), 0))
            hrow = tk.Frame(top_row, bg=PANEL)
            hrow.pack(fill="x")
            tk.Frame(hrow, bg=GREEN, width=px(3), height=px(14)).pack(
                side="left", padx=(0, px(6)))
            tk.Label(hrow, text="示意图", bg=PANEL, fg=TEXT, font=FONT_B).pack(side="left")
            tk.Label(hrow, text=f" · {name}（{len(items)} 张）", bg=PANEL, fg=DIM,
                     font=FONT_S).pack(side="left")
            tk.Label(hrow, text="轮播 · 原图按标注框裁出，等比不拉伸 · 右上角 × 移除",
                     bg=PANEL, fg=MUTED, font=FONT_S).pack(side="right")
            holder = tk.Frame(top_row, bg=PANEL)
            holder.pack(fill="x", pady=(px(6), 0))

            def on_del(sample):
                ctl0 = getattr(self, "_mat_props_ctl", None)
                cur = ctl0["state"]["i"] if ctl0 else 0
                if not self._hide_ref_sample(name, sample):
                    return
                rest = self._material_samples(name)
                build_preview(rest, min(cur, max(0, len(rest) - 1)))

            ctl = self._build_ref_carousel(
                holder, items, px(240), px(160), on_open=None, anchor="center",
                on_delete=on_del,
                tip="示意图轮播（从原图按标注框裁出，等比不拉伸）；左右箭头翻看，"
                    "右上角 × 移除不适合的示意图")
            self._mat_props_ctl = ctl
            if ctl is not None and focus_idx > 0:
                ctl["show"](focus_idx)

        if not is_new:
            init_items = []
            try:
                init_items = list(self._material_samples(name))
            except Exception:
                init_items = []
            if not init_items and ref_path:
                try:
                    with Image.open(ref_path) as src:
                        init_items = [{"img": None, "box": None,
                                       "ref": Path(ref_path).name,
                                       "crop": src.convert("RGB")}]
                except Exception:
                    init_items = []
            build_preview(init_items, 0)
        body = tk.Frame(win, bg=PANEL)
        body.pack(fill="both", expand=True, padx=px(16), pady=px(14))
        body.columnconfigure(1, weight=1)
        tk.Label(body, text="新增物料" if is_new else "编辑物料属性",
                 bg=PANEL, fg=TEXT, font=FONT_H).grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, px(2)))
        tk.Label(body, text="品类/材质/形态/结构/用途 属本体本质属性，跨照片稳定，用于区分物料与命名；"
                           "不要填颜色、大小、方位、动作等随照片变化的偶然属性。",
                 bg=PANEL, fg=DIM, font=FONT_S, wraplength=px(440), justify="left").grid(
            row=1, column=0, columnspan=2, sticky="w", pady=(0, px(8)))

        def _field(row, label, value):
            tk.Label(body, text=label, bg=PANEL, fg=DIM, font=FONT_S).grid(
                row=row, column=0, sticky="w", pady=px(4))
            var = tk.StringVar(value=value or "")
            ent = tk.Entry(body, textvariable=var, width=36, bg=FIELD, fg=TEXT,
                           insertbackground=TEXT, bd=0, relief="flat", highlightthickness=1,
                           highlightbackground=BORDER, highlightcolor=GREEN, font=FONT_S)
            ent.grid(row=row, column=1, sticky="ew", padx=(px(10), 0), pady=px(4), ipady=px(4))
            return var, ent

        name_var, name_ent = _field(2, "物料名称", name)
        desc_var, _ = _field(3, "说明（可选）", desc)
        hint_map = {
            "kind": "品类（如 盒 / 袋 / 板 / 杆 / 支架）",
            "material": "材质（如 纸质 / 塑料 / 金属 / 泡沫）",
            "form": "形态（如 方形 / 长条形 / 圆柱形 / 片状）",
            "structure": "结构（如 带盖 / 带孔 / 折叠 / 捆扎，可空）",
            "function": "用途（如 包装 / 承载 / 分隔 / 固定，可空）",
        }
        meta_vars = {}
        pid = self._project_id()
        try:
            kind_words = list(self.project_store.kind_vocab(pid)) if pid else []
        except Exception:
            kind_words = []
        for i, (key, zh) in enumerate(ONTOLOGY_COLUMNS):
            row = 4 + i
            if key == "kind":
                tk.Label(body, text=zh, bg=PANEL, fg=DIM, font=FONT_S).grid(
                    row=row, column=0, sticky="w", pady=px(4))
                var = tk.StringVar(value=(meta or {}).get(key, "") or "")
                combo = DarkCombo(body, textvariable=var, width=34)
                combo.configure(values=kind_words)
                combo.grid(row=row, column=1, sticky="ew", padx=(px(10), 0), pady=px(4))
                # 下拉展开时 Enter 只确认选中项，不连带触发窗口「保存」
                combo.entry.unbind("<Return>")

                def _combo_return(_e=None, c=combo):
                    if c._popup is not None and c._shown:
                        c._on_return()
                        return "break"
                    return None

                combo.entry.bind("<Return>", _combo_return)
                self._attach_tip(combo.entry,
                                 "品类：点右侧箭头从项目品类词表选择，或直接输入新词"
                                 "（保存时自动加入词表并作为新分组）")
                meta_vars[key] = var
            else:
                meta_vars[key], _ = _field(row, zh, (meta or {}).get(key, ""))
        tk.Label(body, text="品类可从项目词表下拉选择，也可输入新词（保存时自动加入词表）；"
                           "可选字段留空即可；字段含义：" + "；".join(
            f"{zh}—{hint_map.get(key, zh)}" for key, zh in ONTOLOGY_COLUMNS),
            bg=PANEL, fg=DIM, font=FONT_S, wraplength=px(480),
            justify="left").grid(row=4 + len(ONTOLOGY_COLUMNS), column=0, columnspan=2,
                                 sticky="w", pady=(px(4), 0))
        result = {"val": None}

        def ok(_e=None):
            nm = name_var.get().strip()
            if not nm:
                messagebox.showwarning("物料名称不能为空", "请填写物料名称。", parent=win)
                name_ent.focus_set()
                return
            m = {k: v.get().strip() for k, v in meta_vars.items() if v.get().strip()}
            result["val"] = (nm, desc_var.get().strip(), m)
            win.destroy()

        btns = tk.Frame(body, bg=PANEL)
        btns.grid(row=5 + len(ONTOLOGY_COLUMNS), column=0, columnspan=2, sticky="ew",
                  pady=(px(12), 0))
        self._btn(btns, "保存", ok, green=True).pack(side="right")
        self._btn(btns, "取消", win.destroy).pack(side="right", padx=(0, px(8)))
        win.bind("<Return>", ok)
        win.bind("<Escape>", lambda e: win.destroy())
        win.update_idletasks()
        w = max(px(520), win.winfo_reqwidth())
        h = win.winfo_reqheight()
        x = max(0, self.root.winfo_rootx() + (self.root.winfo_width() - w) // 2)
        y = max(0, self.root.winfo_rooty() + (self.root.winfo_height() - h) // 2)
        win.geometry(f"{w}x{h}+{x}+{y}")
        win.grab_set()
        win.focus_set()
        self.root.wait_window(win)
        return result["val"]

    def _ask_merge_target(self, names):
        """合并物料：弹出深色小窗选择保留的主名，返回主名或 None。"""
        px = self._px
        win = tk.Toplevel(self.root)
        win.title("合并物料")
        win.configure(bg=PANEL)
        win.transient(self.root)
        win.resizable(False, False)
        tk.Label(win, text="合并物料", bg=PANEL, fg=TEXT, font=FONT_H).pack(
            anchor="w", padx=px(16), pady=(px(14), px(2)))
        tk.Label(win, text="选中的物料视为同一种，其余物料的标注框将统一改为所选主名：",
                 bg=PANEL, fg=DIM, font=FONT_S).pack(anchor="w", padx=px(16))
        lb = tk.Listbox(win, bg=FIELD, fg=TEXT, font=FONT_S, bd=0, highlightthickness=1,
                        highlightbackground=BORDER, highlightcolor=GREEN,
                        selectbackground=GREEN_DIM, selectforeground=GREEN,
                        activestyle="none", exportselection=False,
                        height=min(len(names), 8), width=30)
        lb.pack(fill="x", padx=px(16), pady=(px(8), px(4)))
        for n in names:
            lb.insert("end", n)
        lb.selection_set(0)
        result = {"name": None}

        def ok(_e=None):
            sel = lb.curselection()
            if sel:
                result["name"] = names[sel[0]]
            win.destroy()

        row = tk.Frame(win, bg=PANEL)
        row.pack(fill="x", padx=px(16), pady=px(14))
        self._btn(row, "合并", ok, green=True).pack(side="right")
        self._btn(row, "取消", win.destroy).pack(side="right", padx=(0, px(8)))
        lb.bind("<Double-Button-1>", ok)
        win.bind("<Return>", ok)
        win.bind("<Escape>", lambda e: win.destroy())
        win.update_idletasks()
        w = max(px(340), win.winfo_reqwidth())
        h = win.winfo_reqheight()
        x = max(0, self.root.winfo_rootx() + (self.root.winfo_width() - w) // 2)
        y = max(0, self.root.winfo_rooty() + (self.root.winfo_height() - h) // 2)
        win.geometry(f"{w}x{h}+{x}+{y}")
        win.grab_set()
        win.focus_set()
        self.root.wait_window(win)
        return result["name"]

    def merge_classes(self):
        """把选中的多个同物异名物料合并为一个：改写全部标注文件并保存，并登记别名。"""
        sel = self._tree_sel_indices()
        if len(sel) < 2:
            self.log("请先在物料列表中选中至少两个要合并的物料（Ctrl/Shift 可多选）")
            return
        names = [self.classes[i] for i in sel if 0 <= i < len(self.classes)]
        target = self._ask_merge_target(names)
        if not target or target not in self.classes:
            return
        target_idx = self.classes.index(target)
        sources = [self.classes.index(n) for n in names
                   if n != target and n in self.classes]
        if not sources:
            return
        src_set = set(sources)
        if self.dirty:
            self.save_labels(silent=True)
        # 旧索引→新索引：被合并类别指向主名的新索引，其余保持相对顺序
        new_index, ni = {}, 0
        for i in range(len(self.classes)):
            if i in src_set:
                continue
            new_index[i] = ni
            ni += 1
        for s in sources:
            new_index[s] = new_index[target_idx]
        changed_boxes = 0
        for p in self.images:
            lp = self._label_path(p)
            if not lp.exists():
                continue
            lines, changed = [], False
            for ln in lp.read_text("utf-8").splitlines():
                f = ln.split()
                if len(f) < 5:
                    continue
                c = int(float(f[0]))
                if c in src_set:
                    changed = True
                    changed_boxes += 1
                f[0] = str(new_index.get(c, 0))
                lines.append(" ".join(f))
            if changed:
                lp.write_text("".join(k + "\n" for k in lines), "utf-8")
        # 主名描述/元数据：主名没有时借用第一个有内容的来源物料
        desc = self.material_descs.get(target, "")
        meta = dict(self.material_metas.get(target) or {})
        for s in sources:
            sn = self.classes[s]
            if not desc and self.material_descs.get(sn, ""):
                desc = self.material_descs.get(sn, "")
            if not meta and self.material_metas.get(sn):
                meta = dict(self.material_metas.get(sn) or {})
        source_names = [self.classes[s] for s in sources]
        self.classes = [c for i, c in enumerate(self.classes) if i not in src_set]
        self.material_descs = {c: (desc if c == target else self.material_descs.get(c, ""))
                               for c in self.classes}
        self.material_metas = {c: (dict(meta) if c == target
                                   else dict(self.material_metas.get(c) or {}))
                               for c in self.classes}
        self.counts = [0] * len(self.classes)
        if 0 <= self.cur < len(self.images):
            self.boxes = [[new_index.get(b[0], 0), *b[1:]] for b in self.boxes]
        self.sel_class = max(0, min(self.sel_class, len(self.classes) - 1))
        self.sel_box = -1
        self._refresh_counts()
        self._refresh_classes()
        self._refresh_list()
        self._redraw()
        self._refresh_status()
        self.save_classes(silent=True)
        self._prune_unused_kinds()
        if self.project_root is not None:
            try:
                pid = self._project_id()
                if pid:
                    self.project_store.add_material_aliases(
                        pid, {n: target for n in source_names})
                self._purge_material_artifacts(source_names)
                self._load_manifest()  # 别名/物料变更后刷新基准视图
            except Exception as e:
                self.log(f"别名登记失败：{e}")
        self._refresh_classes()
        self.log(f"已合并物料：{'、'.join(source_names)} → {target}"
                 f"（改写标注框 {changed_boxes} 个）")

    def delete_class(self):
        sel = self._tree_sel_indices()
        if not sel:
            self.log("请先在物料列表中选中要删除的物料")
            return
        removed = set(sel)
        names = [self.classes[i] for i in sel]
        prompt = (f"删除物料「{names[0]}」及其全部标注框？" if len(names) == 1
                  else f"删除选中的 {len(names)} 个物料及其全部标注框？\n{'、'.join(names)}")
        if not messagebox.askyesno("删除物料", prompt, parent=self.root):
            return
        # 旧索引→新索引映射（跳过被删类别），保证剩余框索引不错位
        new_index, ni = {}, 0
        for i in range(len(self.classes)):
            if i not in removed:
                new_index[i] = ni
                ni += 1
        for p in self.images:
            lp = self._label_path(p)
            if not lp.exists():
                continue
            keep = []
            for ln in lp.read_text("utf-8").splitlines():
                f = ln.split()
                if len(f) < 5:
                    continue
                c = int(float(f[0]))
                if c in removed:
                    continue
                f[0] = str(new_index[c])
                keep.append(" ".join(f))
            lp.write_text("".join(k + "\n" for k in keep), "utf-8")
        self.boxes = [[new_index[b[0]], *b[1:]] for b in self.boxes if b[0] not in removed]
        self.classes = [c for i, c in enumerate(self.classes) if i not in removed]
        for n in names:
            self.material_descs.pop(n, None)
            self.material_metas.pop(n, None)
        self.sel_class = max(0, min(self.sel_class, len(self.classes) - 1))
        self.sel_box = -1
        self._refresh_counts()
        self._refresh_classes()
        self._refresh_list()
        self._redraw()
        self._refresh_status()
        self.save_classes(silent=True)
        self._prune_unused_kinds()
        if self.project_root is not None:
            self._purge_material_artifacts(names)
            self._load_manifest()  # 统一物料清单变更后刷新基准视图
        self._refresh_classes()
        self.log(f"已删除物料「{'、'.join(names)}」及其标注")

    def import_material_list(self):
        """从物料清单文件（xlsx/csv/txt/json）导入物料名，合并到当前项目物料表。"""
        if self.dataset_root is None or not self.dataset_root.is_dir():
            messagebox.showwarning("请先打开项目", "请先新建或打开一个项目，再导入物料清单。",
                                   parent=self.root)
            return
        f = filedialog.askopenfilename(
            parent=self.root, title="导入物料清单",
            initialdir=self._pick_start_dir(),
            filetypes=[("物料清单", "*.xlsx *.xlsm *.csv *.txt *.json"),
                       ("所有文件", "*.*")])
        if not f:
            return
        try:
            entries = read_material_entries(f)
        except Exception as e:
            messagebox.showerror("导入失败", f"读取物料清单失败：{e}", parent=self.root)
            return
        if not entries:
            messagebox.showwarning("导入物料清单", "文件中没有读取到任何物料名称。",
                                   parent=self.root)
            self.log(f"物料清单为空：{f}")
            return
        names = [e[0] for e in entries]
        desc_in = {e[0]: e[1] for e in entries if len(e) > 1 and e[1]}
        meta_in = {e[0]: e[2] for e in entries if len(e) > 2 and e[2]}
        added = [n for n in names if n not in self.classes]
        existing = len(names) - len(added)
        desc_changed = False
        for n, d in desc_in.items():
            if n in self.classes and d and self.material_descs.get(n, "") != d:
                self.material_descs[n] = d
                desc_changed = True
        meta_changed = 0
        for n, m in meta_in.items():
            cur = self.material_metas.get(n) or {}
            merged = dict(cur)
            merged.update({k: v for k, v in m.items() if v})
            if merged != cur:
                self.material_metas[n] = merged
                meta_changed += 1
        if added:
            self.classes.extend(added)
            for n in added:
                self.material_descs[n] = desc_in.get(n, "")
                self.material_metas.setdefault(n, {})
            self.counts.extend([0] * len(added))
        if added or desc_changed or meta_changed:
            self.save_classes(silent=True)
            if added:
                self._refresh_counts()
                self._refresh_classes()
                self._refresh_status()
        if self.project_root is not None:
            self._load_manifest()  # 统一物料清单变化后刷新基准视图（名称/描述/元数据）
        self.log(f"导入物料清单：共 {len(names)} 个，新增 {len(added)} 个"
                 + (f"，已存在 {existing} 个" if existing else "")
                 + ("，更新说明 %d 个" % len(desc_in) if desc_changed else "")
                 + ("，导入本体元数据 %d 个" % meta_changed if meta_changed else ""))

    def export_material_template(self):
        """导出物料清单模板（xlsx；预填现有物料，可直接增改后回导）。"""
        base = Path(self._pick_start_dir())
        f = filedialog.asksaveasfilename(
            parent=self.root, title="导出物料清单模板",
            initialdir=str(base), initialfile=MATERIAL_TEMPLATE_NAME,
            defaultextension=".xlsx",
            filetypes=[("Excel 工作簿", "*.xlsx"), ("CSV 文件", "*.csv")])
        if not f:
            return
        try:
            out = write_material_template(f, classes=self.classes,
                                          descs=self.material_descs,
                                          metas=self.material_metas)
        except PermissionError:
            # 目标文件被占用（常见于该模板仍在 Excel 中打开）：自动改存为带时间戳的新文件
            fp = Path(f)
            alt = fp.with_name(f"{fp.stem}_{time.strftime('%H%M%S')}{fp.suffix}")
            try:
                out = write_material_template(str(alt), classes=self.classes,
                                              descs=self.material_descs,
                                              metas=self.material_metas)
                self.log(f"目标文件被占用（可能正在 Excel 中打开），已改存为：{out}")
            except Exception as e2:
                self.log(f"导出物料清单模板失败：{e2}")
                messagebox.showerror("导出失败", f"导出模板失败：{e2}", parent=self.root)
                return
        except Exception as e:
            self.log(f"导出物料清单模板失败：{e}")
            messagebox.showerror("导出失败", f"导出模板失败：{e}", parent=self.root)
            return
        self.log(f"已导出物料清单模板：{out}"
                 + (f"（预填现有 {len(self.classes)} 个物料）" if self.classes else ""))
        messagebox.showinfo("导出模板", f"模板已保存：\n{out}", parent=self.root)

    def save_classes(self, silent=False):
        """保存统一物料清单：数据库（项目模式，唯一权威）+ classes.txt + data.yaml。"""
        if self.dataset_root is None:
            if not silent:
                self.log("请先选择图片目录")
            return
        if self.project_root is not None:
            try:
                self.projects.save_materials(
                    self.project_root,
                    [(c, self.material_descs.get(c, ""), self.material_metas.get(c, {}))
                     for c in self.classes])
            except Exception as e:
                self.log(f"物料清单写入数据库失败：{e}")
        write_classes(self.dataset_root, self.classes)
        self._write_data_yaml()
        if not silent:
            self.log(f"已保存物料表（{len(self.classes)} 个）与 data.yaml")

    def _write_data_yaml(self):
        write_data_yaml(self.dataset_root, self.image_dir, self.classes)

    # ---- 画布 ----
    def _schedule_fit(self, _e=None):
        if self._fit_job is not None:
            try:
                self.root.after_cancel(self._fit_job)
            except Exception:
                pass
        self._fit_job = self.root.after(70, self._fit_now)

    def _fit_now(self):
        self._fit_job = None
        self._fit_and_redraw()

    def _fit_and_redraw(self, force=False):
        if self.pil is None:
            self.photo = None
            self._fit_key = None
            self._redraw()
            return
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        iw, ih = self.pil.size
        s = min(cw / iw, ch / ih)
        dw, dh = max(1, int(iw * s)), max(1, int(ih * s))
        ox, oy = (cw - dw) // 2, (ch - dh) // 2
        key = (id(self.pil), ox, oy, dw, dh)
        if not force and key == self._fit_key and self.photo is not None:
            return
        self._fit_key = key
        self.disp = (ox, oy, dw, dh)
        if s < 1:
            im = self.pil.resize((dw, dh), Image.LANCZOS, reducing_gap=2.0)
        else:
            im = self.pil.resize((dw, dh), Image.BICUBIC)
        self.photo = ImageTk.PhotoImage(im)
        self._redraw()

    def _redraw(self):
        c = self.canvas
        c.delete("all")
        if hasattr(self, "box_class_combo"):
            self._refresh_box_class()
        if self.photo is not None:
            ox, oy, dw, dh = self.disp
            c.create_image(ox, oy, anchor="nw", image=self.photo)
        ox, oy, dw, dh = self.disp
        if dw <= 0:
            return
        lw = max(1, self._px(2))
        lw1 = max(1, self._px(1))
        dash = (self._px(4), self._px(3))
        off = self._px(4)
        rad = max(2, self._px(3))
        if self.verify:
            for name, score, (x, y, w, h) in self.verify_boxes:
                px, py, pw, ph = ox + x * dw, oy + y * dh, w * dw, h * dh
                no = self.classes.index(name) + 1 if name in self.classes else None
                vcolor = class_color(no - 1) if no else GREEN
                c.create_rectangle(px, py, px + pw, py + ph, outline=vcolor, width=lw)
                c.create_text(px, py - off, anchor="sw", fill=vcolor, font=FONT_S,
                              text=(f"{no}  " if no else "") + f"{name} {score:.2f}")
            return
        reveal = self._slide_reveal
        for i, (cls, x, y, w, h) in enumerate(self.boxes):
            if reveal is not None and i >= reveal[1]:
                break  # 幻灯片入场动画：标注框随扫描进度逐个显现
            px, py, pw, ph = ox + x * dw, oy + y * dh, w * dw, h * dh
            color = class_color(cls)
            sel = (i == self.sel_box)
            c.create_rectangle(px, py, px + pw, py + ph, outline=color,
                               width=(lw * 2 if sel else lw))
            if 0 <= cls < len(self.classes):
                label = f"{cls + 1}  {self.classes[cls]}"
            else:
                label = "未指定物料"
            c.create_text(px, py - off, anchor="sw", fill=color, font=FONT_S, text=label)
        for (x, y, w, h) in self.track_hl:
            px, py, pw, ph = ox + x * dw, oy + y * dh, w * dw, h * dh
            c.create_rectangle(px, py, px + pw, py + ph, outline=YELLOW, width=lw, dash=dash)
        if self.mode == "select" and 0 <= self.sel_box < len(self.boxes):
            hs = max(3, self._px(4))
            for hx, hy in self._handle_points(self.sel_box):
                c.create_rectangle(hx - hs, hy - hs, hx + hs, hy + hs,
                                   fill=YELLOW, outline="#0a0a0a")
            cx, cy, r = self._badge_geom(self.sel_box)
            c.create_oval(cx - r, cy - r, cx + r, cy + r, fill="#ef4444",
                          outline="#0a0a0a")
            c.create_text(cx, cy, text="×", fill="#ffffff",
                          font=("Microsoft YaHei UI", 9, "bold"))
        if self.drag and self.drag["kind"] == "draw":
            x0, y0, x1, y1 = (self.drag[k] for k in ("x0", "y0", "x1", "y1"))
            px, py = ox + min(x0, x1) * dw, oy + min(y0, y1) * dh
            c.create_rectangle(px, py, px + abs(x1 - x0) * dw, py + abs(y1 - y0) * dh,
                               outline=YELLOW, width=lw1, dash=dash)
        if self.poly:
            pts = [(ox + px * dw, oy + py * dh) for px, py in self.poly]
            hover = None
            if self.poly_hover is not None:
                hover = (ox + self.poly_hover[0] * dw, oy + self.poly_hover[1] * dh)
            if len(pts) >= 2:
                c.create_line(*[v for p in pts for v in p], fill=GREEN, width=lw)
            if len(pts) >= 3:
                c.create_line(pts[-1][0], pts[-1][1], pts[0][0], pts[0][1],
                              fill=YELLOW, width=lw1, dash=dash)
            if hover is not None:
                c.create_line(pts[-1][0], pts[-1][1], hover[0], hover[1],
                              fill=GREEN, width=lw)
                if len(pts) >= 2:
                    c.create_line(hover[0], hover[1], pts[0][0], pts[0][1],
                                  fill=YELLOW, width=lw1, dash=dash)
            for pt in pts:
                c.create_oval(pt[0] - rad, pt[1] - rad, pt[0] + rad, pt[1] + rad,
                              fill=GREEN, outline="#0a0a0a")

    # ---- 验证 / 部署 ----
    def toggle_verify(self):
        self.verify = not self.verify
        self.verify_boxes = []
        self._refresh_verify_bar()
        self._refresh_chips()
        self._redraw()
        if self.verify:
            if not self.onnx_path:
                self._auto_select_model(notify=True)
            if self.onnx_path:
                self.run_verify()
            else:
                self.log("验证模式：当前项目还没有训练生成的模型，请先完成训练（或点「切换模型」选择已有 onnx）")

    def pick_model(self):
        f = filedialog.askopenfilename(parent=self.root, title="切换验证/部署模型（ONNX）",
                                       initialdir=self._model_pick_dir(),
                                       filetypes=[("ONNX", "*.onnx")])
        if f:
            self.onnx_path = f
            self._vmodel.clear()
            self._refresh_verify_bar()
            self._refresh_chips()
            if self.verify:
                self.run_verify()

    def _conf_changed(self, _v=None):
        if hasattr(self, "conf_val_label"):
            self.conf_val_label.configure(text=f"{int(self.conf_var.get())}%")
        if self.verify and self.onnx_path:
            self.run_verify()

    def run_verify(self):
        if self.verify_busy or self.cur < 0 or not self.onnx_path:
            return
        self.verify_busy = True
        img, conf, path = str(self.images[self.cur]), self.conf_var.get() / 100.0, self.onnx_path
        threading.Thread(target=self._verify_worker, args=(path, img, conf),
                         daemon=True).start()

    def _verify_worker(self, path, img_path, conf):
        """直接用 onnxruntime 做 YOLO 推理（letterbox + NMS），不走 ultralytics，
        避免它检测到 GPU 后尝试联网自动安装 onnxruntime-gpu 导致卡死无响应。"""
        try:
            import ast as _ast
            import onnxruntime as ort
            cached = self._vmodel.get(path)
            if cached is None:
                so = ort.SessionOptions()
                so.log_severity_level = 3
                sess = ort.InferenceSession(path, sess_options=so,
                                            providers=["CPUExecutionProvider"])
                meta = sess.get_modelmeta().custom_metadata_map or {}
                names = {}
                if meta.get("names"):
                    try:
                        names = {int(k): str(v) for k, v in
                                 _ast.literal_eval(meta["names"]).items()}
                    except Exception:
                        names = {}
                inp = sess.get_inputs()[0]
                imgsz = next((int(v) for v in inp.shape[2:]
                              if isinstance(v, int) and v > 0), 640)
                cached = (sess, names, imgsz, inp.name)
                self._vmodel[path] = cached
            sess, names, imgsz, in_name = cached
            im = Image.open(img_path).convert("RGB")
            iw, ih = im.size
            s = min(imgsz / iw, imgsz / ih)
            nw, nh = max(1, int(round(iw * s))), max(1, int(round(ih * s)))
            resized = im.resize((nw, nh), Image.BILINEAR)
            canvas = Image.new("RGB", (imgsz, imgsz), (114, 114, 114))
            padx, pady = (imgsz - nw) // 2, (imgsz - nh) // 2
            canvas.paste(resized, (padx, pady))
            blob = (np.asarray(canvas, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
            out = sess.run(None, {in_name: blob})[0]
            if out.ndim == 3:
                out = out[0]
            if out.shape[0] < out.shape[1]:
                out = out.T  # (8400, 4+nc)
            x1s = out[:, 0] - out[:, 2] / 2
            y1s = out[:, 1] - out[:, 3] / 2
            x2s = out[:, 0] + out[:, 2] / 2
            y2s = out[:, 1] + out[:, 3] / 2
            cls_scores = out[:, 4:]
            cand = []
            if cls_scores.size:
                if cls_scores.max() > 1.0001:
                    cls_scores = 1.0 / (1.0 + np.exp(-cls_scores))
                cids = cls_scores.argmax(axis=1)
                sc = cls_scores[np.arange(len(cls_scores)), cids]
                keep = np.where(sc >= conf)[0]
                for i in keep:
                    cand.append((int(cids[i]), float(sc[i]),
                                 [float(x1s[i]), float(y1s[i]), float(x2s[i]), float(y2s[i])]))
            # 按类别做 NMS（IoU 阈值 0.7，与 ultralytics 默认一致）
            result = []
            for c in sorted({c for c, _, _ in cand}):
                idxs = sorted([k for k, (cc, _, _) in enumerate(cand) if cc == c],
                              key=lambda k: cand[k][1], reverse=True)
                sel = []
                for k in idxs:
                    b = cand[k][2]
                    ok = True
                    for j in sel:
                        bb = cand[j][2]
                        ix1, iy1 = max(b[0], bb[0]), max(b[1], bb[1])
                        ix2, iy2 = min(b[2], bb[2]), min(b[3], bb[3])
                        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                        a1 = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
                        a2 = max(1e-6, (bb[2] - bb[0]) * (bb[3] - bb[1]))
                        if inter / (a1 + a2 - inter) > 0.7:
                            ok = False
                            break
                    if ok:
                        sel.append(k)
                for k in sel:
                    _, score, b = cand[k]
                    bx1 = max(0.0, min(iw, (b[0] - padx) / s))
                    by1 = max(0.0, min(ih, (b[1] - pady) / s))
                    bx2 = max(0.0, min(iw, (b[2] - padx) / s))
                    by2 = max(0.0, min(ih, (b[3] - pady) / s))
                    if bx2 - bx1 < 1 or by2 - by1 < 1:
                        continue
                    result.append((names.get(c, str(c)), score,
                                   (bx1 / iw, by1 / ih, (bx2 - bx1) / iw, (by2 - by1) / ih)))
            self.q.put(("verify", result))
        except Exception as e:
            self.q.put(("log", f"验证失败：{e}"))
        finally:
            self.verify_busy = False

    def deploy(self):
        if not self.onnx_path or not self.classes:
            self.log("部署需要已选模型与物料表")
            return
        root = find_runtime_root()
        if root is None:
            self.log("未找到运行根（含 common 的目录），无法部署")
            return
        md = root / "common" / "models"
        md.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.onnx_path, md / "best_opset17.onnx")
        (md / "classes.json").write_text(json.dumps(
            {"classes": self.classes, "num_classes": len(self.classes),
             "onnx_file": "best.onnx", "source": "label_trainer"},
            ensure_ascii=False, indent=2), "utf-8")
        self.log(f"已部署到识别端：{md}")

    # ---- 训练 ----
    def open_cfg(self):
        win = tk.Toplevel(self.root)
        win.title("训练参数配置")
        win.configure(bg=PANEL)
        win.transient(self.root)
        vars_ = {}
        for i, (key, label) in enumerate([("model", "基础模型"), ("epochs", "轮数"),
                                          ("imgsz", "输入尺寸"), ("batch", "批大小"),
                                          ("device", "设备 auto/0/cpu")]):
            tk.Label(win, text=label, bg=PANEL, fg=TEXT, font=FONT_S).grid(
                row=i, column=0, sticky="w", padx=10, pady=4)
            v = tk.StringVar(value=str(self.cfg[key]))
            tk.Entry(win, textvariable=v, bg=FIELD, fg=TEXT, insertbackground=TEXT,
                     bd=0, highlightthickness=1, highlightbackground=BORDER,
                     width=24).grid(row=i, column=1, padx=10, pady=4)
            vars_[key] = v

        def ok():
            try:
                self.cfg = {"model": vars_["model"].get().strip(),
                            "epochs": int(vars_["epochs"].get()),
                            "imgsz": int(vars_["imgsz"].get()),
                            "batch": int(vars_["batch"].get()),
                            "device": vars_["device"].get().strip()}
            except ValueError:
                messagebox.showerror("参数错误", "轮数/尺寸/批大小须为整数", parent=win)
                return
            win.destroy()
            self.log(f"训练参数：{self.cfg}")
        self._btn(win, "保存", ok, green=True).grid(row=5, column=0, columnspan=2,
                                                   pady=10)

    def start_train(self):
        if self.train_proc is not None:
            self.log("训练已在运行")
            return
        if not self.images or not self.classes:
            messagebox.showwarning("无法训练", "请先导入图片并添加物料", parent=self.root)
            return
        if sum(self.counts) == 0:
            messagebox.showwarning("无法训练", "还没有任何标注框", parent=self.root)
            return
        if self.dirty:
            self.save_labels(silent=True)
        self.save_classes()
        cmd = [sys.executable, "-u", str(BACKEND),
               "--data", str(self.dataset_root / "data.yaml"),
               "--model", self.cfg["model"], "--epochs", str(self.cfg["epochs"]),
               "--imgsz", str(self.cfg["imgsz"]), "--batch", str(self.cfg["batch"]),
               "--device", self.cfg["device"],
               "--project", str(self.dataset_root / "runs"), "--name", "train",
               "--opset", "17"]
        self.log("启动训练：" + " ".join(cmd[2:]))
        self.train_proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            encoding="utf-8", errors="replace", creationflags=NO_WINDOW)
        self.train_stage = "训练启动中..."
        self._train_model_exported = False
        self.stage_label.configure(text=self.train_stage)
        self.progress.configure(value=0)
        self._refresh_chips()
        threading.Thread(target=self._read_train, daemon=True).start()

    def _read_train(self):
        proc = self.train_proc
        for line in proc.stdout:
            self.q.put(("train", line.rstrip("\n")))
        proc.wait()
        self.q.put(("train_exit", proc.returncode))

    def stop_train(self):
        if self.train_proc is not None:
            self.train_proc.terminate()
            self.log("已发送停止训练指令")

    def _cuda_check(self):
        try:
            p = subprocess.run([sys.executable, "-u", str(BACKEND), "--check"],
                               capture_output=True, text=True, encoding="utf-8",
                               errors="replace", creationflags=NO_WINDOW, timeout=120)
            for ln in (p.stdout or "").splitlines():
                if ln.startswith("LOG "):
                    self.q.put(("log", ln[4:]))
        except Exception as e:
            self.q.put(("log", f"CUDA 检测失败：{e}"))

    def _auto_save_train_version(self):
        """训练完成后自动把当前标注、物料清单与本次训练导出的 ONNX 固化为新版本。"""
        if self.dataset_root is None or self.project_root is None:
            return None
        try:
            if self.dirty:
                self.save_labels(silent=True)
            model = None
            if getattr(self, "_train_model_exported", False) and self.onnx_path:
                p = Path(self.onnx_path)
                if p.is_file():
                    model = str(p)
            name = time.strftime("训练模型 %Y-%m-%d %H:%M:%S")
            note = "训练完成自动保存" + (f"，模型：{Path(model).name}" if model
                                          else "（本次未找到导出的模型文件）")
            vid = self.projects.create_version(self.project_root, self.images, self.classes,
                                               self.material_descs, name, note, model_file=model)
            if model:
                self.log(f"训练完成已自动保存版本 v{vid}（含模型 {Path(model).name}）：{name}")
            else:
                self.log(f"训练完成已自动保存版本 v{vid}（无模型文件）：{name}")
            return vid
        except Exception as e:
            self.log(f"训练完成自动保存版本失败：{e}")
            return None

    def _auto_save_batch_version(self, okc, total, cancelled=False):
        """批量标注结束后自动把当前标注固化为新版本，便于回退或对比。"""
        if okc <= 0 or self.dataset_root is None or self.project_root is None:
            return None
        try:
            if self.dirty:
                self.save_labels(silent=True)
            name = time.strftime("批量标注 %Y-%m-%d %H:%M:%S")
            note = f"批量标注自动保存：成功 {okc}/{total} 张" + ("（已中断）" if cancelled else "")
            vid = self.projects.create_version(self.project_root, self.images, self.classes,
                                               self.material_descs, name, note)
            self.log(f"已自动保存新版本 v{vid}：{name}（成功 {okc}/{total} 张）")
            return vid
        except Exception as e:
            self.log(f"自动保存版本失败：{e}")
            return None

    def _poll(self):
        try:
            while True:
                kind, payload = self.q.get_nowait()
                if kind == "log":
                    self.log(payload)
                elif kind == "verify":
                    self.verify_boxes = payload
                    self._redraw()
                    if payload:
                        top = max(b[1] for b in payload)
                        self.log(f"验证完成：检测到 {len(payload)} 个目标（最高置信度 {top:.0%}）")
                    else:
                        self.log("验证完成：未检测到目标（可调低置信阈值再试）")
                elif kind == "train":
                    self._on_train_line(payload)
                elif kind == "train_exit":
                    if self.train_proc is not None:
                        self.train_proc = None
                        if payload != 0 and not self.train_stage.startswith("训练完成"):
                            self.train_stage = f"训练退出（code={payload}）"
                        self.stage_label.configure(text=self.train_stage)
                        self._refresh_chips()
                elif kind == "vext":
                    idx, total, saved = payload
                    if self._vext is not None:
                        total_txt = f" / {total}" if total > 0 else ""
                        self._vext["msg"].configure(
                            text=f"已读取 {idx}{total_txt} 帧，已抽取 {saved} 帧")
                        if total > 0:
                            self._vext["bar"].configure(value=min(100.0, idx * 100.0 / total))
                elif kind == "vext_done":
                    saved, dest, err, cancelled, desc, nkeys = payload
                    dlg = self._vext["dlg"] if self._vext is not None else None
                    proj = self._vext.get("project", "") if self._vext is not None else ""
                    video_src = self._vext.get("video", "") if self._vext is not None else ""
                    self._vext = None
                    if dlg is not None:
                        try:
                            dlg.destroy()
                        except Exception:
                            pass
                    if err:
                        self.log(f"视频抽帧失败：{err}")
                        messagebox.showerror("视频抽帧失败", err, parent=self.root)
                    elif saved == 0:
                        if cancelled:
                            self.log("已取消视频抽帧")
                        else:
                            self.log("视频抽帧未得到任何帧")
                            messagebox.showwarning("视频抽帧", "没有读取到任何帧。", parent=self.root)
                    else:
                        extra = "（中途取消，保留已抽取部分）" if cancelled else ""
                        pre = f"；预选稳定关键帧 {nkeys} 个（标注时直接复用）" if nkeys else ""
                        self.log(f"视频抽帧完成：{saved} 帧（{desc}）→ {dest}{extra}{pre}")
                        pj = Path(proj) if proj else None
                        if pj is not None and pj.is_dir():
                            self._record_import("video", video_src, dest, saved, pj)
                            self.load_directory(pj)
                            self._select_first_image(Path(dest))
                        else:
                            self.load_directory(Path(dest))
                elif kind == "ai_one":
                    p, boxes, err, dt = payload
                    self._ai_busy = False
                    self._ai_mode = ""
                    self._set_ai_ui()
                    if err:
                        self.log(f"AI 标注失败（耗时 {dt:.1f} 秒）：" + err)
                        messagebox.showerror("AI 标注失败", err, parent=self.root)
                    elif not (0 <= self.cur < len(self.images) and self.images[self.cur] == p):
                        self.log("AI 标注完成，但当前已切换图片，结果未应用")
                    elif self.boxes and not messagebox.askyesno(
                            "覆盖确认",
                            f"当前图已有 {len(self.boxes)} 个标注框，是否用 AI 结果"
                            f"（{len(boxes)} 个框）替换？", parent=self.root):
                        self.log("已取消应用 AI 标注结果")
                    else:
                        self._push_undo()  # AI 覆盖前留快照，Ctrl+Z 可还原
                        boxes, added = self._apply_ai_boxes(boxes)
                        if added:
                            self.log("AI 自动新增物料：" + "、".join(added))
                        self.boxes = boxes
                        self.dirty = True
                        self.save_labels(silent=True)
                        self._redraw()
                        self._refresh_counts()
                        self._refresh_classes()
                        self._refresh_list()
                        self._refresh_status()
                        tail = "" if boxes else "（未识别到目标）"
                        dt_tag = "直接采用盘点结果" if dt < 0 else f"耗时 {dt:.1f} 秒"
                        self.log(f"AI 标注完成：{p.name} → {len(boxes)} 个框{tail}"
                                 f"（{dt_tag}）")
                elif kind == "ai_log":
                    self.log(payload)
                elif kind == "ai_save":
                    p, boxes, dt = payload
                    boxes, added = self._apply_ai_boxes(boxes)
                    if added:
                        self.log("AI 自动新增物料：" + "、".join(added))
                    lp = self._label_path(p)
                    write_label_file(lp, boxes)
                    self._set_label_cache(p, boxes)
                    # 实时同步界面：物料框数、图片列表标注标记、未标注计数、状态栏
                    for b in boxes:
                        ci = b[0]
                        if 0 <= ci < len(self.counts):
                            self.counts[ci] += 1
                    if boxes and self.unlabeled > 0:
                        self.unlabeled -= 1
                    self._batch_done_n += 1
                    self._refresh_classes()
                    # 幻灯片：哪张完成就切到哪张展示（排队匀速播放 + 扫描入场动画）
                    self._queue_slide(p, boxes)
                    self._refresh_status()
                    dt_tag = "直接采用盘点结果" if dt < 0 else f"{dt:.1f} 秒"
                    self.log(f"AI 标注 {p.name} → {len(boxes)} 个框（{dt_tag}）")
                elif kind == "ai_v2_result":
                    res, targets, elapsed = payload
                    self._apply_v2_batch_result(res, targets, elapsed)
                    self.q.put(("ai_batch_done", (len(targets), len(targets), False, elapsed)))
                elif kind == "ai_batch_done":
                    okc, total, cancelled, total_time = payload
                    self._ai_busy = False
                    self._ai_mode = ""
                    self._set_ai_ui()
                    self._refresh_counts()
                    self._refresh_classes()
                    self._refresh_list()
                    self._refresh_status()
                    tail = "（已中断）" if cancelled else ""
                    avg = (total_time / okc) if okc else 0.0
                    self.log(f"AI 批量标注结束：成功 {okc}/{total} 张{tail}，"
                             f"总耗时 {total_time:.1f} 秒，平均 {avg:.1f} 秒/张")
                    self._auto_save_batch_version(okc, total, cancelled)
                elif kind == "ai_manifest":
                    self.ai_manifest = payload
                    self._refresh_manifest_label()
                    # 盘点结果已写入物料库：以盘点返回的完整清单为准同步物料栏（替换时旧污染类名一起清掉）
                    if payload and payload.get("names"):
                        descs = payload.get("desc") or {}
                        metas = payload.get("meta") or {}
                        new_names = [n for n in payload["names"] if n]
                        changed = (new_names != self.classes)
                        self.classes = list(new_names)
                        self.material_descs = {
                            n: (descs.get(n, self.material_descs.get(n, "")) or "")
                            for n in new_names}
                        self.material_metas = {}
                        for n in new_names:
                            nm = metas.get(n) or self.material_metas.get(n) or {}
                            if nm:
                                self.material_metas[n] = dict(nm)
                        self.sel_class = 0 if new_names else -1
                        self._refresh_counts()
                        self._refresh_classes()
                        self._refresh_status()
                        self._refresh_list()
                        if changed:
                            if self.dataset_root is not None:
                                try:
                                    self.save_classes(silent=True)
                                except OSError:
                                    pass
                            self.log(f"物料清单已同步为盘点结果：共 {len(new_names)} 类")
                    if payload and payload.get("v2"):
                        self._persist_v2_result(payload)
                    if self._ai_mode == "manifest":
                        self._ai_busy = False
                        self._ai_mode = ""
                        self._set_ai_ui()
        except queue.Empty:
            pass
        # 自动保存：改完即落盘（拖动/闭合线进行中不存，松手后下一轮轮询即保存）
        if self.dirty and self.cur >= 0 and self.drag is None and not self.poly:
            self.save_labels(silent=True)
        self.root.after(100, self._poll)

    def _on_train_line(self, ln):
        if ln.startswith("EPOCH "):
            cur, total = ln.split()[1:3]
            self.progress.configure(value=int(cur) * 100.0 / max(1, int(total)))
            self.train_stage = f"训练中：epoch {cur}/{total}"
            self.stage_label.configure(text=self.train_stage)
        elif ln.startswith("VAL "):
            m50, m5095 = ln.split()[1:3]
            self.log(f"验证 mAP50={m50} mAP50-95={m5095}")
        elif ln.startswith("BEST "):
            self.log("最佳权重：" + ln[5:])
        elif ln.startswith("EXPORT "):
            self.onnx_path = ln[7:]
            self._train_model_exported = True
            self._vmodel.clear()
            self._refresh_verify_bar()
            self.log("已导出 ONNX：" + self.onnx_path)
        elif ln.startswith("DONE"):
            self.train_proc = None
            self.progress.configure(value=100)
            self.train_stage = "训练完成，可切到验证效果查看"
            self.stage_label.configure(text=self.train_stage)
            self.log("训练完成")
            self._auto_save_train_version()
            self._refresh_chips()
        elif ln.startswith("FAIL "):
            self.train_stage = "训练失败：" + ln[5:]
            self.stage_label.configure(text=self.train_stage)
            self.log(self.train_stage)
        elif ln.startswith("LOG "):
            self.log(ln[4:])
        elif ln.strip():
            self.log(ln)

    def _on_close(self):
        if self.dirty and self.cur >= 0:
            try:
                self.save_labels(silent=True)  # 关窗前兜底保存未落盘的标注
            except Exception:
                pass
        if self.train_proc is not None:
            self.train_proc.terminate()
        try:
            self.db.close()
        except Exception:
            pass
        self.root.destroy()


def main():
    enable_dpi_awareness()
    root = tk.Tk()
    app = App(root)
    if len(sys.argv) > 1 and Path(sys.argv[1]).is_dir():
        app.load_directory(Path(sys.argv[1]))
    root.mainloop()


if __name__ == "__main__":
    main()
