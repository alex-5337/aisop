"""主题调色板、动态主题变量、物料色卡、矢量图标与字体常量。

主题由 apply_theme_globals 切换；其他模块一律通过 theme.X 动态读取当前颜色。
"""
import math

from PIL import Image, ImageDraw, ImageTk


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
    "YOLO": "#ff4d8d",        # YOLO11 识别框（与标注框区分）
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
    "YOLO": "#be185d",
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
GREEN = GREEN_DIM = YELLOW = ORANGE = YOLO = CANVAS_BG = DEEP = ""
LOG_FG = LOG_TS = MUTED = ON_GREEN = ""


def apply_theme_globals(mode):
    """把指定主题写入模块级颜色变量（新建控件、画布重绘即刻生效）。"""
    global BG, PANEL, FIELD, BORDER, TEXT, DIM, GREEN, GREEN_DIM, YELLOW, ORANGE, YOLO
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
    YOLO = pal["YOLO"]
    CANVAS_BG = pal["CANVAS_BG"]
    DEEP = pal["DEEP"]
    LOG_FG = pal["LOG_FG"]
    LOG_TS = pal["LOG_TS"]
    MUTED = pal["MUTED"]
    ON_GREEN = pal["ON_GREEN"]
    return pal


_THEME_FG_ROLES = ("TEXT", "DIM", "GREEN", "YELLOW", "ORANGE", "YOLO", "LOG_FG", "LOG_TS",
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
