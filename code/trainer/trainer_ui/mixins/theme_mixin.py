"""外观与基础控件构造：ttk 样式、图标按钮、悬停提示、主题切换、卡片与面板显示。

职责边界：仅包含与「外观与基础控件构造」相关的方法，不持有独立状态，通过 self 共享 App 状态。
"""

import tkinter as tk
from tkinter import ttk

from .. import theme
from ..theme import (FONT_B, FONT_H, FONT_S, THEMES, THEME_DARK, _ICON_GLYPHS,
                     apply_theme_globals, theme_color_map, vector_icon_photo)


class ThemeMixin:
    """外观与基础控件构造：ttk 样式、图标按钮、悬停提示、主题切换、卡片与面板显示。"""

    def _build_style(self):
        st = ttk.Style(self.root)
        px = self._px
        pal = THEMES.get(theme._CURRENT_THEME, THEME_DARK)
        dis_bg, press_bg, act_bg = (
            pal["BTN_DISABLED_BG"], pal["BTN_PRESSED_BG"], pal["BTN_ACTIVE_BG"])
        dis_fg = pal["BTN_DISABLED_FG"]
        if st.theme_use() != "clam":
            st.theme_use("clam")
        st.configure("TButton", background=theme.FIELD, foreground=theme.TEXT, bordercolor=theme.BORDER,
                     lightcolor=theme.FIELD, darkcolor=theme.FIELD, focuscolor=theme.FIELD,
                     relief="flat", padding=(px(12), px(6)), font=FONT_S, anchor="center")
        st.map("TButton",
               background=[("disabled", dis_bg), ("pressed", press_bg), ("active", act_bg)],
               foreground=[("disabled", dis_fg)],
               bordercolor=[("disabled", theme.BORDER)],
               lightcolor=[("pressed", press_bg), ("active", act_bg)],
               darkcolor=[("pressed", press_bg), ("active", act_bg)])
        st.configure("Primary.TButton", background=theme.GREEN, foreground=pal["ON_GREEN"],
                     bordercolor=theme.GREEN, lightcolor=theme.GREEN, darkcolor=theme.GREEN, font=FONT_B)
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
        st.configure("Icon.TButton", background=theme.FIELD, foreground=theme.TEXT, bordercolor=theme.BORDER,
                     lightcolor=theme.FIELD, darkcolor=theme.FIELD, focuscolor=theme.FIELD,
                     relief="flat", padding=(px(2), px(2)),
                     font=("Segoe UI Symbol", 10), anchor="center")
        st.map("Icon.TButton",
               background=[("disabled", dis_bg), ("pressed", press_bg), ("active", act_bg)],
               foreground=[("disabled", dis_fg)],
               bordercolor=[("disabled", theme.BORDER)],
               lightcolor=[("pressed", press_bg), ("active", act_bg)],
               darkcolor=[("pressed", press_bg), ("active", act_bg)])
        # 模式按钮用小内边距：右栏窄，三个按钮并排时不能用默认大 padding，否则挤出面板
        st.configure("Mode.TButton", background=theme.FIELD, foreground=theme.TEXT, bordercolor=theme.BORDER,
                     padding=(px(4), px(5)))
        st.configure("ModeOn.TButton", background=theme.GREEN_DIM, foreground=theme.GREEN,
                     bordercolor=theme.GREEN, lightcolor=theme.GREEN_DIM, darkcolor=theme.GREEN_DIM, font=FONT_B,
                     padding=(px(4), px(5)))
        st.map("ModeOn.TButton",
               background=[("pressed", pal["MODE_ON_PRESSED_BG"]),
                           ("active", pal["MODE_ON_PRESSED_BG"])],
               lightcolor=[("pressed", pal["MODE_ON_PRESSED_BG"]),
                           ("active", pal["MODE_ON_PRESSED_BG"])],
               darkcolor=[("pressed", pal["MODE_ON_PRESSED_BG"]),
                          ("active", pal["MODE_ON_PRESSED_BG"])])
        st.configure("TProgressbar", background=theme.GREEN, troughcolor=theme.FIELD,
                     bordercolor=theme.PANEL, lightcolor=theme.GREEN, darkcolor=theme.GREEN,
                     thickness=px(6))
        st.configure("Slim.Vertical.TScrollbar", background=pal["SCROLL_BG"],
                     troughcolor=theme.PANEL, bordercolor=theme.PANEL,
                     lightcolor=pal["SCROLL_BG"], darkcolor=pal["SCROLL_BG"],
                     arrowcolor=pal["SCROLL_ARROW"], gripcount=0, arrowsize=px(12))
        st.map("Slim.Vertical.TScrollbar", background=[("active", pal["SCROLL_ACTIVE_BG"])])
        st.configure("TScale", background=theme.PANEL, troughcolor=theme.FIELD,
                     bordercolor=theme.FIELD, lightcolor=theme.GREEN, darkcolor=theme.GREEN)
        # 物料树（品类 → 物料）：与列表同底色，选中绿底绿字
        st.configure("Cls.Treeview", background=theme.FIELD, foreground=theme.TEXT,
                     fieldbackground=theme.FIELD, font=FONT_S, rowheight=px(22),
                     borderwidth=0)
        st.map("Cls.Treeview", background=[("selected", theme.GREEN_DIM)],
               foreground=[("selected", theme.GREEN)])

    def _btn(self, parent, text, cmd, green=False, style=None, **kw):
        kw.setdefault("cursor", "hand2")
        b = ttk.Button(parent, text=text, command=cmd,
                       style=style or ("Primary.TButton" if green else "TButton"), **kw)
        return b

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
            return theme.GREEN
        if name in ("star", "sun"):
            return theme.YELLOW
        return theme.TEXT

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
            self._set_icon_btn(btn, glyph="sun" if theme._CURRENT_THEME == "dark" else "moon")

    def toggle_theme(self):
        """在暗色 / 亮色主题间切换：重配 ttk 样式、就地换肤全部控件、重绘图标与画布。"""
        old = theme._CURRENT_THEME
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
                tw.configure(bg=theme.BORDER)
                self._tip_win = tw
                self._tip_label = tk.Label(tw, text=text, bg=theme.CANVAS_BG, fg=theme.TEXT,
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
        return tk.Frame(parent, bg=theme.PANEL, highlightbackground=theme.BORDER,
                        highlightthickness=1, **kw)

    def _header(self, parent, text, on_hide=None, hide_text="«"):
        px = self._px
        row = tk.Frame(parent, bg=theme.PANEL)
        row.pack(fill="x", padx=px(12), pady=(px(10), px(5)))
        tk.Frame(row, bg=theme.GREEN, width=px(3), height=px(14)).pack(side="left", padx=(0, px(8)))
        tk.Label(row, text=text, bg=theme.PANEL, fg=theme.TEXT, font=FONT_H, anchor="w").pack(side="left")
        if on_hide is not None:
            self._icon_btn(row, hide_text, on_hide, "隐藏该栏（可在底部图标恢复显示）"
                           ).pack(side="right")
        return row

    def _build_restore_bar(self, parent):
        # 侧栏收起后，这里会出现对应的「显示xxx」按钮，点一下即可恢复
        self.restore_bar = tk.Frame(parent, bg=theme.BG)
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
        tk.Frame(parent, bg=theme.BORDER, height=1).pack(fill="x", padx=self._px(12),
                                                    pady=(self._px(8), 0))
