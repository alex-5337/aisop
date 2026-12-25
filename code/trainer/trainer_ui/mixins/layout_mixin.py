"""主窗口布局：四栏结构、分隔条拖动、日志/状态与标签刷新。

职责边界：仅包含与「主窗口布局」相关的方法，不持有独立状态，通过 self 共享 App 状态。
"""

import tkinter as tk
from pathlib import Path
from tkinter import ttk
from types import SimpleNamespace

from ltcore.config import ANCHOR_EVERY_FRAMES

from .. import theme
from ..runtime import now_hms
from ..theme import FONT_B, FONT_S, FONT_TITLE
from ..widgets import DarkCombo


class LayoutMixin:
    """主窗口布局：四栏结构、分隔条拖动、日志/状态与标签刷新。"""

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
            ghost = tk.Frame(paned, bg=theme.GREEN, width=max(2, px(2)))
            ghost.place(x=e.x, y=0, relheight=1.0)
        else:
            ghost = tk.Frame(paned, bg=theme.GREEN, height=max(2, px(2)))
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
        brand = tk.Frame(top, bg=theme.PANEL)
        brand.pack(side="left", padx=px(14), pady=px(10))
        tk.Label(brand, text="AI", bg=theme.GREEN, fg=theme.ON_GREEN,
                 font=("Microsoft YaHei UI", 11, "bold"), padx=px(7), pady=px(1)).pack(side="left")
        tk.Label(brand, text="视觉标准化管理系统", bg=theme.PANEL, fg=theme.TEXT,
                 font=FONT_TITLE).pack(side="left", padx=(px(10), px(8)))
        tk.Label(brand, text="标注与训练", bg=theme.PANEL, fg=theme.DIM,
                 font=FONT_S).pack(side="left", pady=(px(4), 0))
        # 主题切换按钮放最右侧；先 pack 才会占住最右位置，步骤条排在它左边
        self.theme_btn = self._icon_btn(top, "sun" if theme._CURRENT_THEME == "dark" else "moon",
                                        self.toggle_theme, "切换亮色 / 暗色主题")
        self.theme_btn.pack(side="right", padx=(0, px(4)))
        steps = tk.Frame(top, bg=theme.PANEL)
        steps.pack(side="right", padx=px(14))
        self.chips = []
        for i, name in enumerate(["采集图片", "标注目标", "训练模型", "验证效果"]):
            if i:
                tk.Label(steps, text="›", bg=theme.PANEL, fg=theme.MUTED,
                         font=("Microsoft YaHei UI", 11)).pack(side="left", padx=(px(5), 0))
            lb = tk.Label(steps, text=f"{i + 1}  {name}", bg=theme.FIELD, fg=theme.DIM,
                          font=FONT_S, padx=px(11), pady=px(4))
            lb.pack(side="left", padx=(px(5) if i else 0, 0))
            self.chips.append(lb)

        # 主区（横向可拖拽分栏） + 底部日志（纵向可拖拽分栏）
        self.vpaned = tk.PanedWindow(self.root, orient="vertical", bg=theme.BORDER, bd=0,
                                     sashwidth=px(3), sashrelief="flat",
                                     showhandle=False, handlesize=0)
        self.vpaned.pack(fill="both", expand=True, padx=px(14), pady=(0, px(4)))
        self.hpaned = tk.PanedWindow(self.vpaned, orient="horizontal", bg=theme.BG, bd=0,
                                     sashwidth=px(6), sashrelief="flat",
                                     showhandle=False, handlesize=0)
        self.vpaned.add(self.hpaned, stretch="always", minsize=px(280))
        self.bottom_frame = tk.Frame(self.vpaned, bg=theme.BG)
        # 底部栏拖动手柄：整条横带都能抓，悬停变上下箭头光标，拖动时只显示指示线
        self.vsplit_handle = tk.Frame(self.bottom_frame, bg=theme.BG, height=px(8),
                                      cursor="sb_v_double_arrow")
        self.vsplit_handle.pack(side="top", fill="x")
        self.vsplit_handle.pack_propagate(False)
        tk.Frame(self.vsplit_handle, bg=theme.BORDER, height=1).place(
            relx=0.5, rely=0.5, anchor="center", relwidth=0.22)
        self.vsplit_handle.bind("<ButtonPress-1>", self._vsash_press)
        self.vsplit_handle.bind("<B1-Motion>", self._vsash_drag)
        self.vsplit_handle.bind("<ButtonRelease-1>", self._vsash_release)
        self._log_collapsed = False
        self._log_height = px(112)
        self.status_row = tk.Frame(self.bottom_frame, bg=theme.PANEL,
                                   highlightbackground=theme.BORDER, highlightthickness=1)
        self.status_row.pack(side="top", fill="x", pady=(px(2), 0))
        self.status = tk.Label(self.status_row, bg=theme.PANEL, fg=theme.DIM, font=FONT_S, anchor="w",
                               padx=px(10), pady=px(4))
        self.status.pack(side="left", fill="x", expand=True)
        self.log_toggle_btn = self._icon_btn(self.status_row, "▾", self._toggle_log,
                                             "收起 / 展开日志栏")
        self.log_toggle_btn.pack(side="right", padx=(0, px(6)), pady=px(1))
        logf = tk.Frame(self.bottom_frame, bg=theme.DEEP, highlightbackground=theme.BORDER,
                        highlightthickness=1)
        logf.pack(side="top", fill="both", expand=True, pady=(px(8), px(6)))
        self.logf = logf
        sb2 = ttk.Scrollbar(logf, style="Slim.Vertical.TScrollbar")
        sb2.pack(side="right", fill="y")
        self.log_text = tk.Text(logf, height=3, bg=theme.DEEP, fg=theme.LOG_FG, font=FONT_S,
                                bd=0, highlightthickness=0, state="disabled",
                                padx=px(10), pady=px(6), yscrollcommand=sb2.set)
        self.log_text.pack(fill="both", expand=True)
        sb2.config(command=self.log_text.yview)
        self.log_text.tag_configure("t", foreground=theme.LOG_TS)
        # stretch="never"：窗口放大/最大化时多余高度给上方主区，日志栏不被拉高
        self.vpaned.add(self.bottom_frame, height=px(112), minsize=px(60), stretch="never")

        # 左栏：项目与图片列表
        left = self._card(self.hpaned, width=px(244))
        left.pack_propagate(False)
        self._header(left, "项目与图片", on_hide=lambda: self._hide_pane("images"))
        self.dir_label = tk.Label(left, text="尚未选择项目（点击「项目管理」新建或打开）",
                                  bg=theme.PANEL, fg=theme.DIM, font=FONT_S, wraplength=px(218),
                                  justify="left", anchor="w")
        self.dir_label.pack(fill="x", padx=px(12), pady=(0, px(8)))
        row = tk.Frame(left, bg=theme.PANEL)
        row.pack(fill="x", padx=px(12))
        self._btn(row, "项目管理", self.manage_projects).pack(side="left", expand=True, fill="x")
        self._btn(row, "标注版本管理", self.manage_versions).pack(side="left", expand=True,
                                                           fill="x", padx=(px(6), 0))
        row = tk.Frame(left, bg=theme.PANEL)
        row.pack(fill="x", padx=px(12), pady=(px(6), 0))
        self._btn(row, "导入视频", self.choose_video).pack(side="left", expand=True, fill="x")
        self._btn(row, "导入图片", self.import_images).pack(side="left", expand=True,
                                                           fill="x", padx=(px(6), 0))
        row = tk.Frame(left, bg=theme.PANEL)
        row.pack(fill="x", padx=px(12), pady=(px(6), 0))
        self._btn(row, "导入文件夹", self.import_folder).pack(side="left", expand=True, fill="x")
        self._divider(left)
        lrow = tk.Frame(left, bg=theme.PANEL)
        lrow.pack(fill="x", padx=px(12), pady=(px(6), 0))
        self.list_title = tk.Label(lrow, text="图片列表", bg=theme.PANEL, fg=theme.DIM,
                                   font=FONT_S, anchor="w")
        self.list_title.pack(side="left")
        self._icon_btn(lrow, "✕", self.delete_selected_images,
                       "删除选中的图片（含标注）；多选可批量删除（也可右键图片列表）"
                       ).pack(side="right")
        lf = tk.Frame(left, bg=theme.PANEL)
        lf.pack(fill="both", expand=True, padx=px(12), pady=(px(6), px(2)))
        tk.Label(left, text="提示：Ctrl / Shift + 点击可多选图片", bg=theme.PANEL, fg=theme.DIM,
                 font=FONT_S, anchor="w").pack(fill="x", padx=px(12), pady=(0, px(8)))
        sb = ttk.Scrollbar(lf, style="Slim.Vertical.TScrollbar")
        sb.pack(side="right", fill="y")
        self.img_list = tk.Listbox(lf, bg=theme.FIELD, fg=theme.TEXT, font=FONT_S, bd=0,
                                   highlightthickness=0, selectbackground=theme.GREEN_DIM,
                                   selectforeground=theme.GREEN, activestyle="none",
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
        row = tk.Frame(mat, bg=theme.PANEL)
        row.pack(fill="x", padx=px(12))
        row.columnconfigure(0, weight=1)
        self.class_entry = tk.Entry(row, bg=theme.FIELD, fg=theme.TEXT, insertbackground=theme.TEXT,
                                    bd=0, relief="flat", highlightthickness=1,
                                    highlightbackground=theme.BORDER, highlightcolor=theme.GREEN,
                                    font=FONT_S, width=8)
        self.class_entry.grid(row=0, column=0, sticky="ew", ipady=px(5))
        self.class_entry.bind("<Return>", lambda e: self.add_class())
        self._icon_btn(row, "+", self.add_class,
                       "添加物料：输入名称后点击（回车同效）").grid(
            row=0, column=1, sticky="nsew", padx=(px(4), 0))
        row = tk.Frame(mat, bg=theme.PANEL)
        row.pack(fill="x", padx=px(12), pady=(px(6), 0))
        self.cls_count_label = tk.Label(row, text="共 0 个物料", bg=theme.PANEL, fg=theme.DIM,
                                        font=FONT_S, anchor="w")
        self.cls_count_label.pack(side="left")
        row = tk.Frame(mat, bg=theme.PANEL)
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
        lf2 = tk.Frame(mat, bg=theme.PANEL)
        lf2.pack(fill="both", expand=True, padx=px(12), pady=(px(6), px(2)))
        self.class_ref_box = tk.Frame(mat, bg=theme.PANEL)
        self.class_ref_box.pack(fill="x", padx=px(12), pady=(0, px(4)))
        tk.Label(mat, text="提示：Ctrl / Shift 点击多选，Ctrl+A 全选；拖动可排序，拖到其他品类可改归属",
                 bg=theme.PANEL, fg=theme.DIM, font=FONT_S, anchor="w", justify="left",
                 wraplength=px(176)).pack(fill="x", padx=px(12), pady=(0, px(8)))
        sb3 = ttk.Scrollbar(lf2, style="Slim.Vertical.TScrollbar")
        sb3.pack(side="right", fill="y")
        self.class_tree = ttk.Treeview(lf2, style="Cls.Treeview", show="tree",
                                       selectmode="extended", yscrollcommand=sb3.set)
        self.class_tree.column("#0", width=px(190), stretch=True)
        self.class_tree.pack(fill="both", expand=True)
        sb3.config(command=self.class_tree.yview)
        self.class_tree.bind("<<TreeviewSelect>>", self._on_class_select)
        self.class_tree.bind("<Control-a>", self._on_class_ctrl_a)
        self.class_tree.bind("<Control-A>", self._on_class_ctrl_a)
        self.class_tree.bind("<Double-Button-1>", self._on_class_dblclick)
        self.class_tree.bind("<ButtonPress-1>", self._class_drag_press, add="+")
        self.class_tree.bind("<B1-Motion>", self._class_drag_motion, add="+")
        self.class_tree.bind("<ButtonRelease-1>", self._class_drag_release, add="+")
        self.class_tree.bind("<ButtonRelease-1>", self._on_class_click_count, add="+")
        self._attach_tip(
            self.class_tree,
            "物料树（品类 → 物料）：单击选中，点品类节点选中整类，双击物料编辑属性；"
            "按住 Ctrl / Shift 点击可多选，Ctrl+A 可全选，"
            "多选后配合上方「合并」按钮合并同物异名物料或「删除」按钮批量删除；"
            "「复制」按钮可复制选中物料；上下拖动可调整顺序，拖到其他品类分组即改归属")

        # 中栏：验证工具条 + 画布（主区块，不可隐藏）
        mid = tk.Frame(self.hpaned, bg=theme.BG)
        mid.rowconfigure(1, weight=1)
        mid.columnconfigure(0, weight=1)
        bar = self._card(mid)
        bar.grid(row=0, column=0, sticky="ew", pady=(0, px(8)))
        bar_row1 = tk.Frame(bar, bg=theme.PANEL)
        bar_row1.pack(fill="x", padx=px(10), pady=(px(6), px(2)))
        self.verify_btn = self._btn(bar_row1, "验证效果", self.toggle_verify)
        self.verify_btn.pack(side="left", padx=(px(2), px(4)))
        self.model_btn = self._btn(bar_row1, "切换模型", self.pick_model)
        self._attach_tip(self.model_btn,
                         "通常自动使用最近训练生成的 onnx；仅在需要对比其他/外部模型时手动切换")
        self.model_btn.pack(side="left", padx=px(4))
        self.deploy_btn = self._btn(bar_row1, "部署到识别端", self.deploy, green=True)
        self.deploy_btn.pack(side="left", padx=px(4))
        self.model_label = tk.Label(bar_row1, text="未加载模型", bg=theme.PANEL, fg=theme.DIM,
                                    font=FONT_S, anchor="e")
        self.model_label.pack(side="right", padx=px(4))
        self._attach_tip(
            self.model_label,
            "验证/部署使用当前模型；系统会自动加载项目模型输出目录 runs/train/weights 下最近训练的 ONNX，"
            "点「切换模型」也会直接打开该输出目录")
        bar_row2 = tk.Frame(bar, bg=theme.PANEL)
        bar_row2.pack(fill="x", padx=px(12), pady=(0, px(6)))
        tk.Label(bar_row2, text="置信阈值", bg=theme.PANEL, fg=theme.DIM, font=FONT_S).pack(side="left")
        self.conf_var = tk.IntVar(value=25)
        self.conf_scale = tk.Scale(bar_row2, from_=5, to=95, orient="horizontal",
                                   variable=self.conf_var, showvalue=0,
                                   bg=theme.PANEL, fg=theme.TEXT, troughcolor=theme.FIELD,
                                   activebackground=theme.GREEN, sliderrelief="flat",
                                   highlightthickness=0, bd=0,
                                   sliderlength=px(14), width=px(8), length=px(160),
                                   command=self._conf_changed)
        self.conf_scale.pack(side="left", padx=(px(8), px(2)))
        self.conf_val_label = tk.Label(bar_row2, text="25%", bg=theme.PANEL, fg=theme.TEXT,
                                       font=FONT_S, width=4, anchor="w")
        self.conf_val_label.pack(side="left")
        tk.Label(bar_row2, text="（仅用于「验证效果」时过滤低置信框）", bg=theme.PANEL, fg=theme.DIM,
                 font=FONT_S).pack(side="left", padx=(px(8), 0))
        canvas_wrap = tk.Frame(mid, bg=theme.CANVAS_BG, highlightbackground=theme.BORDER,
                               highlightthickness=1)
        canvas_wrap.grid(row=1, column=0, sticky="nsew")
        canvas_wrap.rowconfigure(0, weight=1)
        canvas_wrap.columnconfigure(0, weight=1)
        self.canvas = tk.Canvas(canvas_wrap, bg=theme.CANVAS_BG, highlightthickness=0, bd=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", self._schedule_fit)
        self.canvas.bind("<ButtonPress-1>", self._mouse_down)
        self.canvas.bind("<B1-Motion>", self._mouse_move)
        self.canvas.bind("<Motion>", self._mouse_move)
        self.canvas.bind("<ButtonRelease-1>", self._mouse_up)
        self.canvas.bind("<Double-Button-1>", self._poly_close)
        self.canvas.bind("<Button-3>", self._poly_close)
        hint_row = tk.Frame(mid, bg=theme.BG)
        hint_row.grid(row=2, column=0, sticky="ew", pady=(px(6), 0))
        self.hint = tk.Label(hint_row, text="", bg=theme.BG, fg=theme.DIM, font=FONT_S, anchor="w")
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
        self.box_bar = tk.Frame(right, bg=theme.FIELD, highlightbackground=theme.BORDER,
                                highlightthickness=1)
        self.box_bar.pack(fill="x", padx=px(12), pady=(px(2), px(6)))
        self.box_bar.columnconfigure(0, weight=1)
        head = tk.Frame(self.box_bar, bg=theme.FIELD)
        head.grid(row=0, column=0, sticky="ew", padx=px(8), pady=(px(4), 0))
        tk.Frame(head, bg=theme.GREEN, width=px(3), height=px(14)).pack(side="left", padx=(0, px(6)))
        tk.Label(head, text="选中框物料", bg=theme.FIELD, fg=theme.TEXT, font=FONT_B).pack(side="left")
        self.box_class_hint = tk.Label(head, text="先选中标注框", bg=theme.FIELD, fg=theme.DIM,
                                       font=FONT_S)
        self.box_class_hint.pack(side="right")
        self.box_class_var = tk.StringVar()
        self.box_class_combo = DarkCombo(self.box_bar, textvariable=self.box_class_var, width=16)
        self.box_class_combo.configure(bg=theme.FIELD)
        self.box_class_combo.grid(row=1, column=0, sticky="ew", padx=px(8), pady=(px(3), px(2)))
        self.box_class_combo.configure(state="disabled")
        self.box_class_combo.bind("<<ComboboxSelected>>", self._commit_box_class)
        self.box_class_combo.bind("<Return>", self._commit_box_class)
        self.box_class_combo.bind(
            "<FocusOut>", lambda e: self._commit_box_class(e, keep_focus=True))
        self.box_class_combo.entry.bind(
            "<FocusIn>", lambda e: self.root.after_idle(self._select_box_class_text), add="+")
        tk.Label(self.box_bar, text="输入编号/名称筛选，Enter 确认",
                 bg=theme.FIELD, fg=theme.DIM, font=FONT_S).grid(row=2, column=0, sticky="w",
                                                     padx=px(9), pady=(0, px(5)))
        self._attach_tip(
            self.box_class_combo.entry,
            "选中框物料：输入编号或文字可实时模糊筛选（如输入“3”或“方包”可匹配对应物料），"
            "↑/↓ 选择、Enter 确认；想新建物料名时，先按 Esc 关掉筛选再回车")
        row = tk.Frame(right, bg=theme.PANEL)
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
        row = tk.Frame(right, bg=theme.PANEL)
        row.pack(fill="x", padx=px(12), pady=px(2))
        self._icon_btn(row, "◀", lambda: self.nav(-1), "上一张（快捷键 A）"
                       ).pack(side="left", expand=True, fill="x")
        self._icon_btn(row, "▶", lambda: self.nav(1), "下一张（快捷键 D）"
                       ).pack(side="left", expand=True, fill="x", padx=(px(6), 0))

        self._divider(right)
        self._header(right, "AI 自动标注")
        row = tk.Frame(right, bg=theme.PANEL)
        row.pack(fill="x", padx=px(12), pady=px(2))
        self.ai_current_btn = self._btn(row, "标注当前图", self.ai_annotate_current)
        self.ai_current_btn.pack(side="left", expand=True, fill="x")
        self.ai_batch_btn = self._btn(row, "批量未标注", self._ai_batch_click)
        self.ai_batch_btn.pack(side="left", expand=True, fill="x", padx=(px(6), 0))
        row = tk.Frame(right, bg=theme.PANEL)
        row.pack(fill="x", padx=px(12), pady=(px(4), px(2)))
        tk.Label(row, text="自动新增物料", bg=theme.PANEL, fg=theme.TEXT, font=FONT_B).pack(side="left")
        self.ai_auto_add_var = tk.BooleanVar(
            value=bool(self.llm_cfg.get("auto_add", True)))
        # 右侧开关样式按钮：明确显示「已开启 / 已关闭」，比原来的单个勾选块更直观
        self.ai_auto_add_chk = tk.Button(
            row, command=self._toggle_auto_add, bd=0, relief="flat", cursor="hand2",
            font=FONT_S, padx=px(8), pady=px(2), highlightthickness=1,
            highlightbackground=theme.BORDER, activebackground=theme.GREEN_DIM, activeforeground=theme.GREEN,
            disabledforeground=theme.DIM)
        self.ai_auto_add_chk.pack(side="right")
        self._sync_auto_add_chk()
        self.ai_auto_add_hint = tk.Label(
            right, text="开：可新增类别（自动盘点）\n关：只用现有物料清单",
            bg=theme.PANEL, fg=theme.DIM, font=FONT_S, wraplength=px(240), justify="left")
        self.ai_auto_add_hint.pack(anchor="w", padx=px(12), pady=(0, px(2)))
        row = tk.Frame(right, bg=theme.PANEL)
        row.pack(fill="x", padx=px(12), pady=px(2))
        self.ai_manifest_label = tk.Label(row, text="基准: 未建立", bg=theme.PANEL, fg=theme.DIM,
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
        # 原「关键帧」手动标星 / 智能关键帧按钮已删除：已抽帧序列里每 N 张取 1 个关键帧交给 AI，
        # 其余帧由本地 ViT 跟踪补齐；这里只显示提示。
        row = tk.Frame(right, bg=theme.PANEL)
        row.pack(fill="x", padx=px(12), pady=px(2))
        self.ai_anchor_label = tk.Label(
            row, text=f"AI 看图：每 {ANCHOR_EVERY_FRAMES} 张已抽帧取 1 个关键帧\n其余帧本地跟踪补全",
            bg=theme.PANEL, fg=theme.DIM, font=FONT_S, anchor="w", justify="left",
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
        row = tk.Frame(right, bg=theme.PANEL)
        row.pack(fill="x", padx=px(12), pady=px(2))
        self.ai_model_label = tk.Label(row, text=f"模型: {self.llm_cfg['model']}", bg=theme.PANEL,
                                       fg=theme.DIM, font=FONT_S, anchor="w")
        self.ai_model_label.pack(side="left", fill="x", expand=True)
        self._btn(row, "接口设置", self.open_ai_settings).pack(side="right")
        self._refresh_manifest_label()

        self._divider(right)
        self._header(right, "模型训练")
        self.train_btn = self._btn(right, "开始训练", self.start_train, green=True)
        self.train_btn.pack(fill="x", padx=px(12), pady=px(2))
        row = tk.Frame(right, bg=theme.PANEL)
        row.pack(fill="x", padx=px(12), pady=px(2))
        self._btn(row, "训练参数配置", self.open_cfg).pack(side="left", expand=True, fill="x")
        self.stop_btn = self._btn(row, "停止训练", self.stop_train)
        self.stop_btn.pack(side="left", expand=True, fill="x", padx=(px(6), 0))
        self.progress = ttk.Progressbar(right, maximum=100, style="TProgressbar")
        self.progress.pack(fill="x", padx=px(12), pady=(px(6), px(4)))
        self.stage_label = tk.Label(right, text=self.train_stage, bg=theme.PANEL, fg=theme.DIM,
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
            lb.configure(bg=theme.GREEN if on else theme.FIELD, fg=theme.ON_GREEN if on else theme.DIM,
                         font=FONT_B if on else FONT_S)
