"""AI 接口设置：大模型接口/提示词配置弹窗与高级参数（遮挡/补帧/外观）弹窗。"""

import tkinter as tk
from ltcore.config import AI_SCOPE_NOTE_KEY_PREFIX, CONSOLIDATE_PROMPT, DEFAULT_AI_PROMPT, DEFAULT_KEYFRAME_THR, DEFAULT_WORKERS, INVENTORY_PROMPT, LOCATE_PROMPT, MAX_SCOPE_NOTE_CHARS, MAX_WORKERS, TRACK_TUNING_BOUNDS, TRACK_TUNING_DEFAULTS, UNLIMITED, normalize_track_cfg
from ltcore.llm import llm_chat
from ltcore.llm_v2 import OCCLUSION_MODES
from tkinter import messagebox, ttk

from .. import theme
from ..theme import FONT_H, FONT_S

AI_VIEW_MODES = (("只看关键帧", "keyframes"), ("全部帧交给 AI", "all"))
SCOPE_MODES = (
    ("全部目标", "all"),
    ("只标指定物料", "include"),
    ("不标指定物料", "exclude"),
    ("自定义说明", "custom"),
)
_SCOPE_INC_PRE = "只标注以下物料/类别："
_SCOPE_INC_SUF = "；画面中其他目标不要标注。"
_SCOPE_EXC_PRE = "不要标注以下物料/类别："
_SCOPE_EXC_SUF = "；其余目标正常标注。"


def build_scope_note(mode, text):
    """范围预设 + 关键词 → 注入提示词的项目范围说明；全部目标或无关键词返回空。"""
    t = str(text or "").strip()
    if mode == "include" and t:
        return (_SCOPE_INC_PRE + t + _SCOPE_INC_SUF)[:MAX_SCOPE_NOTE_CHARS]
    if mode == "exclude" and t:
        return (_SCOPE_EXC_PRE + t + _SCOPE_EXC_SUF)[:MAX_SCOPE_NOTE_CHARS]
    if mode == "custom":
        return t[:MAX_SCOPE_NOTE_CHARS]
    return ""


def parse_scope_note(note):
    """已保存的项目范围说明 → (模式, 关键词/说明)；旧自由文本按自定义说明回填。"""
    s = str(note or "").strip()
    if not s:
        return "all", ""
    if s.startswith(_SCOPE_INC_PRE) and s.endswith(_SCOPE_INC_SUF):
        return "include", s[len(_SCOPE_INC_PRE):-len(_SCOPE_INC_SUF)].strip()
    if s.startswith(_SCOPE_EXC_PRE) and s.endswith(_SCOPE_EXC_SUF):
        return "exclude", s[len(_SCOPE_EXC_PRE):-len(_SCOPE_EXC_SUF)].strip()
    return "custom", s


# 高级参数窗口只展示当前 v2 流程实际读取的参数（其余旧字段仅在数据库里兼容保留）
ADVANCED_TRACK_DEFS = (
    ("tracker_score_thr", "补帧置信度阈值",
     "本地跟踪给非关键帧补框时，ViT 跟踪置信度低于该值算跟丢（0~1，默认 0.20）；"
     "数值调低跟得更久但更容易跟漂。只影响非关键帧自动补框。"),
    ("emb_rotations", "外观旋转方向数",
     "每张裁剪图做旋转平均的方向数（1~16，默认 8）；用于跨帧实例关联与类别一致性校正，"
     "方向越多越抗旋转误归，但外观特征提取越慢。"),
)


class AiSettingsMixin:
    """AI 接口设置：大模型接口/提示词配置弹窗与高级参数（遮挡/补帧/外观）弹窗。"""

    def open_ai_settings(self):
        px = self._px
        cfg = self.llm_cfg
        win = tk.Toplevel(self.root)
        win.title("AI 自动标注接口设置")
        win.configure(bg=theme.PANEL)
        win.transient(self.root)
        win.resizable(False, False)
        tk.Label(win, text="大模型接口设置", bg=theme.PANEL, fg=theme.TEXT,
                 font=FONT_H).pack(anchor="w", padx=px(16), pady=(px(14), px(4)))
        tk.Label(win, text="配置保存在训练器目录下的 trainer.db（独立部署，不与其他系统共用），"
                           "API Key 使用 Windows DPAPI 加密存储。",
                 bg=theme.PANEL, fg=theme.DIM, font=FONT_S, wraplength=px(520),
                 justify="left").pack(anchor="w", padx=px(16))
        vars_ = {}
        old_key = cfg.get("api_key", "")
        mask = (old_key[:6] + "••••••••" + old_key[-4:]) if len(old_key) > 12 else ("已保存" if old_key else "")
        for key, label in [("base_url", "接口地址"), ("model", "模型名称"), ("api_key", "API Key")]:
            tk.Label(win, text=label, bg=theme.PANEL, fg=theme.DIM, font=FONT_S).pack(
                anchor="w", padx=px(16), pady=(px(10), px(2)))
            # API Key 以掩码象征性显示；不改掩码则沿用已保存的密钥，直接输入新值即替换
            v = tk.StringVar(value=mask if key == "api_key" else cfg.get(key, ""))
            e = tk.Entry(win, textvariable=v, width=48, bg=theme.FIELD, fg=theme.TEXT,
                         insertbackground=theme.TEXT, bd=0, relief="flat", highlightthickness=1,
                         highlightbackground=theme.BORDER, highlightcolor=theme.GREEN, font=FONT_S)
            e.pack(fill="x", padx=px(16), ipady=px(4))
            if key == "api_key":
                e.bind("<FocusIn>", lambda ev, en=e: en.after(10, lambda: en.select_range(0, "end")))
                tip = "已保存密钥以掩码显示，直接输入新 Key 可替换" if old_key else "尚未设置 API Key，请填写"
                tk.Label(win, text=tip, bg=theme.PANEL, fg=theme.DIM,
                         font=FONT_S).pack(anchor="w", padx=px(16), pady=(px(2), 0))
            vars_[key] = v
        wrow = tk.Frame(win, bg=theme.PANEL)
        wrow.pack(fill="x", padx=px(16), pady=(px(10), px(2)))
        tk.Label(wrow, text="批量并发数", bg=theme.PANEL, fg=theme.DIM, font=FONT_S).pack(side="left")
        workers_var = tk.IntVar(value=int(cfg.get("workers", DEFAULT_WORKERS)))
        tk.Spinbox(wrow, from_=1, to=MAX_WORKERS, textvariable=workers_var, width=4,
                   bg=theme.FIELD, fg=theme.TEXT, bd=0, highlightthickness=1,
                   highlightbackground=theme.BORDER, highlightcolor=theme.GREEN,
                   disabledbackground=theme.PANEL, disabledforeground=theme.DIM,
                   font=FONT_S, buttonbackground=theme.FIELD).pack(side="left", padx=(px(8), 0))
        tk.Label(wrow, text=f"（1~{MAX_WORKERS}，越大越快，受接口限流约束）", bg=theme.PANEL, fg=theme.DIM,
                 font=FONT_S).pack(side="left", padx=(px(8), 0))
        ntot = len(getattr(self, "images", None) or [])
        try:
            cur_mode = "all" if (cfg or {}).get("ai_view_mode") == "all" else "keyframes"
        except Exception:
            cur_mode = "keyframes"
        view_var = tk.StringVar(value=cur_mode)
        arow = tk.Frame(win, bg=theme.PANEL)
        arow.pack(fill="x", padx=px(16), pady=(px(10), px(2)))
        tk.Label(arow, text="AI 看图", bg=theme.PANEL, fg=theme.DIM, font=FONT_S).pack(side="left")
        view_btns = {}
        view_hint = tk.Label(win, text="", bg=theme.PANEL, fg=theme.DIM, font=FONT_S,
                             wraplength=px(520), justify="left")
        view_hint.pack(anchor="w", padx=px(16), pady=(px(2), 0))

        def _pick_view_mode(mode):
            view_var.set(mode)
            for k_, b_ in view_btns.items():
                b_.configure(style="ModeOn.TButton" if k_ == mode else "Mode.TButton")
            if mode == "all":
                view_hint.configure(
                    text=f"全部帧交给 AI（共 {ntot} 张）：逐帧找框，不抽关键帧、不做本地补框；更慢、更耗 token。")
            else:
                try:
                    nk = len(self.projects.keyframes_for_project(
                        self.project_root, list(self.images),
                        thr=self.llm_cfg.get("keyframe_thr"))) if (
                        self.project_root is not None and self.images) else ntot
                except Exception:
                    nk = ntot
                view_hint.configure(
                    text=f"只看关键帧（当前 {nk}/{ntot} 张）：AI 只对关键帧找框，其余非关键帧本地跟踪自动补框（推荐）。")

        for lbl, val in AI_VIEW_MODES:
            b = self._btn(arow, lbl, lambda v=val: _pick_view_mode(v),
                          style="ModeOn.TButton" if val == cur_mode else "Mode.TButton")
            b.pack(side="left", padx=(px(8), 0))
            view_btns[val] = b
        _pick_view_mode(cur_mode)
        pid = None
        try:
            pid = self._project_id()
        except Exception:
            pid = None
        raw_scope = ""
        if pid:
            try:
                raw_scope = self.project_store.get_app_state(
                    AI_SCOPE_NOTE_KEY_PREFIX + str(pid)) or ""
            except Exception:
                pass
        scope_mode, scope_kw = parse_scope_note(raw_scope)
        scope_mode_var = tk.StringVar(value=scope_mode)
        scope_text_var = tk.StringVar(value=scope_kw)
        srow = tk.Frame(win, bg=theme.PANEL)
        srow.pack(fill="x", padx=px(16), pady=(px(10), px(2)))
        tk.Label(srow, text="标注范围", bg=theme.PANEL, fg=theme.DIM, font=FONT_S).pack(side="left")
        scope_btns = {}
        scope_entry = tk.Entry(win, textvariable=scope_text_var, width=48, bg=theme.FIELD,
                               fg=theme.TEXT, insertbackground=theme.TEXT, bd=0, relief="flat",
                               highlightthickness=1, highlightbackground=theme.BORDER,
                               highlightcolor=theme.GREEN, font=FONT_S,
                               disabledbackground=theme.PANEL, disabledforeground=theme.DIM)
        scope_hint = tk.Label(win, text="", bg=theme.PANEL, fg=theme.DIM, font=FONT_S,
                              wraplength=px(520), justify="left")

        def _pick_scope_mode(mode):
            scope_mode_var.set(mode)
            for k_, b_ in scope_btns.items():
                b_.configure(style="ModeOn.TButton" if k_ == mode else "Mode.TButton")
            if mode == "all":
                scope_entry.configure(state="disabled")
                scope_hint.configure(text="不限定范围：标注全部可见目标（范围说明留空）。")
            else:
                scope_entry.configure(state="normal")
                hints = {
                    "include": "填写只标注的物料/类别关键词，用顿号或逗号分隔，如：轴承、螺钉",
                    "exclude": "填写不标注的物料/类别关键词，如：托盘、背景纸箱",
                    "custom": "填写自由范围说明（最多 500 字），直接注入找框与补漏提示词",
                }
                scope_hint.configure(text=hints.get(mode, ""))

        for lbl, val in SCOPE_MODES:
            b = self._btn(srow, lbl, lambda v=val: _pick_scope_mode(v),
                          style="ModeOn.TButton" if val == scope_mode else "Mode.TButton")
            b.pack(side="left", padx=(px(8), 0))
            scope_btns[val] = b
        scope_entry.pack(fill="x", padx=px(16), pady=(px(6), px(2)), ipady=px(4))
        scope_hint.pack(anchor="w", padx=px(16), pady=(px(2), 0))
        _pick_scope_mode(scope_mode)
        tk.Label(win, text="说明：本地跟踪用 ViT 跟踪模型（有 NVIDIA GPU 时自动走 CUDA 加速）；"
                           "跨帧实例关联用感知哈希 + 外观原型；批量遮挡处理、本地补帧与外观参数可在「高级参数…」里调整。",
                 bg=theme.PANEL, fg=theme.DIM, font=FONT_S, wraplength=px(520), justify="left").pack(
            anchor="w", padx=px(16), pady=(px(2), 0))
        # 高级参数单独弹窗编辑（不撑高本对话框）
        adv_row = tk.Frame(win, bg=theme.PANEL)
        adv_row.pack(fill="x", padx=px(16), pady=(px(10), px(2)))
        self._btn(adv_row, "高级参数…", lambda: self._open_track_advanced(win),
                  style="Small.TButton").pack(side="left")
        tk.Label(adv_row, text="批量遮挡处理 / 补帧置信度 / 外观旋转方向数",
                 bg=theme.PANEL, fg=theme.DIM, font=FONT_S).pack(side="left", padx=(px(8), 0))
        prow = tk.Frame(win, bg=theme.PANEL)
        prow.pack(fill="x", padx=px(16), pady=(px(10), px(2)))
        tk.Label(prow, text="提示词", bg=theme.PANEL, fg=theme.DIM, font=FONT_S).pack(side="left")
        self._btn(prow, "恢复预制", lambda: _restore_prompt(),
                  style="Small.TButton").pack(side="right")
        # 四类提示词分页共用同一编辑区：找框（锚点整图）/ 精看（盘点核心）/ 同义归并 / 自由标注重命名（兜底）
        prompt_defs = [
            ("找框提示词", "locate_prompt", LOCATE_PROMPT,
             "用于锚点帧整图找框：只输出候选框与粗略名，供后续裁剪放大精看；"
             "改动后旧找框缓存自动失效，下次盘点重跑找框"),
            ("基准盘点提示词", "inventory_prompt", INVENTORY_PROMPT,
             "用于逐实例裁剪放大精看：细看外形/封装/材质/标签并给出规范名"),
            ("同义归并提示词", "consolidate_prompt", CONSOLIDATE_PROMPT,
             "用于把多帧精看出的同物异名归并为一个规范名（外形/结构/标签不同不合并）"),
            ("标注提示词", "prompt", DEFAULT_AI_PROMPT,
             "仅在不勾选「自动新增物料」或没有基准清单时用于逐图自由命名检测；"
             "正常盘点走基准清单，不使用本提示词"),
        ]
        tabrow = tk.Frame(win, bg=theme.PANEL)
        tabrow.pack(fill="x", padx=px(16), pady=(px(4), px(2)))
        ptxt_frame = tk.Frame(win, bg=theme.FIELD, highlightthickness=1,
                              highlightbackground=theme.BORDER, highlightcolor=theme.GREEN)
        ptxt_frame.pack(fill="x", padx=px(16))
        prompt_texts = {}
        prompt_holders = {}
        prompt_tabs = {}
        hint_label = tk.Label(win, text="", bg=theme.PANEL, fg=theme.DIM, font=FONT_S, anchor="w")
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
            holder = tk.Frame(ptxt_frame, bg=theme.FIELD)
            prompt_holders[_key] = holder
            t = tk.Text(holder, height=9, width=48, bg=theme.FIELD, fg=theme.TEXT,
                        insertbackground=theme.TEXT, bd=0, highlightthickness=0,
                        font=FONT_S, wrap="word", padx=px(8), pady=px(6))
            sb = ttk.Scrollbar(holder, style="Slim.Vertical.TScrollbar", command=t.yview)
            t.configure(yscrollcommand=sb.set)
            sb.pack(side="right", fill="y")
            t.pack(side="left", fill="both", expand=True)
            t.insert("1.0", cfg.get(_key) or _default_txt)
            prompt_texts[_key] = t
        _show_prompt_tab("prompt")
        status = tk.Label(win, text="", bg=theme.PANEL, fg=theme.DIM, font=FONT_S, anchor="w",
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
            smode = scope_mode_var.get()
            skw = scope_text_var.get().strip()
            if pid and smode in ("include", "exclude") and not skw:
                messagebox.showwarning("标注范围未填写",
                                       f"已选择「{dict((v, k) for k, v in SCOPE_MODES)[smode]}」，"
                                       "请填写要限定/排除的物料或类别关键词，或改选「全部目标」。",
                                       parent=win)
                return
            scope_note = build_scope_note(smode, skw)
            try:
                w = int(workers_var.get())
                w = max(1, min(MAX_WORKERS, w))
            except Exception:
                w = DEFAULT_WORKERS
            # 旧字段 keyframe_thr / manifest_cap / anchor_sec 已不再被新流程读取，保存时原样保留
            thr = float(self.llm_cfg.get("keyframe_thr", DEFAULT_KEYFRAME_THR) or 0)
            cap = self.llm_cfg.get("manifest_cap", UNLIMITED)
            try:
                anchor_sec = float(self.llm_cfg.get("anchor_sec", 0.25) or 0.25)
            except Exception:
                anchor_sec = 0.25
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
                    locate_prompt=prompt_texts["locate_prompt"].get("1.0", "end"),
                    ai_view_mode=view_var.get())
            except Exception as e:
                messagebox.showerror("保存失败", f"配置写入数据库失败：{e}", parent=win)
                return
            if pid:
                try:
                    key_scope = AI_SCOPE_NOTE_KEY_PREFIX + str(pid)
                    if scope_note:
                        self.project_store.set_app_state(key_scope, scope_note)
                    elif hasattr(self.project_store, "delete_app_state"):
                        self.project_store.delete_app_state(key_scope)
                except Exception:
                    pass
            self.llm_cfg = self.llm_store.load()
            self.ai_workers = int(self.llm_cfg.get("workers", DEFAULT_WORKERS))
            self.ai_model_label.configure(text=f"模型: {self.llm_cfg['model']}")
            if hasattr(self, "_refresh_keyframe_label"):
                self._refresh_keyframe_label()
            self._refresh_list()
            self.log(f"AI 接口配置已保存（Key 加密写入 SQLite，提示词/并发数={self.ai_workers} 已更新）")
            win.destroy()

        def test():
            status.configure(text="测试连接中…", fg=theme.DIM)
            win.update_idletasks()
            cfg2 = {"base_url": vars_["base_url"].get().strip(),
                    "model": vars_["model"].get().strip(),
                    "api_key": resolve_key()}
            try:
                reply = llm_chat(cfg2, [{"role": "user", "content": "只回复两个字：正常"}],
                                 timeout=30)
                status.configure(text="连接成功，模型回复：" + reply[:40], fg=theme.GREEN)
            except Exception as e:
                status.configure(text="连接失败：" + str(e)[:120], fg=theme.YELLOW)

        row = tk.Frame(win, bg=theme.PANEL)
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
        """高级参数独立窗口：批量遮挡 / 本地补帧 / 外观旋转（只列当前 v2 生效项）。"""
        px = self._px
        win = tk.Toplevel(parent or self.root)
        win.title("高级参数（遮挡 / 补帧 / 外观）")
        win.configure(bg=theme.PANEL)
        win.transient(parent or self.root)
        win.resizable(False, False)
        tk.Label(win, text="高级参数", bg=theme.PANEL, fg=theme.TEXT, font=FONT_H).pack(
            anchor="w", padx=px(16), pady=(px(14), px(4)))
        tk.Label(win, text="默认值适配多数场景；以下均为当前 v2 流程实际生效的参数，保存后下次标注生效。",
                 bg=theme.PANEL, fg=theme.DIM, font=FONT_S, wraplength=px(560), justify="left").pack(
            anchor="w", padx=px(16))
        # 批量遮挡处理：与全局风格一致的分段模式按钮（不使用浅色系统 Combobox）
        occl_labels = list(OCCLUSION_MODES)
        cfg_now = self.llm_cfg or {}
        cur_occl = next((lbl for lbl, val in OCCLUSION_MODES.items()
                         if val == cfg_now.get("occlusion_mode", "object")), occl_labels[0])
        occl_var = tk.StringVar(value=cur_occl)
        orow = tk.Frame(win, bg=theme.PANEL)
        orow.pack(fill="x", padx=px(16), pady=(px(10), px(2)))
        tk.Label(orow, text="批量遮挡处理", bg=theme.PANEL, fg=theme.DIM, font=FONT_S).pack(side="left")
        occl_btns = {}

        def _pick_occl(lbl):
            occl_var.set(lbl)
            for k_, b_ in occl_btns.items():
                b_.configure(style="ModeOn.TButton" if k_ == lbl else "Mode.TButton")

        for lbl in occl_labels:
            b = self._btn(orow, lbl, lambda l=lbl: _pick_occl(l),
                          style="ModeOn.TButton" if lbl == cur_occl else "Mode.TButton")
            b.pack(side="left", padx=(px(10) if not occl_btns else px(4), 0))
            occl_btns[lbl] = b
        tk.Label(win, text="固定机位有足够参照时识别明显遮挡：跳过被挡物体=只删被挡框；"
                           "跳过整帧=整帧不写；全部保留=不做遮挡过滤",
                 bg=theme.PANEL, fg=theme.DIM, font=FONT_S, wraplength=px(560), justify="left").pack(
            anchor="w", padx=px(16), pady=(px(2), 0))
        tcfg = normalize_track_cfg(cfg_now.get("track_cfg"))
        grid = tk.Frame(win, bg=theme.PANEL)
        grid.pack(fill="x", padx=px(16), pady=(px(10), px(2)))
        tcfg_vars = {}
        for tk_name, label, tip in ADVANCED_TRACK_DEFS:
            cell = tk.Frame(grid, bg=theme.PANEL)
            cell.pack(fill="x", pady=px(5))
            top_row = tk.Frame(cell, bg=theme.PANEL)
            top_row.pack(fill="x")
            tk.Label(top_row, text=label, bg=theme.PANEL, fg=theme.TEXT, font=FONT_S, width=15,
                     anchor="w").pack(side="left")
            v = tk.StringVar(value=f"{float(tcfg.get(tk_name, TRACK_TUNING_DEFAULTS[tk_name])):g}")
            e = tk.Entry(top_row, textvariable=v, width=7, justify="center", bg=theme.FIELD, fg=theme.TEXT,
                         insertbackground=theme.TEXT, bd=0, relief="flat", highlightthickness=1,
                         highlightbackground=theme.BORDER, highlightcolor=theme.GREEN, font=FONT_S)
            e.pack(side="left", padx=(px(4), 0))
            self._attach_tip(e, tip)
            tk.Label(cell, text=tip, bg=theme.PANEL, fg=theme.DIM, font=FONT_S,
                     wraplength=px(540), justify="left").pack(anchor="w", pady=(px(2), 0))
            tcfg_vars[tk_name] = (v, label, tip)
        tk.Label(win, text="说明：修改并保存后，下次 AI 标注/本地补框按新参数生效；旧版流程的跨帧/归并配置不再在界面展示，如需兼容仍保留在配置中。",
                 bg=theme.PANEL, fg=theme.DIM, font=FONT_S, wraplength=px(560), justify="left").pack(
            anchor="w", padx=px(16), pady=(px(6), 0))
        status = tk.Label(win, text="", bg=theme.PANEL, fg=theme.YELLOW, font=FONT_S, anchor="w")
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
            default_lbl = next((lbl for lbl, val in OCCLUSION_MODES.items()
                                if val == "object"), occl_labels[0])
            _pick_occl(default_lbl)
            status.configure(text="已填回默认值，点「保存」生效。", fg=theme.DIM)

        def _save():
            new_cfg = dict(tcfg)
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
                self.llm_store.set_occlusion_mode(
                    OCCLUSION_MODES.get(occl_var.get(), "object"))
            except Exception as e:
                messagebox.showerror("保存失败", f"高级参数写入数据库失败：{e}", parent=win)
                return
            self.llm_cfg = self.llm_store.load()
            self.log("高级参数已保存（遮挡处理/本地补帧置信度/外观旋转方向数已更新，下次标注生效）")
            _close()

        row = tk.Frame(win, bg=theme.PANEL)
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
