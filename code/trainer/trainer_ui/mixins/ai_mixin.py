"""AI 自动标注：接口设置、基准清单、单张/批量标注、人工抽检与词表/轨迹窗口。

职责边界：仅包含与「AI 自动标注」相关的方法，不持有独立状态，通过 self 共享 App 状态。
"""

import json
import threading
import time
import tkinter as tk
from PIL import Image, ImageTk
from ltcore.config import CONSOLIDATE_PROMPT, DEFAULT_AI_PROMPT, DEFAULT_KEYFRAME_THR, DEFAULT_WORKERS, INVENTORY_PROMPT, LOCATE_PROMPT, MAX_WORKERS, TRACK_TUNING_BOUNDS, TRACK_TUNING_DEFAULTS, UNLIMITED, normalize_track_cfg
from ltcore.llm import _crop_rect, _padded_rect, annotate_batch, build_manifest, detect_boxes, llm_chat, manifest_frame_boxes, prompt_signature
from ltcore.llm_v2 import (annotate_v2, is_invalid_kind, is_valid_new_kind,
                           normalize_kind, pipeline_signature_v2)
from ltcore.media import img_display_name, write_label_file
from pathlib import Path
from tkinter import messagebox, ttk

from .. import theme
from ..theme import FONT_B, FONT_H, FONT_S


class AiMixin:
    """AI 自动标注：接口设置、基准清单、单张/批量标注、人工抽检与词表/轨迹窗口。"""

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
        # 原「盘点上限」「突变阈值」控件已随智能关键帧一起删除；视频帧由「AI 看图间隔」自动取锚点帧。
        # AI 看图间隔：视频帧多时只让 AI 隔这么久看一张锚点帧（其余帧由本地跟踪补齐）
        arow = tk.Frame(win, bg=theme.PANEL)
        arow.pack(fill="x", padx=px(16), pady=(px(10), px(2)))
        tk.Label(arow, text="AI 看图间隔", bg=theme.PANEL, fg=theme.DIM, font=FONT_S).pack(side="left")
        anchor_var = tk.StringVar(value=f"{float(cfg.get('anchor_sec', 0.25)):g}")
        tk.Entry(arow, textvariable=anchor_var, width=6, justify="center",
                 bg=theme.FIELD, fg=theme.TEXT, insertbackground=theme.TEXT, bd=0, relief="flat",
                 highlightthickness=1, highlightbackground=theme.BORDER, highlightcolor=theme.GREEN,
                 font=FONT_S).pack(side="left", padx=px(8))
        tk.Label(arow, text="秒（默认 0.25：每隔这段时间让 AI 看一张；越小越不漏、token 越多，"
                            "中间帧本地跟踪补齐）",
                 bg=theme.PANEL, fg=theme.DIM, font=FONT_S).pack(side="left")
        krow = tk.Frame(win, bg=theme.PANEL)
        krow.pack(fill="x", padx=px(16), pady=(px(10), px(2)))
        tk.Label(krow, text="盘点方式", bg=theme.PANEL, fg=theme.DIM, font=FONT_S).pack(side="left")
        tk.Label(krow, text="视频帧按间隔取锚点交给 AI，其余帧本地跟踪补全；独立图片全部参与",
                 bg=theme.PANEL, fg=theme.GREEN, font=FONT_S).pack(side="left", padx=(px(8), 0))
        tk.Label(win, text="说明：本地跟踪用 ViT 跟踪模型（有 NVIDIA GPU 时自动走 CUDA 加速）；"
                           "跨帧串轨迹用外观模型 + 运动预测；阈值可在「高级参数…」里单独打开窗口调整。",
                 bg=theme.PANEL, fg=theme.DIM, font=FONT_S, wraplength=px(520), justify="left").pack(
            anchor="w", padx=px(16), pady=(px(2), 0))
        # 高级参数单独弹窗编辑（不撑高本对话框）
        adv_row = tk.Frame(win, bg=theme.PANEL)
        adv_row.pack(fill="x", padx=px(16), pady=(px(10), px(2)))
        self._btn(adv_row, "高级参数…", lambda: self._open_track_advanced(win),
                  style="Small.TButton").pack(side="left")
        tk.Label(adv_row, text="跨帧续接 / 外观匹配 / 本地跟踪 / 名称归并阈值（改后下次盘点按新参数重建轨迹）",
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
             "用于逐实例裁剪放大精看：细看外形/封装/材质/标签并给出规范名"
             "（锚点间隔与本地 ViT 跟踪为内置流程）"),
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
        """高级参数独立窗口：跨帧串轨迹 / 本地跟踪 / 名称归并阈值（单独保存，不撑高主设置框）。"""
        px = self._px
        win = tk.Toplevel(parent or self.root)
        win.title("高级参数（跨帧 / 跟踪 / 归并）")
        win.configure(bg=theme.PANEL)
        win.transient(parent or self.root)
        win.resizable(False, False)
        tk.Label(win, text="高级参数", bg=theme.PANEL, fg=theme.TEXT, font=FONT_H).pack(
            anchor="w", padx=px(16), pady=(px(14), px(4)))
        tk.Label(win, text="默认值适配多数场景；改动保存后，下次盘点按新参数重建轨迹（定位/精看缓存仍会复用）。",
                 bg=theme.PANEL, fg=theme.DIM, font=FONT_S, wraplength=px(560), justify="left").pack(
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
        grid = tk.Frame(win, bg=theme.PANEL)
        grid.pack(fill="x", padx=px(16), pady=(px(10), px(2)))
        tcfg_vars = {}
        for i, (tk_name, label, tip) in enumerate(adv_defs):
            cell = tk.Frame(grid, bg=theme.PANEL)
            cell.grid(row=i // 2, column=i % 2, sticky="w", padx=(0, px(22)), pady=px(4))
            tk.Label(cell, text=label, bg=theme.PANEL, fg=theme.DIM, font=FONT_S, width=15,
                     anchor="w").pack(side="left")
            v = tk.StringVar(value=f"{float(tcfg.get(tk_name, TRACK_TUNING_DEFAULTS[tk_name])):g}")
            e = tk.Entry(cell, textvariable=v, width=7, justify="center", bg=theme.FIELD, fg=theme.TEXT,
                         insertbackground=theme.TEXT, bd=0, relief="flat", highlightthickness=1,
                         highlightbackground=theme.BORDER, highlightcolor=theme.GREEN, font=FONT_S)
            e.pack(side="left", padx=(px(4), 0))
            self._attach_tip(e, tip)
            tcfg_vars[tk_name] = (v, label, tip)
        tk.Label(win,
                 text="说明：跨帧续接填 0 = 不限（所有轨迹常驻内存，隔多久都能按外观认回）；填正数 = 最多等多少秒。"
                      "长间隔认回只靠位置重合或外观相似，不会硬凑；补帧置信度调低跟得更久但更容易跟漂。",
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
            status.configure(text="已填回默认值，点「保存」生效。", fg=theme.DIM)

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
                self.ai_manifest_label.configure(text=text, fg=theme.GREEN)
            else:
                self.ai_manifest_label.configure(text=f"基准: {n} 类物料", fg=theme.GREEN)
        else:
            self.ai_manifest_label.configure(text="基准: 未建立", fg=theme.DIM)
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
                          bg=theme.GREEN_DIM if on else theme.FIELD,
                          fg=theme.GREEN if on else theme.DIM,
                          activebackground=theme.GREEN_DIM if on else theme.FIELD)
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
            mode_desc = "新流程：全帧找框（含品类与属性）→ 按品类合并（属性+图片）→ 生成规范类别"
        else:
            mode_desc = f"新流程：按现有物料清单（{len(self.classes)} 类）归入，不新增类别"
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
        try:
            pid = self._project_id()
            if pid:
                self.project_store.delete_app_state("v2_progress_" + str(pid))
        except Exception:
            pass
        if self.dataset_root is not None:
            try:
                self.save_classes(silent=True)
            except Exception:
                pass
        try:
            self._prune_unused_kinds()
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
        win.configure(bg=theme.PANEL)
        win.transient(self.root)
        win.geometry(f"{px(720)}x{px(560)}")
        tk.Label(win, text="人工抽检（只处理低置信 / 未定类 / 本体校验 / 找框失败）",
                 bg=theme.PANEL, fg=theme.TEXT, font=FONT_H).pack(anchor="w", padx=px(14), pady=(px(12), px(2)))
        tk.Label(win, text="「定类为」把该轨迹归入所选物料并重写受影响帧；「忽略」仅消除复核标记。",
                 bg=theme.PANEL, fg=theme.DIM, font=FONT_S, wraplength=px(680), justify="left").pack(
            anchor="w", padx=px(14))
        body = tk.Frame(win, bg=theme.PANEL)
        body.pack(fill="both", expand=True, padx=px(14), pady=px(8))
        canvas = tk.Canvas(body, bg=theme.PANEL, highlightthickness=0)
        sb = ttk.Scrollbar(body, style="Slim.Vertical.TScrollbar", command=canvas.yview)
        inner = tk.Frame(canvas, bg=theme.PANEL)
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
                tk.Label(parent, text="（无视图）", bg=theme.PANEL, fg=theme.DIM, font=FONT_S).pack()
                return
            self._review_photos.append(ph)
            tk.Label(parent, image=ph, bg=theme.PANEL).pack()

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
                tk.Label(inner, text="全部复核完成 ✓", bg=theme.PANEL, fg=theme.GREEN,
                         font=FONT_B).pack(pady=px(20))
                return
            for item in items:
                card = tk.Frame(inner, bg=theme.FIELD, highlightthickness=1,
                                highlightbackground=theme.BORDER)
                card.pack(fill="x", pady=px(6))
                kind = item.get("kind")
                reasons = "、".join(str(x) for x in (item.get("reasons") or []))
                title = (f"物料 {item.get('name')} · 本体校验" if kind == "ontology"
                         else f"轨迹 {item.get('track_id')}")
                tk.Label(card, text=f"{title} · {reasons}",
                         bg=theme.FIELD, fg=theme.YELLOW, font=FONT_B, anchor="w",
                         wraplength=px(660), justify="left").pack(
                    fill="x", padx=px(10), pady=(px(8), px(4)))
                if kind == "ontology":
                    btns = tk.Frame(card, bg=theme.FIELD)
                    btns.pack(fill="x", padx=px(10), pady=px(8))
                    self._btn(btns, "忽略", lambda it=item: conclude(res, it, "ignore"),
                              style="Small.TButton").pack(side="left")
                elif kind == "failed_frame":
                    tk.Label(card, text=f"帧 {item.get('frame')} 找框失败，需人工补标",
                             bg=theme.FIELD, fg=theme.DIM, font=FONT_S, anchor="w").pack(
                        fill="x", padx=px(10))
                    btns = tk.Frame(card, bg=theme.FIELD)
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
                    btns = tk.Frame(card, bg=theme.FIELD)
                    btns.pack(fill="x", padx=px(10), pady=px(8))
                    tk.Label(btns, text="定类为", bg=theme.FIELD, fg=theme.DIM, font=FONT_S).pack(side="left")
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
        win.configure(bg=theme.PANEL)
        win.geometry(f"{px(420)}x{px(480)}")
        win.transient(parent)
        tk.Label(win, text="品类词表（物料列表按品类树形分组；删/改/合并时在用物料同步改归）",
                 bg=theme.PANEL, fg=theme.DIM, font=FONT_S, wraplength=px(380),
                 justify="left").pack(anchor="w", padx=px(10), pady=(px(10), px(6)))
        lb = tk.Listbox(win, selectmode="extended", bg=theme.FIELD, fg=theme.TEXT, font=FONT_S,
                        bd=0, highlightthickness=1, highlightbackground=theme.BORDER,
                        selectbackground=theme.GREEN_DIM, selectforeground=theme.GREEN,
                        activestyle="none")
        lb.pack(fill="both", expand=True, padx=px(10))
        bar = tk.Frame(win, bg=theme.PANEL)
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
            dlg.configure(bg=theme.PANEL)
            dlg.transient(win)
            dlg.resizable(False, False)
            tk.Label(dlg, text=prompt, bg=theme.PANEL, fg=theme.TEXT, font=FONT_S,
                     wraplength=px(320), justify="left").pack(
                anchor="w", padx=px(16), pady=(px(12), px(6)))
            var = tk.StringVar(value=initial)
            e = tk.Entry(dlg, textvariable=var, width=24, bg=theme.FIELD, fg=theme.TEXT,
                         insertbackground=theme.TEXT, bd=0, relief="flat", highlightthickness=1,
                         highlightbackground=theme.BORDER, highlightcolor=theme.GREEN, font=FONT_S)
            e.pack(fill="x", padx=px(16), ipady=px(4))
            row = tk.Frame(dlg, bg=theme.PANEL)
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

        def check_word(w, allow_existing=True):
            if not w:
                return False
            if allow_existing and w in vocab():
                return True
            if is_invalid_kind(w) or not is_valid_new_kind(w):
                messagebox.showwarning(
                    "品类维护",
                    "品类词须为 2~4 字具体中文词，不能为空，也不能是“其他/未知/未分类”。",
                    parent=win)
                return False
            return True

        def add():
            w = ask("新增品类", "品类词（2~4 字具体上位词，不含「其他」）：")
            if not w or not check_word(w):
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
            new = ask("品类改名", f"「{old}」改名为：", old)
            if not new or new == old or not check_word(new):
                return
            old_words = vocab()
            if self.project_store.kind_vocab_rename(pid, old, new):
                reassign({old: new}, old_words)
                self.log(f"品类改名：{old} → {new}")
                refresh()

        def remove():
            sel = selected()
            if not sel:
                return
            cnt = counts(vocab())
            used_sel = [w for w in sel if cnt.get(w, 0) > 0]
            if used_sel:
                target = ask(
                    "删除品类",
                    f"「{'、'.join(used_sel)}」下仍有在用物料，不能改归「其他」。\n"
                    "请填写迁移目标品类词（2~4 字具体词）：", "")
                if not target:
                    return
                if target in sel or not check_word(target, allow_existing=True):
                    messagebox.showwarning("删除品类", "迁移目标不能是被删除的词。", parent=win)
                    return
                msg = (f"删除品类词：{'、'.join(sel)}？\n"
                       f"{sum(cnt.get(w, 0) for w in used_sel)} 个在用物料将改归「{target}」。")
            else:
                target = None
                msg = f"删除品类词：{'、'.join(sel)}？"
            if not messagebox.askyesno("删除品类", msg, parent=win):
                return
            old_words = vocab()
            removed = []
            for w in sel:
                if w in used_sel:
                    if self.project_store.kind_vocab_remove(pid, w, migrate_to=target):
                        removed.append(w)
                else:
                    if self.project_store.kind_vocab_remove(pid, w):
                        removed.append(w)
            if used_sel and target:
                reassign({w: target for w in removed if w in used_sel}, old_words)
            if removed:
                self.log(f"品类词表删除：{'、'.join(removed)}")
            refresh()

        def merge():
            sel = selected()
            if not sel:
                messagebox.showinfo("合并", "请选中要合并的品类词（可多选）。", parent=win)
                return
            target = ask("合并品类", f"将「{'、'.join(sel)}」合并到哪个品类词？", sel[0])
            if not target or not check_word(target):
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
        win.configure(bg=theme.PANEL)
        win.geometry(f"{px(900)}x{px(560)}")
        top = tk.Frame(win, bg=theme.PANEL)
        top.pack(fill="x", padx=px(10), pady=(px(10), px(4)))
        tk.Label(top, text="筛选", bg=theme.PANEL, fg=theme.DIM, font=FONT_S).pack(side="left")
        fvar = tk.StringVar(value="全部")
        cb = ttk.Combobox(top, textvariable=fvar, state="readonly", width=18,
                          values=["全部", "待复核"] + list(self.classes), font=FONT_S)
        cb.pack(side="left", padx=px(6))
        cnt_var = tk.StringVar()
        tk.Label(top, textvariable=cnt_var, bg=theme.PANEL, fg=theme.DIM, font=FONT_S).pack(
            side="left", padx=px(8))
        tk.Label(top, text="双击行：跳到首帧并高亮成员框", bg=theme.PANEL, fg=theme.DIM,
                 font=FONT_S).pack(side="right")
        body = tk.Frame(win, bg=theme.PANEL)
        body.pack(fill="both", expand=True, padx=px(10), pady=px(6))
        left = tk.Frame(body, bg=theme.PANEL)
        left.pack(side="left", fill="both", expand=True)
        st = ttk.Style(win)
        st.configure("Tracks.Treeview", background=theme.FIELD, foreground=theme.TEXT,
                     fieldbackground=theme.FIELD, font=FONT_S, rowheight=px(22))
        st.map("Tracks.Treeview", background=[("selected", theme.GREEN_DIM)],
               foreground=[("selected", theme.GREEN)])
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
        right = tk.Frame(body, bg=theme.PANEL, width=px(360))
        right.pack(side="right", fill="both", padx=(px(10), 0))
        right.pack_propagate(False)
        info_var = tk.StringVar(value="选中一条轨迹")
        tk.Label(right, textvariable=info_var, bg=theme.PANEL, fg=theme.TEXT, font=FONT_S,
                 wraplength=px(340), justify="left").pack(anchor="w")
        preview = tk.Label(right, bg=theme.FIELD, fg=theme.DIM, font=FONT_S, text="（无视图）")
        preview.pack(fill="x", pady=px(6))
        tk.Label(right, text="成员裁剪（点击跳帧）", bg=theme.PANEL, fg=theme.DIM,
                 font=FONT_S).pack(anchor="w")
        strip = tk.Frame(right, bg=theme.PANEL)
        strip.pack(fill="both", expand=True)
        btns = tk.Frame(right, bg=theme.PANEL)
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
                b = tk.Button(strip, image=mph, bg=theme.FIELD, bd=0, relief="flat",
                              activebackground=theme.GREEN_DIM, cursor="hand2",
                              command=lambda r=m.get("frame"), t=tr: jump(r, t))
                b.grid(row=i // 3, column=i % 3, padx=px(3), pady=px(3))
            if len(members) > 12:
                tk.Label(strip, text=f"…共{len(members)}框", bg=theme.PANEL, fg=theme.DIM,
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
