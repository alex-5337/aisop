"""标注版本管理对话框。"""

import re
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from . import theme
from .theme import FONT_H, FONT_S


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
        self.configure(bg=theme.BG)
        self.transient(parent)
        self.resizable(False, False)
        tk.Label(self, text="标注版本管理", bg=theme.BG, fg=theme.TEXT, font=FONT_H).pack(
            anchor="w", padx=px(16), pady=(px(14), px(2)))
        tk.Label(self, text="版本是项目标注的不可变快照（标注+物料清单）；训练完成后会自动生成含模型的版本，"
                            "可下载该版本的 ONNX 模型，也可导出标准 YOLO 数据集。",
                 bg=theme.BG, fg=theme.DIM, font=FONT_S, wraplength=px(520), justify="left").pack(
            anchor="w", padx=px(16))

        nrow = tk.Frame(self, bg=theme.PANEL, highlightbackground=theme.BORDER, highlightthickness=1)
        nrow.pack(fill="x", padx=px(16), pady=(px(12), px(8)))
        r = tk.Frame(nrow, bg=theme.PANEL)
        r.pack(fill="x", padx=px(12), pady=px(8))
        app._btn(r, "存当前为新版本", self._save_current, green=True).pack(side="left")
        tk.Label(r, text="把当前全部标注与物料清单固化为快照", bg=theme.PANEL, fg=theme.DIM,
                 font=FONT_S).pack(side="left", padx=(px(8), 0))

        lrow = tk.Frame(self, bg=theme.PANEL, highlightbackground=theme.BORDER, highlightthickness=1)
        lrow.pack(fill="both", expand=True, padx=px(16), pady=(0, px(10)))
        head = tk.Frame(lrow, bg=theme.PANEL)
        head.pack(fill="x", padx=px(12), pady=(px(8), px(4)))
        tk.Label(head, text="已有版本", bg=theme.PANEL, fg=theme.TEXT, font=FONT_H).pack(side="left")
        self.count_label = tk.Label(head, text="", bg=theme.PANEL, fg=theme.DIM, font=FONT_S)
        self.count_label.pack(side="right")
        lf = tk.Frame(lrow, bg=theme.FIELD)
        lf.pack(fill="both", expand=True, padx=px(12), pady=(0, px(10)))
        sb = ttk.Scrollbar(lf, style="Slim.Vertical.TScrollbar")
        sb.pack(side="right", fill="y")
        self.listbox = tk.Listbox(lf, bg=theme.FIELD, fg=theme.TEXT, font=FONT_S, bd=0,
                                  highlightthickness=0, selectbackground=theme.GREEN_DIM,
                                  selectforeground=theme.GREEN, activestyle="none",
                                  exportselection=False, height=8, yscrollcommand=sb.set)
        self.listbox.pack(side="left", fill="both", expand=True)
        sb.config(command=self.listbox.yview)
        ops = tk.Frame(lrow, bg=theme.PANEL)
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
        ops2 = tk.Frame(lrow, bg=theme.PANEL)
        ops2.pack(fill="x", padx=px(12), pady=(0, px(4)))
        app._btn(ops2, "重命名", self._rename,
                 style="Small.TButton").pack(side="left")
        app._btn(ops2, "删除", self._delete,
                 style="Small.TButton").pack(side="left", padx=(px(6), 0))
        self.model_status = tk.Label(lrow, text="选中版本后显示模型状态（有模型 / 无模型）",
                                     bg=theme.PANEL, fg=theme.DIM, font=FONT_S, anchor="w",
                                     wraplength=px(540), justify="left")
        self.model_status.pack(fill="x", padx=px(12), pady=(0, px(2)))
        tk.Label(lrow, text="训练完成的版本带 ONNX 模型，可点「下载模型」保存；恢复会覆盖当前标注"
                            "（恢复前自动备份当前状态）。",
                 bg=theme.PANEL, fg=theme.DIM, font=FONT_S).pack(anchor="w", padx=px(12), pady=(0, px(8)))
        self.listbox.bind("<<ListboxSelect>>", self._on_select_version)
        self._vids = []
        self._refresh()

        bottom = tk.Frame(self, bg=theme.BG)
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
        win.configure(bg=theme.BG)
        win.transient(self)
        win.resizable(False, False)
        tk.Label(win, text=prompt, bg=theme.BG, fg=theme.TEXT, font=FONT_S).pack(
            anchor="w", padx=px(16), pady=(px(14), px(6)))
        var = tk.StringVar(value=initial)
        e = tk.Entry(win, textvariable=var, bg=theme.FIELD, fg=theme.TEXT, insertbackground=theme.TEXT,
                     bd=0, relief="flat", highlightthickness=1,
                     highlightbackground=theme.BORDER, highlightcolor=theme.GREEN, font=FONT_S)
        e.pack(fill="x", padx=px(16), ipady=px(4))
        row = tk.Frame(win, bg=theme.BG)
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
                                f"{r['image_count']}图/{r['box_count']}框/{r['class_count']}个物料"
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
            self.model_status.configure(text="选中版本后显示模型状态（有模型 / 无模型）", fg=theme.DIM)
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
                fg=theme.GREEN)
        else:
            self.model_status.configure(
                text=f"v{row['id']}：无模型（仅标注与物料清单快照，不能下载模型）" + note, fg=theme.DIM)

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
                                               name.strip(), note.strip(),
                                               metas=self.app.material_metas)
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
                                         time.strftime("恢复前备份 %H:%M:%S"), "自动备份",
                                         metas=self.app.material_metas)
        try:
            classes, descs, metas = self.app.projects.restore_version(self.project, vid)
        except Exception as e:
            messagebox.showerror("恢复失败", str(e), parent=self)
            return
        self.app.classes = classes
        self.app.material_descs = descs
        self.app.material_metas = {n: dict(metas.get(n) or {}) for n in classes if metas.get(n)}
        self.app.load_directory(self.project)
        model = self.app.projects.get_version_model(self.project, vid)
        if model is not None:
            self.app.onnx_path = str(model)
            self.app._vmodel.clear()
            self.app._refresh_verify_bar()
            self.app.log(f"已恢复版本 v{vid} 关联模型：{model.name}")
        self.app.log(f"已恢复标注版本 v{vid}（{len(classes)} 个物料）")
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
