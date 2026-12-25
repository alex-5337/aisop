"""项目管理对话框。"""

import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

from . import theme
from .theme import FONT_H, FONT_S
from .widgets import DarkCheck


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
        self.configure(bg=theme.BG)
        self.transient(parent)
        self.resizable(False, False)

        tk.Label(self, text="项目管理", bg=theme.BG, fg=theme.TEXT, font=FONT_H).pack(
            anchor="w", padx=px(16), pady=(px(14), px(2)))
        tk.Label(self, text=f"项目根目录：{self.root_dir}", bg=theme.BG, fg=theme.DIM, font=FONT_S,
                 wraplength=px(440), justify="left").pack(anchor="w", padx=px(16))

        nrow = tk.Frame(self, bg=theme.PANEL, highlightbackground=theme.BORDER, highlightthickness=1)
        nrow.pack(fill="x", padx=px(16), pady=(px(12), px(8)))
        tk.Label(nrow, text="新建项目", bg=theme.PANEL, fg=theme.TEXT, font=FONT_H).pack(
            anchor="w", padx=px(12), pady=(px(8), px(4)))
        r = tk.Frame(nrow, bg=theme.PANEL)
        r.pack(fill="x", padx=px(12), pady=(0, px(8)))
        self.name_var = tk.StringVar(value="")
        self.name_entry = tk.Entry(r, textvariable=self.name_var, bg=theme.FIELD, fg=theme.TEXT,
                                   insertbackground=theme.TEXT, bd=0, relief="flat",
                                   highlightthickness=1, highlightbackground=theme.BORDER,
                                   highlightcolor=theme.GREEN, font=FONT_S)
        self.name_entry.pack(side="left", fill="x", expand=True, ipady=px(4))
        self.name_entry.bind("<Return>", lambda e: self._create())
        app._btn(r, "创建并打开", self._create, green=True).pack(side="left", padx=(px(6), 0))
        tk.Label(nrow, text="项目以 8 位 UUID 区分（作为文件夹名），项目名可重复，仅作显示用途。",
                 bg=theme.PANEL, fg=theme.DIM, font=FONT_S).pack(anchor="w", padx=px(12), pady=(0, px(8)))

        lrow = tk.Frame(self, bg=theme.PANEL, highlightbackground=theme.BORDER, highlightthickness=1)
        lrow.pack(fill="both", expand=True, padx=px(16), pady=(0, px(10)))
        head = tk.Frame(lrow, bg=theme.PANEL)
        head.pack(fill="x", padx=px(12), pady=(px(8), px(4)))
        tk.Label(head, text="已有项目", bg=theme.PANEL, fg=theme.TEXT, font=FONT_H).pack(side="left")
        self.show_archived = tk.BooleanVar(value=False)
        DarkCheck(head, text="显示已归档", variable=self.show_archived,
                  command=self._refresh, padx=px(8), pady=px(2)).pack(
            side="left", padx=(px(10), 0))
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
        self.listbox.bind("<Double-Button-1>", lambda e: self._open_selected())
        ops = tk.Frame(lrow, bg=theme.PANEL)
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
                 bg=theme.PANEL, fg=theme.DIM, font=FONT_S).pack(anchor="w", padx=px(12), pady=(0, px(8)))
        self._paths = []
        self._archived = []
        self._names = []
        self._refresh()

        bottom = tk.Frame(self, bg=theme.BG)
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
                self.listbox.itemconfigure(shown, foreground=theme.DIM)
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
        win.configure(bg=theme.PANEL)
        win.transient(self)
        win.resizable(False, False)
        result = {"name": None}
        tk.Label(win, text=title, bg=theme.PANEL, fg=theme.TEXT, font=FONT_H).pack(
            anchor="w", padx=px(16), pady=(px(12), px(6)))
        var = tk.StringVar(value=initial)
        entry = tk.Entry(win, textvariable=var, width=32, bg=theme.FIELD, fg=theme.TEXT,
                         insertbackground=theme.TEXT, bd=0, relief="flat", highlightthickness=1,
                         highlightbackground=theme.BORDER, highlightcolor=theme.GREEN, font=FONT_S)
        entry.pack(fill="x", padx=px(16), ipady=px(4))

        def ok():
            result["name"] = var.get().strip()
            win.destroy()

        entry.bind("<Return>", lambda e: ok())
        row = tk.Frame(win, bg=theme.PANEL)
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
