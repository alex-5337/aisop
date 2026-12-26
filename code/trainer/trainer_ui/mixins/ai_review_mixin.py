"""AI 词表维护窗口：项目品类（大类-中类-小类）词表增删改合并。"""

import tkinter as tk
from ltcore.llm_v2 import is_invalid_kind, is_valid_new_kind, normalize_kind
from tkinter import messagebox, ttk

from .. import theme
from ..theme import FONT_S


class AiReviewMixin:
    """AI 词表维护：项目品类词表增删改合并。"""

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
                lb.insert("end", f"{w}（{cnt.get(w, 0)} 个物料）")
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
                    "品类须为「大类-中类-小类」三级路径（每段 2~4 字，如 机械件-紧固件-螺钉；"
                    "旧单段词兼容），不能为空或“其他/未知/未分类”。",
                    parent=win)
                return False
            return True

        def add():
            w = ask("新增品类", "品类路径 大类-中类-小类（如 机械件-紧固件-螺钉）：")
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
