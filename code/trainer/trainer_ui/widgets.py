"""自定义深色基础控件：DarkCombo（可输入模糊筛选下拉框）、DarkCheck（布尔开关）。"""

import tkinter as tk
from tkinter import font as tkfont

from . import theme
from .theme import FONT_S, vector_icon_photo


class DarkCombo(tk.Frame):
    """深色可输入下拉框：tk.Entry + 深色下拉列表，替代浅色 ttk.Combobox。
    支持输入文字实时模糊筛选（子串/按序字符/多关键词），↑/↓ 选择、Enter 确认。
    兼容所用 API：configure(values/state)、cget(state)、bind、focus_set、
    selection_range、icursor；选中下拉项时触发 <<ComboboxSelected>>。"""

    def __init__(self, parent, textvariable=None, width=12):
        super().__init__(parent, bg=theme.PANEL)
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
        self.entry = tk.Entry(self, textvariable=self.var, bg=theme.FIELD, fg=theme.TEXT,
                              disabledbackground=theme.FIELD, disabledforeground=theme.DIM,
                              insertbackground=theme.TEXT, bd=0, relief="flat",
                              highlightthickness=1, highlightbackground=theme.BORDER,
                              highlightcolor=theme.GREEN, font=FONT_S, width=width)
        self.entry.pack(side="left", fill="x", expand=True, ipady=4)
        sz = max(12, int(round(14 * self.winfo_fpixels("1i") / 96.0)))
        self._icon_on = vector_icon_photo("chevron_down", theme.TEXT, sz)
        self._icon_off = vector_icon_photo("chevron_down", theme.DIM, sz)
        self.btn = tk.Button(self, image=self._icon_on, bg=theme.FIELD, bd=0, relief="flat",
                             activebackground=theme.GREEN_DIM, highlightthickness=0,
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
        top.configure(bg=theme.BORDER)
        try:
            top.attributes("-topmost", True)
        except tk.TclError:
            pass
        lb = tk.Listbox(top, bg=theme.FIELD, fg=theme.TEXT, font=FONT_S, bd=0, highlightthickness=0,
                        selectbackground=theme.GREEN_DIM, selectforeground=theme.GREEN,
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
        super().__init__(parent, bg=theme.PANEL, fg=theme.DIM, bd=0, relief="flat",
                         disabledforeground=theme.DIM,
                         activebackground=theme.GREEN_DIM, activeforeground=theme.GREEN,
                         font=FONT_S, anchor="w", command=self._toggle, **kw)
        self._var.trace_add("write", lambda *a: self._sync())
        self._sync()

    def _sync(self):
        on = bool(self._var.get())
        # 用 ●/○（雅黑可渲染），避免 ☑/☐ 缺字形显示为白块
        self.configure(text=("● " if on else "○ ") + self._text,
                       bg=theme.FIELD if on else theme.PANEL,
                       fg=theme.GREEN if on else theme.DIM)

    def _toggle(self):
        self._var.set(not bool(self._var.get()))
        if self._command:
            self._command()


class DarkSlider(tk.Canvas):
    """深色圆角滑块：Canvas 绘制轨道与圆钮，替代老旧的 tk.Scale。
    绑定 IntVar；拖动/点击/方向键更新数值并回调 command(value)，松手回调
    release_command(value)；程序 var.set 只重绘不回调。兼容 configure(state=…)。"""

    def __init__(self, parent, variable=None, from_=0, to=100, command=None,
                 release_command=None, width=180, height=28, bg=None, **kw):
        self._var = variable if variable is not None else tk.IntVar(value=int(from_))
        self._min = int(from_)
        self._max = int(to)
        self._command = command
        self._release_command = release_command
        self._state = "normal"
        self._dragging = False
        super().__init__(parent, width=width, height=height,
                         bg=bg or theme.PANEL, highlightthickness=0, bd=0,
                         cursor="hand2", **kw)
        self._var.trace_add("write", lambda *a: self._redraw())
        self.bind("<Configure>", lambda e: self._redraw())
        self.bind("<ButtonPress-1>", self._on_press)
        self.bind("<B1-Motion>", self._on_drag)
        self.bind("<ButtonRelease-1>", self._on_release)
        self.bind("<Left>", lambda e: self._step(-1))
        self.bind("<Right>", lambda e: self._step(1))
        self.bind("<Prior>", lambda e: self._step(10))
        self.bind("<Next>", lambda e: self._step(-10))
        self._redraw()

    def configure(self, **kw):
        if "state" in kw:
            self._state = "disabled" if kw.pop("state") == "disabled" else "normal"
            self._redraw()
        if kw:
            super().configure(**kw)

    def cget(self, key):
        if key == "state":
            return self._state
        return super().cget(key)

    def set_range(self, lo, hi):
        """按当前摄像头的硬件范围重设滑块区间，并把数值收拢到新区间内。"""
        lo, hi = int(lo), int(hi)
        if hi <= lo:
            hi = lo + 1
        if (lo, hi) == (self._min, self._max):
            return
        self._min, self._max = lo, hi
        value = max(lo, min(hi, int(self._var.get())))
        if value != int(self._var.get()):
            self._var.set(value)
        else:
            self._redraw()

    def range(self):
        return self._min, self._max

    def _geom(self):
        w = self.winfo_width()
        if w <= 1:
            w = int(self.cget("width"))
        h = self.winfo_height()
        if h <= 1:
            h = int(self.cget("height"))
        pad = 8
        x0 = pad
        x1 = max(x0 + 1, w - pad)
        return w, h, h // 2, x0, x1

    def _frac(self):
        span = max(1, self._max - self._min)
        v = int(self._var.get())
        return max(0.0, min(1.0, (v - self._min) / span))

    def _redraw(self):
        if not self.winfo_exists():
            return
        self.delete("all")
        _w, h, cy, x0, x1 = self._geom()
        tx = x0 + self._frac() * (x1 - x0)
        disabled = self._state == "disabled"
        track = theme.FIELD if disabled else theme.BORDER
        active = theme.MUTED if disabled else theme.GREEN
        knob = theme.MUTED if disabled else theme.GREEN
        th = max(3, int(round(h * 0.13)))
        self.create_line(x0, cy, x1, cy, width=th, capstyle=tk.ROUND, fill=track)
        if tx > x0 + 0.5:
            self.create_line(x0, cy, tx, cy, width=th, capstyle=tk.ROUND, fill=active)
        r = max(4, int(round(h * 0.20)))
        self.create_oval(tx - r - 2, cy - r - 2, tx + r + 2, cy + r + 2,
                         fill=theme.PANEL, outline="")
        self.create_oval(tx - r, cy - r, tx + r, cy + r, fill=knob, outline="")

    def _pos_value(self, x):
        _w, _h, _cy, x0, x1 = self._geom()
        frac = max(0.0, min(1.0, (x - x0) / max(1, x1 - x0)))
        return int(round(self._min + frac * (self._max - self._min)))

    def _set(self, value, fire=True, release=False):
        value = max(self._min, min(self._max, int(round(value))))
        changed = value != int(self._var.get())
        if changed:
            self._var.set(value)
        if fire:
            if self._command and changed:
                self._command(value)
            if release and self._release_command:
                self._release_command(value)

    def _step(self, delta):
        if self._state == "disabled":
            return "break"
        old = int(self._var.get())
        new = max(self._min, min(self._max, old + delta))
        if new != old:
            self._var.set(new)
            if self._command:
                self._command(new)
            elif self._release_command:
                self._release_command(new)
        return "break"

    def _on_press(self, e):
        if self._state == "disabled":
            return "break"
        self.focus_set()
        self._dragging = True
        self._set(self._pos_value(e.x), fire=True)
        return "break"

    def _on_drag(self, e):
        if self._state == "disabled" or not self._dragging:
            return "break"
        self._set(self._pos_value(e.x), fire=True)
        return "break"

    def _on_release(self, e):
        if self._state == "disabled":
            return "break"
        if self._dragging:
            self._dragging = False
            self._set(self._pos_value(e.x), fire=True, release=True)
        return "break"
