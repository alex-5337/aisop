"""与 Tk 无关的运行辅助：时间戳、DPI 感知、默认起始目录、绘制光标。"""
import os
import time
from pathlib import Path

from .paths import APP_DIR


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
    local = APP_DIR / "pen.cur"
    if local.is_file():
        return "@" + local.as_posix()
    if os.name == "nt":
        cur_dir = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "Cursors"
        for name in ("aero_pen.cur", "pen_r.cur"):
            p = cur_dir / name
            if p.is_file():
                return "@" + p.as_posix()
    return "pencil"
