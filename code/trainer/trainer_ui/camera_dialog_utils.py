"""摄像头录像窗口的纯函数工具：格式化、参数解析与打开回退。"""
from __future__ import annotations

from pathlib import Path


def fmt_size(n):
    n = float(n or 0)
    if n >= 1024 ** 3:
        return f"{n / 1024 ** 3:.2f} GB"
    if n >= 1024 ** 2:
        return f"{n / 1024 ** 2:.1f} MB"
    if n >= 1024:
        return f"{n / 1024:.0f} KB"
    return f"{int(n)} B"


def fmt_elapsed(sec):
    sec = max(0, int(sec or 0))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def parse_number(text, label, integer=False, allow_negative=False):
    s = str(text or "").strip()
    if not s:
        return 0
    try:
        v = float(s)
    except ValueError:
        raise ValueError(f"{label} 需要填写数字")
    if integer:
        if v != int(v):
            raise ValueError(f"{label} 需要填写整数")
        v = int(v)
    if not allow_negative and v < 0:
        raise ValueError(f"{label} 不能为负数")
    return v


def parse_resolution(text):
    s = str(text or "").strip()
    if not s or s == "摄像头默认":
        return 0, 0
    for sep in ("×", "x", "X", "*"):
        if sep in s:
            left, right = s.split(sep, 1)
            try:
                return max(0, int(left)), max(0, int(right))
            except ValueError:
                break
    return 0, 0


def resolution_label(width, height):
    if not width or not height:
        return "摄像头默认"
    return f"{int(width)}×{int(height)}"


def merge_live_payload(base, update):
    """合并连续实时参数指令：嵌套 offsets 合并，其余键取最新值。"""
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in (base or {}).items()}
    for key, value in (update or {}).items():
        if key == "offsets" and isinstance(value, dict):
            out.setdefault("offsets", {}).update(value)
        else:
            out[key] = value
    return out


def open_attempts(rec, cfg, allow_fallback):
    attempts = [dict(cfg)]
    if allow_fallback:
        fb = {"camera_index": cfg.get("camera_index", 0), "backend": "auto",
              "width": 0, "height": 0, "fps": 0, "fourcc": "", "props": {}}
        if fb != cfg:
            attempts.append(fb)
    last = None
    for attempt in attempts:
        try:
            rec.open(**attempt)
            return attempt
        except Exception as e:
            last = e
            try:
                rec.close()
            except Exception:
                pass
    raise last or RuntimeError("无法打开摄像头")
