"""仓储层共享小工具：时间戳与 JSON 列解析。"""

import json
import time

def _now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _json_obj(text):
    """把 JSON 文本安全解析为 dict；非法/空值返回 {}。"""
    if isinstance(text, dict):
        return text
    try:
        v = json.loads(text or "{}")
    except (ValueError, TypeError):
        return {}
    return v if isinstance(v, dict) else {}
