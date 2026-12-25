# -*- coding: utf-8 -*-
r"""llm_v2 测试共享夹具：示例框常量、造图工具与 LLM mock（不含测试类）。"""
from __future__ import annotations

import contextlib
import sys
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

_TRAINER = Path(__file__).resolve().parent.parent  # code/trainer
if str(_TRAINER) not in sys.path:
    sys.path.insert(0, str(_TRAINER))

from ltcore import llm_v2  # noqa: E402
from ltcore.llm import tracking as _tracking  # noqa: E402


BOX_A = [0.10, 0.10, 0.20, 0.20]
BOX_B = [0.60, 0.60, 0.20, 0.20]


def _make_image(path, seed=0, size=256):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1000 + seed)
    arr = rng.integers(0, 200, size=(size, size, 3), dtype=np.uint8)
    arr[0, 0] = (seed % 256, 7, 7)
    Image.fromarray(arr, "RGB").save(path)
    return path


@contextlib.contextmanager
def _patch_llm(fake):
    def bad_chat(*a, **k):
        raise AssertionError("测试中不应发生真实 LLM 调用")
    def no_focus(*a, **k):
        return {"name": "", "desc": "", "meta": {}, "label": {"text": ""}, "zooms": 0}
    with mock.patch.multiple(llm_v2, _ask_json=fake, llm_chat=bad_chat), \
            mock.patch.object(llm_v2._llm, "_focus_one", no_focus), \
            mock.patch.object(_tracking, "_reid_session", lambda: None):
        yield


def _kind(prompt):
    if prompt.startswith("你是目标检测标注员"):
        return "detect"
    if prompt.startswith("图中红框"):
        return "miss"
    if "物料品类判定员" in prompt:
        return "repair"
    if "同一物理实例" in prompt:
        return "trackname"
    if "候选实例组" in prompt:
        return "kindmerge"
    if "候选物料类" in prompt:
        return "classmerge"
    if "初判品类可能相同也可能不同" in prompt:
        return "kindgroup"
    if "易混类别" in prompt:
        return "recheck"
    if prompt.startswith("你是物料归类裁决员"):
        return "tinyresolve"
    if "待检查帧" in prompt and "参考中的同一个物体" in prompt:
        return "gap"
    if "候选类别名" in prompt:
        return "describe"
    if "规范类别词典" in prompt and "候选类别" in prompt:
        return "lexicon"
    if "唯一类别" in prompt:
        return "classify"
    if "参考图" in prompt and "同一种物料" in prompt:
        return "confirm"
    return "unknown"
