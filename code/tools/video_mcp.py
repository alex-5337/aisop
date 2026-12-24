# -*- coding: utf-8 -*-
"""视频查看 MCP 服务器（stdio JSON-RPC 2.0，仅依赖 Pillow/cv2，不依赖 mcp SDK）。

供 AI 客户端（TRAE / Claude / Cursor 等）以工具调用方式自主看视频：
open_video 打开视频/帧目录；get_frame 取帧；step_frame 前后回看；
zoom 放大区域；zoom_out 缩小回上层；pick_point 点点（坐标 + 颜色 + 局部放大图）。
"""
from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
SERVER_NAME = "video-viewer"
SERVER_VERSION = "1.0.0"
PROTOCOL_VERSION = "2024-11-05"

STATE = {"video": None, "index": 0, "zoom_stack": []}


# ---------------- 视频/帧读取 ----------------
def _open_source(path_str):
    p = Path(path_str).expanduser()
    if not p.exists():
        raise ValueError("路径不存在：%s" % p)
    if p.is_dir():
        frames = sorted(
            (q for q in p.rglob("*") if q.suffix.lower() in IMG_EXTS),
            key=lambda q: (str(q.parent), q.name))
        if not frames:
            raise ValueError("目录下没有图片帧：%s" % p)
        with Image.open(frames[0]) as im:
            w, h = im.size
        return {"kind": "frames", "path": p, "frames": frames, "total": len(frames),
                "fps": None, "w": w, "h": h, "duration": None}
    if cv2 is None:
        raise ValueError("读取视频文件需要 opencv-python，未安装")
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        raise ValueError("无法打开视频：%s" % p)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if total <= 0:
        raise ValueError("无法读取帧数：%s" % p)
    return {"kind": "video", "path": p, "frames": None, "total": total,
            "fps": fps, "w": w, "h": h, "duration": (total / fps if fps > 0 else None)}


def _read_frame(src, idx):
    idx = max(0, min(int(src["total"]) - 1, int(idx)))
    if src["kind"] == "frames":
        with Image.open(src["frames"][idx]) as im:
            return im.convert("RGB"), idx
    cap = cv2.VideoCapture(str(src["path"]))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            raise ValueError("读取第 %d 帧失败" % idx)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb), idx
    finally:
        cap.release()


def _b64_jpeg(im, max_side=1280, quality=90):
    if max_side and max_side > 0 and max(im.size) > max_side:
        im = im.copy()
        im.thumbnail((max_side, max_side), Image.LANCZOS)
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="JPEG", quality=int(quality))
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _norm_box(raw, W, H):
    """接受 0~1 归一化 [x,y,w,h] 或像素 [x,y,w,h]，返回归一化裁剪框。"""
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        raise ValueError("box 需要 [x,y,w,h] 四个数")
    x, y, w, h = [float(v) for v in raw]
    if max(abs(x), abs(y), abs(w), abs(h)) > 1.5:
        x, y, w, h = x / W, y / H, w / W, h / H
    x = max(0.0, min(1.0, x))
    y = max(0.0, min(1.0, y))
    w = max(0.005, min(1.0 - x, w))
    h = max(0.005, min(1.0 - y, h))
    return [x, y, w, h]


def _crop(im, box):
    W, H = im.size
    x, y, w, h = box
    return im.crop((int(round(x * W)), int(round(y * H)),
                    int(round((x + w) * W)), int(round((y + h) * H))))


def _need_video():
    if not STATE["video"]:
        raise ValueError("请先调用 open_video(path) 打开视频文件或帧目录")
    return STATE["video"]


def _view_result(im, text, max_side):
    return [{"type": "text", "text": text},
            {"type": "image", "data": _b64_jpeg(im, max_side=max_side),
             "mimeType": "image/jpeg"}]


# ---------------- 工具实现 ----------------
def tool_open_video(path):
    src = _open_source(path)
    STATE["video"] = src
    STATE["index"] = 0
    STATE["zoom_stack"] = []
    lines = ["已打开：%s" % src["path"], "类型：%s，共 %d 帧，分辨率 %dx%d" % (
        "视频文件" if src["kind"] == "video" else "帧图片目录", src["total"], src["w"], src["h"])]
    if src["fps"]:
        lines.append("fps=%.2f，时长≈%.1fs" % (src["fps"], src["duration"] or 0.0))
    lines.append("接下来可用 get_frame / step_frame / zoom / zoom_out / pick_point。")
    return [{"type": "text", "text": "\n".join(lines)}]


def tool_get_frame(index=None, time=None, max_side=1280):
    src = _need_video()
    if time is not None:
        if not src.get("fps"):
            raise ValueError("帧目录模式无 fps，请传 index 而不是 time")
        idx = int(round(float(time) * src["fps"]))
    elif index is not None:
        idx = int(index)
    else:
        idx = STATE["index"]
    im, idx = _read_frame(src, idx)
    STATE["index"] = idx
    STATE["zoom_stack"] = []
    t = ("第 %d 帧（共 %d 帧%s）" % (
        idx, src["total"], "，t≈%.2fs" % (idx / src["fps"]) if src.get("fps") else ""))
    return _view_result(im, t + "，整帧 %dx%d" % im.size, max_side)


def tool_step_frame(step=1, max_side=1280):
    src = _need_video()
    return tool_get_frame(index=STATE["index"] + int(step), max_side=max_side)


def tool_zoom(box, frame=None, max_side=1600, relative=False):
    """放大区域；box 默认相对整帧原图坐标（0~1 或像素）。
    relative=True 时 box 相对当前放大视图（即上一轮 zoom 的裁剪区域）坐标。"""
    src = _need_video()
    idx = STATE["index"] if frame is None else int(frame)
    im, idx = _read_frame(src, idx)
    W, H = im.size
    nb = _norm_box(box, W, H)
    if relative and STATE["zoom_stack"]:
        vb = STATE["zoom_stack"][-1]["box"]
        nb = [max(0.0, min(1.0, vb[0] + nb[0] * vb[2])),
              max(0.0, min(1.0, vb[1] + nb[1] * vb[3])),
              max(0.005, nb[2] * vb[2]), max(0.005, nb[3] * vb[3])]
    STATE["index"] = idx
    STATE["zoom_stack"].append({"frame": idx, "box": nb})
    crop = _crop(im, nb)
    px = [int(round(nb[0] * W)), int(round(nb[1] * H)),
          int(round((nb[0] + nb[2]) * W)), int(round((nb[1] + nb[3]) * H))]
    text = ("放大：第 %d 帧 区域 box=%s（归一化）像素框=%s，裁剪后 %dx%d，缩放栈深 %d"
            % (idx, [round(v, 4) for v in nb], px, crop.width, crop.height, len(STATE["zoom_stack"])))
    return _view_result(crop, text, max_side)


def tool_zoom_out(steps=1, max_side=1280):
    src = _need_video()
    for _ in range(max(1, int(steps))):
        if STATE["zoom_stack"]:
            STATE["zoom_stack"].pop()
    idx = STATE["index"]
    im, idx = _read_frame(src, idx)
    if STATE["zoom_stack"]:
        nb = STATE["zoom_stack"][-1]["box"]
        crop = _crop(im, nb)
        text = ("缩小回上一层：第 %d 帧 区域 box=%s，缩放栈深 %d"
                % (idx, [round(v, 4) for v in nb], len(STATE["zoom_stack"])))
        return _view_result(crop, text, max_side)
    return _view_result(im, "缩小回整帧：第 %d 帧（共 %d 帧）" % (idx, src["total"]), max_side)


def tool_pick_point(x, y, radius=0.08, frame=None, max_side=1200):
    src = _need_video()
    idx = STATE["index"] if frame is None else int(frame)
    im, idx = _read_frame(src, idx)
    W, H = im.size
    xn, yn = float(x), float(y)
    if max(abs(xn), abs(yn)) > 1.5:  # 像素坐标
        xn, yn = xn / W, yn / H
    xn = max(0.0, min(1.0, xn))
    yn = max(0.0, min(1.0, yn))
    r = float(radius)
    rb = r / max(W, H) if r > 1.5 else r
    rb = max(0.005, min(0.5, rb))
    box = [max(0.0, xn - rb), max(0.0, yn - rb),
           min(1.0, xn + rb) - max(0.0, xn - rb), min(1.0, yn + rb) - max(0.0, yn - rb)]
    crop = _crop(im, box).convert("RGB")
    px, py = int(round(xn * W)), int(round(yn * H))
    rgb = im.getpixel((min(W - 1, px), min(H - 1, py)))
    # 在裁剪图上画十字标记该点
    cw, ch = crop.size
    cx = int(round((xn - box[0]) / max(box[2], 1e-6) * cw))
    cy = int(round((yn - box[1]) / max(box[3], 1e-6) * ch))
    d = ImageDraw.Draw(crop)
    d.line([(cx - 18, cy), (cx + 18, cy)], fill=(255, 0, 0), width=2)
    d.line([(cx, cy - 18), (cx, cy + 18)], fill=(255, 0, 0), width=2)
    d.ellipse([cx - 24, cy - 24, cx + 24, cy + 24], outline=(255, 0, 0), width=2)
    text = ("点点：第 %d 帧 归一化(%.4f, %.4f) 像素(%d, %d)，该点颜色 RGB=%s；"
            "周边放大图 box=%s（半径 %.3f）" % (
                idx, xn, yn, px, py, tuple(int(v) for v in rgb),
                [round(v, 4) for v in box], rb))
    return _view_result(crop, text, max_side)


def tool_contact_sheet(frames=None, count=12, cols=4, cell=360, max_side=1600):
    """一次看多帧缩略图网格（先扫全片找候选物料，再单帧细看）。返回拼图+帧号映射。"""
    src = _need_video()
    total = int(src["total"])
    if isinstance(frames, (list, tuple)) and frames:
        idxs = [max(0, min(total - 1, int(v))) for v in frames][:64]
    else:
        cnt = max(1, min(48, int(count or 12)))
        idxs = [min(total - 1, int((i + 0.5) * total / cnt)) for i in range(cnt)]
    idxs = list(dict.fromkeys(idxs))
    cols = max(1, min(len(idxs), int(cols or 4)))
    rows = (len(idxs) + cols - 1) // cols
    cell_w = cell
    cell_h = int(round(cell * 0.62))
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), (24, 24, 24))
    d = ImageDraw.Draw(sheet)
    for k, idx in enumerate(idxs):
        im, _ = _read_frame(src, idx)
        im.thumbnail((cell_w - 4, cell_h - 4), Image.LANCZOS)
        cx = (k % cols) * cell_w + (cell_w - im.width) // 2
        cy = (k // cols) * cell_h + (cell_h - im.height) // 2
        sheet.paste(im, (cx, cy))
        d.rectangle([(k % cols) * cell_w + 2, (k // cols) * cell_h + 2,
                     (k % cols) * cell_w + 58, (k // cols) * cell_h + 20], fill=(0, 0, 0))
        d.text(((k % cols) * cell_w + 5, (k // cols) * cell_h + 4), "F%d" % idx, fill=(255, 230, 0))
    rows_txt = []
    for r in range(rows):
        part = idxs[r * cols:(r + 1) * cols]
        rows_txt.append("行%d：%s" % (r + 1, " ".join("格%d=帧%d" % (c + 1, v)
                                                    for c, v in enumerate(part))))
    text = ("缩略拼图 %d 帧（%d列×%d行），每格左上角黄字是帧号：\n%s\n"
            "先用它扫全片找不同物料/变化区域，再用 get_frame(index=帧号) 或 zoom(box) 细看。"
            % (len(idxs), cols, rows, "\n".join(rows_txt)))
    return _view_result(sheet, text, max_side)


TOOLS = [
    {
        "name": "open_video",
        "description": "打开一个视频文件（mp4 等）或帧图片目录，记录为当前视频。返回帧数/fps/分辨率。",
        "inputSchema": {"type": "object", "properties": {
            "path": {"type": "string", "description": "视频文件路径或帧图片目录路径"}},
            "required": ["path"]},
    },
    {
        "name": "get_frame",
        "description": "取指定帧：可传 index（帧号，从 0 开始）或 time（秒）或都不传=当前帧。返回整帧图片与帧信息。",
        "inputSchema": {"type": "object", "properties": {
            "index": {"type": "integer", "description": "帧号（0 起）"},
            "time": {"type": "number", "description": "时间（秒），需视频有 fps"},
            "max_side": {"type": "integer", "description": "返回图片最大边像素，默认 1280；0=原分辨率"}}},
    },
    {
        "name": "step_frame",
        "description": "基于当前帧前后翻看（回看/前进）：step 为正向后、为负向前。返回该帧整图。",
        "inputSchema": {"type": "object", "properties": {
            "step": {"type": "integer", "description": "步数（负数为回看），默认 1"},
            "max_side": {"type": "integer", "description": "返回图片最大边像素，默认 1280"}}},
    },
    {
        "name": "zoom",
        "description": "放大当前/指定帧的某个区域。box 默认相对整帧原图的 0~1 归一化 [x,y,w,h]（也接受像素）；relative=true 时相对当前放大视图。返回放大裁剪图并压入缩放栈。",
        "inputSchema": {"type": "object", "properties": {
            "box": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4,
                    "description": "区域 [x,y,w,h]，0~1 归一化或像素；默认相对整帧原图"},
            "frame": {"type": "integer", "description": "帧号（不传=当前帧）"},
            "relative": {"type": "boolean", "description": "true=box 相对当前放大视图坐标，默认 false（相对整帧）"},
            "max_side": {"type": "integer", "description": "返回图片最大边像素，默认 1600"}},
            "required": ["box"]},
    },
    {
        "name": "contact_sheet",
        "description": "一次看多帧缩略图网格（带帧号）：scan 全片找不同物料/变化点，再用 get_frame/zoom 细看。可传 frames 指定帧号或 count 均匀采样。",
        "inputSchema": {"type": "object", "properties": {
            "frames": {"type": "array", "items": {"type": "integer"},
                       "description": "指定帧号列表（不传则均匀采样）"},
            "count": {"type": "integer", "description": "均匀采样帧数，默认 12（最多 48）"},
            "cols": {"type": "integer", "description": "列数，默认 4"},
            "cell": {"type": "integer", "description": "单格像素尺寸，默认 360"},
            "max_side": {"type": "integer", "description": "拼图输出最大边像素，默认 1600"}}},
    },
    {
        "name": "zoom_out",
        "description": "缩小回上一层视图（弹出缩放栈）；栈空则回整帧。",
        "inputSchema": {"type": "object", "properties": {
            "steps": {"type": "integer", "description": "回退层数，默认 1"},
            "max_side": {"type": "integer", "description": "返回图片最大边像素，默认 1280"}}},
    },
    {
        "name": "pick_point",
        "description": "点点：给帧内一点（0~1 归一化或像素 x,y），返回该点像素坐标/颜色与该点周边放大图（图上红字十字标记该点）。",
        "inputSchema": {"type": "object", "properties": {
            "x": {"type": "number", "description": "点 x（0~1 归一化或像素）"},
            "y": {"type": "number", "description": "点 y（0~1 归一化或像素）"},
            "radius": {"type": "number", "description": "周边半径（归一化，默认 0.08）"},
            "frame": {"type": "integer", "description": "帧号（不传=当前帧）"},
            "max_side": {"type": "integer", "description": "返回图片最大边像素，默认 1200"}},
            "required": ["x", "y"]},
    },
]

_DISPATCH = {
    "open_video": tool_open_video,
    "get_frame": tool_get_frame,
    "step_frame": tool_step_frame,
    "zoom": tool_zoom,
    "zoom_out": tool_zoom_out,
    "contact_sheet": tool_contact_sheet,
    "pick_point": tool_pick_point,
}


# ---------------- JSON-RPC stdio ----------------
def _result(req_id, result):
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _error(req_id, code, message):
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def handle_message(msg):
    if not isinstance(msg, dict):
        return _error(None, -32600, "invalid request")
    method = msg.get("method")
    req_id = msg.get("id")
    if method == "initialize":
        proto = (msg.get("params") or {}).get("protocolVersion") or PROTOCOL_VERSION
        return _result(req_id, {
            "protocolVersion": proto,
            "capabilities": {"tools": {}},
            "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
        })
    if method == "ping":
        return _result(req_id, {})
    if method == "tools/list":
        return _result(req_id, {"tools": TOOLS})
    if method == "tools/call":
        params = msg.get("params") or {}
        name = params.get("name")
        args = params.get("arguments") or {}
        fn = _DISPATCH.get(name)
        if fn is None:
            return _result(req_id, {"content": [
                {"type": "text", "text": "未知工具：%s" % name}], "isError": True})
        try:
            content = fn(**args)
            return _result(req_id, {"content": content, "isError": False})
        except Exception as ex:
            return _result(req_id, {"content": [
                {"type": "text", "text": "工具 %s 出错：%s" % (name, ex)}], "isError": True})
    if req_id is None:  # notification（如 notifications/initialized）
        return None
    return _error(req_id, -32601, "method not found: %s" % method)


def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except Exception:
            continue
        try:
            resp = handle_message(msg)
        except Exception as ex:
            resp = _error(msg.get("id") if isinstance(msg, dict) else None, -32603, str(ex))
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
