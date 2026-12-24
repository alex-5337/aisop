"""OpenAI 兼容 HTTP 调用与消息文本提取。"""

import base64
import io
import json

from PIL import Image

def llm_chat_raw(cfg, messages, timeout=90, tools=None, tool_choice=None, temperature=None):
    """调用 OpenAI 兼容接口，返回 assistant message（含 content / tool_calls），供工具调用循环使用。
    temperature 缺省 0（最稳定）；仲裁等需要少量多样性的场景可显式传 0.1。"""
    import urllib.error
    import urllib.request
    url = cfg["base_url"].rstrip("/") + "/chat/completions"
    # enable_thinking=false：关闭混合思考模型的思考模式，提速并避免思考文本混入输出；
    # cfg["enable_thinking"]=True 时打开思考模式（推理内容走 reasoning_content，不进正文）
    payload = {"model": cfg["model"], "messages": messages,
               "temperature": 0 if temperature is None else float(temperature),
               "enable_thinking": bool(cfg.get("enable_thinking"))}
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = tool_choice or "auto"
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, method="POST", headers={
        "Content-Type": "application/json",
        "Authorization": "Bearer " + cfg["api_key"]})
    try:
        # 大模型请求直连，不继承系统里可能残留的 VPN/代理环境变量
        # （HTTP_PROXY/HTTPS_PROXY 指向已退出的本地代理时会被 WinError 10061 拒绝）。
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            detail = e.read().decode("utf-8", "replace")[:300]
        except Exception:
            pass
        raise RuntimeError(f"HTTP {e.code} {detail}".strip())
    except Exception as e:
        raise RuntimeError(str(e))
    try:
        return data["choices"][0]["message"]
    except Exception:
        raise RuntimeError("返回格式异常：" + json.dumps(data, ensure_ascii=False)[:300])


def _message_text(msg):
    """取 assistant message 的文本内容（兼容 content 为字符串或分段列表）。"""
    c = (msg or {}).get("content")
    if isinstance(c, list):
        return "".join(p.get("text", "") for p in c if isinstance(p, dict)).strip()
    return (c or "").strip()


def llm_chat(cfg, messages, timeout=90, temperature=None):
    return _message_text(llm_chat_raw(cfg, messages, timeout=timeout, temperature=temperature))


def image_data_url(pil_img, max_side=1280, quality=88):
    """编码为 data URL；max_side<=0 表示不缩放（原始分辨率），quality 为 JPEG 质量。"""
    im = pil_img.convert("RGB")
    w, h = im.size
    if max_side and max_side > 0:
        scale = min(1.0, max_side / max(w, h))
        if scale < 1.0:
            im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=int(quality))
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii"), im.size
