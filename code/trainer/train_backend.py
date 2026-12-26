# train_backend.py
# 标注与训练 exe 的训练后端：调用 ultralytics 完成训练与 ONNX 导出。
# 与 C++ 端约定按行协议输出（其余原始输出直接进日志窗）：
#   LOG <文本>          普通日志
#   EPOCH <当前> <总数>  训练进度
#   VAL <mAP50> <mAP50-95>  每轮验证指标
#   BEST <best.pt 路径>
#   EXPORT <onnx 路径>
#   DONE / FAIL <原因>
# 用法：
#   python train_backend.py --check
#   python train_backend.py --data data.yaml --model yolo11n.pt --epochs 100
#       --imgsz 640 --batch 16 --device auto --project runs --name train --opset 17
import argparse
import os
import shutil
import sys
from pathlib import Path

# 离线优先：禁止 Ultralytics 启动时做联网检查/自动安装/事件上报，预训练权重用随包本地文件
os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")


def emit(line):
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def resolve_local_model(model_arg, base_dir=None):
    """训练模型路径优先用本地文件（绝对路径或训练器目录随包权重），找不到返回 None。"""
    here = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parent
    raw = str(model_arg or "").strip()
    if not raw:
        return None
    p = Path(raw)
    if p.is_absolute():
        candidates = [p]
    else:
        candidates = [here / raw, here / "models" / p.name, here / "weights" / p.name, p]
    for c in candidates:
        try:
            if c.is_file():
                return str(c.resolve())
        except OSError:
            continue
    return None


# 国内 GitHub 加速源（按优先级尝试）：{path} 为 github.com 后的路径（以 / 开头）
_GH_MIRROR_TEMPLATES = (
    "https://files.m.daocloud.io/github.com{path}",
    "https://gh-proxy.com/https://github.com{path}",
    "https://ghproxy.net/https://github.com{path}",
)


def _github_mirror_urls(url):
    """GitHub 资源地址 → 国内加速源地址列表（加速源在前，GitHub 原地址最后兜底）。"""
    low = url.lower()
    if low.startswith("https://github.com/"):
        path = url[len("https://github.com"):]
    elif low.startswith("http://github.com/"):
        path = url[len("http://github.com"):]
    else:
        return [url]
    return [tpl.format(path=path) for tpl in _GH_MIRROR_TEMPLATES] + [url]


def enable_github_mirror():
    """Ultralytics 默认从 github.com 下载模型/资源，国内常超时；把 GitHub 下载
    默认改走国内加速源，全部失败后再自动回退 GitHub 原地址。"""
    try:
        from ultralytics.utils import downloads as dl
        orig = getattr(dl, "_aisop_orig_safe_download", None) or dl.safe_download
        dl._aisop_orig_safe_download = orig

        def _safe_download(*args, **kwargs):
            url = args[0] if args else kwargs.get("url")
            if not isinstance(url, (str, Path)):
                return orig(*args, **kwargs)
            urls = _github_mirror_urls(str(url))
            if len(urls) == 1:
                return orig(*args, **kwargs)
            last_err = None
            for i, u in enumerate(urls):
                is_mirror = i < len(urls) - 1
                if args:
                    call_args, call_kw = (u,) + args[1:], dict(kwargs)
                else:
                    call_args, call_kw = args, dict(kwargs)
                    call_kw["url"] = u
                if is_mirror:
                    call_kw["retry"] = 0  # 加速源快速失败，不原地重试等待
                try:
                    if is_mirror:
                        emit("LOG 国内加速源下载：%s" % u)
                    return orig(*call_args, **call_kw)
                except Exception as e:
                    last_err = e
                    if is_mirror:
                        emit("LOG 加速源不可用，切换下一个源：%s" % e)
            raise last_err

        dl.safe_download = _safe_download
    except Exception as e:
        emit("LOG 启用下载兜底失败：%s" % e)


def prepare_offline_font():
    """Ultralytics 遇到非 ASCII 类别名（中文）时会联网下载 Arial.Unicode.ttf，
    网络受限/无法访问 GitHub 时会卡住训练数分钟甚至失败；这里优先使用随训练器
    分发的本地字体（同目录 Arial.Unicode.ttf / fonts/Arial.Unicode.ttf），
    复制到 Ultralytics 缓存目录直接跳过联网；未随包携带时再回退系统字体。"""
    try:
        from ultralytics.utils import USER_CONFIG_DIR
        target = Path(USER_CONFIG_DIR) / "Arial.Unicode.ttf"
        if target.is_file() and target.stat().st_size > 0:
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        here = Path(__file__).resolve().parent
        candidates = [here / "Arial.Unicode.ttf", here / "fonts" / "Arial.Unicode.ttf"]
        fonts_dir = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "Fonts"
        candidates += [fonts_dir / name for name in
                       ("arialuni.ttf", "simhei.ttf", "msyh.ttc", "simsun.ttc", "segoeui.ttf")]
        for src in candidates:
            if src.is_file() and src.stat().st_size > 0:
                shutil.copy2(src, target)
                emit("LOG 已使用本地字体跳过 Ultralytics 在线字体下载：%s" % src.name)
                return
    except Exception as e:
        emit("LOG 准备本地字体失败（Trainer 将回退到默认逻辑）：%s" % e)


def check():
    try:
        import torch
        import ultralytics
    except Exception as e:
        emit("FAIL 缺少依赖：%s（pip install ultralytics）" % e)
        return 1
    if torch.cuda.is_available():
        emit("LOG CUDA 可用: %s" % torch.cuda.get_device_name(0))
    else:
        emit("LOG CUDA 不可用，训练将使用 CPU")
    emit("LOG torch %s / ultralytics %s" % (torch.__version__, ultralytics.__version__))
    emit("DONE")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--data", default="")
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--project", default="runs")
    ap.add_argument("--name", default="train")
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()

    if args.check:
        return check()

    try:
        import torch
        from ultralytics import YOLO
    except Exception as e:
        emit("FAIL 缺少依赖：%s（pip install ultralytics）" % e)
        return 1

    prepare_offline_font()
    enable_github_mirror()
    device = args.device
    if device == "auto":
        device = "0" if torch.cuda.is_available() else "cpu"
    emit("LOG 设备: %s；模型: %s；epochs=%d imgsz=%d batch=%d"
         % (device, args.model, args.epochs, args.imgsz, args.batch))

    try:
        model_arg = resolve_local_model(args.model)
        if model_arg is None:
            emit("FAIL 本地未找到模型权重：%s（请把权重放到训练器目录，离线训练不会联网下载）"
                 % args.model)
            return 1
        emit("LOG 使用本地权重（离线）：%s" % model_arg)
        model = YOLO(model_arg)
        model.add_callback(
            "on_train_epoch_end",
            lambda t: emit("EPOCH %d %d" % (t.epoch + 1, t.epochs)))
        model.add_callback(
            "on_fit_epoch_end",
            lambda t: emit("VAL %.4f %.4f" % (
                t.metrics.get("metrics/mAP50(B)", 0.0),
                t.metrics.get("metrics/mAP50-95(B)", 0.0))))
        results = model.train(
            data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
            device=device, project=args.project, name=args.name, exist_ok=True,
            verbose=False, plots=False)
        best = str(results.save_dir / "weights" / "best.pt")
        emit("BEST %s" % best)
        emit("LOG 训练完成，开始导出 ONNX（opset=%d）" % args.opset)
        onnx = YOLO(best).export(format="onnx", opset=args.opset, imgsz=args.imgsz)
        emit("EXPORT %s" % onnx)
        emit("DONE")
        return 0
    except Exception as e:
        emit("FAIL %s" % e)
        return 1


if __name__ == "__main__":
    sys.exit(main())
