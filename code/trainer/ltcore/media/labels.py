"""YOLO 标注文件、类别表与 data.yaml 读写。"""

from collections import Counter
from functools import lru_cache
from pathlib import Path

from .scanner import label_path
from ..keyframes import MIN_CLASS_FRAMES

_BOX_TOLERANCE = 0.000001
_LABEL_CACHE_LIMIT = 32768


@lru_cache(maxsize=_LABEL_CACHE_LIMIT)
def _frame_classes(path, size, updated, class_count):
    """用标签文件签名失效缓存。同图多个实例只占一份该类样本。"""
    try:
        boxes = read_label_file(path)
    except (OSError, ValueError, OverflowError):
        return ()
    eps = _BOX_TOLERANCE
    return tuple(sorted({
        cls for cls, x, y, w, h in boxes
        if 0 <= cls < class_count and w > 0 and h > 0
        and x >= -eps and y >= -eps and x + w <= 1 + eps and y + h <= 1 + eps
    }))


def frame_labels(root, images, class_count=None):
    """仅统计当前项目可用的标注类别，不对无标注图片臆测类别。"""
    count = len(read_classes(root)) if class_count is None else class_count
    if not count:
        return {}
    result = {}
    for p in images:
        lp = label_path(p)
        try:
            st = lp.stat()
        except OSError:
            continue
        classes = _frame_classes(lp, st.st_size, st.st_mtime_ns, count)
        if classes:
            result[Path(p)] = classes
    return result


def sample_coverage(root, images, classes):
    """有效图数和样本不足的类别，每类按图片去重，包含尚无标注的类别。"""
    labels = frame_labels(root, images, len(classes))
    counts = Counter(cls for ids in labels.values() for cls in ids)
    short = [(name, counts[i]) for i, name in enumerate(classes) if counts[i] < MIN_CLASS_FRAMES]
    return len(labels), short


def labeled(img):
    """该图片是否已有非空标注文件。"""
    lp = label_path(img)
    try:
        return lp.exists() and lp.stat().st_size > 0
    except OSError:
        return False


def label_text(boxes):
    """内部框为左上角归一化坐标 [cls, x, y, w, h]；落盘时必须转成 YOLO 标准中心点
    [cls, cx, cy, w, h]，否则 Ultralytics 会把左上角当中心，训练/推理框整体偏左上。"""
    lines = []
    for b in boxes:
        x, y, w, h = float(b[1]), float(b[2]), float(b[3]), float(b[4])
        cx, cy = x + w / 2.0, y + h / 2.0
        lines.append(f"{b[0]} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
    return "".join(lines)


def read_label_file(path):
    """读取磁盘 YOLO 标注（中心点 cx,cy,w,h）→ 内部左上角坐标 [[cls, x, y, w, h], …]；
    文件不存在返回空表。"""
    path = Path(path)
    boxes = []
    if path.exists():
        for ln in path.read_text("utf-8").splitlines():
            f = ln.split()
            if len(f) >= 5:
                cx, cy, w, h = (float(f[1]), float(f[2]), float(f[3]), float(f[4]))
                boxes.append([int(float(f[0])), cx - w / 2.0, cy - h / 2.0, w, h])
    return boxes


def migrate_legacy_label_text(text):
    """旧版落盘格式修正：旧版误把内部左上角 x,y 直接写进 YOLO 文件（被当成中心点），
    这里把每个框的左上角 x,y 加上半个宽高，转成标准 YOLO 中心点文本。"""
    out = []
    for ln in text.splitlines():
        f = ln.split()
        if len(f) < 5:
            continue
        c = int(float(f[0]))
        x, y, w, h = (float(f[1]), float(f[2]), float(f[3]), float(f[4]))
        out.append(f"{c} {x + w / 2.0:.6f} {y + h / 2.0:.6f} {w:.6f} {h:.6f}\n")
    return "".join(out)


def write_label_file(path, boxes):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(label_text(boxes), "utf-8")


def read_classes(dataset_root):
    cf = Path(dataset_root) / "classes.txt"
    if not cf.exists():
        return []
    return [ln.strip() for ln in cf.read_text("utf-8").splitlines() if ln.strip()]


def write_classes(dataset_root, classes):
    (Path(dataset_root) / "classes.txt").write_text(
        "".join(c + "\n" for c in classes), "utf-8")


def write_subset_data_yaml(dataset_root, images, classes):
    """只训练关键帧：生成图片清单与 data.yaml（train/val 同用该关键帧清单）。"""
    root = Path(dataset_root)
    root.mkdir(parents=True, exist_ok=True)
    list_file = root / "keyframes_train.txt"
    lines = []
    for p in images:
        try:
            rel = Path(p).relative_to(root)
            lines.append("./" + str(rel).replace("\\", "/"))
        except ValueError:
            lines.append(str(Path(p).resolve()).replace("\\", "/"))
    list_file.write_text("".join(ln + "\n" for ln in lines), "utf-8")
    lines = [f"path: {str(root).replace(chr(92), '/')}",
             "train: keyframes_train.txt", "val: keyframes_train.txt", "names:"]
    lines += [f"  {i}: {c}" for i, c in enumerate(classes)]
    out = root / "keyframes_data.yaml"
    out.write_text("\n".join(lines) + "\n", "utf-8")
    return out


def write_data_yaml(dataset_root, image_dir, classes):
    """写 ultralytics 训练用 data.yaml：train/val 指向 images，自动匹配 labels。"""
    root = Path(dataset_root)
    train = root / "images" / "train"
    rel = lambda p: str(Path(p).relative_to(root)).replace("\\", "/")
    train_rel = rel(train) if train.is_dir() else rel(Path(image_dir))
    val = root / "images" / "val"
    val_rel = rel(val) if val.is_dir() else train_rel
    lines = [f"path: {str(root).replace(chr(92), '/')}",
             f"train: {train_rel}", f"val: {val_rel}", "names:"]
    lines += [f"  {i}: {c}" for i, c in enumerate(classes)]
    (root / "data.yaml").write_text("\n".join(lines) + "\n", "utf-8")


def write_portable_data_yaml(root, classes):
    """导出用可移植 data.yaml：相对路径（path: .），第三方解压即可训练。"""
    lines = ["path: .", "train: images", "val: images", "names:"]
    lines += [f"  {i}: {c}" for i, c in enumerate(classes)]
    (Path(root) / "data.yaml").write_text("\n".join(lines) + "\n", "utf-8")


def rewrite_data_yaml_path(d):
    """项目目录移动/改名后，同步 data.yaml 中的绝对路径。"""
    dy = Path(d) / "data.yaml"
    if not dy.exists():
        return
    lines = dy.read_text("utf-8").splitlines()
    lines = [f"path: {str(d).replace(chr(92), '/')}"
             if ln.startswith("path:") else ln for ln in lines]
    dy.write_text("\n".join(lines) + "\n", "utf-8")
