"""项目图片扫描与标注/帧目录路径约定。"""

from pathlib import Path
from ..config import IMG_EXTS

PROJECT_SUBDIRS = ("images/video", "images/photo", "labels/video", "labels/photo", "runs")


def scan_project_images(d):
    """扫描标准化项目 images/video 与 images/photo 下全部图片（按路径排序）。"""
    d = Path(d)
    out = []
    for sub in ("video", "photo"):
        base = d / "images" / sub
        if base.is_dir():
            out.extend(sorted(p for p in base.rglob("*")
                              if p.is_file() and p.suffix.lower() in IMG_EXTS))
    return out


def scan_flat_images(d):
    """扫描单目录下的图片（旧式目录，不带来源结构）。"""
    d = Path(d)
    return sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)


def img_display_name(p, project_root=None):
    """界面显示名：项目内显示相对 images/ 的路径，旧式目录只显示文件名。"""
    if project_root is not None:
        try:
            return Path(p).relative_to(Path(project_root) / "images").as_posix()
        except ValueError:
            pass
    return Path(p).name


def label_path(img):
    """图片 → 对应 YOLO 标注文件路径（images/ 镜像到 labels/）。"""
    img = Path(img)
    s = str(img)
    for sep, rep in (("\\images\\", "\\labels\\"), ("/images/", "/labels/")):
        if sep in s:
            return Path(s.replace(sep, rep, 1)).with_suffix(".txt")
    return img.parent / "labels" / (img.stem + ".txt")


def root_of(img):
    """由图片路径回溯数据集根目录（跳过 train/val/images 层级）。"""
    r = Path(img).parent
    while r.name in ("train", "val", "images") and r.parent != r:
        r = r.parent
    return r
