"""图片导入复制（按策略处理重名与跳过）。"""

import shutil

from dataclasses import dataclass, field
from pathlib import Path
from ..config import IMG_EXTS

from .scanner import label_path

@dataclass
class ImportResult:
    added: list = field(default_factory=list)  # 导入后的目标路径
    overwritten: int = 0
    skipped: int = 0
    cancelled: bool = False


def copy_photos_with_policy(files, photo_dir, ask_conflict):
    """把图片复制进项目 images/photo。

    重名时调用 ask_conflict(文件名) -> (action, apply_all)，action 为
    overwrite / skip / rename / cancel；apply_all 为 True 时后续重名沿用同一动作。
    覆盖会删除旧图片的标注，避免旧框套新图。"""
    photo_dir = Path(photo_dir)
    photo_dir.mkdir(parents=True, exist_ok=True)
    result = ImportResult()
    choice = None  # 勾选“应用到所有”后缓存的动作
    for f in files:
        src = Path(f)
        if not src.is_file() or src.suffix.lower() not in IMG_EXTS:
            result.skipped += 1
            continue
        dst = photo_dir / src.name
        if dst.exists():
            if choice is None:
                act, apply_all = ask_conflict(src.name)
                if act == "cancel":
                    result.cancelled = True
                    break
                if apply_all:
                    choice = act
            else:
                act = choice
            if act == "skip":
                result.skipped += 1
                continue
            if act == "rename":
                i = 2
                while dst.exists():
                    dst = photo_dir / f"{src.stem}_{i}{src.suffix}"
                    i += 1
            else:  # overwrite
                lp = label_path(dst)
                if lp.exists():
                    try:
                        lp.unlink()
                    except OSError:
                        pass
                result.overwritten += 1
        try:
            shutil.copy2(src, dst)
        except OSError:
            result.skipped += 1
            continue
        result.added.append(dst)
    return result
