"""路径与项目目录约定：运行根、项目根、归档目录、数据库位置、UUID 目录名。"""
import re
import shutil
import uuid
from pathlib import Path

# 训练器根目录与模型目录（子包内代码不再用 __file__ 反推层级）
TRAINER_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = TRAINER_ROOT / "models"


def find_runtime_root(here):
    """向上查找含 common/ 的运行根目录；独立部署时返回 None。"""
    d = Path(here)
    for _ in range(5):
        if (d / "common").is_dir():
            return d
        if d.parent == d:
            break
        d = d.parent
    return None


def safe_dir_name(name):
    """把任意来源名清洗成合法的 Windows 目录名。"""
    s = re.sub(r'[\\/:*?"<>|]+', "_", str(name)).strip(" .")
    return s or "item"


def unique_dir(parent, name):
    """在 parent 下取一个不重名的子目录（同名且非空时自动加 _2、_3…），不负责创建。"""
    parent = Path(parent)
    base = safe_dir_name(name)
    d = parent / base
    i = 2
    while d.exists():
        try:
            if not any(d.iterdir()):
                break
        except OSError:
            pass
        d = parent / f"{base}_{i}"
        i += 1
    return d


def is_project_uuid(s):
    """项目目录名固定为 8 位十六进制 UUID；项目显示名存数据库，可重复。"""
    return len(s) == 8 and all(c in "0123456789abcdef" for c in s)


def new_project_uuid(parent):
    parent = Path(parent)
    while True:
        u = uuid.uuid4().hex[:8]
        if not (parent / u).exists():
            return u


def is_project_dir(d):
    """是否为标准化项目目录（含 images/photo 或 images/video 结构，或旧版 project.json）。"""
    d = Path(d)
    if (d / "project.json").exists():  # 旧版遗留标记，迁移后删除
        return True
    images = d / "images"
    return images.is_dir() and ((images / "video").is_dir() or (images / "photo").is_dir())


class TrainerPaths:
    """训练端路径集合。独立部署时 runtime_root=None，项目目录回退到训练器目录下 projects/。"""

    def __init__(self, here=None, runtime_root="auto"):
        self.here = Path(here) if here else Path(__file__).resolve().parent.parent
        if runtime_root == "auto":
            self.runtime_root = find_runtime_root(self.here)
        else:
            self.runtime_root = Path(runtime_root) if runtime_root else None

    @classmethod
    def default(cls):
        return cls(Path(__file__).resolve().parent.parent)

    @property
    def backend_path(self):
        return self.here / "train_backend.py"

    @property
    def log_path(self):
        return self.here / "trainer.log"

    @property
    def projects_root(self):
        if self.runtime_root is not None:
            return self.runtime_root / "output" / "projects"
        return self.here / "projects"

    @property
    def archive_root(self):
        return self.projects_root / "_archive"

    def db_path(self):
        """训练器独立部署：数据库放在训练器自身目录；首次使用时从旧共享库迁移一次。"""
        db = self.here / "trainer.db"
        if not db.exists() and self.runtime_root is not None:
            old = self.runtime_root / "common" / "runtime" / "trainer.db"
            if old.exists():
                try:
                    shutil.copy2(old, db)
                except OSError:
                    pass
        return db

    def project_path(self, pid, status):
        """项目物理位置由 id + status 推导（3NF：不把路径编码进数据库键）。"""
        base = self.archive_root if status == "archived" else self.projects_root
        return base / pid
