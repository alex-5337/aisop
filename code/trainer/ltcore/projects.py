"""项目生命周期服务：标准化目录、UUID 身份、归档/恢复/删除、旧数据迁移与磁盘校正。

本层不依赖 Tk；界面层通过返回值刷新视图（例如 sync_from_disk 返回被迁移的目录映射）。
"""
import hashlib
import json
import shutil
import tempfile
import time
from pathlib import Path

from .keyframes import (_images_signature, select_keyframes,
                        select_keyframes_for_project, split_images_by_source)
from .media import (PROJECT_SUBDIRS, label_path, migrate_legacy_label_text, read_classes,
                    rewrite_data_yaml_path, scan_project_images, video_frames_dir,
                    write_classes, write_data_yaml, write_portable_data_yaml)
from .paths import (is_project_dir, is_project_uuid, new_project_uuid, safe_dir_name,
                    unique_dir)

# 项目内标记：已使用标准 YOLO 中心点格式落盘（存在则不再做历史坐标迁移）
LABEL_FORMAT_MARKER = ".label_format_v2"


class ProjectService:
    def __init__(self, paths, store):
        self.paths = paths
        self.store = store

    # ---- 目录与迁移 ----
    @staticmethod
    def is_project_dir(d):
        return is_project_dir(d)

    def layout(self, d, display_name=None):
        """确保标准子目录存在，并把项目登记进数据库（兼容旧 project.json）。"""
        d = Path(d)
        for sub in PROJECT_SUBDIRS:
            (d / sub).mkdir(parents=True, exist_ok=True)
        self._migrate_legacy_json(d, display_name)
        return d

    def _migrate_legacy_json(self, d, display_name=None):
        """旧版 project.json / ai_manifest.json → 数据库，然后删除 JSON 文件。"""
        d = Path(d)
        pid = d.name
        status = "archived" if d.parent == self.paths.archive_root else "active"
        created, imports, meta_name = None, [], None
        pj = d / "project.json"
        if pj.exists():
            try:
                meta = json.loads(pj.read_text("utf-8"))
                if isinstance(meta, dict):
                    created = meta.get("created")
                    imports = meta.get("imports") or []
                    meta_name = meta.get("name")
            except (OSError, ValueError):
                pass
        self.store.register(pid, created, status=status, name=display_name or meta_name)
        for im in imports:
            if isinstance(im, dict):
                self.store.add_import(pid, im.get("kind", ""), im.get("source", ""),
                                      im.get("target", ""), im.get("count", 0))
        if pj.exists():
            try:
                pj.unlink()
            except OSError:
                pass
        mj = d / "ai_manifest.json"
        if mj.exists():
            try:
                data = json.loads(mj.read_text("utf-8"))
                if isinstance(data, dict) and data.get("names"):
                    self.store.manifest_save(pid, data)
            except (OSError, ValueError):
                pass
            try:
                mj.unlink()
            except OSError:
                pass

    def _ensure_uuid(self, d):
        """旧版“目录名=项目名”项目迁为 8 位 UUID 目录，原目录名转为显示名。"""
        d = Path(d)
        if is_project_uuid(d.name):
            return d
        old_pid = d.name
        display = old_pid
        self._migrate_legacy_json(d, display_name=display)
        new = d.parent / new_project_uuid(d.parent)
        d.rename(new)
        self.store.change_id(old_pid, new.name)
        self.store.set_name(new.name, display)
        rewrite_data_yaml_path(new)
        return new

    def open(self, d):
        """打开/规范化项目目录：迁移旧结构、登记数据库，返回规范后的项目目录。"""
        d = Path(d)
        d = self._ensure_uuid(d)
        self.layout(d)
        if self.store.get(d.name) is None:
            self.store.register(d.name, name=d.name)
        return d

    # ---- 增删改查 ----
    def create(self, name):
        """新建项目：目录名 8 位 UUID，显示名存库（可重复）。"""
        root = self.paths.projects_root
        root.mkdir(parents=True, exist_ok=True)
        display = str(name).strip() or "未命名项目"
        d = root / new_project_uuid(root)
        for sub in PROJECT_SUBDIRS:
            (d / sub).mkdir(parents=True, exist_ok=True)
        (d / LABEL_FORMAT_MARKER).write_text("1", "utf-8")
        self.store.register(d.name, name=display)
        return d

    def rename(self, path, new_name):
        """重命名：只改数据库显示名（可重复），UUID 目录与数据不动。"""
        path = Path(path)
        name = str(new_name).strip()
        if not name:
            raise ValueError("项目名不能为空")
        self.store.set_name(path.name, name)
        return path

    def archive(self, path):
        path = Path(path)
        self.store.register(path.name)
        arc = self.paths.archive_root
        arc.mkdir(parents=True, exist_ok=True)
        dest = arc / path.name
        if dest.exists():
            raise FileExistsError(f"归档目录已存在同名项目：{dest}")
        shutil.move(str(path), str(dest))
        self.store.set_status(path.name, "archived")
        return dest

    def restore(self, pid):
        src = self.paths.archive_root / pid
        if not src.is_dir():
            raise FileNotFoundError(f"归档项目不存在：{pid}")
        self.store.register(pid, status="archived")
        root = self.paths.projects_root
        root.mkdir(parents=True, exist_ok=True)
        dest = root / pid
        if dest.exists():
            raise FileExistsError(f"项目目录已存在：{dest}")
        shutil.move(str(src), str(dest))
        self.store.set_status(pid, "active")
        rewrite_data_yaml_path(dest)
        return dest

    def delete(self, path):
        """删除项目目录；数据库软删除并登记删除时间（留档可审计）。"""
        path = Path(path)
        shutil.rmtree(path)
        self.store.set_status(path.name, "deleted")

    def display_name(self, pid):
        info = self.store.get(pid)
        return info["name"] if info else pid

    # ---- 统一物料清单（classes 与旧版基准条目合并迁移） ----
    def load_materials(self, project_dir):
        """读取项目统一物料清单 [{"name","descr"}…]（顺序=标签索引）。

        首次访问旧项目时：以 classes.txt 顺序为准（保证既有标注索引不变），
        描述与额外物料名从旧版基准条目 project_manifest_items 补齐，随后写入统一表。"""
        d = Path(project_dir)
        pid = d.name
        mats = self.store.get_materials(pid)
        if mats:
            return mats
        classes = read_classes(d)
        legacy = self.store.legacy_manifest_items(pid)
        legacy_desc = {n: ds for n, ds in legacy}
        out, seen = [], set()
        for n in classes:
            if n and n not in seen:
                seen.add(n)
                out.append({"name": n, "descr": legacy_desc.get(n, "")})
        for n, ds in legacy:
            if n and n not in seen:
                seen.add(n)
                out.append({"name": n, "descr": ds})
        if out:
            self.store.save_materials(pid, [(m["name"], m["descr"]) for m in out])
            write_classes(d, [m["name"] for m in out])
        return out

    def save_materials(self, project_dir, materials):
        """保存统一物料清单到数据库；materials 为 [(name, descr), …]。"""
        self.store.save_materials(Path(project_dir).name, list(materials))

    # ---- 历史标注坐标格式迁移（旧版把左上角当 YOLO 中心点落盘） ----
    def migrate_label_storage(self):
        """一次性把所有项目的标注文件与数据库版本快照修正为标准 YOLO 中心点格式。
        每个项目内有迁移标记（新建项目创建时已带标记），只迁移旧项目；
        数据库版本快照用 app_state 标记只迁一次。返回迁移的文件数。"""
        n = 0
        roots = []
        for base in (Path(self.paths.projects_root), Path(self.paths.archive_root)):
            if base.is_dir():
                roots.append(base)
        for base in roots:
            for root in base.iterdir():
                if not root.is_dir() or root.name == "_archive":
                    continue
                marker = root / LABEL_FORMAT_MARKER
                if marker.exists():
                    continue
                labels = root / "labels"
                if labels.is_dir():
                    for lp in labels.rglob("*.txt"):
                        try:
                            old = lp.read_text("utf-8")
                            new = migrate_legacy_label_text(old)
                            if new != old:
                                lp.write_text(new, "utf-8")
                                n += 1
                        except OSError:
                            pass
                try:
                    marker.write_text("1", "utf-8")
                except OSError:
                    pass
        try:
            if self.store.get_app_state("label_format_v2") != "1":
                self.store.migrate_version_labels(migrate_legacy_label_text)
                self.store.set_app_state("label_format_v2", "1")
        except Exception:
            pass
        return n

    # ---- 关键帧（默认全部帧都是关键帧；智能挑选改为按钮显式触发） ----
    def keyframes_for_project(self, project_dir, images, thr=None, max_keys=None):
        """返回当前生效的关键帧集合：默认全部图片都是关键帧（全量盘点）。
        只有显式执行过『智能关键帧』或手动点选星标（写入关键帧覆盖记录）时，
        才按覆盖结果筛选（is_key=1 保留、0 排除）。"""
        if project_dir is None:
            return list(images)
        root = Path(project_dir)
        return self._apply_keyframe_overrides(root, images, list(images))

    def smart_keyframes_for_project(self, project_dir, images, thr=None, max_keys=None):
        """按钮『智能关键帧』：按画面变化自动挑选关键帧并写入覆盖表。
        返回选中的关键帧列表；之后盘点只使用这些关键帧（可再点星标手动微调）。"""
        root = Path(project_dir)
        picked = select_keyframes_for_project(images, root, max_keys=max_keys, thr=thr)
        picked_set = set(picked)
        img_dir = root / "images"
        for p in images:
            try:
                rel = str(Path(p).relative_to(img_dir))
            except ValueError:
                continue
            self.store.set_keyframe_override(root.name, rel, p in picked_set)
        return picked

    def reset_keyframes_to_all(self, project_dir, images):
        """恢复默认：清除关键帧覆盖记录，全部图片重新成为关键帧（全量盘点）。"""
        if project_dir is None:
            return
        root = Path(project_dir)
        img_dir = root / "images"
        for p in images:
            try:
                rel = str(Path(p).relative_to(img_dir))
            except ValueError:
                continue
            self.store.clear_keyframe_override(root.name, rel)

    def migrate_keyframes_to_all(self):
        """一次性迁移：关键帧默认改为全部帧，清除旧版『算法挑选』时期留下的覆盖记录。
        返回清除的记录数；已迁移过返回 0。"""
        try:
            if self.store.get_app_state("keyframe_all_default_v1") == "1":
                return 0
        except Exception:
            return 0
        n = 0
        for base in (Path(self.paths.projects_root), Path(self.paths.archive_root)):
            if not base.is_dir():
                continue
            for root in base.iterdir():
                if not root.is_dir() or root.name == "_archive":
                    continue
                try:
                    for rel in self.store.keyframe_overrides(root.name):
                        self.store.clear_keyframe_override(root.name, rel)
                        n += 1
                except Exception:
                    pass
        self.store.set_app_state("keyframe_all_default_v1", "1")
        return n

    def _apply_keyframe_overrides(self, root, images, keys):
        """手动覆盖优先于算法：is_key=1 强制入选、0 强制排除；按 images 顺序输出。
        仅对当前仍存在的图片生效，已删除图片的覆盖自动忽略。"""
        ov = self.store.keyframe_overrides(root.name)
        if not ov:
            return keys
        img_dir = root / "images"
        rel_of = {}
        for p in images:
            try:
                rel_of[str(Path(p).relative_to(img_dir))] = Path(p)
            except ValueError:
                continue
        cur = set()
        for p in keys:
            try:
                cur.add(str(Path(p).relative_to(img_dir)))
            except ValueError:
                continue
        for rel, flag in ov.items():
            if rel not in rel_of:
                continue
            if flag:
                cur.add(rel)
            else:
                cur.discard(rel)
        order = {r: i for i, r in enumerate(rel_of)}
        return [rel_of[r] for r in sorted(cur, key=lambda r: order.get(r, len(order)))]

    def set_keyframe_override(self, project_dir, rel, is_key):
        self.store.set_keyframe_override(Path(project_dir).name, rel, is_key)

    def clear_keyframe_override(self, project_dir, rel):
        self.store.clear_keyframe_override(Path(project_dir).name, rel)

    # ---- 标注版本（项目级快照 / 恢复 / 导出） ----
    def create_version(self, project_dir, images, classes, descs, name, note="", model_file=None):
        """把当前工作区（全部标注+物料清单）固化为不可变快照，返回版本号。
        model_file 存在时把该 ONNX 模型复制归档到项目 models/ 下并关联到版本。"""
        root = Path(project_dir)
        labels, box_count = {}, 0
        for p in images:
            lp = label_path(p)
            if not lp.exists():
                continue
            txt = lp.read_text("utf-8")
            if not txt.strip():
                continue
            try:
                rel = str(lp.relative_to(root / "labels"))
            except ValueError:
                continue
            labels[rel] = txt
            box_count += sum(1 for ln in txt.splitlines() if ln.strip())
        cls = [(c, descs.get(c, "")) for c in classes]
        vid = self.store.version_create(root.name, name, note, cls, labels,
                                        len(images), box_count)
        if model_file:
            src = Path(model_file)
            if src.is_file():
                try:
                    mdir = root / "models"
                    mdir.mkdir(parents=True, exist_ok=True)
                    stem = safe_dir_name(src.stem) or "model"
                    dst = mdir / f"v{vid}_{stem}{src.suffix or '.onnx'}"
                    shutil.copy2(src, dst)
                    self.store.version_set_model(root.name, vid, f"models/{dst.name}")
                except OSError:
                    pass
        return vid

    def get_version_model(self, project_dir, vid):
        """返回版本归档的 ONNX 模型路径；没有关联模型返回 None。"""
        root = Path(project_dir)
        v = self.store.version_get(root.name, vid)
        if v is None or not v.get("model_path"):
            return None
        p = root / v["model_path"]
        return p if p.is_file() else None

    def export_version_model(self, project_dir, vid, dest_file):
        """把版本归档的 ONNX 模型复制到指定下载路径。"""
        src = self.get_version_model(project_dir, vid)
        if src is None:
            raise ValueError("该版本没有关联模型（仅训练完成后自动生成的版本带模型）")
        dst = Path(dest_file)
        if dst.parent and not dst.parent.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.resolve() != src.resolve():
            shutil.copy2(src, dst)
        return dst

    def list_versions(self, project_dir):
        return self.store.version_list(Path(project_dir).name)

    def rename_version(self, project_dir, vid, name, note):
        self.store.version_rename(Path(project_dir).name, vid, name, note)

    def delete_version(self, project_dir, vid):
        root = Path(project_dir)
        v = self.store.version_get(root.name, vid)
        if v is not None and v.get("model_path"):
            try:
                (root / v["model_path"]).unlink()
            except OSError:
                pass
        self.store.version_delete(root.name, vid)

    def restore_version(self, project_dir, vid):
        """用版本覆盖工作区：清空 labels 按快照重写，物料清单按版本顺序还原。
        返回 (classes, descs)；调用方负责刷新界面。"""
        root = Path(project_dir)
        v = self.store.version_get(root.name, vid)
        if v is None:
            raise ValueError("版本不存在")
        labels_root = root / "labels"
        if labels_root.is_dir():
            for p in labels_root.rglob("*.txt"):
                try:
                    p.unlink()
                except OSError:
                    pass
        for rel, content in v["labels"].items():
            lp = labels_root / rel
            lp.parent.mkdir(parents=True, exist_ok=True)
            lp.write_text(content, "utf-8")
        classes = [n for n, _ in v["classes"]]
        descs = {n: d for n, d in v["classes"]}
        self.store.save_materials(root.name, [(n, descs.get(n, "")) for n in classes])
        write_classes(root, classes)
        write_data_yaml(root, root / "images", classes)
        return classes, descs

    def export_version(self, project_dir, vid, dest_zip, include_images=True):
        """导出标准 YOLO 数据集 zip：图片取当前项目，标注/类别取版本快照。"""
        root = Path(project_dir)
        v = self.store.version_get(root.name, vid)
        if v is None:
            raise ValueError("版本不存在")
        stem_map = {}
        for p in scan_project_images(root):
            rel = str(p.relative_to(root / "images"))
            stem_map[str(Path(rel).with_suffix(""))] = (rel, p)
        tmp = Path(tempfile.mkdtemp(prefix="yolo_export_"))
        exported, missing = 0, 0
        try:
            pkg = tmp / (safe_dir_name(v["name"]) or f"version_{vid}")
            (pkg / "labels").mkdir(parents=True, exist_ok=True)
            if include_images:
                (pkg / "images").mkdir(parents=True, exist_ok=True)
            for rel, content in v["labels"].items():
                lp = pkg / "labels" / rel
                lp.parent.mkdir(parents=True, exist_ok=True)
                lp.write_text(content, "utf-8")
                if include_images:
                    hit = stem_map.get(str(Path(rel).with_suffix("")))
                    if hit is not None:
                        irel, ip = hit
                        dp = pkg / "images" / irel
                        dp.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(ip, dp)
                        exported += 1
                    else:
                        missing += 1
            classes = [n for n, _ in v["classes"]]
            write_classes(pkg, classes)
            write_portable_data_yaml(pkg, classes)
            meta = {"name": v["name"], "note": v["note"], "created": v["created"],
                    "image_count": v["image_count"], "box_count": v["box_count"],
                    "class_count": v["class_count"], "include_images": include_images,
                    "exported_images": exported, "missing_images": missing}
            (pkg / "meta.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=2), "utf-8")
            base = str(Path(dest_zip).with_suffix(""))
            shutil.make_archive(base, "zip", root_dir=str(tmp), base_dir=pkg.name)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        return {"labels": len(v["labels"]), "exported": exported, "missing": missing}

    def list_projects(self):
        """未删除项目（含归档），附带磁盘路径。"""
        out = []
        for r in self.store.list():
            r = dict(r)
            r["path"] = self.paths.project_path(r["id"], r["status"])
            out.append(r)
        return out

    # ---- 磁盘与数据库校正 ----
    def sync_from_disk(self):
        """以磁盘为准校正注册表：旧目录迁移为 UUID、补录/迁移、清理失效项。

        返回 [(旧路径, 新路径)]，供界面在“当前打开项目被迁移”时重载。"""
        renames = []
        found = {}
        for base, status in ((self.paths.projects_root, "active"),
                             (self.paths.archive_root, "archived")):
            if not base.is_dir():
                continue
            for p in sorted(base.iterdir()):
                if not p.is_dir() or p.name.startswith("_") or not is_project_dir(p):
                    continue
                if not is_project_uuid(p.name):
                    old = p
                    p = self._ensure_uuid(p)
                    renames.append((old, p))
                else:
                    self._migrate_legacy_json(p)
                found[p.name] = status
        for pid, status in self.store.all_ids_with_status():
            if status == "deleted":
                continue  # 已删除项目仅留档，不参与磁盘校正
            if pid not in found:
                # 目录在程序外被移除：登记删除时间而非抹掉记录
                self.store.mark_deleted_missing(pid)
            elif status != found[pid]:
                self.store.update_status_only(pid, found[pid])
        return renames

    # ---- 导入记录 / 视频目录 ----
    def record_import(self, project_dir, kind, source, target, count):
        project_dir = Path(project_dir)
        try:
            rel_target = Path(target).resolve().relative_to(project_dir.resolve()).as_posix()
        except Exception:
            rel_target = str(target)
        self.store.add_import(project_dir.name, kind, source, rel_target, count)

    def video_frames_dir(self, video_path, project_dir):
        return video_frames_dir(video_path, Path(project_dir))

    # ---- 项目文件访问辅助 ----
    def scan_images(self, project_dir):
        return scan_project_images(project_dir)

    @staticmethod
    def existing_dirs(parent, name):
        return unique_dir(parent, name)
