"""项目与数据集：项目生命周期、目录加载、图片/视频导入与抽帧。

职责边界：仅包含与「项目与数据集」相关的方法，不持有独立状态，通过 self 共享 App 状态。
"""

import threading
import tkinter as tk
from ltcore.config import IMG_EXTS, IMG_PATTERNS
from ltcore.media import copy_photos_with_policy, img_display_name, label_path, read_classes, read_label_file, root_of, scan_flat_images, scan_project_images, win_short_path, write_classes
from ltcore.paths import is_project_dir
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from .. import theme
from ..dialogs import DirPickerDialog, ProjectDialog, VersionDialog, VideoFrameDialog
from ..runtime import preferred_start_dir
from ..theme import FONT_B, FONT_H, FONT_S
from ..widgets import DarkCheck


class DatasetMixin:
    """项目与数据集：项目生命周期、目录加载、图片/视频导入与抽帧。"""

    def _label_path(self, img):
        return label_path(img)

    def _label_boxes(self, p):
        """读某张图的标注（带缓存：上千张图反复统计数量时不再重复读盘）。"""
        key = str(p)
        v = self._label_boxes_cache.get(key)
        if v is None:
            v = read_label_file(self._label_path(p))
            self._label_boxes_cache[key] = v
        return v

    def _label_annotated(self, p):
        key = str(p)
        v = self._annot_cache.get(key)
        if v is None:
            try:
                lp = self._label_path(p)
                v = lp.exists() and lp.stat().st_size > 0
            except OSError:
                v = False
            self._annot_cache[key] = v
        return v

    def _set_label_cache(self, p, boxes):
        """写标注文件后同步两个缓存（是否已标 + 框列表）。"""
        key = str(p)
        self._annot_cache[key] = bool(boxes)
        self._label_boxes_cache[key] = [list(b) for b in boxes]
        self._sample_cache = None
        self._ref_sig = None

    def _invalidate_label_caches(self):
        """物料/标注结构变化后清空派生缓存：避免旧类别索引或旧示例图继续显示。"""
        self._label_boxes_cache.clear()
        self._annot_cache.clear()
        self._img_pos = {}
        self._sample_cache = None
        self._ref_sig = None

    def _img_index(self, p):
        """图片路径 → 列表下标（带字典缓存，避免上千张图反复线性查找）。"""
        if len(self._img_pos) != len(self.images):
            self._img_pos = {x: i for i, x in enumerate(self.images)}
        return self._img_pos.get(p)

    def _root_of(self, img):
        return root_of(img)

    def _pick_start_dir(self):
        return str(preferred_start_dir())

    @staticmethod
    def _is_project_dir(d):
        return is_project_dir(d)

    def _scan_project_images(self, d):
        return scan_project_images(d)

    def _img_display_name(self, p):
        return img_display_name(p, self.project_root)

    def create_project(self, name):
        """新建项目（界面包装）：核心创建逻辑在 ProjectService。"""
        d = self.projects.create(name)
        self.load_directory(d)
        self.log(f"已创建项目：{self.projects.display_name(d.name)}（{d.name}）→ {d}")
        return d

    def manage_projects(self):
        ProjectDialog.open(self.root, self)

    def manage_versions(self):
        if self._require_project() is None:
            return
        VersionDialog.open(self.root, self)

    def _restore_last_project(self):
        """开机自动打开上次的项目（仍存在且未删除时）。"""
        last = self.project_store.get_app_state("last_project")
        if not last:
            return
        meta = self.project_store.get(last)
        if meta is None or meta["status"] == "deleted":
            return
        p = self.paths.project_path(last, meta["status"])
        if p.is_dir():
            self.load_directory(p)

    def sync_projects(self):
        """校正项目注册表；当前打开项目被迁移（旧名称目录→UUID）时同步重载。"""
        for old, new in self.projects.sync_from_disk():
            if self.project_root is not None and Path(self.project_root) == old:
                self.load_directory(new)

    def rename_project(self, old_dir, new_name):
        """重命名项目：只改数据库显示名（可重复），UUID 目录与数据不动。"""
        old = self.projects.rename(old_dir, new_name)
        if self.project_root is not None and Path(self.project_root) == old:
            self.dir_label.configure(text=f"项目：{str(new_name).strip()}\n{old}")
        self.log(f"项目已重命名为：{str(new_name).strip()}（{old.name}）")
        return old

    def delete_project(self, d):
        """删除项目（软删除登记删除时间）；当前打开的项目同时清空界面。"""
        d = Path(d)
        self.projects.delete(d)
        if self.project_root is not None and Path(self.project_root) == d:
            self._unload_project()
        self.log(f"项目已删除：{d.name}（删除时间已登记入库）")

    def archive_project(self, d):
        """归档（UUID 目录移入 _archive，状态登记 archived）。"""
        d = Path(d)
        dest = self.projects.archive(d)
        if self.project_root is not None and Path(self.project_root) == d:
            self._unload_project()
        self.log(f"项目已归档：{d.name} → {dest}")
        return dest

    def restore_project(self, pid):
        """恢复归档（UUID 目录移回 output/projects，状态置 active）。"""
        dest = self.projects.restore(pid)
        self.log(f"归档已恢复：{pid} → {dest}")
        return dest

    def _unload_project(self):
        self.project_root = None
        self.image_dir = None
        self.dataset_root = None
        self.images = []
        self._invalidate_label_caches()
        self.classes = []
        self.material_descs = {}
        self.material_metas = {}
        self.counts = []
        self.unlabeled = 0
        self.cur = -1
        self.boxes = []
        self.verify_boxes = []
        self.dirty = False
        self.poly = []
        self.poly_hover = None
        self.pil = None
        self.ai_manifest = None
        self.dir_label.configure(text="尚未选择项目（点击「项目管理」新建或打开）")
        self._fit_and_redraw()
        self._refresh_list()
        self._refresh_classes()
        self._refresh_manifest_label()
        self._refresh_chips()
        self._refresh_status()

    def _require_project(self):
        if self.project_root is not None and Path(self.project_root).is_dir():
            return self.project_root
        self.log("请先通过「项目管理」新建或打开一个项目")
        self.manage_projects()
        if self.project_root is not None and Path(self.project_root).is_dir():
            return self.project_root
        return None

    def _record_import(self, kind, source, target, count, project=None):
        project = Path(project) if project else self.project_root
        if project is not None:
            self.projects.record_import(project, kind, source, target, count)

    def load_directory(self, d):
        d = Path(d)
        try:
            migrated = self.projects.migrate_label_storage()
            if migrated:
                self.log(f"已修正历史标注坐标格式：{migrated} 个标注文件"
                         "（旧版框整体偏左上问题，内部显示不变）")
        except Exception as e:
            self.log(f"标注坐标格式迁移失败：{e}")
        try:
            cleared = self.projects.migrate_keyframes_to_all()
            if cleared:
                self.log(f"已清除旧版关键帧标记 {cleared} 条（该功能已移除，视频改按间隔自动取锚点帧）")
        except Exception as e:
            self.log(f"关键帧默认全量迁移失败：{e}")
        display = None
        if self._is_project_dir(d):
            d = self.projects.open(d)  # 旧目录自动迁移为 UUID 并登记
            self.project_root = d
            self.image_dir = d / "images"
            self.dataset_root = d
            self.images = self.projects.scan_images(d)
            display = self.projects.display_name(d.name)
            mats = self.projects.load_materials(d)  # 统一物料清单（DB 为准）
            self.classes = [m["name"] for m in mats]
            self.material_descs = {m["name"]: m["descr"] for m in mats}
            self.material_metas = {m["name"]: (m.get("meta") or {}) for m in mats
                                   if m.get("meta")}
            if self.classes and read_classes(d) != self.classes:
                write_classes(d, self.classes)  # classes.txt 随数据库统一清单同步
        else:
            self.project_root = None
            self.image_dir = d
            self.dataset_root = self._root_of(d / "x.jpg")
            self.images = scan_flat_images(d)
            self.classes = read_classes(self.dataset_root)
            self.material_descs = {}
            self.material_metas = {}
        self.sel_class = 0
        self.cur = -1
        self._invalidate_label_caches()
        self.boxes = []
        self.verify_boxes = []
        # 自动加载当前项目最近训练导出的 ONNX（重启/换项目无需手动选模型）
        self.onnx_path = None
        self._vmodel.clear()
        self._auto_select_model(notify=True)
        self.dir_label.configure(
            text=(f"项目：{display}\n{d}" if self.project_root is not None else str(d)))
        self._load_manifest()
        self._refresh_counts()
        self._refresh_list()
        if self.project_root is not None and self.classes:
            try:
                self._prune_unused_kinds()
            except Exception:
                pass
        self._refresh_classes()
        if self.project_root is not None:
            self.project_store.set_app_state("last_project", Path(self.project_root).name)
        self.log(f"已加载{'项目「' + display + '」' if self.project_root is not None else '目录'}：{d}"
                 f"（{len(self.images)} 张图片，{len(self.classes)} 个物料）")
        if self.images:
            self.load_image(0)
        else:
            self.pil = None
            self._fit_and_redraw()
        self._refresh_verify_bar()
        self._refresh_chips()
        self._refresh_status()

    def _select_first_image(self, target):
        """选中 target（目录或图片文件）对应的首个图片。"""
        try:
            base = Path(target).resolve()
        except Exception:
            return
        for i, p in enumerate(self.images):
            try:
                rp = p.resolve()
                if rp == base or base in rp.parents:
                    self.load_image(i)
                    return
            except (ValueError, OSError):
                continue

    def _select_first_of(self, paths):
        want = set()
        for p in paths:
            try:
                want.add(Path(p).resolve())
            except OSError:
                pass
        for i, p in enumerate(self.images):
            try:
                if p.resolve() in want:
                    self.load_image(i)
                    return
            except OSError:
                continue

    def _ask_file_conflict(self, name):
        """重名冲突对话框（类似 Windows 资源管理器）：覆盖 / 跳过 / 追加（保留两者）。
        返回 (动作, 是否应用到本次导入的所有重名文件)；关闭窗口视为取消导入。"""
        px = self._px
        win = tk.Toplevel(self.root)
        win.title("文件已存在")
        win.configure(bg=theme.PANEL)
        win.transient(self.root)
        win.resizable(False, False)
        result = {"action": "cancel", "all": False}
        tk.Label(win, text="目标位置已存在同名文件", bg=theme.PANEL, fg=theme.TEXT,
                 font=FONT_H).pack(anchor="w", padx=px(16), pady=(px(14), px(4)))
        tk.Label(win, text=name, bg=theme.PANEL, fg=theme.GREEN, font=FONT_B,
                 wraplength=px(420), justify="left").pack(anchor="w", padx=px(16))
        tk.Label(win, text="覆盖：替换旧图片，并删除旧图片的标注\n"
                           "跳过：保留旧文件，不导入这张\n"
                           "追加：自动改名（如 xxx_2.jpg），两张都保留",
                 bg=theme.PANEL, fg=theme.DIM, font=FONT_S, justify="left").pack(
            anchor="w", padx=px(16), pady=(px(8), px(4)))
        all_var = tk.BooleanVar(value=False)
        DarkCheck(win, text="对本次导入的所有重名文件执行相同操作", variable=all_var,
                  padx=px(8), pady=px(2)).pack(anchor="w", padx=px(16), pady=(px(4), px(8)))

        def pick(action):
            result["action"] = action
            result["all"] = all_var.get()
            win.destroy()

        row = tk.Frame(win, bg=theme.PANEL)
        row.pack(fill="x", padx=px(16), pady=(0, px(14)))
        self._btn(row, "覆盖", lambda: pick("overwrite")).pack(side="left")
        self._btn(row, "跳过", lambda: pick("skip")).pack(side="left", padx=(px(8), 0))
        self._btn(row, "追加（保留两者）", lambda: pick("rename"),
                  green=True).pack(side="left", padx=(px(8), 0))
        self._btn(row, "取消导入", win.destroy).pack(side="right")
        win.bind("<Escape>", lambda e: win.destroy())
        win.update_idletasks()
        w = max(px(440), win.winfo_reqwidth())
        h = win.winfo_reqheight()
        x = max(0, self.root.winfo_rootx() + (self.root.winfo_width() - w) // 2)
        y = max(0, self.root.winfo_rooty() + (self.root.winfo_height() - h) // 2)
        win.geometry(f"{w}x{h}+{x}+{y}")
        win.grab_set()
        win.focus_set()
        win.protocol("WM_DELETE_WINDOW", win.destroy)
        self.root.wait_window(win)
        return result["action"], result["all"]

    def _copy_photos_with_conflicts(self, files, photo_dir):
        """把图片复制进 photo 目录（复制与冲突策略在 ltcore.media，本方法提供重名询问 UI）。"""
        return copy_photos_with_policy(files, photo_dir, self._ask_file_conflict)

    def import_images(self):
        project = self._require_project()
        if project is None:
            return
        files = filedialog.askopenfilenames(
            parent=self.root, title="导入图片", initialdir=self._pick_start_dir(),
            filetypes=[("图片", IMG_PATTERNS), ("所有文件", "*.*")])
        if not files:
            return
        photo_dir = project / "images" / "photo"
        res = self._copy_photos_with_conflicts(files, photo_dir)
        if res.added:
            self._record_import("images", "选择文件", photo_dir, len(res.added), project)
            self.load_directory(project)
            self._select_first_of(res.added)
            extra = f"（覆盖 {res.overwritten}）" if res.overwritten else ""
            self.log(f"已导入独立图片 {len(res.added)} 张{extra} → "
                     f"{photo_dir.relative_to(project).as_posix()}")
        else:
            self.log("未导入任何图片" + ("（已取消）" if res.cancelled else ""))
        if res.skipped:
            self.log(f"已跳过 {res.skipped} 个文件（重名跳过或格式不支持）")
        if res.cancelled:
            self.log("导入已取消，此前已复制的文件保留")
        self._refresh_status()

    def import_folder(self):
        project = self._require_project()
        if project is None:
            return
        d = DirPickerDialog.pick(self.root, self, self._pick_start_dir(),
                                 title="选择要导入的图片文件夹")
        if not d:
            return
        src_dir = Path(d)
        files = sorted(p for p in src_dir.rglob("*")
                       if p.is_file() and p.suffix.lower() in IMG_EXTS)
        if not files:
            messagebox.showwarning("导入文件夹", "该文件夹及其子文件夹内没有可导入的图片。",
                                   parent=self.root)
            self.log(f"文件夹内没有图片：{src_dir}")
            return
        photo_dir = project / "images" / "photo"
        res = self._copy_photos_with_conflicts(files, photo_dir)
        if res.added:
            self._record_import("folder", src_dir, photo_dir, len(res.added), project)
            self.load_directory(project)
            self._select_first_of(res.added)
            extra = f"（覆盖 {res.overwritten}）" if res.overwritten else ""
            self.log(f"已从文件夹提取独立图片 {len(res.added)} 张{extra} → "
                     f"images/photo（来源：{src_dir}）")
        else:
            self.log("未导入任何图片" + ("（已取消）" if res.cancelled else ""))
        if res.skipped:
            self.log(f"已跳过 {res.skipped} 张图片（重名跳过或复制失败）")
        if res.cancelled:
            self.log("导入已取消，此前已复制的文件保留")
        self._refresh_status()

    def choose_video(self):
        if self._vext is not None:
            self.log("已有抽帧任务在进行")
            return
        project = self._require_project()
        if project is None:
            return
        f = filedialog.askopenfilename(
            parent=self.root, title="选择视频", initialdir=self._pick_start_dir(),
            filetypes=[("视频文件", "*.mp4 *.avi *.mov *.mkv *.wmv *.m4v *.webm"),
                       ("所有文件", "*.*")])
        if not f:
            return
        params = VideoFrameDialog.pick(self.root, self, f, project)
        if params:
            self.extract_video_frames(f, params)

    def extract_video_frames(self, video, params):
        try:
            import cv2
        except Exception as e:
            messagebox.showerror("缺少依赖", f"视频抽帧需要 OpenCV：{e}", parent=self.root)
            return
        if self._vext is not None:
            self.log("已有抽帧任务在进行")
            return
        px = self._px
        step, desc, dest = params["step"], params["desc"], Path(params["dest"])
        dlg = tk.Toplevel(self.root)
        dlg.title("正在抽取视频帧")
        dlg.configure(bg=theme.PANEL)
        dlg.transient(self.root)
        dlg.resizable(False, False)
        tk.Label(dlg, text=Path(video).name, bg=theme.PANEL, fg=theme.TEXT, font=FONT_H).pack(
            anchor="w", padx=px(16), pady=(px(14), px(2)))
        tk.Label(dlg, text=f"抽取方式：{desc}    输出目录：{dest}", bg=theme.PANEL, fg=theme.DIM,
                 font=FONT_S, anchor="w", justify="left", wraplength=px(520)).pack(
            fill="x", padx=px(16))
        msg = tk.Label(dlg, text="准备中…", bg=theme.PANEL, fg=theme.DIM, font=FONT_S, anchor="w")
        msg.pack(fill="x", padx=px(16), pady=(px(10), px(4)))
        bar = ttk.Progressbar(dlg, maximum=100, style="TProgressbar")
        bar.pack(fill="x", padx=px(16), pady=(0, px(10)))
        cancel = threading.Event()
        self._vext = {"dlg": dlg, "cancel": cancel, "bar": bar, "msg": msg,
                      "project": str(self.project_root) if self.project_root else "",
                      "video": str(video)}
        btn = self._btn(dlg, "取消", self._vext_cancel)
        btn.pack(side="right", padx=px(16), pady=(0, px(14)))
        self._vext["btn"] = btn
        dlg.update_idletasks()
        w = max(px(560), dlg.winfo_reqwidth())
        h = dlg.winfo_reqheight()
        x = max(0, self.root.winfo_rootx() + (self.root.winfo_width() - w) // 2)
        y = max(0, self.root.winfo_rooty() + (self.root.winfo_height() - h) // 2)
        dlg.geometry(f"{w}x{h}+{x}+{y}")
        dlg.protocol("WM_DELETE_WINDOW", self._vext_cancel)

        def worker():
            proj_str = self._vext["project"]
            saved = 0
            err = ""
            desc_out = desc
            # 智能抽帧已停用（注释保留，后续如需恢复取消注释并恢复对话框选项）：
            # 实测智能抽帧会丢信息、效果不如全量/等间隔抽帧，统一改为按间隔或逐帧抽取。
            # if step <= 0:
            #     try:
            #         saved, nstates = smart_extract_frames(
            #             video, dest, thr=self.llm_cfg.get("keyframe_thr"), cancel=cancel,
            #             on_progress=lambda f, s: self.q.put(("vext", (int(f * 100), 100, s))))
            #         desc_out = f"智能抽帧·覆盖 {nstates} 个稳定状态"
            #     except Exception as e:
            #         err = str(e)
            # else:
            cap = cv2.VideoCapture(win_short_path(video))
            if not cap.isOpened():
                self.q.put(("vext_done", (0, str(dest), "无法打开视频文件", False, desc, 0)))
                return
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            try:
                vid_fps = float(cap.get(cv2.CAP_PROP_FPS) or params.get("fps") or 0)
            except Exception:
                vid_fps = 0.0
            idx = 0
            step_n = max(1, int(step))
            try:
                Path(dest).mkdir(parents=True, exist_ok=True)
                while not cancel.is_set():
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if idx % step_n == 0:
                        ok_enc, buf = cv2.imencode(
                            ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                        if ok_enc:
                            saved += 1
                            (Path(dest) / f"{saved:05d}.jpg").write_bytes(buf.tobytes())
                    idx += 1
                    if idx % 15 == 0:
                        self.q.put(("vext", (idx, total, saved)))
            except Exception as e:
                err = str(e)
            finally:
                cap.release()
            # 登记抽帧方式：统一登记为等间隔/逐帧（"uniform"）
            if proj_str and saved and not err:
                try:
                    self.project_store.video_meta_set(
                        Path(proj_str).name, Path(dest).name, "uniform", saved)
                    if vid_fps > 0:
                        # 记录帧率：AI 盘点时按“约每 1 秒 1 个锚点帧”选帧，其余帧本地跟踪补齐
                        self.project_store.set_app_state(
                            f"video_fps_{Path(dest).name}", f"{vid_fps:.3f}")
                except Exception:
                    pass
            # 导入时预选关键帧已停用（注释保留）：默认全部帧都是关键帧，
            # 智能关键帧改由右侧面板按钮显式触发。
            # nkeys = 0
            # if saved and not err and proj_str:
            #     try:
            #         frames = sorted(Path(dest).glob("*.jpg"))
            #         nkeys = len(self.projects.keyframes_for_project(
            #             Path(proj_str), frames, thr=self.llm_cfg.get("keyframe_thr")))
            #     except Exception:
            #         nkeys = 0
            nkeys = 0
            self.q.put(("vext_done", (saved, str(dest), err, cancel.is_set(), desc_out, nkeys)))

        threading.Thread(target=worker, daemon=True).start()

    def _vext_cancel(self):
        if self._vext is not None:
            self._vext["cancel"].set()
            self._vext["btn"].configure(state="disabled")
            self._vext["msg"].configure(text="正在取消…")
