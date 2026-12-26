"""AI 标注执行：单张/批量标注流程（v1 与 v2）、结果回写与标注计数。"""

import json
import threading
import time
from ltcore.config import AI_SCOPE_NOTE_KEY_PREFIX
from ltcore.llm import annotate_batch, detect_boxes, manifest_frame_boxes
from ltcore.llm_v2 import OCCLUSION_MODES, annotate_v2
from ltcore.media import img_display_name, write_label_file
from tkinter import messagebox


class AiBatchMixin:
    """AI 标注执行：单张/批量标注流程（v1 与 v2）、结果回写与标注计数。"""

    def _set_ai_ui(self):
        if self._ai_busy:
            self.ai_current_btn.configure(state="disabled")
            if self._ai_mode == "batch":
                self.ai_batch_btn.configure(text="停止批量标注", state="normal")
            else:
                self.ai_batch_btn.configure(state="disabled")
        else:
            self.ai_current_btn.configure(state="normal")
            self.ai_batch_btn.configure(text="批量未标注", state="normal")
        if hasattr(self, "ai_auto_add_chk"):
            self.ai_auto_add_chk.configure(state="disabled" if self._ai_busy else "normal")

    def _ai_boxes_for(self, img_path, manifest=None):
        """单图检测（核心逻辑在 ltcore.llm.detect_boxes）。"""
        return detect_boxes(self.llm_cfg, img_path, list(self.classes), manifest)

    def _ai_scope_note(self, pid):
        """读取当前项目的标注范围说明（注入 v2 找框与补漏提示词）。"""
        if not pid:
            return ""
        try:
            return str(self.project_store.get_app_state(
                AI_SCOPE_NOTE_KEY_PREFIX + str(pid)) or "")
        except Exception:
            return ""

    def _apply_ai_boxes(self, named):
        """把 (类别名, x, y, w, h) 转成 YOLO 索引框。
        勾选「自动新增物料」时新类别自动加入类别表并保存；未勾选时只保留现有物料。"""
        auto_add = bool(self.ai_auto_add_var.get())
        if not auto_add:
            named = [t for t in named if t[0] in self.classes]
        added = []
        for name, *_ in named:
            if name and name not in self.classes:
                self.classes.append(name)
                self.material_descs.setdefault(name, "")
                self.material_metas.setdefault(name, {})
                self.counts.append(0)
                added.append(name)
        if added:
            self._refresh_classes()
            self._refresh_status()
            if self.dataset_root is not None:
                try:
                    self.save_classes(silent=True)
                except OSError:
                    pass
        boxes = [[self.classes.index(name), x, y, w, h] for name, x, y, w, h in named]
        return boxes, added

    def ai_annotate_current(self):
        if self._ai_busy:
            self.log("AI 标注正在进行中，请稍候")
            return
        if self.cur < 0:
            messagebox.showwarning("无法标注", "请先加载图片。", parent=self.root)
            return
        if not self.llm_cfg.get("api_key"):
            self.open_ai_settings()
            return
        if self.ai_flow_v2:
            self._ai_annotate_current_v2()
            return
        p = self.images[self.cur]
        if self.project_root is not None and p not in set(self._project_keyframes()):
            messagebox.showinfo(
                "非关键帧",
                "当前图片不是关键帧。AI 识别只处理关键帧；\n"
                "可在图片列表点行首 ★ 把它设为关键帧后再标注（批量时非关键帧由本地跟踪自动补框）。",
                parent=self.root)
            return
        auto_add = bool(self.ai_auto_add_var.get())
        if auto_add:
            manifest = self.ai_manifest
        else:
            if not self.classes:
                messagebox.showwarning(
                    "无法标注",
                    "当前未勾选「自动新增物料」，请先添加或导入物料清单，"
                    "或勾选后由大模型自动新增物料。", parent=self.root)
                return
            manifest = {"names": list(self.classes),
                        "desc": dict(self.material_descs),
                        "meta": {k: dict(v) for k, v in self.material_metas.items() if v},
                        "aliases": {}, "keyframes": []}
        self._ai_busy = True
        self._ai_mode = "single"
        self._set_ai_ui()
        mode_txt = "自动新增物料" if auto_add else f"按现有物料清单（{len(self.classes)} 个物料）"
        self.log(f"AI 标注中：{p.name}（模式：{mode_txt}，模型 {self.llm_cfg['model']}）…")

        def worker():
            t0 = time.time()
            try:
                local_manifest = manifest
                # 过期判断放后台线程，避免主线程读图卡顿
                if auto_add and self._manifest_stale(manifest):
                    self.q.put(("ai_log", "场景基准缺失或已过期，先盘点识别物料…"))
                    try:
                        local_manifest = self._build_manifest_worker()
                        self.q.put(("ai_manifest", local_manifest))
                    except Exception as e:
                        self.q.put(("ai_log", "基准建立失败，改用自由命名：" + str(e)))
                        local_manifest = None
                if auto_add and local_manifest:
                    # 边认边标：盘点阶段已为这帧生成过标注框，直接采用，不再调接口
                    pre = manifest_frame_boxes(local_manifest, self._img_display_name(p))
                    if pre is not None:
                        self.q.put(("ai_one", (p, pre, "", -1.0)))
                        return
                boxes = self._ai_boxes_for(p, local_manifest)
                self.q.put(("ai_one", (p, boxes, "", time.time() - t0)))
            except Exception as e:
                self.q.put(("ai_one", (p, None, str(e), time.time() - t0)))

        threading.Thread(target=worker, daemon=True).start()

    def _ai_annotate_current_v2(self):
        """标注当前图 · v2：单帧也走 单次找框 → 候选/词典 → 逐轨迹定类。"""
        auto_add = bool(self.ai_auto_add_var.get())
        if not auto_add and not self.classes:
            messagebox.showwarning(
                "无法标注",
                "当前未勾选「自动新增物料」，请先添加或导入物料清单，"
                "或勾选后由大模型自动新增物料。", parent=self.root)
            return
        self._ai_busy = True
        self._ai_mode = "single"
        self._set_ai_ui()
        p = self.images[self.cur]
        root = self.project_root
        if root is not None and p not in set(self._project_keyframes()):
            messagebox.showinfo(
                "非关键帧",
                "当前图片不是关键帧。AI 识别只处理关键帧；\n"
                "可在图片列表点行首 ★ 把它设为关键帧后再标注（批量时非关键帧由本地跟踪自动补框）。",
                parent=self.root)
            return
        disp = lambda q: img_display_name(q, root)
        class_snapshot = list(self.classes)
        desc_snapshot = dict(self.material_descs)
        meta_snapshot = {k: dict(v) for k, v in self.material_metas.items() if v}
        pid = self._project_id()
        kinds_snapshot = self.project_store.kind_vocab(pid) if pid else None
        scope_note = self._ai_scope_note(pid)
        mode_txt = "自动新增物料" if auto_add else f"按现有物料清单（{len(self.classes)} 个物料）"
        self.log(f"AI 标注中（v2）：{p.name}（模式：{mode_txt}，模型 {self.llm_cfg['model']}）…")

        def worker():
            t0 = time.time()
            try:
                res = annotate_v2(self.llm_cfg, [p], root, display_name=disp,
                                  existing_classes=class_snapshot,
                                  existing_desc=desc_snapshot,
                                  existing_meta=meta_snapshot,
                                  auto_add=auto_add, workers=self.ai_workers,
                                  cancel=self._ai_cancel,
                                  on_log=lambda m: self.q.put(("ai_log", m)),
                                  cache=self.project_store, pid=pid, kinds=kinds_snapshot,
                                  scope_note=scope_note, keyframes=[p])
                self.q.put(("ai_manifest", res))
                rel = disp(p)
                named = [tuple(b) for b in (res.get("frames") or {}).get(rel, [])]
                self.q.put(("ai_one", (p, named, "", time.time() - t0)))
            except Exception as e:
                self.q.put(("ai_one", (p, None, str(e), time.time() - t0)))
        threading.Thread(target=worker, daemon=True).start()

    def _ai_batch_click(self):
        if self._ai_busy:
            if self._ai_mode == "batch":
                self._ai_cancel.set()
                self.log("已请求停止 AI 批量标注…")
            return
        if not self.images:
            messagebox.showwarning("无法标注", "请先导入图片或打开项目。", parent=self.root)
            return
        if not self.llm_cfg.get("api_key"):
            self.open_ai_settings()
            return
        if self.ai_flow_v2:
            self._ai_batch_click_v2()
            return
        auto_add = bool(self.ai_auto_add_var.get())
        if not auto_add and not self.classes:
            messagebox.showwarning(
                "无法标注",
                "当前未勾选「自动新增物料」，且现有物料清单为空。\n"
                "请先添加/导入物料清单，或勾选「自动新增物料」后重试。", parent=self.root)
            return
        targets = []
        for p in self.images:
            lp = self._label_path(p)
            if not (lp.exists() and lp.read_text("utf-8").strip()):
                targets.append(p)
        if not targets:
            self.log("所有图片都已标注，没有需要批量标注的图片")
            return
        if auto_add:
            mode_desc = "盘点建立/刷新场景基准清单（未过期自动复用），可自动新增物料"
        else:
            mode_desc = (f"直接按现有物料清单（{len(self.classes)} 个物料）标注，"
                         "不盘点、不新增物料")
        if not messagebox.askyesno(
                "批量 AI 标注",
                f"将对 {len(targets)} 张未标注图片以 {self.ai_workers} 并发调用 "
                f"{self.llm_cfg['model']} 自动标注，\n{mode_desc}；"
                "期间可点「停止批量标注」中断。是否继续？",
                parent=self.root):
            return
        self._ai_busy = True
        self._ai_mode = "batch"
        self._ai_cancel.clear()
        # 幻灯片进度计数 & 清空上一轮未播完的队列
        self._stop_slides()
        self._batch_done_n = 0
        self._batch_total = len(targets)
        self._set_ai_ui()
        mode_tag = "自动新增物料" if auto_add else f"现有清单（{len(self.classes)} 个物料）"
        self.log(f"开始 AI 批量标注：共 {len(targets)} 张未标注图片，{self.ai_workers} 并发"
                 f"（模型 {self.llm_cfg['model']}，模式：{mode_tag}）")

        classes_snapshot = list(self.classes)
        initial_manifest = (self.ai_manifest if auto_add
                            else {"names": list(self.classes),
                                  "desc": dict(self.material_descs),
                                  "meta": {k: dict(v) for k, v in self.material_metas.items()
                                           if v},
                                  "aliases": {}, "keyframes": []})

        def worker():
            manifest = initial_manifest
            try:
                # 过期判断放后台线程，避免主线程读图卡顿
                if auto_add and self._manifest_stale(manifest):
                    self.q.put(("ai_log", "场景基准缺失或已过期，先盘点识别物料…"))
                    try:
                        manifest = self._build_manifest_worker()
                        self.q.put(("ai_manifest", manifest))
                    except Exception as e:
                        self.q.put(("ai_log", "基准建立失败，改用自由命名：" + str(e)))
                        manifest = None
                direct_done, rest = 0, list(targets)
                if auto_add and manifest:
                    # 边认边标：盘点阶段已有结果的帧直接落盘；定位漏掉的帧走闭集检测补标
                    direct = []
                    rest = []
                    for p in targets:
                        fb = manifest_frame_boxes(manifest, self._img_display_name(p))
                        if fb is not None:
                            direct.append((p, fb))
                        else:
                            rest.append(p)
                    if direct:
                        self.q.put(("ai_log", f"边认边标：{len(direct)} 张直接采用盘点结果，"
                                              f"{len(rest)} 张补标"))
                        for p, fb in direct:
                            if self._ai_cancel.is_set():
                                break
                            self.q.put(("ai_save", (p, fb, -1.0)))
                            direct_done += 1
                if self._ai_cancel.is_set():
                    s_ok, s_tot, s_can, s_time = 0, len(rest), True, 0.0
                else:
                    s_ok, s_tot, s_can, s_time = annotate_batch(
                        self.llm_cfg, rest, classes_snapshot, manifest, self.ai_workers,
                        cancel=self._ai_cancel,
                        on_saved=lambda p, boxes, dt: self.q.put(("ai_save", (p, boxes, dt))),
                        on_error=lambda p, err, dt: self.q.put(
                            ("ai_log", f"AI 标注失败 {p.name}（耗时 {dt:.1f} 秒）：{err}")))
                summary = (s_ok + direct_done, len(targets), s_can, s_time)
            except Exception as e:
                # 兜底：异常也必须发 done，否则 _ai_busy 不复位、按钮永久置灰
                self.q.put(("ai_log", f"批量标注异常中断：{e}"))
                summary = (0, len(targets), True, 0.0)
            self.q.put(("ai_batch_done", summary))

        threading.Thread(target=worker, daemon=True).start()

    def _ai_batch_click_v2(self):
        """批量未标注 · 新流程（单次全帧找框+属性初判+切图 → 短轨 → 词典 → 逐轨迹定类）。"""
        auto_add = bool(self.ai_auto_add_var.get())
        if not auto_add and not self.classes:
            messagebox.showwarning(
                "无法标注",
                "当前未勾选「自动新增物料」，且现有物料清单为空。\n"
                "请先添加/导入物料清单，或勾选「自动新增物料」后重试。", parent=self.root)
            return
        targets = []
        for p in self.images:
            lp = self._label_path(p)
            if not (lp.exists() and lp.read_text("utf-8").strip()):
                targets.append(p)
        if not targets:
            self.log("所有图片都已标注，没有需要批量标注的图片")
            return
        view_all = self._ai_view_mode() == "all"
        if auto_add:
            mode_desc = ("新流程：全部帧找框（含大类-中类-小类品类路径与属性）→ 轨迹命名 → 同品类合并生成规范物料"
                         if view_all else
                         "新流程：关键帧找框（含大类-中类-小类品类路径与属性）→ 非关键帧本地跟踪补框 → 轨迹命名 → 同品类合并生成规范物料")
        else:
            mode_desc = f"新流程：按现有物料清单（{len(self.classes)} 个物料）归入，不新增物料"
        keyframes_snapshot = self._project_keyframes()
        if not keyframes_snapshot:
            messagebox.showwarning(
                "无法标注", "当前没有关键帧，请先点左侧「自动」选关键帧或在图片列表点 ★ 手动标记，"
                           "或在「接口设置」把 AI 看图改为「全部帧交给 AI」。",
                parent=self.root)
            return
        occl_mode = self.llm_cfg.get("occlusion_mode", "object")
        choice = next((lbl for lbl, val in OCCLUSION_MODES.items() if val == occl_mode),
                      "跳过被挡物体")
        batch_cfg = dict(self.llm_cfg, occlusion_mode=occl_mode)
        if view_all:
            ai_scope_txt = (f"AI 将对全部 {len(self.images)} 张图片逐帧找框"
                            "（不抽关键帧、不做本地补框），只写入未标注图片。\n")
        else:
            ai_scope_txt = (f"AI 只看 {len(keyframes_snapshot)}/{len(self.images)} 张关键帧找框，"
                            "其余非关键帧由本地跟踪自动补框（零 token）；只写入未标注图片。\n")
        if not messagebox.askyesno(
                "批量 AI 标注（新流程）",
                f"将对 {len(targets)} 张未标注图片用新流程自动标注"
                f"（{self.llm_cfg['model']}，{self.ai_workers} 并发）。\n{mode_desc}。\n"
                f"批量遮挡处理选为「{choice}」。固定机位有足够参照时可识别明显遮挡。\n"
                + ai_scope_txt +
                "期间可点「停止批量标注」中断。是否继续？",
                parent=self.root):
            return
        self._ai_busy = True
        self._ai_mode = "batch"
        self._ai_cancel.clear()
        self._stop_slides()
        self._batch_done_n = 0
        self._batch_total = len(targets)
        self._set_ai_ui()
        scope_log = ("全部帧找框" if view_all else
                     f"AI 只看关键帧 {len(keyframes_snapshot)} 张，其余本地跟踪自动补框")
        self.log(f"开始 AI 批量标注 v2：{len(targets)} 张未标注图片，项目全部帧 {len(self.images)} 张"
                 f"（{scope_log}），{self.ai_workers} 并发（模型 {self.llm_cfg['model']}）")
        images_snapshot = list(self.images)
        root = self.project_root
        disp = lambda q: img_display_name(q, root)
        classes_snapshot = list(self.classes)
        desc_snapshot = dict(self.material_descs)
        meta_snapshot = {k: dict(v) for k, v in self.material_metas.items() if v}
        pid = self._project_id()
        kinds_snapshot = self.project_store.kind_vocab(pid) if pid else None
        scope_note = self._ai_scope_note(pid)
        workers = self.ai_workers
        progress = {}

        def worker():
            t0 = time.time()
            try:
                res = annotate_v2(batch_cfg, images_snapshot, root, display_name=disp,
                                  existing_classes=classes_snapshot,
                                  existing_desc=desc_snapshot,
                                  existing_meta=meta_snapshot,
                                  auto_add=auto_add, workers=workers,
                                  cancel=self._ai_cancel,
                                  on_log=lambda m: self.q.put(("ai_log", m)),
                                  cache=self.project_store, pid=pid, progress=progress,
                                  kinds=kinds_snapshot, scope_note=scope_note,
                                  keyframes=keyframes_snapshot)
                self.q.put(("ai_v2_result", (res, list(targets), time.time() - t0)))
            except Exception as e:
                elapsed = time.time() - t0
                cancelled = self._ai_cancel.is_set()
                # 记下中断时的阶段/进度；跑过的找框与重认结果在项目缓存里，重新点击可接着复用。
                saved_progress = dict(progress or {})
                saved_progress.update({"finished": False, "cancelled": bool(cancelled),
                                       "updated": time.time()})
                try:
                    self.project_store.set_app_state("v2_progress_" + str(pid),
                                                     json.dumps(saved_progress, ensure_ascii=False))
                except Exception:
                    pass
                stage_text = ""
                if progress:
                    stage_text = "中断时进度：%s %s/%s。已保存进度；重新点击「批量标注」会复用已完成的找框/重认结果继续。" % (
                        progress.get("label") or progress.get("stage") or "",
                        progress.get("done", "?"), progress.get("total", "?"))
                    if progress.get("detail"):
                        stage_text += " " + str(progress.get("detail"))
                if cancelled:
                    self.q.put(("ai_log", "已停止 AI 批量标注（原标注未变）。" + stage_text))
                else:
                    self.q.put(("ai_log", "批量标注异常中断：" + str(e) + (("；" + stage_text) if stage_text else "")))
                self.q.put(("ai_batch_done", (0, len(targets), cancelled, elapsed)))
        threading.Thread(target=worker, daemon=True).start()

    def _apply_v2_batch_result(self, res, targets, elapsed):
        """把 v2 批量结果同步到 UI 并写入 targets 的 YOLO 标签。"""
        old_names = list(self.classes)
        old_manifest = self.ai_manifest if isinstance(self.ai_manifest, dict) else {}
        new_names = [n for n in (res.get("names") or []) if n]
        # 批量只写未标注子集：保留既有物料与顺序，避免旧标注索引在替换清单后错位/丢类
        missing = [n for n in old_names if n not in new_names]
        if missing:
            new_names.extend(missing)
            res["names"] = new_names
            descs = dict(res.get("desc") or {})
            metas = dict(res.get("meta") or {})
            refs = dict(res.get("refs") or {})
            old_refs = old_manifest.get("refs") or {}
            for n in missing:
                descs.setdefault(n, self.material_descs.get(n, ""))
                if self.material_metas.get(n):
                    metas.setdefault(n, dict(self.material_metas.get(n) or {}))
                if n not in refs and old_refs.get(n):
                    refs[n] = old_refs[n]
            res["desc"], res["meta"], res["refs"] = descs, metas, refs
        self.ai_manifest = res
        self._refresh_manifest_label()
        descs = res.get("desc") or {}
        metas = res.get("meta") or {}
        self.classes = list(new_names)
        self.material_descs = {n: (descs.get(n, "") or "") for n in new_names}
        self.material_metas = {n: dict(metas.get(n) or {}) for n in new_names if metas.get(n)}
        self.sel_class = 0 if new_names else -1
        self._persist_v2_result(res)
        try:
            pid = self._project_id()
            if pid:
                self.project_store.delete_app_state("v2_progress_" + str(pid))
        except Exception:
            pass
        if self.dataset_root is not None:
            try:
                self.save_classes(silent=True)
            except Exception:
                pass
        try:
            self._prune_unused_kinds()
        except Exception:
            pass
        idx = {n: i for i, n in enumerate(self.classes)}
        frames = res.get("frames") or {}
        skipped = set(res.get("skipped_frames") or [])
        n_written = 0
        target_set = set(str(p) for p in targets)
        for p in targets:
            rel = self._img_display_name(p)
            if rel in skipped:
                continue
            raw = frames.get(rel) or []
            boxes = []
            for item in raw:
                if not isinstance(item, (list, tuple)) or len(item) != 5:
                    continue
                nm = str(item[0])
                if nm not in idx:
                    continue
                try:
                    x, y, w, h = [float(v) for v in item[1:]]
                except Exception:
                    continue
                boxes.append([idx[nm], x, y, w, h])
            write_label_file(self._label_path(p), boxes)
            self._set_label_cache(p, boxes)
            n_written += 1
        # 非 target 帧的既有标注按物料名映射到新清单索引（仅物料顺序变化时需改写）
        if old_names and old_names != new_names:
            for p in self.images:
                if str(p) in target_set:
                    continue
                lp = self._label_path(p)
                if not lp.exists():
                    continue
                lines, changed = [], False
                for ln in lp.read_text("utf-8").splitlines():
                    f = ln.split()
                    if len(f) < 5:
                        continue
                    c = int(float(f[0]))
                    nm = old_names[c] if 0 <= c < len(old_names) else None
                    nc = idx.get(nm)
                    if nc is None:
                        continue
                    if nc != c:
                        changed = True
                        f[0] = str(nc)
                    lines.append(" ".join(f))
                if changed:
                    lp.write_text("".join(k + "\n" for k in lines), "utf-8")
        self._invalidate_label_caches()
        self._refresh_counts()
        self._refresh_classes()
        self._refresh_list()
        self._refresh_status()
        st = res.get("stats") or {}
        self.log("新流程完成：写入 %d 张未标注图片（找框 %s 帧、本次调用 %s 帧，"
                 "轨迹 %s 条，物料 %s 个，未定 %s 框）" % (
                     n_written, st.get("frames", "-"), st.get("detect_calls", "-"),
                     st.get("tracks", "-"),
                     st.get("classes", len(new_names)), st.get("unresolved", 0)))
        if 0 <= self.cur < len(self.images) and self.images[self.cur] in targets:
            self.dirty = False
            self.load_image(self.cur)
        return n_written

    def _refresh_counts(self):
        self.counts = [0] * len(self.classes)
        self.unlabeled = 0
        for p in self.images:
            boxes = self._label_boxes(p)
            for b in boxes:
                c = b[0]
                if 0 <= c < len(self.counts):
                    self.counts[c] += 1
            if not boxes:
                self.unlabeled += 1
            self._annot_cache[str(p)] = bool(boxes)
