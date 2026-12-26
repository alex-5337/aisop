"""验证/部署/训练：ONNX 推理验证、部署到识别端、训练子进程与轮询、关闭清理。

职责边界：仅包含与「验证/部署/训练」相关的方法，不持有独立状态，通过 self 共享 App 状态。
"""

import json
import numpy as np
import queue
import shutil
import subprocess
import sys
import threading
import time
import tkinter as tk
from PIL import Image
from ltcore.config import NO_WINDOW
from ltcore.media import (
    MIN_CLASS_FRAMES, MIN_LABELED_FRAMES, sample_coverage, write_label_file, write_subset_data_yaml,
)
from ltcore.paths import find_runtime_root
from pathlib import Path
from tkinter import filedialog, messagebox

from .. import theme
from ..paths import BACKEND
from ..theme import FONT_S

SAMPLE_WARNING_LIMIT = 8


class VerifyTrainMixin:
    """验证/部署/训练：ONNX 推理验证、部署到识别端、训练子进程与轮询、关闭清理。"""

    def toggle_verify(self):
        self.verify = not self.verify
        self.verify_boxes = []
        self._refresh_verify_bar()
        self._refresh_chips()
        self._redraw()
        if self.verify:
            if not self.onnx_path:
                self._auto_select_model(notify=True)
            if self.onnx_path:
                self.run_verify()
            else:
                self.log("验证模式：当前项目还没有训练生成的模型，请先完成训练（或点「切换模型」选择已有 onnx）")

    def pick_model(self):
        f = filedialog.askopenfilename(parent=self.root, title="切换验证/部署模型（ONNX）",
                                       initialdir=self._model_pick_dir(),
                                       filetypes=[("ONNX", "*.onnx")])
        if f:
            self.onnx_path = f
            self._vmodel.clear()
            self._refresh_verify_bar()
            self._refresh_chips()
            if self.verify:
                self.run_verify()

    def _conf_changed(self, _v=None):
        if hasattr(self, "conf_val_label"):
            self.conf_val_label.configure(text=f"{int(self.conf_var.get())}%")
        if self.verify and self.onnx_path:
            self.run_verify()

    def run_verify(self):
        if self.verify_busy or self.cur < 0 or not self.onnx_path:
            return
        self.verify_busy = True
        img, conf, path = str(self.images[self.cur]), self.conf_var.get() / 100.0, self.onnx_path
        threading.Thread(target=self._verify_worker, args=(path, img, conf),
                         daemon=True).start()

    def _retry_verify_current(self):
        """旧帧推理结果被丢弃后，确保当前帧仍能补跑一次验证。"""
        if not (self.verify and self.onnx_path and self.cur >= 0):
            return
        if self.verify_busy:
            self.root.after(120, self._retry_verify_current)
            return
        self.run_verify()

    def _verify_worker(self, path, img_path, conf):
        """直接用 onnxruntime 做 YOLO 推理（letterbox + NMS），不走 ultralytics，
        避免它检测到 GPU 后尝试联网自动安装 onnxruntime-gpu 导致卡死无响应。"""
        try:
            import ast as _ast
            import onnxruntime as ort
            cached = self._vmodel.get(path)
            if cached is None:
                so = ort.SessionOptions()
                so.log_severity_level = 3
                sess = ort.InferenceSession(path, sess_options=so,
                                            providers=["CPUExecutionProvider"])
                meta = sess.get_modelmeta().custom_metadata_map or {}
                names = {}
                if meta.get("names"):
                    try:
                        names = {int(k): str(v) for k, v in
                                 _ast.literal_eval(meta["names"]).items()}
                    except Exception:
                        names = {}
                inp = sess.get_inputs()[0]
                imgsz = next((int(v) for v in inp.shape[2:]
                              if isinstance(v, int) and v > 0), 640)
                cached = (sess, names, imgsz, inp.name)
                self._vmodel[path] = cached
            sess, names, imgsz, in_name = cached
            im = Image.open(img_path).convert("RGB")
            iw, ih = im.size
            s = min(imgsz / iw, imgsz / ih)
            nw, nh = max(1, int(round(iw * s))), max(1, int(round(ih * s)))
            resized = im.resize((nw, nh), Image.BILINEAR)
            canvas = Image.new("RGB", (imgsz, imgsz), (114, 114, 114))
            padx, pady = (imgsz - nw) // 2, (imgsz - nh) // 2
            canvas.paste(resized, (padx, pady))
            blob = (np.asarray(canvas, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
            out = sess.run(None, {in_name: blob})[0]
            if out.ndim == 3:
                out = out[0]
            if out.shape[0] < out.shape[1]:
                out = out.T  # (8400, 4+nc)
            x1s = out[:, 0] - out[:, 2] / 2
            y1s = out[:, 1] - out[:, 3] / 2
            x2s = out[:, 0] + out[:, 2] / 2
            y2s = out[:, 1] + out[:, 3] / 2
            cls_scores = out[:, 4:]
            cand = []
            if cls_scores.size:
                if cls_scores.max() > 1.0001:
                    cls_scores = 1.0 / (1.0 + np.exp(-cls_scores))
                cids = cls_scores.argmax(axis=1)
                sc = cls_scores[np.arange(len(cls_scores)), cids]
                keep = np.where(sc >= conf)[0]
                for i in keep:
                    cand.append((int(cids[i]), float(sc[i]),
                                 [float(x1s[i]), float(y1s[i]), float(x2s[i]), float(y2s[i])]))
            # 按类别做 NMS（IoU 阈值 0.7，与 ultralytics 默认一致）
            result = []
            for c in sorted({c for c, _, _ in cand}):
                idxs = sorted([k for k, (cc, _, _) in enumerate(cand) if cc == c],
                              key=lambda k: cand[k][1], reverse=True)
                sel = []
                for k in idxs:
                    b = cand[k][2]
                    ok = True
                    for j in sel:
                        bb = cand[j][2]
                        ix1, iy1 = max(b[0], bb[0]), max(b[1], bb[1])
                        ix2, iy2 = min(b[2], bb[2]), min(b[3], bb[3])
                        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                        a1 = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
                        a2 = max(1e-6, (bb[2] - bb[0]) * (bb[3] - bb[1]))
                        if inter / (a1 + a2 - inter) > 0.7:
                            ok = False
                            break
                    if ok:
                        sel.append(k)
                for k in sel:
                    _, score, b = cand[k]
                    bx1 = max(0.0, min(iw, (b[0] - padx) / s))
                    by1 = max(0.0, min(ih, (b[1] - pady) / s))
                    bx2 = max(0.0, min(iw, (b[2] - padx) / s))
                    by2 = max(0.0, min(ih, (b[3] - pady) / s))
                    if bx2 - bx1 < 1 or by2 - by1 < 1:
                        continue
                    result.append((names.get(c, str(c)), score,
                                   (bx1 / iw, by1 / ih, (bx2 - bx1) / iw, (by2 - by1) / ih)))
            self.q.put(("verify", (img_path, result)))
        except Exception as e:
            self.q.put(("log", f"验证失败：{e}"))
        finally:
            self.verify_busy = False

    def deploy(self):
        if not self.onnx_path or not self.classes:
            self.log("部署需要已选模型与物料表")
            return
        root = find_runtime_root()
        if root is None:
            self.log("未找到运行根（含 common 的目录），无法部署")
            return
        md = root / "common" / "models"
        md.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.onnx_path, md / "best_opset17.onnx")
        (md / "classes.json").write_text(json.dumps(
            {"classes": self.classes, "num_classes": len(self.classes),
             "onnx_file": "best.onnx", "source": "label_trainer"},
            ensure_ascii=False, indent=2), "utf-8")
        self.log(f"已部署到识别端：{md}")

    def open_cfg(self):
        win = tk.Toplevel(self.root)
        win.title("训练参数配置")
        win.configure(bg=theme.PANEL)
        win.transient(self.root)
        vars_ = {}
        for i, (key, label) in enumerate([("model", "基础模型"), ("epochs", "轮数"),
                                          ("imgsz", "输入尺寸"), ("batch", "批大小"),
                                          ("device", "设备 auto/0/cpu")]):
            tk.Label(win, text=label, bg=theme.PANEL, fg=theme.TEXT, font=FONT_S).grid(
                row=i, column=0, sticky="w", padx=10, pady=4)
            v = tk.StringVar(value=str(self.cfg[key]))
            tk.Entry(win, textvariable=v, bg=theme.FIELD, fg=theme.TEXT, insertbackground=theme.TEXT,
                     bd=0, highlightthickness=1, highlightbackground=theme.BORDER,
                     width=24).grid(row=i, column=1, padx=10, pady=4)
            vars_[key] = v
        kf_var = tk.BooleanVar(value=bool(self.cfg.get("keyframes_only", False)))
        tk.Checkbutton(win, text="只训练关键帧（训练与验证只用关键帧，缩短训练时长）",
                       variable=kf_var, bg=theme.PANEL, fg=theme.TEXT,
                       selectcolor=theme.FIELD, activebackground=theme.PANEL,
                       activeforeground=theme.TEXT, font=FONT_S, anchor="w"
                       ).grid(row=5, column=0, columnspan=2, sticky="w", padx=10, pady=4)

        def ok():
            try:
                self.cfg = {"model": vars_["model"].get().strip(),
                            "epochs": int(vars_["epochs"].get()),
                            "imgsz": int(vars_["imgsz"].get()),
                            "batch": int(vars_["batch"].get()),
                            "device": vars_["device"].get().strip(),
                            "keyframes_only": bool(kf_var.get())}
            except ValueError:
                messagebox.showerror("参数错误", "轮数/尺寸/批大小须为整数", parent=win)
                return
            win.destroy()
            self.log(f"训练参数：{self.cfg}")
        self._btn(win, "保存", ok, green=True).grid(row=6, column=0, columnspan=2,
                                                   pady=10)

    def start_train(self):
        if self.train_proc is not None:
            self.log("训练已在运行")
            return
        if not self.images or not self.classes:
            messagebox.showwarning("无法训练", "请先导入图片并添加物料", parent=self.root)
            return
        if sum(self.counts) == 0:
            messagebox.showwarning("无法训练", "还没有任何标注框", parent=self.root)
            return
        if self.dirty:
            self.save_labels(silent=True)
        self.save_classes()
        data_yaml = self.dataset_root / "data.yaml"
        self._train_only_keyframes = bool(self.cfg.get("keyframes_only"))
        if self._train_only_keyframes:
            if self.project_root is not None:
                keys = self.projects.keyframes_for_project(
                    self.project_root, list(self.images),
                    thr=self.llm_cfg.get("keyframe_thr"))
            else:
                keys = list(self.images)
            keys = [p for p in keys if Path(p).is_file()]
            labeled_keys = [p for p in keys if self._label_boxes(p)]
            skipped = len(keys) - len(labeled_keys)
            if not labeled_keys:
                messagebox.showwarning(
                    "无法训练",
                    "关键帧里没有已标注图片，请先完成关键帧标注（或先自动选择/手动标记关键帧）。",
                    parent=self.root)
                return
            train_images = labeled_keys
        else:
            train_dir = self.dataset_root / "images" / "train"
            has_split = train_dir.is_dir()
            train_images = [p for p in self.images if Path(p).is_file()
                            and (not has_split or train_dir in Path(p).parents)]
        total, short = sample_coverage(self.dataset_root, train_images, self.classes)
        if total < MIN_LABELED_FRAMES or short:
            scope = "仅关键帧" if self._train_only_keyframes else "训练集"
            lines = [f"{scope}有效标注图片 {total}/{MIN_LABELED_FRAMES} 张（实际/建议），同类多框按一张计。"]
            if short:
                items = [f"{name} {count}/{MIN_CLASS_FRAMES}" for name, count in short]
                self.log("训练样本不足的物料：" + "、".join(items))
                lines.append(f"{len(short)} 类低于建议数量，" + "、".join(items[:SAMPLE_WARNING_LIMIT]))
                if len(items) > SAMPLE_WARNING_LIMIT:
                    lines.append("完整清单见日志。")
            lines.append("点击「取消」可先补拍、补标或切换密集档。点击「确定」继续训练。")
            if not messagebox.askokcancel("训练样本不足", "\n\n".join(lines), parent=self.root,
                                          default=messagebox.CANCEL, icon=messagebox.WARNING):
                self.log("已取消训练，等待补充样本")
                return
        if self._train_only_keyframes:
            data_yaml = write_subset_data_yaml(self.dataset_root, labeled_keys, self.classes)
            self.log(f"只训练关键帧：{len(labeled_keys)}/{len(self.images)} 张"
                     + (f"（跳过未标注关键帧 {skipped} 张）" if skipped else "")
                     + "（关键帧清单 data.yaml）")
        cmd = [sys.executable, "-u", str(BACKEND),
               "--data", str(data_yaml),
               "--model", self.cfg["model"], "--epochs", str(self.cfg["epochs"]),
               "--imgsz", str(self.cfg["imgsz"]), "--batch", str(self.cfg["batch"]),
               "--device", self.cfg["device"],
               "--project", str(self.dataset_root / "runs"), "--name", "train",
               "--opset", "17"]
        self.log("启动训练：" + " ".join(cmd[2:]))
        self.train_proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            encoding="utf-8", errors="replace", creationflags=NO_WINDOW)
        self.train_stage = "训练启动中..."
        self._train_model_exported = False
        self.stage_label.configure(text=self.train_stage)
        self.progress.configure(value=0)
        self._refresh_chips()
        threading.Thread(target=self._read_train, daemon=True).start()

    def _read_train(self):
        proc = self.train_proc
        for line in proc.stdout:
            self.q.put(("train", line.rstrip("\n")))
        proc.wait()
        self.q.put(("train_exit", proc.returncode))

    def stop_train(self):
        if self.train_proc is not None:
            self.train_proc.terminate()
            self.log("已发送停止训练指令")

    def _cuda_check(self):
        try:
            p = subprocess.run([sys.executable, "-u", str(BACKEND), "--check"],
                               capture_output=True, text=True, encoding="utf-8",
                               errors="replace", creationflags=NO_WINDOW, timeout=120)
            for ln in (p.stdout or "").splitlines():
                if ln.startswith("LOG "):
                    self.q.put(("log", ln[4:]))
        except Exception as e:
            self.q.put(("log", f"CUDA 检测失败：{e}"))

    def _auto_save_train_version(self):
        """训练完成后自动把当前标注、物料清单与本次训练导出的 ONNX 固化为新版本。"""
        if self.dataset_root is None or self.project_root is None:
            return None
        try:
            if self.dirty:
                self.save_labels(silent=True)
            model = None
            if getattr(self, "_train_model_exported", False) and self.onnx_path:
                p = Path(self.onnx_path)
                if p.is_file():
                    model = str(p)
            name = time.strftime("训练模型 %Y-%m-%d %H:%M:%S")
            note = "训练完成自动保存" + ("（仅关键帧）" if getattr(
                self, "_train_only_keyframes", False) else "") + (
                f"，模型：{Path(model).name}" if model else "（本次未找到导出的模型文件）")
            vid = self.projects.create_version(self.project_root, self.images, self.classes,
                                               self.material_descs, name, note, model_file=model,
                                               metas=self.material_metas)
            if model:
                self.log(f"训练完成已自动保存版本 v{vid}（含模型 {Path(model).name}）：{name}")
            else:
                self.log(f"训练完成已自动保存版本 v{vid}（无模型文件）：{name}")
            return vid
        except Exception as e:
            self.log(f"训练完成自动保存版本失败：{e}")
            return None

    def _auto_save_batch_version(self, okc, total, cancelled=False):
        """批量标注结束后自动把当前标注固化为新版本，便于回退或对比。"""
        if okc <= 0 or self.dataset_root is None or self.project_root is None:
            return None
        try:
            if self.dirty:
                self.save_labels(silent=True)
            name = time.strftime("批量标注 %Y-%m-%d %H:%M:%S")
            note = f"批量标注自动保存：成功 {okc}/{total} 张" + ("（已中断）" if cancelled else "")
            vid = self.projects.create_version(self.project_root, self.images, self.classes,
                                               self.material_descs, name, note,
                                               metas=self.material_metas)
            self.log(f"已自动保存新版本 v{vid}：{name}（成功 {okc}/{total} 张）")
            return vid
        except Exception as e:
            self.log(f"自动保存版本失败：{e}")
            return None

    def _poll(self):
        try:
            while True:
                kind, payload = self.q.get_nowait()
                if kind == "log":
                    self.log(payload)
                elif kind == "verify":
                    if isinstance(payload, tuple) and len(payload) == 2:
                        vpath, vboxes = payload
                    else:
                        vpath, vboxes = None, payload
                    # 播放/快速切图时旧帧的推理结果晚到：不能画到当前帧上
                    if vpath is not None and not (
                            0 <= self.cur < len(self.images)
                            and str(self.images[self.cur]) == vpath):
                        # 等旧推理线程收尾后，对当前帧补一次验证，避免验证框永久缺失
                        if self.verify and self.onnx_path:
                            self.root.after(60, self._retry_verify_current)
                        continue
                    self.verify_boxes = vboxes
                    self._redraw()
                    if vboxes:
                        top = max(b[1] for b in vboxes)
                        self.log(f"验证完成：检测到 {len(vboxes)} 个目标（最高置信度 {top:.0%}）")
                    else:
                        self.log("验证完成：未检测到目标（可调低置信阈值再试）")
                elif kind == "train":
                    self._on_train_line(payload)
                elif kind == "train_exit":
                    if self.train_proc is not None:
                        self.train_proc = None
                        if payload != 0 and not self.train_stage.startswith("训练完成"):
                            self.train_stage = f"训练退出（code={payload}）"
                        self.stage_label.configure(text=self.train_stage)
                        self._refresh_chips()
                elif kind == "vext":
                    idx, total, saved = payload
                    if self._vext is not None:
                        total_txt = f" / {total}" if total > 0 else ""
                        self._vext["msg"].configure(
                            text=f"已读取 {idx}{total_txt} 帧，已抽取 {saved} 帧")
                        if total > 0:
                            self._vext["bar"].configure(value=min(100.0, idx * 100.0 / total))
                elif kind == "vext_done":
                    saved, dest, err, cancelled, desc, nkeys = payload
                    dlg = self._vext["dlg"] if self._vext is not None else None
                    proj = self._vext.get("project", "") if self._vext is not None else ""
                    video_src = self._vext.get("video", "") if self._vext is not None else ""
                    self._vext = None
                    if dlg is not None:
                        try:
                            dlg.destroy()
                        except Exception:
                            pass
                    if err:
                        self.log(f"视频抽帧失败：{err}")
                        messagebox.showerror("视频抽帧失败", err, parent=self.root)
                    elif saved == 0:
                        if cancelled:
                            self.log("已取消视频抽帧")
                        else:
                            self.log("视频抽帧未得到任何帧")
                            messagebox.showwarning("视频抽帧", "没有读取到任何帧。", parent=self.root)
                    else:
                        extra = "（中途取消，保留已抽取部分）" if cancelled else ""
                        pre = f"；自动关键帧 {nkeys} 个（AI 只识别关键帧，其余本地跟踪补框）" if nkeys else ""
                        self.log(f"视频抽帧完成：{saved} 帧（{desc}）→ {dest}{extra}{pre}")
                        pj = Path(proj) if proj else None
                        if pj is not None and pj.is_dir():
                            self._record_import("video", video_src, dest, saved, pj)
                            self.load_directory(pj)
                            self._select_first_image(Path(dest))
                        else:
                            self.load_directory(Path(dest))
                elif kind == "ai_one":
                    p, boxes, err, dt = payload
                    self._ai_busy = False
                    self._ai_mode = ""
                    self._set_ai_ui()
                    if err:
                        self.log(f"AI 标注失败（耗时 {dt:.1f} 秒）：" + err)
                        messagebox.showerror("AI 标注失败", err, parent=self.root)
                    elif not (0 <= self.cur < len(self.images) and self.images[self.cur] == p):
                        self.log("AI 标注完成，但当前已切换图片，结果未应用")
                    elif self.boxes and not messagebox.askyesno(
                            "覆盖确认",
                            f"当前图已有 {len(self.boxes)} 个标注框，是否用 AI 结果"
                            f"（{len(boxes)} 个框）替换？", parent=self.root):
                        self.log("已取消应用 AI 标注结果")
                    else:
                        self._push_undo()  # AI 覆盖前留快照，Ctrl+Z 可还原
                        boxes, added = self._apply_ai_boxes(boxes)
                        if added:
                            self.log("AI 自动新增物料：" + "、".join(added))
                        self.boxes = boxes
                        self.dirty = True
                        self.save_labels(silent=True)
                        self._redraw()
                        self._refresh_counts()
                        self._refresh_classes()
                        self._refresh_list()
                        self._refresh_status()
                        tail = "" if boxes else "（未识别到目标）"
                        dt_tag = "直接采用盘点结果" if dt < 0 else f"耗时 {dt:.1f} 秒"
                        self.log(f"AI 标注完成：{p.name} → {len(boxes)} 个框{tail}"
                                 f"（{dt_tag}）")
                elif kind == "ai_log":
                    self.log(payload)
                elif kind == "ai_save":
                    p, boxes, dt = payload
                    boxes, added = self._apply_ai_boxes(boxes)
                    if added:
                        self.log("AI 自动新增物料：" + "、".join(added))
                    lp = self._label_path(p)
                    write_label_file(lp, boxes)
                    self._set_label_cache(p, boxes)
                    # 实时同步界面：物料框数、图片列表标注标记、未标注计数、状态栏
                    for b in boxes:
                        ci = b[0]
                        if 0 <= ci < len(self.counts):
                            self.counts[ci] += 1
                    if boxes and self.unlabeled > 0:
                        self.unlabeled -= 1
                    self._batch_done_n += 1
                    self._refresh_classes()
                    # 幻灯片：哪张完成就切到哪张展示（排队匀速播放 + 扫描入场动画）
                    self._queue_slide(p, boxes)
                    self._refresh_status()
                    dt_tag = "直接采用盘点结果" if dt < 0 else f"{dt:.1f} 秒"
                    self.log(f"AI 标注 {p.name} → {len(boxes)} 个框（{dt_tag}）")
                elif kind == "ai_v2_result":
                    res, targets, elapsed = payload
                    written = self._apply_v2_batch_result(res, targets, elapsed)
                    self.q.put(("ai_batch_done", (written, len(targets), False, elapsed)))
                elif kind == "ai_batch_done":
                    okc, total, cancelled, total_time = payload
                    self._ai_busy = False
                    self._ai_mode = ""
                    self._set_ai_ui()
                    self._refresh_counts()
                    self._refresh_classes()
                    self._refresh_list()
                    self._refresh_status()
                    tail = "（已中断）" if cancelled else ""
                    avg = (total_time / okc) if okc else 0.0
                    self.log(f"AI 批量标注结束：成功 {okc}/{total} 张{tail}，"
                             f"总耗时 {total_time:.1f} 秒，平均 {avg:.1f} 秒/张")
                    self._auto_save_batch_version(okc, total, cancelled)
                elif kind == "ai_manifest":
                    self.ai_manifest = payload
                    self._refresh_manifest_label()
                    # 盘点结果已写入物料库：以盘点返回的完整清单为准同步物料栏（替换时旧污染类名一起清掉）
                    if payload and payload.get("names"):
                        descs = payload.get("desc") or {}
                        metas = payload.get("meta") or {}
                        new_names = [n for n in payload["names"] if n]
                        changed = (new_names != self.classes)
                        self.classes = list(new_names)
                        self.material_descs = {
                            n: (descs.get(n, self.material_descs.get(n, "")) or "")
                            for n in new_names}
                        self.material_metas = {}
                        for n in new_names:
                            nm = metas.get(n) or self.material_metas.get(n) or {}
                            if nm:
                                self.material_metas[n] = dict(nm)
                        self.sel_class = 0 if new_names else -1
                        self._refresh_counts()
                        self._refresh_classes()
                        self._refresh_status()
                        self._refresh_list()
                        if changed:
                            if self.dataset_root is not None:
                                try:
                                    self.save_classes(silent=True)
                                except OSError:
                                    pass
                            self.log(f"物料清单已同步为盘点结果：共 {len(new_names)} 个物料")
                    if payload and payload.get("v2"):
                        self._persist_v2_result(payload)
                    if self._ai_mode == "manifest":
                        self._ai_busy = False
                        self._ai_mode = ""
                        self._set_ai_ui()
        except queue.Empty:
            pass
        # 自动保存：改完即落盘（拖动/闭合线进行中不存，松手后下一轮轮询即保存）
        if self.dirty and self.cur >= 0 and self.drag is None and not self.poly:
            self.save_labels(silent=True)
        self.root.after(100, self._poll)

    def _on_train_line(self, ln):
        if ln.startswith("EPOCH "):
            cur, total = ln.split()[1:3]
            self.progress.configure(value=int(cur) * 100.0 / max(1, int(total)))
            self.train_stage = f"训练中：epoch {cur}/{total}"
            self.stage_label.configure(text=self.train_stage)
        elif ln.startswith("VAL "):
            m50, m5095 = ln.split()[1:3]
            self.log(f"验证 mAP50={m50} mAP50-95={m5095}")
        elif ln.startswith("BEST "):
            self.log("最佳权重：" + ln[5:])
        elif ln.startswith("EXPORT "):
            self.onnx_path = ln[7:]
            self._train_model_exported = True
            self._vmodel.clear()
            self._refresh_verify_bar()
            self.log("已导出 ONNX：" + self.onnx_path)
        elif ln.startswith("DONE"):
            self.train_proc = None
            self.progress.configure(value=100)
            self.train_stage = "训练完成，可切到验证效果查看"
            self.stage_label.configure(text=self.train_stage)
            self.log("训练完成")
            self._auto_save_train_version()
            self._refresh_chips()
        elif ln.startswith("FAIL "):
            self.train_stage = "训练失败：" + ln[5:]
            self.stage_label.configure(text=self.train_stage)
            self.log(self.train_stage)
        elif ln.startswith("LOG "):
            self.log(ln[4:])
        elif ln.strip():
            self.log(ln)

    def _on_close(self):
        if self.dirty and self.cur >= 0:
            try:
                self.save_labels(silent=True)  # 关窗前兜底保存未落盘的标注
            except Exception:
                pass
        if self.train_proc is not None:
            self.train_proc.terminate()
        try:
            self.db.close()
        except Exception:
            pass
        self.root.destroy()
