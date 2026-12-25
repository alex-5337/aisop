"""AI 基准盘点：基准清单加载/落库、锚点帧采样、「自动新增物料」开关与盘点调度。"""

import json
import threading
import tkinter as tk
from ltcore.llm import build_manifest, prompt_signature
from ltcore.llm_v2 import pipeline_signature_v2
from pathlib import Path

from .. import theme


def _aggregate_manifest_tracks(tracks):
    """兼容旧 v2 状态：把同一最终类别的多条轨迹合并展示为一条，待复核无类轨迹保持独立。"""
    out, by_class = [], {}
    for tr in tracks or []:
        if not isinstance(tr, dict):
            continue
        cls = tr.get("class")
        if not cls:
            out.append(tr)
            continue
        cur = by_class.get(cls)
        if cur is None:
            cur = {
                "track_id": tr.get("track_id"), "class": cls,
                "members": list(tr.get("members") or []),
                "views": list(tr.get("views") or []),
                "review": list(tr.get("review") or []),
                "links": list(tr.get("links") or []),
            }
            by_class[cls] = cur
            out.append(cur)
            continue
        cur["members"].extend(tr.get("members") or [])
        seen_frames = {v.get("frame") for v in cur["views"] if isinstance(v, dict)}
        for v in tr.get("views") or []:
            if len(cur["views"]) >= 3:
                break
            if isinstance(v, dict) and v.get("frame") not in seen_frames:
                cur["views"].append(v)
                seen_frames.add(v.get("frame"))
        for r in tr.get("review") or []:
            if r not in cur["review"]:
                cur["review"].append(r)
    for tr in out:
        if tr.get("class"):
            tr["members"].sort(key=lambda m: (str(m.get("frame") or ""),
                                              list(m.get("box") or [0])[0]))
    return out


class AiManifestMixin:
    """AI 基准盘点：基准清单加载/落库、锚点帧采样、「自动新增物料」开关与盘点调度。"""

    def _project_id(self):
        """基准清单归属的项目 UUID；旧式散目录不持久化清单（仅内存）。"""
        return Path(self.project_root).name if self.project_root is not None else None

    def _load_manifest(self):
        self.ai_manifest = None
        pid = self._project_id()
        if pid:
            data = self.project_store.manifest_get(pid)
            if data and data.get("names"):
                try:
                    raw_v2 = self.project_store.get_app_state(f"v2_state_{pid}")
                    if raw_v2:
                        saved_v2 = json.loads(raw_v2)
                        v2_names = list(saved_v2.get("names") or []) if isinstance(saved_v2, dict) else []
                        man_names = list(data.get("names") or [])
                        # 拖拽调整物料顺序只改清单顺序，不应让 v2 状态失效；按集合比较是否仍是同一批物料
                        if (isinstance(saved_v2, dict) and saved_v2.get("v2")
                                and len(v2_names) == len(man_names)
                                and set(v2_names) == set(man_names)):
                            for k in ("frames", "tracks", "dictionary", "review", "stats",
                                      "refs", "track_group_v"):
                                if k in saved_v2:
                                    data[k] = saved_v2.get(k)
                            data["tracks"] = _aggregate_manifest_tracks(data.get("tracks"))
                            data["v2"] = True
                            self.ai_manifest = data
                            self._refresh_manifest_label()
                            return
                except Exception:
                    pass
                # 旧版：附上同版本盘点生成的逐帧标注框（边认边标）；版本/关键帧对不上则丢弃
                try:
                    raw = self.project_store.get_app_state(f"auto_labels_{pid}")
                    if raw:
                        saved = json.loads(raw)
                        if (saved.get("sig") == prompt_signature(self.llm_cfg)
                                and saved.get("keyframes") == list(data.get("keyframes", []))):
                            data["frames"] = saved.get("frames") or {}
                            data["refill"] = saved.get("refill") or []
                except Exception:
                    pass
                self.ai_manifest = data
        self._refresh_manifest_label()

    def _refresh_manifest_label(self):
        if not hasattr(self, "ai_manifest_label"):
            return
        if self.ai_manifest:
            n = len(self.ai_manifest.get("names", []))
            if self.ai_manifest.get("v2"):
                self.ai_manifest_label.configure(text=f"词典: {n} 类", fg=theme.GREEN)
            else:
                self.ai_manifest_label.configure(text=f"基准: {n} 类物料", fg=theme.GREEN)
        else:
            self.ai_manifest_label.configure(text="基准: 未建立", fg=theme.DIM)
        if hasattr(self, "ai_tracks_btn"):
            nt = len((self.ai_manifest or {}).get("tracks") or []) if self.ai_manifest else 0
            self.ai_tracks_btn.configure(text=f"轨迹 {nt}",
                                         state="normal" if nt else "disabled")

    def _persist_v2_result(self, res):
        """把 v2 结果落库：物料清单/别名 + v2_state JSON（含 track/词典/待复核）。"""
        pid = self._project_id()
        if not pid:
            return
        try:
            self.project_store.manifest_save(pid, {
                "names": list(res.get("names") or []),
                "desc": res.get("desc") or {},
                "meta": res.get("meta") or {},
                "aliases": res.get("aliases") or {},
                "keyframes": [],
            }, replace=True)
            self.project_store.set_app_state(f"v2_state_{pid}",
                                               json.dumps(res, ensure_ascii=False))
            try:
                self.project_store.set_app_state(f"v2_sig_{pid}", pipeline_signature_v2(self.llm_cfg))
            except Exception:
                pass
        except Exception as e:
            self.log(f"保存 v2 标注状态失败：{e}")

    def _project_keyframes(self, thr=None):
        """当前参与 AI 盘点的帧：独立图片全部参与；视频帧按「AI 看图间隔」自动取锚点帧，
        其余帧由本地跟踪补齐（不再有手动星标/智能关键帧）。"""
        return self._sample_ai_anchors(list(self.images))

    def _sample_ai_anchors(self, keys):
        """视频帧多时只让 AI 每隔 anchor_sec 秒（默认 0.25 秒）看 1 个锚点帧，其余帧由本地 ViT 跟踪补齐
        （token 只按锚点花，标注仍覆盖每一帧）；图片或少量帧保持全部参与。"""
        if not keys:
            return keys
        try:
            sec = float(self.llm_cfg.get("anchor_sec", 0.25) or 0.25)
        except Exception:
            sec = 0.25
        sec = max(0.05, min(10.0, sec))
        groups = {}
        for k in keys:
            groups.setdefault(str(Path(k).parent), []).append(k)
        picked = set()
        for parent, grp in groups.items():
            grp = sorted(grp)
            norm = parent.replace("\\", "/") + "/"
            if "/images/video/" not in norm or len(grp) <= 60:
                picked.update(grp)
                continue
            try:
                fps = float(self.project_store.get_app_state(
                    f"video_fps_{Path(parent).name}") or 0)
            except Exception:
                fps = 0.0
            stride = max(1, int(round((fps if fps > 0 else 25.0) * sec)))
            anchors = grp[::stride]
            if anchors and anchors[-1] != grp[-1]:
                anchors.append(grp[-1])
            picked.update(anchors)
        return [k for k in keys if k in picked]

    def _build_manifest_worker(self):
        """阶段A：关键帧盘点生成场景基准清单（核心逻辑在 ltcore.llm，本方法只负责落库与日志转发）。"""
        thr = self.llm_cfg.get("keyframe_thr")
        manifest = build_manifest(
            self.llm_cfg, self.images, self.project_root, thr=thr,
            display_name=lambda k: self._img_display_name(k),
            on_log=lambda m: self.q.put(("ai_log", m)),
            keyframes=self._project_keyframes(thr),
            cache=self.project_store)
        pid = self._project_id()
        if pid:
            sig = prompt_signature(self.llm_cfg)
            sig_key = f"manifest_sig_{pid}"
            try:
                old_sig = self.project_store.get_app_state(sig_key)
                had_manifest = self.project_store.manifest_get(pid) is not None
            except Exception:
                old_sig, had_manifest = None, False
            # 盘点/归并提示词升级或基准版本变化：旧基准已不可信，整体替换旧物料清单
            replace = bool(had_manifest and old_sig != sig)
            if replace:
                self.q.put(("ai_log", "盘点提示词/基准版本已更新：用新盘点结果整体替换旧物料清单"))
            self.project_store.manifest_save(pid, manifest, replace=replace)
            try:
                self.project_store.set_app_state(sig_key, sig)
            except Exception:
                pass
            frames = manifest.get("frames") or {}
            try:
                self.project_store.set_app_state(
                    f"auto_labels_{pid}",
                    json.dumps({"sig": sig, "keyframes": manifest.get("keyframes") or [],
                                "frames": frames,
                                "refill": manifest.get("refill") or []}, ensure_ascii=False))
            except Exception:
                pass
            merged = self.project_store.manifest_get(pid)
            if merged:
                merged["frames"] = frames
                merged["refill"] = manifest.get("refill") or []
                return merged
        return manifest

    def _sync_auto_add_chk(self):
        """刷新「自动新增物料」开关按钮的文字与配色。"""
        btn = getattr(self, "ai_auto_add_chk", None)
        var = getattr(self, "ai_auto_add_var", None)
        if btn is None or var is None:
            return
        on = bool(var.get())
        try:
            btn.configure(text="● 已开启" if on else "○ 已关闭",
                          bg=theme.GREEN_DIM if on else theme.FIELD,
                          fg=theme.GREEN if on else theme.DIM,
                          activebackground=theme.GREEN_DIM if on else theme.FIELD)
        except tk.TclError:
            pass

    def _toggle_auto_add(self):
        """点击开关：翻转状态并保存（任务进行中不允许切换）。"""
        if self._ai_busy:
            self.log("AI 任务进行中，稍后再切换「自动新增物料」")
            return
        self.ai_auto_add_var.set(not bool(self.ai_auto_add_var.get()))
        self._sync_auto_add_chk()
        self._on_auto_add_toggled()

    def _on_auto_add_toggled(self):
        enabled = bool(self.ai_auto_add_var.get())
        if self._ai_busy:
            self.ai_auto_add_var.set(not enabled)
            self._sync_auto_add_chk()
            self.log("AI 任务进行中，稍后再切换「自动新增物料」")
            return
        try:
            self.llm_store.set_auto_add(enabled)
            self.llm_cfg["auto_add"] = enabled
        except Exception as e:
            self.log(f"保存「自动新增物料」开关失败：{e}")
        self._sync_auto_add_chk()
        if enabled:
            if self.ai_flow_v2:
                self.log("自动新增物料：开（下次 AI 标注按新流程建立/扩展词典）")
                if not self.images:
                    self.log("尚未导入图片：导入后执行 AI 标注会建立词典")
                elif not self.llm_cfg.get("api_key"):
                    self.log("尚未配置 API Key：请先在「接口设置」中填写")
                self._set_ai_ui()
                return
            self.log("自动新增物料：开（盘点识别物料，可新增类别；视频按「AI 看图间隔」取锚点帧，其余帧本地跟踪补全）")
            if not self.images:
                self.log("尚未导入图片：导入后执行 AI 标注时会自动盘点识别物料")
            elif not self.llm_cfg.get("api_key"):
                self.log("尚未配置 API Key：请先在「接口设置」中填写，配置后再勾选或执行 AI 标注")
            else:
                self.log("勾选即刷新基准：开始盘点识别物料…")
                if self._start_manifest_build():
                    return  # _start_manifest_build 内已刷新按钮状态
        else:
            self.log("自动新增物料：关（按现有词典/物料清单标注，不新增类别）")
        self._set_ai_ui()

    def _start_manifest_build(self):
        """盘点识别物料：由「自动新增物料」开关勾选时触发，或标注前基准缺失/过期时自动调用。"""
        if self._ai_busy or not self.images:
            return False
        if not self.llm_cfg.get("api_key"):
            self.log("尚未配置 API Key，无法盘点识别物料")
            return False
        self._ai_busy = True
        self._ai_mode = "manifest"
        self._set_ai_ui()

        def worker():
            try:
                man = self._build_manifest_worker()
                self.q.put(("ai_manifest", man))
            except Exception as e:
                self.q.put(("ai_log", "基准建立失败：" + str(e)))
                self.q.put(("ai_manifest", None))

        threading.Thread(target=worker, daemon=True).start()
        return True

    def _manifest_stale(self, manifest):
        """基准是否缺失或已过期（盘点/归并提示词版本变化，或当前关键帧集合与基准记录不一致）。"""
        if not self.images:
            return False
        if not manifest or not manifest.get("names"):
            return True
        if manifest.get("v2"):
            return False
        if not isinstance(manifest.get("frames"), dict):
            return True  # 旧版基准没有逐帧标注结果，重算一次（命中缓存时很快）
        pid = self._project_id()
        if pid:
            try:
                sig_now = prompt_signature(self.llm_cfg)
                if self.project_store.get_app_state(f"manifest_sig_{pid}") != sig_now:
                    return True
            except Exception:
                pass
        try:
            thr = self.llm_cfg.get("keyframe_thr")
            keys = self._project_keyframes(thr)
            now = [self._img_display_name(k) for k in keys]
        except Exception:
            return False
        return now != list(manifest.get("keyframes", []))
