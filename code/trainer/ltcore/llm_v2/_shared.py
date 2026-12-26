"""跨阶段共用的类条目工具：命名匹配、代表框与样例图挑选、中位框与去重追加。"""
from __future__ import annotations

import math
import re

import numpy as np

from ..config import is_invalid_kind
from .geometry import _area
from .kindmerge import _hash_dist_safe
from .postprocess import canonical_class_name, is_compound_class_name

MAX_MERGE_IMAGES = 16


def _obs_sig_part(o):
    """观测框的确定性签名片段：属性 + 框 + 感知哈希 + 实例归属（外观向量由方向数决定，单独入签）。"""
    h = o.get("hash")
    if h is not None:
        try:
            h = int.from_bytes(np.packbits(np.asarray(h, dtype=bool)).tobytes(), "big")
        except Exception:
            h = str(h)
    return [o.get("id"), o.get("meta"),
            [round(float(v), 4) for v in (o.get("box") or [])], h, o.get("inst_id")]


def _match_class_name(raw, kind, auto_add, existing_names):
    raw = str(raw or "").strip()
    if not raw:
        return ""
    if not auto_add and existing_names:
        if raw in existing_names:
            return raw
        canon = canonical_class_name(raw)
        for x in existing_names:
            if x == canon or canonical_class_name(x) == canon:
                return x
        return ""
    canon = canonical_class_name(raw)
    if not canon or len(canon) < 2 or len(canon) > 12:
        return ""
    if is_invalid_kind(canon) or is_compound_class_name(canon):
        return ""
    return canon


def _median_box(boxes):
    boxes = [b for b in (boxes or []) if isinstance(b, (list, tuple)) and len(b) >= 4]
    if not boxes:
        return [0.0, 0.0, 0.0, 0.0]
    out = []
    for j in range(4):
        vals = sorted(float(b[j]) for b in boxes)
        out.append(vals[len(vals) // 2])
    return out


def _rep_obs_of(entry, obs_by_id):
    objs = [obs_by_id[i] for i in (entry.get("members") or []) if i in obs_by_id]
    if not objs:
        return None
    return max(objs, key=lambda o: (
        str(o.get("confidence") or "high").lower() == "high",
        float(o.get("sharp") or 0.0), _area(o["box"])))


def _pick_best_obs(members, obs_by_id, limit=6):
    """从轨迹成员中挑质量最佳的 limit 张裁剪：清晰、框大小/宽高比接近中位、不贴边，
    优先不同帧。用于轨迹命名，避免模糊/边角视图带偏命名。"""
    objs = [obs_by_id[i] for i in (members or []) if i in obs_by_id]
    if not objs:
        return []
    def _b(o):
        b = o.get("box") or [0.0, 0.0, 0.0, 0.0]
        try:
            x, y, w, h = [float(v) for v in b[:4]]
        except Exception:
            return 0.5, 0.5, 0.1, 0.1
        return x, y, w, h
    areas = sorted(max(1e-6, _b(o)[2] * _b(o)[3]) for o in objs)
    aspects = sorted(max(1e-6, _b(o)[2] / max(_b(o)[3], 1e-6)) for o in objs)
    med_a = areas[len(areas) // 2]
    med_r = aspects[len(aspects) // 2]
    max_sharp = max(float(o.get("sharp") or 0.0) for o in objs)
    scored = []
    for o in objs:
        x, y, w, h = _b(o)
        sharp = max(0.0, float(o.get("sharp") or 0.0))
        sharp_n = (min(1.0, math.log1p(sharp) / math.log1p(2000.0))
                   if max_sharp > 0 else 0.0)
        area_sim = math.exp(-abs(math.log(max(1e-6, w * h) / med_a)))
        aspect_sim = math.exp(-abs(math.log(max(1e-6, w / max(h, 1e-6)) / med_r)))
        edge = (x <= 0.002 or y <= 0.002
                or x + w >= 0.998 or y + h >= 0.998)
        tiny = w * h < 0.002
        conf = 0.35 if str(o.get("confidence") or "high").lower() == "high" else 0.0
        score = (1.2 * sharp_n + 0.8 * area_sim + 0.5 * aspect_sim + conf
                 + (0.3 if not edge else -0.5) - (0.5 if tiny else 0.0))
        scored.append((score, o))
    scored.sort(key=lambda t: t[0], reverse=True)
    limit = max(1, int(limit))
    out, frames = [], set()
    for _s, o in scored:
        if o.get("frame") in frames:
            continue
        frames.add(o.get("frame"))
        out.append(o)
        if len(out) >= limit:
            return out
    for _s, o in scored:
        if o not in out:
            out.append(o)
            if len(out) >= limit:
                break
    return out


def _pick_diverse_obs(members, obs_by_id, limit=3, rep=None):
    """从一组框里选最多 limit 张样例：先在清晰视图里挑视觉差异最大者（优先不同帧）。

    模糊/失焦视图不参与挑选，除非整条轨迹都模糊，避免标签字母被模糊帧带偏。
    """
    objs = [obs_by_id[i] for i in (members or []) if i in obs_by_id]
    if not objs:
        return []
    max_sharp = max(float(o.get("sharp") or 0.0) for o in objs)
    if max_sharp > 0:
        floor = max(8.0, max_sharp * 0.35)
        pool = [o for o in objs if float(o.get("sharp") or 0.0) >= floor]
        if len(pool) < min(2, len(objs)):
            pool = sorted(objs, key=lambda o: float(o.get("sharp") or 0.0),
                          reverse=True)[:min(2, len(objs))]
    else:
        pool = list(objs)
    pool_ids = {o.get("id") for o in pool}
    if rep is None or rep.get("id") not in obs_by_id or rep.get("id") not in pool_ids:
        rep = _rep_obs_of({"members": [o["id"] for o in pool]}, obs_by_id)
    if rep is None:
        rep = pool[0]
    picked = [rep]
    used = {rep.get("id")}
    ordered = sorted(pool, key=lambda o: (str(o.get("frame")), str(o.get("id"))))
    limit = max(1, int(limit))
    while len(picked) < limit:
        best = None
        best_score = None
        for o in ordered:
            if o.get("id") in used:
                continue
            dmin = 999
            for p in picked:
                d = _hash_dist_safe(o.get("hash"), p.get("hash"))
                if d < dmin:
                    dmin = d
            new_frame = 1 if all(o.get("frame") != p.get("frame") for p in picked) else 0
            score = (dmin, new_frame, float(o.get("sharp") or 0.0))
            if best_score is None or score > best_score:
                best_score = score
                best = o
        if best is None:
            break
        picked.append(best)
        used.add(best.get("id"))
    return picked


def _entry_samples(entry, obs_by_id, limit=3):
    rep = _rep_obs_of(entry, obs_by_id)
    return _pick_diverse_obs(entry.get("members") or [], obs_by_id, limit, rep=rep)


def _image_range_label(start, count):
    if count <= 1:
        return "第%d张" % start
    return "第%d~%d张" % (start, start + count - 1)


_KEY_LABEL_SHIZI_RE = re.compile(r"([A-Za-z0-9]+)标识")
_KEY_LABEL_BIAO_RE = re.compile(r"([A-Za-z0-9]+)标(?![签字识牌记志准])")


def _class_name_key(name):
    """归并用的类名归一键：在规范名基础上抹平写法差异（V标/V标签、带X标识/X标识、型）。"""
    s = canonical_class_name(name).replace("型", "")
    s = _KEY_LABEL_SHIZI_RE.sub(r"\1标签", s)
    s = _KEY_LABEL_BIAO_RE.sub(r"\1标签", s)
    if s.startswith("带") and len(s) >= 3:
        s = s[1:]
    return s


def _append_unique(dst, items):
    for x in items:
        x = str(x or "").strip()
        if x and x not in dst:
            dst.append(x)


class _Cancelled(Exception):
    pass


class _NeverCancel:
    def is_set(self):
        return False
