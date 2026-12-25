"""跨阶段共用的类条目工具：命名匹配、代表框与样例图挑选、中位框与去重追加。"""
from __future__ import annotations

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


def _pick_diverse_obs(members, obs_by_id, limit=3, rep=None):
    """从一组框里选最多 limit 张视觉差异最大的样例（代表图 + 最远哈希，优先不同帧）。"""
    objs = [obs_by_id[i] for i in (members or []) if i in obs_by_id]
    if not objs:
        return []
    if rep is None or rep.get("id") not in obs_by_id:
        rep = _rep_obs_of({"members": list(members or [])}, obs_by_id)
    if rep is None:
        rep = objs[0]
    picked = [rep]
    used = {rep.get("id")}
    ordered = sorted(objs, key=lambda o: (str(o.get("frame")), str(o.get("id"))))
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
            score = (dmin, new_frame)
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
