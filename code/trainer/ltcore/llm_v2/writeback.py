"""归并回写阶段的框级过滤：低支持度类的多物体合并大框丢弃。"""
from __future__ import annotations

from collections import defaultdict

from .geometry import _area, _contain

MULTI_OBJ_MIN_AREA = 0.06


def _drop_multi_object_boxes(entries, obs_by_id):
    """低支持度类的超大框若内含 ≥2 个不同类的独立框，判为多物体合并框丢弃。"""
    total_frames = len({o.get("frame") for o in obs_by_id.values() if o.get("frame")})
    support = {e["name"]: len(e.get("members") or []) for e in entries}
    max_stable = max(30, int(0.2 * total_frames))
    by_frame = defaultdict(list)
    for e in entries:
        for oid in e.get("members") or []:
            o = obs_by_id.get(oid)
            if o is not None and o.get("box"):
                by_frame[o.get("frame")].append((oid, e["name"], o["box"]))
    dropped = set()
    for items in by_frame.values():
        for oid, cls, box in items:
            if _area(box) < MULTI_OBJ_MIN_AREA:
                continue
            if support.get(cls, 0) > max_stable:
                continue
            inside = set()
            for oid2, cls2, box2 in items:
                if cls2 == cls or oid2 == oid:
                    continue
                if _area(box2) > 0.6 * _area(box):
                    continue
                if _contain(box, box2) >= 0.6:
                    inside.add(cls2)
                    if len(inside) >= 2:
                        break
            if len(inside) >= 2:
                dropped.add(oid)
    return dropped
