"""图像缓存、成员裁剪、最佳视角挑选与切图存档。"""

from __future__ import annotations

import hashlib
import math
import shutil

from PIL import Image
from pathlib import Path
from ..llm import _ahash, _crop_rect, _crop_sharpness, _hash_dist, _padded_rect
from ..paths import safe_dir_name

from .prompts import MAX_VIEWS

_IMG_CACHE_CAP = 64


def _open_image(path, cache=None):
    """开图并转 RGB；带一个有界缓存（cache 为 dict 时复用，超过上限清最旧）。"""
    key = str(path)
    if cache is not None and key in cache:
        return cache[key]
    try:
        # with 上下文确保读完即关文件句柄（缓存只持有像素数据，不占文件，避免 Windows 删图被锁）
        with Image.open(path) as src:
            im = src.convert("RGB")
    except Exception:
        return None
    if cache is not None:
        if len(cache) >= _IMG_CACHE_CAP:
            cache.clear()
        cache[key] = im
    return im


def _member_crop(frames, m, img_cache=None, crop_root=None):
    """取成员框裁剪：优先复用框框环节存档的裁剪图（crop_root 下 m["crop"]），
    存档缺失时回退整帧现裁。返回 PIL 图或 None。"""
    cp = m.get("crop")
    if cp and crop_root is not None:
        try:
            fp = Path(crop_root) / cp
            if fp.exists():
                with Image.open(fp) as im:
                    return im.convert("RGB")
        except Exception:
            pass
    im = _open_image(frames[m["fi"]], img_cache)
    if im is None:
        return None
    return _crop_rect(im, _padded_rect(m["box"], 0.05))


def select_views(frames, tr, max_views=MAX_VIEWS, img_cache=None, crop_root=None):
    """挑 1~3 张最佳视角（清晰度 × 尺度；去近似重复）。返回 [{fi,box,crop}]。"""
    cands = []
    for m in tr["members"]:
        try:
            crop = _member_crop(frames, m, img_cache, crop_root)
            if crop is None or crop.width < 8 or crop.height < 8:
                continue
            sharp = _crop_sharpness(crop)
            score = sharp * math.sqrt(min(crop.size))
            cands.append((score, m, _ahash(crop)))
        except Exception:
            continue
    cands.sort(key=lambda x: x[0], reverse=True)
    picked = []
    picked_hash = []
    for score, m, h in cands:
        if len(picked) >= max_views:
            break
        if any(m["fi"] == p["fi"] for p in picked):
            continue
        if any(_hash_dist(h, ph) < 3 for ph in picked_hash):
            continue
        picked.append({"fi": m["fi"], "box": list(m["box"]), "crop": m.get("crop")})
        picked_hash.append(h)
    return picked


def _view_images(frames, specs, img_cache=None, crop_root=None):
    out = []
    for sp in specs:
        try:
            crop = _member_crop(frames, sp, img_cache, crop_root)
            if crop is None:
                continue
            crop = crop.copy()
            if min(crop.size) < 320:
                s = min(4.0, 320.0 / max(1, min(crop.size)))
                crop = crop.resize((max(1, int(round(crop.width * s))),
                                    max(1, int(round(crop.height * s)))), Image.LANCZOS)
            out.append(crop)
        except Exception:
            continue
    return out


def _save_frame_crops(frame_path, rel_name, dets, project_root, img_cache=None):
    """按源图版本和框坐标存档，避免重检后相同序号复用另一件物料的旧图。
    相对路径写回 det["crop"]，供后续轨迹/描述/定类直接复用，避免反复开整帧重裁。
    已存在的存档跳过（缓存复用/重跑幂等）；存档失败不阻断，下游回退现裁。"""
    if not dets or project_root is None:
        return
    crop_dir = Path(project_root) / "crops"
    try:
        stat = Path(frame_path).stat()
        crop_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return
    source = (str(rel_name), stat.st_size, stat.st_mtime_ns)
    im = None
    for d in dets:
        key = hashlib.sha1(repr((source, tuple(d["box"]))).encode("utf-8")).hexdigest()
        cp = crop_dir / ("d_%s.jpg" % key)
        d["crop"] = "crops/" + cp.name
        if cp.exists():
            continue
        try:
            if im is None:
                im = _open_image(frame_path, img_cache)
            if im is None:
                continue
            _crop_rect(im, _padded_rect(d["box"], 0.05)).save(cp, quality=88)
        except Exception:
            continue


def archive_manual_crops(project_root, img_path, entries):
    """手工补框保存时切图存档：crops/manual_<图名>_<序号>.jpg；该类缺参考图时补 material_refs。

    entries=[(类名, [x,y,w,h])…]（归一化框）。不覆盖已有参考图（自动选图更可信）。
    返回 (切图数, 补参考图数)。
    """
    if project_root is None or not entries:
        return 0, 0
    root = Path(project_root)
    crop_dir = root / "crops"
    ref_dir = root / "material_refs"
    crop_dir.mkdir(parents=True, exist_ok=True)
    ref_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(img_path).stem
    n_crop = n_ref = 0
    with Image.open(img_path) as src:
        im = src.convert("RGB")
        for i, (name, box) in enumerate(entries):
            if not name:
                continue
            try:
                cp = crop_dir / ("manual_%s_%d.jpg" % (stem, i))
                _crop_rect(im, _padded_rect(box, 0.05)).save(cp, quality=88)
                n_crop += 1
                dst = ref_dir / (safe_dir_name(name) + ".jpg")
                if not dst.exists():
                    shutil.copyfile(cp, dst)
                    n_ref += 1
            except Exception:
                continue
    return n_crop, n_ref


CROP_MIN_SIDE = 320
LABEL_CROP_MIN_SIDE = 512   # 标签/手性类裁剪分辨率下限：小字标识需更高分辨率


def _prep_llm_crop(im, min_side=CROP_MIN_SIDE):
    crop = im.copy()
    if min(crop.size) < min_side:
        cap = 8.0 if min_side > CROP_MIN_SIDE else 4.0
        s = min(cap, float(min_side) / max(1, min(crop.size)))
        crop = crop.resize((max(1, int(round(crop.width * s))),
                            max(1, int(round(crop.height * s)))), Image.LANCZOS)
    return crop


def _obs_crop_im(obs, img_cache=None, project_root=None):
    cp = obs.get("crop")
    if cp and project_root is not None:
        try:
            im = _open_image(Path(project_root) / str(cp), img_cache)
            if im is not None:
                return im
        except Exception:
            pass
    fp = obs.get("frame_path")
    if fp is not None:
        im = _open_image(fp, img_cache)
        if im is not None:
            try:
                return _crop_rect(im, _padded_rect(obs["box"], 0.05))
            except Exception:
                return None
    return None
