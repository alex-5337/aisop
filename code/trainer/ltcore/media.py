"""媒体与数据集文件层：图片扫描、YOLO 标注读写、classes/data.yaml、图片导入复制、视频抽帧信息、物料清单导入导出。"""
import csv
import ctypes
import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from .config import IMG_EXTS
from .paths import unique_dir

PROJECT_SUBDIRS = ("images/video", "images/photo", "labels/video", "labels/photo", "runs")


# ---- 项目内图片/标注文件 ----
def scan_project_images(d):
    """扫描标准化项目 images/video 与 images/photo 下全部图片（按路径排序）。"""
    d = Path(d)
    out = []
    for sub in ("video", "photo"):
        base = d / "images" / sub
        if base.is_dir():
            out.extend(sorted(p for p in base.rglob("*")
                              if p.is_file() and p.suffix.lower() in IMG_EXTS))
    return out


def scan_flat_images(d):
    """扫描单目录下的图片（旧式目录，不带来源结构）。"""
    d = Path(d)
    return sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)


def img_display_name(p, project_root=None):
    """界面显示名：项目内显示相对 images/ 的路径，旧式目录只显示文件名。"""
    if project_root is not None:
        try:
            return Path(p).relative_to(Path(project_root) / "images").as_posix()
        except ValueError:
            pass
    return Path(p).name


def label_path(img):
    """图片 → 对应 YOLO 标注文件路径（images/ 镜像到 labels/）。"""
    img = Path(img)
    s = str(img)
    for sep, rep in (("\\images\\", "\\labels\\"), ("/images/", "/labels/")):
        if sep in s:
            return Path(s.replace(sep, rep, 1)).with_suffix(".txt")
    return img.parent / "labels" / (img.stem + ".txt")


def root_of(img):
    """由图片路径回溯数据集根目录（跳过 train/val/images 层级）。"""
    r = Path(img).parent
    while r.name in ("train", "val", "images") and r.parent != r:
        r = r.parent
    return r


def labeled(img):
    """该图片是否已有非空标注文件。"""
    lp = label_path(img)
    try:
        return lp.exists() and lp.stat().st_size > 0
    except OSError:
        return False


def label_text(boxes):
    """内部框为左上角归一化坐标 [cls, x, y, w, h]；落盘时必须转成 YOLO 标准中心点
    [cls, cx, cy, w, h]，否则 Ultralytics 会把左上角当中心，训练/推理框整体偏左上。"""
    lines = []
    for b in boxes:
        x, y, w, h = float(b[1]), float(b[2]), float(b[3]), float(b[4])
        cx, cy = x + w / 2.0, y + h / 2.0
        lines.append(f"{b[0]} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
    return "".join(lines)


def read_label_file(path):
    """读取磁盘 YOLO 标注（中心点 cx,cy,w,h）→ 内部左上角坐标 [[cls, x, y, w, h], …]；
    文件不存在返回空表。"""
    path = Path(path)
    boxes = []
    if path.exists():
        for ln in path.read_text("utf-8").splitlines():
            f = ln.split()
            if len(f) >= 5:
                cx, cy, w, h = (float(f[1]), float(f[2]), float(f[3]), float(f[4]))
                boxes.append([int(float(f[0])), cx - w / 2.0, cy - h / 2.0, w, h])
    return boxes


def migrate_legacy_label_text(text):
    """旧版落盘格式修正：旧版误把内部左上角 x,y 直接写进 YOLO 文件（被当成中心点），
    这里把每个框的左上角 x,y 加上半个宽高，转成标准 YOLO 中心点文本。"""
    out = []
    for ln in text.splitlines():
        f = ln.split()
        if len(f) < 5:
            continue
        c = int(float(f[0]))
        x, y, w, h = (float(f[1]), float(f[2]), float(f[3]), float(f[4]))
        out.append(f"{c} {x + w / 2.0:.6f} {y + h / 2.0:.6f} {w:.6f} {h:.6f}\n")
    return "".join(out)


def write_label_file(path, boxes):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(label_text(boxes), "utf-8")


def read_classes(dataset_root):
    cf = Path(dataset_root) / "classes.txt"
    if not cf.exists():
        return []
    return [ln.strip() for ln in cf.read_text("utf-8").splitlines() if ln.strip()]


def write_classes(dataset_root, classes):
    (Path(dataset_root) / "classes.txt").write_text(
        "".join(c + "\n" for c in classes), "utf-8")


def write_data_yaml(dataset_root, image_dir, classes):
    """写 ultralytics 训练用 data.yaml：train/val 指向 images，自动匹配 labels。"""
    root = Path(dataset_root)
    train = root / "images" / "train"
    rel = lambda p: str(Path(p).relative_to(root)).replace("\\", "/")
    train_rel = rel(train) if train.is_dir() else rel(Path(image_dir))
    val = root / "images" / "val"
    val_rel = rel(val) if val.is_dir() else train_rel
    lines = [f"path: {str(root).replace(chr(92), '/')}",
             f"train: {train_rel}", f"val: {val_rel}", "names:"]
    lines += [f"  {i}: {c}" for i, c in enumerate(classes)]
    (root / "data.yaml").write_text("\n".join(lines) + "\n", "utf-8")


def write_portable_data_yaml(root, classes):
    """导出用可移植 data.yaml：相对路径（path: .），第三方解压即可训练。"""
    lines = ["path: .", "train: images", "val: images", "names:"]
    lines += [f"  {i}: {c}" for i, c in enumerate(classes)]
    (Path(root) / "data.yaml").write_text("\n".join(lines) + "\n", "utf-8")


def rewrite_data_yaml_path(d):
    """项目目录移动/改名后，同步 data.yaml 中的绝对路径。"""
    dy = Path(d) / "data.yaml"
    if not dy.exists():
        return
    lines = dy.read_text("utf-8").splitlines()
    lines = [f"path: {str(d).replace(chr(92), '/')}"
             if ln.startswith("path:") else ln for ln in lines]
    dy.write_text("\n".join(lines) + "\n", "utf-8")


# ---- 图片导入（冲突策略由调用方决定） ----
@dataclass
class ImportResult:
    added: list = field(default_factory=list)  # 导入后的目标路径
    overwritten: int = 0
    skipped: int = 0
    cancelled: bool = False


def copy_photos_with_policy(files, photo_dir, ask_conflict):
    """把图片复制进项目 images/photo。

    重名时调用 ask_conflict(文件名) -> (action, apply_all)，action 为
    overwrite / skip / rename / cancel；apply_all 为 True 时后续重名沿用同一动作。
    覆盖会删除旧图片的标注，避免旧框套新图。"""
    photo_dir = Path(photo_dir)
    photo_dir.mkdir(parents=True, exist_ok=True)
    result = ImportResult()
    choice = None  # 勾选“应用到所有”后缓存的动作
    for f in files:
        src = Path(f)
        if not src.is_file() or src.suffix.lower() not in IMG_EXTS:
            result.skipped += 1
            continue
        dst = photo_dir / src.name
        if dst.exists():
            if choice is None:
                act, apply_all = ask_conflict(src.name)
                if act == "cancel":
                    result.cancelled = True
                    break
                if apply_all:
                    choice = act
            else:
                act = choice
            if act == "skip":
                result.skipped += 1
                continue
            if act == "rename":
                i = 2
                while dst.exists():
                    dst = photo_dir / f"{src.stem}_{i}{src.suffix}"
                    i += 1
            else:  # overwrite
                lp = label_path(dst)
                if lp.exists():
                    try:
                        lp.unlink()
                    except OSError:
                        pass
                result.overwritten += 1
        try:
            shutil.copy2(src, dst)
        except OSError:
            result.skipped += 1
            continue
        result.added.append(dst)
    return result


# ---- 视频 ----
def win_short_path(p):
    """Windows 下取 8.3 短路径，规避 OpenCV VideoCapture 对中文路径支持不佳的问题。"""
    if os.name != "nt":
        return str(p)
    try:
        buf = ctypes.create_unicode_buffer(1024)
        n = ctypes.windll.kernel32.GetShortPathNameW(str(p), buf, 1024)
        return buf.value if 0 < n < 1024 else str(p)
    except Exception:
        return str(p)


def probe_video(path):
    import cv2
    cap = cv2.VideoCapture(win_short_path(path))
    try:
        if not cap.isOpened():
            return None
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        return {"fps": fps, "total": total, "w": w, "h": h}
    finally:
        cap.release()


def smart_extract_frames(video, dest, thr=None, cancel=None, on_progress=None):
    """变化驱动智能抽帧：两遍扫描。

    第一遍只算灰度指标（不存图），用稳定态优先选帧逻辑确定“每个稳定状态
    最清晰的一帧”（不设数量上限）；第二遍只把选中帧写盘。静止重复帧与
    运动残影帧都被跳过。返回 (保存帧数, 稳定状态数)。
    on_progress(0~1 进度, 已保存数) 可选回调。"""
    import cv2
    import numpy as np

    from .keyframes import select_indices_from_metrics
    cap = cv2.VideoCapture(win_short_path(video))
    if not cap.isOpened():
        raise RuntimeError("无法打开视频文件")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    try:
        gs = []
        idx = 0
        while True:
            if cancel is not None and cancel.is_set():
                break
            ok, fr = cap.read()
            if not ok:
                break
            g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            gs.append(cv2.resize(g, (320, 180)).astype(np.float32))
            idx += 1
            if on_progress is not None and idx % 30 == 0:
                on_progress(0.5 * idx / max(1, total), 0)
        if not gs:
            return 0, 0
        frac = [0.0] + [float(np.mean(np.abs(gs[i] - gs[i - 1]) > 40))
                        for i in range(1, len(gs))]
        sharp = [cv2.Laplacian(g.astype(np.uint8), cv2.CV_64F).var() for g in gs]
        picked = set(select_indices_from_metrics(frac, sharp, thr=thr, max_keys=None))
        # 第二遍：只写选中帧
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        saved = 0
        idx = 0
        while True:
            if cancel is not None and cancel.is_set():
                break
            ok, fr = cap.read()
            if not ok:
                break
            if idx in picked:
                ok_enc, buf = cv2.imencode(
                    ".jpg", fr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                if ok_enc:
                    saved += 1
                    (dest / f"{saved:05d}.jpg").write_bytes(buf.tobytes())
            idx += 1
            if on_progress is not None and idx % 30 == 0:
                on_progress(0.5 + 0.5 * idx / max(1, total), saved)
        return saved, len(picked)
    finally:
        cap.release()


def video_frames_dir(video_path, project_root):
    """抽帧输出目录：固定标准化到 <项目>/images/video/<视频名>，重名自动加序号。"""
    parent = Path(project_root) / "images" / "video"
    return unique_dir(parent, Path(video_path).stem)


# ---- 物料清单导入 / 导出模板（含本体元数据） ----
MATERIAL_HEADERS = {"物料名称", "物料", "名称", "类别", "class", "name", "material", "label"}
MATERIAL_TEMPLATE_NAME = "物料清单模板.xlsx"
# 物料本体元数据的本质属性列：导出中文表头，导入兼容中英文列名
ONTOLOGY_COLUMNS = (("kind", "品类"), ("material", "材质"), ("form", "形态"),
                    ("structure", "结构"), ("function", "用途"))
_ONTOLOGY_HEADER_LABELS = dict(ONTOLOGY_COLUMNS)


def _clean_material(v):
    s = str(v if v is not None else "").strip().strip('"\'').strip()
    return s


def _match_ontology_field(header):
    """把表头单元格识别为本体元数据字段（中英文均可）；不识别返回空串。"""
    h = _clean_material(header).lower()
    if not h:
        return ""
    for key, zh in ONTOLOGY_COLUMNS:
        if h in (zh, key) or zh in h or key in h:
            return key
    return ""


def _is_desc_header(header):
    h = _clean_material(header).lower()
    return bool(h) and ("说明" in h or "描述" in h or "备注" in h
                        or h in ("desc", "description", "note"))


def _dedupe_material_entries(entries):
    """去重保序：同名物料保留首次出现的位置；说明取第一个非空值，
    本体元数据按字段补齐缺失项（后出现的非空字段覆盖空字段）。"""
    out, index = [], {}
    for ent in entries:
        name = ent[0] if len(ent) > 0 else ""
        descr = ent[1] if len(ent) > 1 else ""
        meta = ent[2] if len(ent) > 2 else {}
        n = _clean_material(name)
        d = _clean_material(descr)
        m = {str(k).strip(): _clean_material(v) for k, v in (meta or {}).items()
             if str(k).strip() and _clean_material(v)}
        if not n:
            continue
        if n in index:
            item = out[index[n]]
            if d and not item[1]:
                item[1] = d
            for k, v in m.items():
                if v and not item[2].get(k):
                    item[2][k] = v
        else:
            index[n] = len(out)
            out.append([n, d, m])
    return [(n, d, m) for n, d, m in out]


def _read_sheet_rows(rows):
    """从二维行（xlsx/csv）解析 [(名称, 说明, 元数据dict)]，兼容新旧两列格式。"""
    out = []
    header_checked = False
    col_desc = 1
    onto_cols = {}
    for row in rows:
        if not row:
            continue
        cells = list(row)
        first = _clean_material(cells[0] if len(cells) > 0 else "")
        if not first:
            continue
        if not header_checked:
            header_checked = True
            if first.lower() in MATERIAL_HEADERS:
                # 表头行：按列名定位本体属性列与说明列
                col_desc = None
                for i, h in enumerate(cells):
                    fld = _match_ontology_field(h)
                    if fld:
                        onto_cols.setdefault(fld, i)
                    elif _is_desc_header(h):
                        col_desc = i
                if col_desc is None:
                    col_desc = 1 if len(cells) > 1 else None
                continue
        desc = ""
        if col_desc is not None and len(cells) > col_desc:
            desc = cells[col_desc]
        meta = {}
        for fld, idx in onto_cols.items():
            if idx < len(cells):
                v = _clean_material(cells[idx])
                if v:
                    meta[fld] = v
        out.append((first, desc, meta))
    return out


def read_material_entries(path):
    """从物料清单文件读取 [(物料名, 说明, 本体元数据dict)]（去重、保序）。

    支持：.xlsx/.xlsm、.csv（按表头识别：物料名称 + 品类/材质/形态/结构/用途 + 说明；
    兼容旧版两列“物料名称+说明”）、.txt（每行一个）、
    .json（数组，或含 classes/names/materials 字段的对象；对象可取 name/class、说明字段
    及本体元数据字段 kind/material/form/structure/function，或嵌套 meta 对象）。
    首行若是表头（物料名称/名称/name 等）自动识别。"""
    path = Path(path)
    suffix = path.suffix.lower()
    entries = []
    if suffix in (".xlsx", ".xlsm"):
        import openpyxl
        wb = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
        try:
            entries = _read_sheet_rows(wb.active.iter_rows(values_only=True))
        finally:
            wb.close()
    elif suffix == ".csv":
        text = None
        for enc in ("utf-8-sig", "gbk", "utf-8"):
            try:
                text = path.read_text(enc)
                break
            except UnicodeDecodeError:
                continue
        if text is None:
            raise ValueError("无法识别 CSV 编码")
        entries = _read_sheet_rows(csv.reader(text.splitlines()))
    elif suffix == ".json":
        data = json.loads(path.read_text("utf-8"))
        if isinstance(data, dict):
            items = None
            for k in ("classes", "names", "materials", "items"):
                if isinstance(data.get(k), list):
                    items = data[k]
                    break
            data = items if items is not None else []
        if isinstance(data, list):
            for it in data:
                if isinstance(it, str):
                    entries.append((it, "", {}))
                elif isinstance(it, dict):
                    name = it.get("name", it.get("class", it.get("物料名称", "")))
                    desc = it.get("desc", it.get("description",
                                                  it.get("说明", it.get("描述", ""))))
                    nested = it.get("meta") if isinstance(it.get("meta"), dict) else {}
                    meta = {}
                    for key, zh in ONTOLOGY_COLUMNS:
                        v = _clean_material(it.get(key, it.get(zh, nested.get(key, ""))))
                        if v:
                            meta[key] = v
                    entries.append((name, desc, meta))
    else:  # .txt 等纯文本，每行一个物料名
        text = None
        for enc in ("utf-8-sig", "gbk", "utf-8"):
            try:
                text = path.read_text(enc)
                break
            except UnicodeDecodeError:
                continue
        if text is None:
            raise ValueError("无法识别文本编码")
        for ln in text.splitlines():
            s = ln.strip()
            if not s or s.startswith("#"):
                continue
            if s.lower() in MATERIAL_HEADERS:
                continue
            entries.append((s, "", {}))
    return _dedupe_material_entries(entries)


def read_material_list(path):
    """读取物料名列表（去重保序），说明与元数据忽略。"""
    return [ent[0] for ent in read_material_entries(path)]


def write_material_template(path, classes=None, descs=None, metas=None):
    """导出物料清单模板（xlsx；无 openpyxl 时回退 CSV）。

    主表列：物料名称 + 本体本质属性（品类/材质/形态/结构/用途）+ 说明（可选）。
    若提供 classes 则预填现有物料、说明与本体元数据，可作为清单备份或在此增改后重新导入。
    另附“填写说明”工作表。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    classes = [c for c in (classes or []) if str(c).strip()]
    descs = descs or {}
    metas = metas or {}
    headers = ["物料名称"] + [zh for _, zh in ONTOLOGY_COLUMNS] + ["说明（可选）"]
    suffix = path.suffix.lower()

    def _row(name):
        meta = metas.get(name) or {}
        return ([name] + [str(meta.get(k, "") or "") for k, _ in ONTOLOGY_COLUMNS]
                + [descs.get(name, "") or ""])

    if suffix != ".csv":
        try:
            import openpyxl
            from openpyxl.styles import Alignment, Font, PatternFill
            from openpyxl.utils import get_column_letter
            wb = openpyxl.Workbook()
            ws = wb.active
            ws.title = "物料清单"
            ws.append(headers)
            head_fill = PatternFill("solid", fgColor="D9EAD3")
            for col in range(1, len(headers) + 1):
                cell = ws.cell(row=1, column=col)
                cell.font = Font(bold=True)
                cell.fill = head_fill
                cell.alignment = Alignment(horizontal="center")
            for name in classes:
                ws.append(_row(name))
            widths = [26, 10, 12, 12, 16, 12, 40]
            for i, w in enumerate(widths[:len(headers)], start=1):
                ws.column_dimensions[get_column_letter(i)].width = w
            ws.freeze_panes = "A2"
            guide = wb.create_sheet("填写说明")
            guide.append(["使用说明"])
            guide["A1"].font = Font(bold=True)
            for ln in ("1. A 列「物料名称」必填（每行一个）；首行表头请保留，第一列为空的行会被忽略。",
                       "2. B~F 列为物料本体元数据（本质属性，跨照片稳定，用于区分物料与命名）：",
                       "   品类（最上位类别词，如 盒/袋/板/杆/支架/标签）；材质（如 纸质/塑料/金属/泡沫）；",
                       "   形态（如 方形/长条形/圆形/片状/袋状）；结构（如 带盖/带孔/折叠/捆扎，可空）；",
                       "   用途（如 包装/承载/分隔/固定/标识，可空）。",
                       "3. 元数据不要填颜色、大小、方位、动作、数量等随照片变化的偶然属性；",
                       "4. G 列「说明（可选）」为辅助描述；",
                       "5. 若模板已预填现有物料，可直接增改后保存；回到训练器点「导入清单」选择该文件，",
                       "   同名物料不会重复添加，仅用非空字段更新说明与元数据；",
                       "6. 也支持导入 .csv（同样表头）/ .txt（每行一个名称）/ .json；",
                       "   旧版仅“物料名称+说明”两列的清单仍可直接导入。"):
                guide.append([ln])
            guide.column_dimensions["A"].width = 96
            wb.save(str(path))
            return path
        except ImportError:
            if suffix == ".xlsx":
                path = path.with_suffix(".csv")
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(headers)
        for name in classes:
            w.writerow(_row(name))
    return path
