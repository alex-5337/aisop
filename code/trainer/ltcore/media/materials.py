"""物料清单模板与条目读取。"""

import csv
import json

from pathlib import Path

MATERIAL_HEADERS = {"物料名称", "物料", "名称", "类别", "class", "name", "material", "label"}


MATERIAL_TEMPLATE_NAME = "物料清单模板.xlsx"


ONTOLOGY_COLUMNS = (("kind", "品类"), ("material", "材质"), ("form", "形态"),
                    ("structure", "结构"), ("function", "用途"))
KIND_LEVEL_HEADERS = (("major", "大类"), ("mid", "中类"), ("minor", "小类"))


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
    """从二维行（xlsx/csv）解析 [(物料, 说明, 元数据dict)]。

    支持四级表头（物料名称/物料 + 大类 + 中类 + 小类 + 材质/形态/结构/用途 + 说明）
    及旧版（物料名称 + 品类 + …）；大类/中类/小类合并为 kind="大类-中类-小类"。
    """
    out = []
    header_checked = False
    name_col = 0
    col_desc = 1
    onto_cols = {}
    level_cols = {}
    for row in rows:
        if not row:
            continue
        cells = list(row)
        if not header_checked:
            header_checked = True
            headers = [_clean_material(c) for c in cells]
            low = [h.lower() for h in headers]
            name_idx = next((i for i, h in enumerate(low) if h in MATERIAL_HEADERS), None)
            if name_idx is not None:
                name_col = name_idx
                col_desc = None
                for i, h in enumerate(headers):
                    lh = h.lower()
                    if lh in ("大类", "中类", "小类"):
                        level_cols[lh] = i
                        continue
                    fld = _match_ontology_field(h)
                    if fld:
                        onto_cols.setdefault(fld, i)
                    elif _is_desc_header(h):
                        col_desc = i
                if col_desc is None:
                    col_desc = name_col + 1 if len(cells) > name_col + 1 else None
                continue
        name = _clean_material(cells[name_col] if name_col < len(cells) else "")
        if not name:
            continue
        desc = ""
        if col_desc is not None and col_desc < len(cells):
            desc = cells[col_desc]
        meta = {}
        for fld, idx in onto_cols.items():
            if idx < len(cells):
                v = _clean_material(cells[idx])
                if v:
                    meta[fld] = v
        if level_cols:
            parts = []
            for _k, zh in KIND_LEVEL_HEADERS:
                idx = level_cols.get(zh)
                v = _clean_material(cells[idx]) if idx is not None and idx < len(cells) else ""
                if v:
                    parts.append(v)
            if parts:
                meta["kind"] = "-".join(parts)
        out.append((name, desc, meta))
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
                    if not meta.get("kind"):
                        parts = [_clean_material(it.get(zh, nested.get(k, "")))
                                 for k, zh in KIND_LEVEL_HEADERS]
                        if any(parts):
                            meta["kind"] = "-".join(p for p in parts if p)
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

    主表列按四级命名：物料名称 + 大类/中类/小类（合称品类）+ 材质/形态/结构/用途 + 说明。
    若提供 classes 则预填现有物料、说明与本体元数据，可作为清单备份或导出表。
    另附“填写说明”工作表。"""
    from ltcore.config import split_kind_path
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    classes = [c for c in (classes or []) if str(c).strip()]
    descs = descs or {}
    metas = metas or {}
    other_cols = [(k, zh) for k, zh in ONTOLOGY_COLUMNS if k != "kind"]
    headers = (["物料名称"] + [zh for _, zh in KIND_LEVEL_HEADERS]
               + [zh for _, zh in other_cols] + ["说明（可选）"])
    suffix = path.suffix.lower()

    def _row(name):
        meta = metas.get(name) or {}
        parts = split_kind_path(meta.get("kind", ""))
        if len(parts) == 1:
            levels = ["", "", parts[0]]
        else:
            levels = (parts + ["", "", ""])[:3]
        return ([name] + levels
                + [str(meta.get(k, "") or "") for k, _ in other_cols]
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
            widths = [26, 14, 14, 14, 14, 14, 18, 14, 40]
            for i, w in enumerate(widths[:len(headers)], start=1):
                ws.column_dimensions[get_column_letter(i)].width = w
            ws.freeze_panes = "A2"
            guide = wb.create_sheet("填写说明")
            guide.append(["使用说明"])
            guide["A1"].font = Font(bold=True)
            for ln in ("1. A 列「物料名称」必填（每行一个），叶级目标称物料、不要称为类；"
                       "首行表头请保留。",
                       "2. 四级命名：大类-中类-小类-物料；B~D 列分别填大类、中类、小类（三段合称品类，"
                       "各 2~4 字，可只填小类兼容旧词）。",
                       "3. 其余列为本体元数据：材质（大类|具体材质）、形态、结构、用途（可空）。",
                       "4. 元数据不要填颜色、大小、方位、动作、数量等随照片变化的偶然属性；",
                       "5. 最后一列「说明（可选）」为辅助描述；",
                       "6. 若模板已预填现有物料，可直接增改后保存；回到训练器点「导入清单」选择该文件，",
                       "   同名物料不会重复添加，仅用非空字段更新说明与元数据；",
                       "7. 兼容旧版表头（物料名称 + 品类 + 材质… / 仅物料名称+说明），"
                       "也支持 .csv / .txt / .json 导入。"):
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
