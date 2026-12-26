"""物料清单模板与条目读取。"""

import csv
import json

from pathlib import Path
from ..config import single_kind

MATERIAL_HEADERS = {"物料名称", "物料", "名称", "类别", "class", "name", "material", "label"}


MATERIAL_TEMPLATE_NAME = "物料清单模板.xlsx"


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
        if "kind" in m:
            kind = single_kind(m.pop("kind"))
            if kind:
                m["kind"] = kind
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

    优先使用品类列，兼容旧模板的小类列。大类和中类不参与归类。
    """
    out = []
    header_checked = False
    name_col = 0
    col_desc = 1
    onto_cols = {}
    minor_col = None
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
                    if lh in ("小类", "minor"):
                        minor_col = i
                        continue
                    fld = _match_ontology_field(h)
                    if fld:
                        onto_cols.setdefault(fld, i)
                    elif _is_desc_header(h):
                        col_desc = i
                if col_desc is None and len(cells) == 2 and not onto_cols and minor_col is None:
                    if name_col == 0 and low[1] not in ("大类", "中类"):
                        col_desc = 1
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
        if not meta.get("kind") and minor_col is not None and minor_col < len(cells):
            meta["kind"] = _clean_material(cells[minor_col])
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
                    name = it.get("name", it.get("class", it.get("物料名称", it.get("物料", ""))))
                    desc = it.get("desc", it.get("description",
                                                  it.get("说明", it.get("描述", ""))))
                    nested = it.get("meta") if isinstance(it.get("meta"), dict) else {}
                    meta = {}
                    for key, zh in ONTOLOGY_COLUMNS:
                        v = _clean_material(it.get(key, it.get(zh, nested.get(key, nested.get(zh, "")))))
                        if v:
                            meta[key] = v
                    if not meta.get("kind"):
                        meta["kind"] = (it.get("小类") or it.get("minor")
                                        or nested.get("小类") or nested.get("minor") or "")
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

    主表只设一个品类列，物料名称不拼接品类。
    若提供 classes 则预填现有物料、说明与本体元数据，可作为清单备份或导出表。
    另附“填写说明”工作表。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    classes = [c for c in (classes or []) if str(c).strip()]
    descs = descs or {}
    metas = metas or {}
    other_cols = [(k, zh) for k, zh in ONTOLOGY_COLUMNS if k != "kind"]
    headers = (["物料名称", "品类"]
               + [zh for _, zh in other_cols] + ["说明（可选）"])
    suffix = path.suffix.lower()

    def _row(name):
        meta = metas.get(name) or {}
        return ([name, single_kind(meta.get("kind"))]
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
            widths = [26, 18, 18, 18, 28, 22, 40]
            for i, w in enumerate(widths[:len(headers)], start=1):
                ws.column_dimensions[get_column_letter(i)].width = w
            ws.freeze_panes = "A2"
            guide = wb.create_sheet("填写说明")
            guide.append(["使用说明"])
            guide["A1"].font = Font(bold=True)
            for ln in ("1. 保留首行表头。A 列填物料名称，每行一个，如「深沟球轴承」。",
                       "2. B 列只填一个品类，如「轴承」。新品类用 2~8 位中文、字母或数字。",
                       "3. C 至 F 列可填写材质、形态、结构和用途。G 列可补充说明。",
                       "4. 物料属性不填颜色、方位、动作、数量等随照片变化的信息。",
                       "5. 在训练器点击「导入清单」。同名物料只更新非空的说明与属性。",
                       "6. 兼容旧表，缺少品类时读取小类。也支持 CSV、TXT 和 JSON。"):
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
