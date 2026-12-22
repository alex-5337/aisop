"""盘点结果归并：名称规范化、冲突判定与同框去重。"""

import difflib
import re
import time

from ..config import CONSOLIDATE_PROMPT, ONTOLOGY_FIELDS, SYSTEM_PROMPT, normalize_track_cfg

from .locate import _norm_label_text
from .parsing import _name_label_tokens, extract_json, normalize_name
from .transport import llm_chat

_SYMBOL_WORDS = ("叉号", "对勾", "箭头", "星形", "菱形", "三角形", "波浪", "十字", "圆形")


def _label_token(text):
    """把标签内容转成可放进规范名的区分词（V→V标、LL→LL标、叉号→叉号标）；无法表达返回空。"""
    t = re.sub(r"\s+", "", str(text or ""))
    if not t:
        return ""
    if re.fullmatch(r"[A-Za-z0-9]{1,4}", t):
        return t.upper() + "标"
    if "图案" in t:
        return "图案标"
    for w in _SYMBOL_WORDS:
        if w in t:
            return w + "标"
    if re.fullmatch(r"[\u4e00-\u9fff]{1,2}", t):
        return t + "标"
    return ""


def _compose_name(base, label_text):
    """规范名 = 标签区分词 + 精看基础名；超过 10 字时依次去掉材质长词、结构修饰，最后保留品类尾部。"""
    base = re.sub(r"\s+", "", str(base or ""))
    tok = _label_token(label_text)
    if not tok or tok in base:
        return base
    if len(tok) + len(base) <= 10:
        return tok + base
    b = base
    for mat in ("牛皮纸", "瓦楞纸板", "瓦楞纸", "牛皮", "塑料", "金属"):
        if mat in b and len(tok) + len(b) - len(mat) <= 10:
            return tok + b.replace(mat, "")
    for pre in ("双道胶带", "十字胶带", "井字胶带", "井字形胶带", "井字形", "十字形",
                "横向胶带", "竖向胶带", "多道胶带", "露瓦楞边", "扁平"):
        if pre in b and len(tok) + len(b) - len(pre) <= 10:
            return tok + b.replace(pre, "")
    tail = b[-5:] if len(tok) + 5 <= 10 else b[-4:]
    return tok + tail


def merge_inventories(inventories):
    """以物料最全的一帧为基准，其余帧只补充“真正新出现”的类别，避免同义重复。
    inventories 每项为 (names, desc, meta)；返回同样三元组。"""
    names, desc, meta = [], {}, {}
    if not inventories:
        return names, desc, meta
    base_n, base_d, base_m = max(inventories, key=lambda t: len(t[0]))
    names, desc, meta = list(base_n), dict(base_d), dict(base_m or {})
    for inv in inventories:
        nk, dk = inv[0], inv[1]
        mk = inv[2] if len(inv) > 2 else {}
        for n in nk:
            if normalize_name(n, names) is None:
                names.append(n)
                desc[n] = dk.get(n, "")
                if mk.get(n):
                    meta[n] = mk[n]
    return names, desc, meta


_SHAPE_GROUPS = {
    "方": ("方", "扁"),
    "小长方": ("小长方", "小号长方"),
    "大长方": ("大长方", "大号长方"),
    "长条": ("长条", "细长", "条形", "条状", "长形"),
    "软皱": ("软皱", "揉皱", "软质", "皱褶"),
    "瓦楞": ("瓦楞",),
    "圆": ("圆", "柱", "卷", "球"),
    "袋": ("袋",),
    "盒": ("盒",),
    "箱": ("箱",),
    "板": ("板", "片", "隔挡", "格挡"),
    "杆": ("杆", "管", "棒", "轴"),
    "架": ("架", "钩"),
    "线": ("线", "缆"),
}


_KIND_FAMILY_RULES = (
    ("线缆", ("线缆", "线材", "电缆", "导线", "连接线", "数据线", "线束", "电源线")),
    ("标签", ("标签", "贴纸", "标牌", "标识", "铭牌")),
    ("显示器", ("显示器", "显示屏", "屏幕", "显示设备", "液晶屏")),
    ("工具", ("工具", "刀")),
    ("支架", ("支架", "架", "钩")),
    ("筒卷", ("卷筒", "卷", "筒")),
    ("管", ("管",)),
    ("箱", ("箱",)),
    ("盒", ("盒",)),
    ("袋", ("袋",)),
    ("包", ("包", "包裹")),
    ("板", ("板", "片", "隔层", "内衬")),
    ("杆", ("杆", "棒", "轴", "棍")),
    ("块", ("块",)),
    ("纸", ("纸", "卡纸")),
)


def _shape_tokens(name):
    """名称里的形状/结构特征标签，用于阻止归并把不同形状的物料混为一类。
    先剥离“纸板箱/木板盒/塑料盒”里的材质词（板是材质不是形状），避免误判形状冲突；
    “小长方形/大长方形”单独成词（同时保留“长条”），避免大小不同的长方形被当成同一形状。"""
    t = re.sub(r"(?:瓦楞)?(?:纸板|木板|塑料|金属)(?=箱|盒|袋|包)", "", name or "")
    t = t.replace("平板", "").replace("面板", "")  # “平板显示器/面板”里的板不是形状特征
    t = t.replace("小长方形", "小长方").replace("大长方形", "大长方").replace("长方形", "长条")
    tokens = {k for k, kws in _SHAPE_GROUPS.items() if any(w in t for w in kws)}
    if tokens & {"小长方", "大长方"}:
        tokens.add("长条")
    return tokens


def _norm_attr(v):
    return re.sub(r"\s+", "", str(v or "")).strip()


_MATERIAL_FAMILIES = (
    ("纸", ("纸",)),
    ("塑", ("塑料", "塑胶", "pvc", "亚克力", "树脂", "泡沫", "海绵", "尼龙", "橡胶", "硅胶")),
    ("金属", ("金属", "铁", "钢", "铝", "铜", "合金", "镀锌", "不锈钢")),
    ("木", ("木", "密度板", "胶合板")),
    ("玻璃", ("玻璃",)),
    ("布", ("布", "织物", "棉", "麻", "帆布", "无纺布")),
    ("陶瓷", ("陶瓷", "瓷")),
    ("皮革", ("皮革", "皮")),
)


def _material_family(v):
    s = _norm_attr(v).lower()
    if not s:
        return ""
    for fam, kws in _MATERIAL_FAMILIES:
        if any(k in s for k in kws):
            return fam
    return ""


_LABEL_CUES = ("标签", "贴纸", "标牌", "标识", "铭牌", "二维码", "条码")


_LABEL_CONTENT_GROUPS = (
    ("叉号", ("叉号", "叉形", "叉", "×", "✗", "✘", "x符号", "x形")),
    ("对勾", ("对勾", "勾号", "√", "✓")),
    ("箭头", ("箭头", "指向")),
    ("文字", ("文字", "文本", "字母", "汉字", "手写", "代号")),
    ("数字", ("数字", "编号", "序号")),
    ("条码", ("条码", "条形码", "barcode")),
    ("二维码", ("二维码", "qr")),
    ("图案", ("图案", "logo", "图标", "图形", "图片")),
    ("符号", ("符号",)),
    ("空白", ("空白", "无内容")),
)


def _is_label_like(name, attrs):
    s = ((name or "") + " " + str((attrs or {}).get("kind", "")) + " "
         + str((attrs or {}).get("function", ""))).lower()
    return any(w in s for w in _LABEL_CUES)


def _label_content_tokens(name, attrs):
    """提取标识载体的内容类型标签（文字/数字/条码/二维码/图案/符号/空白）。"""
    s = ((name or "") + " " + str((attrs or {}).get("structure", ""))).lower()
    return {label for label, kws in _LABEL_CONTENT_GROUPS if any(k in s for k in kws)}


def _form_tokens(v):
    """形态细节的基础形状标签：取括号前的核心词，并剔除“长宽比”等比例词干扰。"""
    s = re.split(r"[（(]", str(v or ""))[0]
    s = re.sub(r"长宽比|高宽比|长宽|厚薄|轮廓|边角|扁平|细长", "", s)
    return _shape_tokens(s)


_RATIO_RE = re.compile(r"(\d+(?:\.\d+)?)\s*[:：]\s*(\d+(?:\.\d+)?)")


def _aspect_ratios(attrs):
    """从形态/结构细节中提取长宽比（如“长宽比约 2:1”→ 2.0），用于区分比例明显不同的相近物料。"""
    s = " ".join(str((attrs or {}).get(k, "") or "") for k in ("form", "structure"))
    out = []
    for a, b in _RATIO_RE.findall(s):
        try:
            va, vb = float(a), float(b)
            if va > 0 and vb > 0:
                out.append(va / vb)
        except ValueError:
            pass
    return out


def _shape_sig(name):
    """名称里的“主形状”签名（方/小长方/大长方/长方/圆），只用于阻止形状明显不同的物料合并。
    像“瓦楞”“线”“板”等次要特征不参与冲突判定，避免互相抵消导致方形和长方形混并。"""
    return _shape_tokens(name) & {"方", "小长方", "大长方", "长条", "圆"}


def _kind_family(name, attrs):
    """品类族：先按名称里的具体品类词判定，再看 kind 属性，容忍各帧 kind 用词不一致。
    “显示器线缆”按名称含“线缆”归到线缆而不是显示器；“带线黑框显示器”归显示器。"""
    n = (name or "").lower()
    k = str((attrs or {}).get("kind", "") or "").lower()
    for src in (n, k):
        if not src:
            continue
        for fam, kws in _KIND_FAMILY_RULES:
            if any(w in src for w in kws):
                return fam
    return ""


def _material_family_soft(v):
    """容错版材质大类：描述里同时含多种材质/不确定（桌面边框+玻璃屏幕、塑料或金属、疑似…）
    时不判为明确材质，避免把同一件物品的不同描述误判成材质冲突。"""
    s = str(v or "").strip().lower()
    if not s:
        return ""
    if any(w in s for w in ("或", "/", "、", "边框", "屏幕", "玻璃", "疑似", "未知")):
        return ""
    return _material_family(s)


def _attrs_conflict(m1, m2, meta):
    """本体论本质属性冲突判定（只认稳定物理/功能属性，避免描述噪声误杀合并）：
    - 材质大类明显不同（纸/塑/金属/木/布/玻璃…）→ 冲突；
    - 品类族明显不同（箱/盒/袋/包/板/杆/管/卷筒/标签/显示器/线缆/支架…）→ 冲突；
    - 标识载体（标签/贴纸/标牌等）：承载内容类型不同 → 冲突（不合并）。"""
    a = (meta or {}).get(m1) or {}
    b = (meta or {}).get(m2) or {}
    fa, fb = _material_family_soft(a.get("material")), _material_family_soft(b.get("material"))
    if fa and fb and fa != fb:
        return True
    ka, kb = _kind_family(m1, a), _kind_family(m2, b)
    if ka and kb and ka != kb:
        return True
    if _is_label_like(m1, a) and _is_label_like(m2, b):
        ca = _label_content_tokens(m1, a)
        cb = _label_content_tokens(m2, b)
        if ca and cb and not (ca & cb):
            return True
    return False


def _merge_conflict(m1, m2, meta):
    """合并前的整对冲突判定：本质属性冲突，或主形状明显不同/标签内容不同。"""
    if _attrs_conflict(m1, m2, meta):
        return True
    a, b = _shape_sig(m1), _shape_sig(m2)
    if a and b and a != b:
        return True
    la, lb = _name_label_tokens(m1), _name_label_tokens(m2)
    if la != lb:
        return True  # 标签/编号不同的物料（含“有编号 vs 无编号”）不得合并，T/U/R 是不同零件
    return False


def _compatible_components(members, meta):
    """组内成员按“两两不冲突”划成相容子组（连通分量），只返回成员数≥2 的子组。"""
    parent = {m: m for m in members}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, m1 in enumerate(members):
        for m2 in members[i + 1:]:
            if not _merge_conflict(m1, m2, meta):
                r1, r2 = find(m1), find(m2)
                if r1 != r2:
                    parent[r2] = r1
    comps = {}
    for m in members:
        comps.setdefault(find(m), []).append(m)
    return [c for c in comps.values() if len(c) >= 2]


def _apply_name_mapping(names, desc, meta, mapping):
    """按 名称→规范名 映射重建清单（保持出现顺序，丢弃被并掉的别名）。"""
    out_names, out_desc, out_meta, seen = [], {}, {}, set()
    for n in names:
        can = mapping.get(n, n)
        if can in seen:
            continue
        seen.add(can)
        out_names.append(can)
        if can == n:
            out_desc[can] = desc.get(n, "")
            if n in meta:
                out_meta[can] = meta[n]
        else:
            out_desc[can] = desc.get(can) or desc.get(n, "")
            out_meta[can] = meta.get(can) or meta.get(n) or {}
    return out_names, out_desc, out_meta


def _family_canonical(family, members):
    """为一整个品类族选最通用的规范名（优先族名本身，如 显示器 / 线缆）。"""
    if any(family in m for m in members):
        return family
    kws = next((kws for f, kws in _KIND_FAMILY_RULES if f == family), ())
    cand = []
    for w in kws:
        cnt = sum(1 for m in members if w in m)
        if cnt:
            cand.append((cnt, len(w), w))
    return max(cand)[2] if cand else members[0]


def _consolidate_ai_once(cfg, names, desc, meta):
    """调一次大模型归并；返回 (out_names, out_desc, out_meta, alias_of) 或 None（失败）。"""
    lines = []
    for i, n in enumerate(names):
        attrs = meta.get(n) or {}
        cells = [str(attrs.get(k, "") or "") for k in ONTOLOGY_FIELDS]
        lines.append(f"{i + 1}. {n} | " + " | ".join(cells) + f" | {desc.get(n, '')}")
    cons_prompt = (cfg.get("consolidate_prompt") or "").strip() or CONSOLIDATE_PROMPT
    msgs = [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": cons_prompt + "\n" + "\n".join(lines)}]
    obj, last_err = None, None
    for attempt in range(2):
        try:
            obj = extract_json(llm_chat(cfg, msgs, timeout=120))
            last_err = None
            break
        except Exception as e:
            last_err = e
            if attempt == 0:
                time.sleep(1.0)
    if last_err is not None:
        return None, last_err
    groups = obj.get("groups", []) if isinstance(obj, dict) else (obj or [])
    alias_of, new_desc, new_meta = {}, {}, {}
    for g in groups if isinstance(groups, list) else []:
        if not isinstance(g, dict):
            continue
        can = str(g.get("canonical", "")).strip()
        if not can:
            continue
        raw = [str(a).strip() for a in (g.get("aliases", []) or [])]
        members = ([can] if can in names else []) + [a for a in raw if a in names and a != can]
        members = list(dict.fromkeys(members))
        if len(members) < 2:
            continue
        for comp in _compatible_components(members, meta):
            comp_can = can if can in comp else ""
            is_label_group = any(_is_label_like(m, (meta or {}).get(m) or {}) for m in comp)
            if is_label_group:
                if not comp_can or not _label_content_tokens(comp_can, {"structure": comp_can}):
                    comp_can = ""
            # 规范名若与组内某成员冲突、或不在组内，则改用组内最短名称，避免整组被丢弃
            if comp_can and any(_merge_conflict(comp_can, m, meta) for m in comp if m != comp_can):
                comp_can = ""
            if not comp_can:
                comp_can = sorted(comp, key=len)[0]
            others = [m for m in comp if m != comp_can]
            if not others:
                continue
            for m in others:
                alias_of[m] = comp_can
            if comp_can not in names:
                new_desc[comp_can] = next((desc.get(m, "") for m in others if desc.get(m)), "")
                attrs = {}
                for m in comp:
                    for k in ONTOLOGY_FIELDS:
                        v = str(((meta.get(m) or {}).get(k)) or "").strip()
                        if v and k not in attrs:
                            attrs[k] = v
                if attrs:
                    new_meta[comp_can] = attrs
    if not alias_of:
        return names, desc, {}, meta
    out_names, out_desc, out_meta, emitted = [], {}, {}, set()
    for n in names:
        if n in alias_of:
            can = alias_of[n]
            if can in new_desc and can not in emitted:
                out_names.append(can)
                out_desc[can] = new_desc[can]
                if can in new_meta:
                    out_meta[can] = new_meta[can]
                emitted.add(can)
            continue
        out_names.append(n)
        out_desc[n] = desc.get(n, "")
        if n in meta:
            out_meta[n] = meta[n]
    for a, can in alias_of.items():
        if can in out_desc and not out_desc.get(can):
            out_desc[can] = desc.get(a, "")
    return out_names, out_desc, out_meta, alias_of


def _auto_merge_names(names, desc, meta, sim_thr=0.80):
    """代码侧兜底归并（不花 token）：解决模型归并不彻底导致同一物品被拆成很多类。
    1) 显示器、线缆整族合一：边框颜色/有无连线/角度/反光只是偶然，都是同一品类；
    2) 同品类族内名称高度相似（≥sim_thr，默认 0.80）且本质属性不冲突的合并为更短规范名。
    返回 (out_names, out_desc, out_meta, [step_mapping, ...])。"""
    cur_names, cur_desc, cur_meta = list(names), dict(desc), dict(meta)
    steps = []
    for fam in ("显示器", "线缆"):
        by_label = {}
        for n in cur_names:
            if _kind_family(n, cur_meta.get(n)) != fam:
                continue
            # 同品类里按标签/编号分组：无编号的整族合一，带编号的仅同编号合并
            sig = tuple(sorted(_name_label_tokens(n)))
            by_label.setdefault(sig, []).append(n)
        for sig, members in by_label.items():
            if len(members) < 2:
                continue
            if sig:
                can = sorted(members, key=len)[0]
            else:
                can = _family_canonical(fam, members)
            if can not in cur_names:
                cur_desc[can] = cur_desc.get(members[0], "")
                cur_meta[can] = cur_meta.get(members[0], {})
            mp = {m: can for m in members if m != can}
            if mp:
                steps.append(mp)
                cur_names, cur_desc, cur_meta = _apply_name_mapping(cur_names, cur_desc, cur_meta, mp)
    for _ in range(3):
        parent = {n: n for n in cur_names}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for i, a in enumerate(cur_names):
            fa = _kind_family(a, cur_meta.get(a))
            for b in cur_names[i + 1:]:
                fb = _kind_family(b, cur_meta.get(b))
                if not fa or fa != fb or fa in ("显示器", "线缆"):
                    continue
                if _is_label_like(a, cur_meta.get(a) or {}) or _is_label_like(b, cur_meta.get(b) or {}):
                    continue
                if _merge_conflict(a, b, cur_meta):
                    continue
                if difflib.SequenceMatcher(None, a, b).ratio() < sim_thr:
                    continue
                r1, r2 = find(a), find(b)
                if r1 != r2:
                    parent[r2] = r1
        comps = {}
        for n in cur_names:
            comps.setdefault(find(n), []).append(n)
        groups = [c for c in comps.values() if len(c) >= 2]
        if not groups:
            break
        mp = {}
        for comp in groups:
            can = sorted(comp, key=lambda x: (len(x), cur_names.index(x)))[0]
            for m in comp:
                if m != can:
                    mp[m] = can
        if not mp:
            break
        steps.append(mp)
        cur_names, cur_desc, cur_meta = _apply_name_mapping(cur_names, cur_desc, cur_meta, mp)
    return cur_names, cur_desc, cur_meta, steps


def consolidate_names(cfg, names, desc, meta=None, on_log=None):
    """按“目标检测类别”粒度归并同物异名：
    AI 归并最多两轮 + 代码侧兜底归并（显示器/线缆整族合一、同族高相似名称合并）。
    返回 (names, desc, aliases, meta)；aliases 为 任意原始名 → 最终规范名 的映射。"""
    meta = dict(meta or {})
    orig_names = list(names)
    if len(names) < 2:
        return names, desc, {}, meta
    cur_names, cur_desc, cur_meta = list(names), dict(desc), dict(meta)
    steps = []
    for _pass in range(2):
        res = _consolidate_ai_once(cfg, cur_names, cur_desc, cur_meta)
        out_names, out_desc, out_meta, step_alias = res if res[0] is not None else (None, None, None, None)
        if not out_names or len(out_names) >= len(cur_names):
            if res[0] is None and on_log and _pass == 0 and len(cur_names) > 2:
                on_log(f"盘点结果归并跳过（{res[1]}）：改由代码规则兜底归并")
            break
        steps.append(step_alias)
        cur_names, cur_desc, cur_meta = out_names, out_desc, out_meta
        if len(cur_names) < 2:
            break
    tt = normalize_track_cfg((cfg or {}).get("track_cfg"))
    cur_names, cur_desc, cur_meta, auto_steps = _auto_merge_names(
        cur_names, cur_desc, cur_meta, sim_thr=tt["merge_sim_thr"])
    steps.extend(auto_steps)
    final_alias = {}
    for o in orig_names:
        c = o
        for mp in steps:
            c = mp.get(c, c)
        if c != o and c in cur_names:
            final_alias[o] = c
    if on_log and len(cur_names) != len(orig_names):
        on_log(f"盘点结果归并：{len(orig_names)} 类 → {len(cur_names)} 类（合并别名 {len(final_alias)} 个）")
    return cur_names, cur_desc, final_alias, cur_meta


def _base_without_label(name):
    """去掉名称里的标签区分词（V标/叉号标等），只留下物品本身的基础名。"""
    s = re.sub(r"(?:[A-Za-z0-9]{1,4}|叉号|对勾|箭头|图案|文字|数字|条码|二维码|符号)标", "",
               str(name or ""))
    return s.strip(" -_·")


def _merge_same_frame_label_dupes(names, desc, aliases, meta_out, track_recs, tracks):
    """同一件物品被两种标签读法拆成两类时（如模糊帧把叉号读成 V）：
    特征：双方都带标签、标签不同、基础名相似、品类相同；两类从不同时出现在同一帧
    （不是并排摆放的两件实物，如 T/U 镜像件），且在不同时段里框反复落在同一个位置（同一格/同一件实物），
    并且有效轨迹票数不等。满足则票少的一类并入票多的一类。"""
    from collections import Counter
    from difflib import SequenceMatcher
    if len(names) < 2:
        return names, desc, aliases, meta_out
    votes = Counter()
    boxes = {}
    frames_of = {}
    names_set = set(names)

    def _canon(n):
        if n in names_set:
            return n
        c = aliases.get(n)
        if c in names_set:
            return c
        return normalize_name(n, names, aliases)

    for rec in track_recs:
        cn = _canon(rec.get("name"))
        if not cn or cn not in names_set:
            continue
        votes[cn] += 1
        by_fi = boxes.setdefault(cn, {})
        for fi, b in rec.get("members") or []:
            by_fi.setdefault(fi, []).append(b)
            frames_of.setdefault(cn, set()).add(fi)

    def _slot_overlap_frames(na, nb):
        """A 类框与 B 类框（不限同一帧、跨时段）落在同一位置（IoU≥0.5）涉及的帧数。"""
        ba, bb = boxes.get(na) or {}, boxes.get(nb) or {}
        all_a = [(fi, b) for fi, lst in ba.items() for b in lst]
        all_b = [(fi, b) for fi, lst in bb.items() for b in lst]
        hit_frames = set()
        for fa, a in all_a:
            aa = max(1e-9, a[2] * a[3])
            for fb, b in all_b:
                x1, y1 = max(a[0], b[0]), max(a[1], b[1])
                x2, y2 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
                if x2 <= x1 or y2 <= y1:
                    continue
                inter = (x2 - x1) * (y2 - y1)
                ab = max(1e-9, b[2] * b[3])
                iou = inter / max(1e-9, aa + ab - inter)
                if iou >= 0.5:
                    hit_frames.add(fa)
                    hit_frames.add(fb)
        return len(hit_frames)

    to_loser = {}
    cur = [n for n in names if _name_label_tokens(n)]
    for i in range(len(cur)):
        na = cur[i]
        if na in to_loser:
            continue
        la = _name_label_tokens(na)
        ba = _base_without_label(na)
        ka = _norm_attr((meta_out.get(na) or {}).get("kind"))
        for nb in cur[i + 1:]:
            if nb in to_loser:
                continue
            lb = _name_label_tokens(nb)
            if not la or not lb or la == lb:
                continue
            bb = _base_without_label(nb)
            if not ba or not bb or SequenceMatcher(None, ba, bb).ratio() < 0.8:
                continue
            kb = _norm_attr((meta_out.get(nb) or {}).get("kind"))
            if ka and kb and ka != kb:
                continue
            if votes.get(na, 0) == votes.get(nb, 0):
                continue
            fa, fb = frames_of.get(na, set()), frames_of.get(nb, set())
            if not fa or not fb:
                continue
            # 两类必须几乎从不同帧同时出现（并排的两件不同零件会长期同框，不合并）
            if len(fa & fb) > 0.1 * min(len(fa), len(fb)):
                continue
            of = _slot_overlap_frames(na, nb)
            if of < 3:
                continue
            loser, winner = (na, nb) if votes.get(na, 0) < votes.get(nb, 0) else (nb, na)
            to_loser[loser] = (winner, of)
    if not to_loser:
        return names, desc, aliases, meta_out
    for loser, (winner, of) in to_loser.items():
        aliases[loser] = winner
        for k, v in list(aliases.items()):
            if v == loser:
                aliases[k] = winner
    out_names = [n for n in names if n not in to_loser]
    out_desc = {k: v for k, v in desc.items() if k not in to_loser}
    out_meta = {k: v for k, v in meta_out.items() if k not in to_loser}
    return out_names, out_desc, aliases, out_meta


_NON_MATERIAL_NAMES = {"手", "手指", "手臂", "人体", "人", "人物", "背景", "看不清", "非物料",
                       "未知物品", "未知物体", "未知", "空背景", "无"}


_CLARITY_BAD_RE = re.compile(r"模糊|过暗|太暗|极暗|过亮|欠曝|被遮挡|遮挡|非物料|看不清|无法")


def _weak_read(res):
    """读数是否不可靠：以 AI 在精看结果里给出的 usable / clarity 为准
    （看不清、过暗、被遮挡、非独立物料等都不算有效读数），不再由程序按像素阈值或描述关键词猜测。"""
    if res.get("usable") is False:
        return True
    name = re.sub(r"\s+", "", str(res.get("name", "") or ""))
    if not name or name in _NON_MATERIAL_NAMES:
        return True
    clarity = str(res.get("clarity", "") or "")
    return bool(_CLARITY_BAD_RE.search(clarity))


def _vote_label(read_items):
    """标签内容多路投票：归一化后所有读数只认同一个标签时直接采用（哪怕只有次裁剪看到）；
    出现多个不同标签时，主裁剪读数 2 分、次裁剪 1 分，最高分需 ≥2 且严格领先第二名，
    否则视为看不清（返回空串，宁缺勿猜）。"""
    tally = {}
    for rank, res, _job in read_items:
        txt = _norm_label_text((res.get("label") or {}).get("text") or "")
        if txt:
            tally[txt] = tally.get(txt, 0) + (2 if rank == 0 else 1)
    if not tally:
        return ""
    if len(tally) == 1:
        return next(iter(tally))
    ranked = sorted(tally.items(), key=lambda kv: kv[1], reverse=True)
    best_t, best_w = ranked[0]
    second_w = ranked[1][1] if len(ranked) > 1 else 0
    return best_t if best_w >= 2 and best_w > second_w else ""


def _track_box_rel(members_a, members_b, gap=12):
    """两段轨迹在时间相近（|Δ锚点|≤gap）时的最大框重合度：
    返回 (score, iou, contain_a)；contain_a 是 A 的框被 B 覆盖的比例（A 为局部框时接近 1）。"""
    best = (0.0, 0.0, 0.0)
    for fa, ba in members_a:
        for fb, bb in members_b:
            if abs(fa - fb) > gap:
                continue
            x1, y1 = max(ba[0], bb[0]), max(ba[1], bb[1])
            x2 = min(ba[0] + ba[2], bb[0] + bb[2])
            y2 = min(ba[1] + ba[3], bb[1] + bb[3])
            if x2 <= x1 or y2 <= y1:
                continue
            inter = (x2 - x1) * (y2 - y1)
            aa = max(1e-9, ba[2] * ba[3])
            ab = max(1e-9, bb[2] * bb[3])
            if max(aa / ab, ab / aa) > 5.0:
                continue  # 大小差太多（如小框被整箱大框包住）不算同一件
            iou = inter / max(1e-9, aa + ab - inter)
            ca = inter / aa
            if ca >= 0.6 or iou >= 0.35:
                sc = max(iou, ca * 0.9)
                if sc > best[0]:
                    best = (sc, iou, ca)
    return best


def _consensus_track_names(recs):
    """同一件实物被拆成多段轨迹时，按“标签编号”统一身份：
    1) 带标签的轨迹按标签区分词（T标/U标/R标/叉号标…）归组，全组统一用票数最高的基础名+标签；
    2) 不带标签的轨迹若在相近帧里明显落在某标签组的框内（局部框常只看一角，容易读偏名字/漏标签），
       跟着该组走。
    这样同一个白色支架不会因为某几帧读到 ∩/U/图案 或只看到“挂孔/盖板/配件”就拆成多个类；
    而 T/U 等不同编号（镜像件）仍各自成组、互不合并。"""
    from collections import Counter
    groups = {}
    for r in recs:
        tok = r.get("label_tok") or ""
        if tok:
            groups.setdefault(tok, []).append(r)
    group_canon = {}
    for tok, members in groups.items():
        base_votes, label_votes = Counter(), Counter()
        for r in members:
            for g in r.get("goods") or []:
                nm = re.sub(r"\s+", "", g["name"])
                if tok in nm:
                    nm = nm.replace(tok, "")
                if not nm:
                    continue
                w = 2 if g["rank"] == 0 else 1
                base_votes[nm] += w
                if g.get("label"):
                    label_votes[g["label"]] += w
        if not base_votes:
            canon = members[0]["name"]
        else:
            best_base = base_votes.most_common(1)[0][0]
            lab_text = next((lab for lab, _w in label_votes.most_common()
                             if _label_token(lab) == tok), "") or tok.replace("标", "")
            canon = _compose_name(best_base, lab_text)
        group_canon[tok] = canon
        for r in members:
            r["name"] = canon
    # 未带标签的轨迹：挂靠到空间/时间上重合度最高的标签组
    labeled = {tok: [m for r in members for m in r["members"]]
               for tok, members in groups.items()
               if sum(len(r["members"]) for r in members) >= 3}
    for r in recs:
        if r.get("label_tok") or not labeled:
            continue
        scored = []
        for tok, boxes in labeled.items():
            sc, _iou, _ca = _track_box_rel(r["members"], boxes)
            if sc > 0:
                scored.append((sc, tok))
        if scored:
            scored.sort(key=lambda x: x[0], reverse=True)
            r["name"] = group_canon[scored[0][1]]
    return recs
