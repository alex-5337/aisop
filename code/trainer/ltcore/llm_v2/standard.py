"""用本地 UNSPSC 候选约束品类，物料命名和归并不得改写核验结果。"""
from collections import Counter, defaultdict

from ..config import is_valid_new_kind, single_kind
from ._shared import _Cancelled
from .prompts import standard_lookup_prompt

LOOKUP_BATCH = 12
QUERY_LENGTH = 60
GENERIC_TERMS = {"设备", "配件", "零件", "工具", "零部件", "金属件", "塑料件", "五金件"}


def _ask_items(cfg, ask_json, items, select, cancel, on_log):
    if cancel.is_set():
        raise _Cancelled()
    try:
        result = ask_json(cfg, standard_lookup_prompt(items, select), [], temperature=0)
    except Exception as exc:
        if on_log:
            on_log("UNSPSC 选类请求失败，未确认的框将转复核，原因 %s" % str(exc)[:120])
        return {}
    if cancel.is_set():
        raise _Cancelled()
    rows = result.get("items") if isinstance(result, dict) else None
    if not isinstance(rows, list):
        return {}
    choices = {}
    for row in rows:
        if not isinstance(row, dict) or type(row.get("id")) is not int:
            continue
        key = row["id"]
        choices[key] = row if key not in choices else {}
    return choices


class StandardSelection:
    """候选按品类词去重查询，不把跨帧关系、项目名称或图片发送给选类调用。"""

    def __init__(self, store, pid):
        self.store = store
        self.terms = store.standard_terms(pid)
        self.labels = dict(self.terms.values())

    def _lookup(self, keys, matches, cfg, ask_json, cancel, on_log):
        items = [{"id": i, "kind": w, "structure": s, "function": f}
                 for i, (w, s, f) in enumerate(keys, 1)]
        queries = _ask_items(cfg, ask_json, items, False, cancel, on_log)
        candidates = []
        for item in items:
            query = queries.get(item["id"], {})
            keywords = []
            for field in ("query", "alternative"):
                text = query.get(field)
                if isinstance(text, str) and text.isascii() and any(c.isalpha() for c in text):
                    keywords.append(text[:QUERY_LENGTH])
            rows = self.store.standard_candidates(keywords)
            if rows:
                candidates.append(dict(item, choices=rows))
        if not candidates:
            return
        picks = _ask_items(cfg, ask_json, candidates, True, cancel, on_log)
        for item in candidates:
            pick = picks.get(item["id"], {})
            code = str(pick.get("code", ""))
            if code not in {row[0] for row in item["choices"]}:
                continue
            zh = self.labels.get(code) or str(pick.get("zh") or "").strip()
            if (not is_valid_new_kind(zh) or zh in GENERIC_TERMS
                    or zh.startswith(("其他", "其它", "未知", "未分类", "杂项"))
                    or not any("\u4e00" <= ch <= "\u9fff" for ch in zh)
                    or (zh in self.terms and self.terms[zh][0] != code)):
                continue
            self.labels[code] = zh
            matches[keys[item["id"] - 1]] = self.terms[zh] = (code, zh)

    def classify(self, obs, cfg, ask_json, kinds, new, cancel, on_log, progress):
        groups = defaultdict(list)
        for o in obs:
            meta = o["meta"]
            key = (single_kind(meta["kind"]), meta["structure"], meta["function"])
            groups[key].append(o)
        matches = {k: self.terms[k[0]] for k in groups if k[0] in self.terms}
        missing = [k for k in groups if k not in matches and k[0] not in GENERIC_TERMS
                   and is_valid_new_kind(k[0]) and not k[0].isdigit()]
        if progress is not None and missing:
            progress.update(label="UNSPSC 标准品类检索", done=0, total=len(missing))
        for start in range(0, len(missing), LOOKUP_BATCH):
            batch = missing[start:start + LOOKUP_BATCH]
            self._lookup(batch, matches, cfg, ask_json, cancel, on_log)
            if progress is not None:
                progress["done"] += len(batch)
        failed = 0
        for key, members in groups.items():
            match = matches.get(key)
            if not match:
                for o in members:
                    self._reject(o, "未确认标准品类")
                failed += len(members)
                continue
            code, zh = match
            if zh not in kinds:
                kinds.append(zh)
                new.append(zh)
            for o in members:
                o["unspsc"] = code
                o["kind"] = o["meta"]["kind"] = zh
        if on_log:
            on_log(f"UNSPSC 品类核验通过 {len(obs) - failed} 框，待复核 {failed} 框")
        return len(obs) - failed, failed

    @staticmethod
    def _reject(o, reason):
        o["standard_issue"] = reason
        o["review"].append(f"{reason}（{o['meta'].get('kind') or '空'}），待人工确认")

    @staticmethod
    def _keep_code(members, known):
        codes = Counter(o.get("unspsc") for o in members if o.get("unspsc"))
        if known:
            return known[0] if codes.get(known[0]) else None
        if not codes:
            return None
        top = codes.most_common(2)
        return top[0][0] if len(top) == 1 or top[0][1] > top[1][1] else None

    def verify(self, entries, by_id, baseline, existing_meta):
        """异码合并或与原物料绑定冲突时禁止多数覆盖少数，保留原类序号。"""
        kept = []
        for e in entries:
            name = e["name"]
            old = existing_meta.get(name, {})
            known = self.terms.get(old.get("kind"))
            member_ids = [i for i in e.get("members") or [] if i in by_id]
            members = [by_id[i] for i in member_ids]
            if not members:
                if name in baseline:
                    e.update(members=[], cand_members=[], meta=dict(old), bucket_kind="")
                    kept.append(e)
                continue
            code = self._keep_code(members, known)
            if code:
                ids = [i for i in member_ids if by_id[i].get("unspsc") == code]
                keep_set = set(ids)
                for i in member_ids:
                    if i not in keep_set:
                        self._reject(by_id[i], "标准品类冲突")
                e["members"] = ids
                cands = []
                for grp in e.get("cand_members") or []:
                    ng = [i for i in grp if i in keep_set]
                    if ng:
                        cands.append(ng)
                e["cand_members"] = cands
                e["meta"]["kind"] = e["bucket_kind"] = self.labels[code]
                e["unspsc"] = code
                kept.append(e)
                continue
            for o in members:
                self._reject(o, "标准品类冲突")
            if name in baseline:
                e.update(members=[], cand_members=[], meta=dict(old), bucket_kind="")
                kept.append(e)
        return kept
