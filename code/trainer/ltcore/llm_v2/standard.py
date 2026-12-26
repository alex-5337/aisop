"""用本地 UNSPSC 候选约束品类，物料命名和归并不得改写核验结果。"""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

from ..config import is_valid_new_kind, single_kind
from ._shared import _Cancelled
from .prompts import standard_lookup_prompt

LOOKUP_BATCH = 24
LOOKUP_WORKERS = 4
LOOKUP_MAX_VARIANTS = 4       # 同品类最多取几个高频描述查码，避免逐框自由文本把分组炸开
LOOKUP_VARIANT_FALLBACK = 12  # 代表描述出现多码时，剩余描述不多才逐组补查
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
        self.static = store.standard_terms(None)
        self.labels = dict(self.terms.values())
        self._cand_cache = {}

    def _local_candidates(self, kind):
        if kind not in self._cand_cache:
            self._cand_cache[kind] = self.store.standard_candidates([kind])
        return self._cand_cache[kind]

    def _lookup(self, keys, cfg, ask_json, cancel, on_log):
        items = [{"id": i, "kind": w, "structure": s, "function": f}
                 for i, (w, s, f) in enumerate(keys, 1)]
        choices_of = {}
        missing_queries = []
        for item in items:
            rows = self._local_candidates(item["kind"])
            if rows:
                choices_of[item["id"]] = rows
            else:
                missing_queries.append(item)
        if missing_queries:
            queries = _ask_items(cfg, ask_json, missing_queries, False, cancel, on_log)
            for item in missing_queries:
                query = queries.get(item["id"], {})
                keywords = []
                for field in ("query", "alternative"):
                    text = query.get(field)
                    if isinstance(text, str) and text.isascii() and any(c.isalpha() for c in text):
                        keywords.append(text[:QUERY_LENGTH])
                rows = self.store.standard_candidates(keywords)
                if rows:
                    choices_of[item["id"]] = rows
        candidates = []
        direct = {}
        for item in items:
            rows = choices_of.get(item["id"])
            if not rows:
                continue
            if len(rows) == 1:
                direct[keys[item["id"] - 1]] = rows[0][0]
            else:
                candidates.append(dict(item, choices=rows))
        if not candidates and not direct:
            return {}
        picks = (_ask_items(cfg, ask_json, candidates, True, cancel, on_log)
                 if candidates else {})
        picked_codes = set(direct.values())
        for item in candidates:
            code = str(picks.get(item["id"], {}).get("code", ""))
            if code in {row[0] for row in item["choices"]}:
                picked_codes.add(code)
        names = self.store.standard_kind_names(picked_codes) if picked_codes else {}
        found = {}

        def _accept(key, code, pick_zh=""):
            zh = self.labels.get(code) or names.get(code) or str(pick_zh or "").strip()
            if (not is_valid_new_kind(zh) or zh in GENERIC_TERMS
                    or zh.startswith(("其他", "其它", "未知", "未分类", "杂项"))
                    or not any("\u4e00" <= ch <= "\u9fff" for ch in zh)
                    or (zh in self.static and self.static[zh][0] != code)):
                return
            found[key] = (code, zh)

        for key, code in direct.items():
            _accept(key, code)
        for item in candidates:
            pick = picks.get(item["id"], {})
            code = str(pick.get("code", ""))
            if code not in {row[0] for row in item["choices"]}:
                continue
            _accept(keys[item["id"] - 1], code, pick.get("zh"))
        return found

    def _merge_found(self, found, matches):
        for key, (code, zh) in found.items():
            old = self.static.get(zh)
            if old and old[0] != code:
                continue
            zh = self.labels.get(code) or zh
            self.labels[code] = zh
            self.terms[zh] = (code, zh)
            matches[key] = (code, zh)

    def _run_lookups(self, keys, matches, cfg, ask_json, cancel, on_log, progress):
        if not keys:
            return
        batches = [keys[i:i + LOOKUP_BATCH] for i in range(0, len(keys), LOOKUP_BATCH)]
        done = 0

        def _finish(batch, found):
            nonlocal done
            self._merge_found(found, matches)
            done += len(batch)
            if progress is not None:
                progress["done"] = progress.get("done", 0) + len(batch)
            if on_log:
                on_log("UNSPSC 标准品类检索 %d/%d 项" % (done, len(keys)))

        if len(batches) == 1 or LOOKUP_WORKERS <= 1:
            for batch in batches:
                found = self._lookup(batch, cfg, ask_json, cancel, on_log)
                _finish(batch, found)
            return
        ex = ThreadPoolExecutor(max_workers=min(LOOKUP_WORKERS, len(batches)))
        try:
            futs = {ex.submit(self._lookup, batch, cfg, ask_json, cancel, on_log): batch
                    for batch in batches}
            for fut in as_completed(futs):
                if cancel.is_set():
                    raise _Cancelled()
                _finish(futs[fut], fut.result())
        finally:
            ex.shutdown(wait=False, cancel_futures=True)

    @staticmethod
    def _plan_lookups(groups, matches):
        by_kind = defaultdict(list)
        for key in groups:
            kind = key[0]
            if (key not in matches and kind not in GENERIC_TERMS
                    and is_valid_new_kind(kind) and not kind.isdigit()):
                by_kind[kind].append(key)
        plan = []
        for kind, keys in by_kind.items():
            keys.sort(key=lambda k: (-len(groups[k]), k[1], k[2]))
            plan.append((kind, keys[:LOOKUP_MAX_VARIANTS], keys[LOOKUP_MAX_VARIANTS:]))
        return plan

    def classify(self, obs, cfg, ask_json, kinds, new, cancel, on_log, progress):
        groups = defaultdict(list)
        for o in obs:
            meta = o["meta"]
            key = (single_kind(meta["kind"]), meta["structure"], meta["function"])
            groups[key].append(o)
        matches = {k: self.terms[k[0]] for k in groups if k[0] in self.terms}
        plan = self._plan_lookups(groups, matches)
        planned = [k for _kind, reps, _rest in plan for k in reps]
        if on_log and plan:
            on_log("UNSPSC 标准品类检索：%d 个品类、%d 个待确认分组（查 %d 项）…"
                   % (len(plan), sum(len(reps) + len(rest) for _k, reps, rest in plan),
                      len(planned)))
        if progress is not None and planned:
            progress.update(label="UNSPSC 标准品类检索", done=0, total=len(planned))
        self._run_lookups(planned, matches, cfg, ask_json, cancel, on_log, progress)
        extra = []
        for kind, reps, rest in plan:
            if not rest:
                continue
            codes = {matches[k][0] for k in reps if k in matches}
            if len(codes) == 1:
                code = next(iter(codes))
                zh = self.labels[code]
                for k in rest:
                    matches[k] = (code, zh)
            elif len(codes) > 1:
                if len(rest) <= LOOKUP_VARIANT_FALLBACK:
                    extra.extend(rest)
                    continue
                weights = Counter()
                for k in reps:
                    if k in matches:
                        weights[matches[k][0]] += len(groups[k])
                code = weights.most_common(1)[0][0]
                zh = self.labels[code]
                for k in rest:
                    matches[k] = (code, zh)
            else:
                if on_log:
                    on_log("UNSPSC 标准品类「%s」代表描述未获可信编码，%d 组转复核"
                           % (kind, len(reps) + len(rest)))
        if extra:
            if progress is not None:
                progress["total"] = progress.get("total", 0) + len(extra)
            self._run_lookups(extra, matches, cfg, ask_json, cancel, on_log, progress)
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
