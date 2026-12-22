"""v2 流程提示词常量与流程指纹。"""

from __future__ import annotations

import hashlib

from ..config import ONTOLOGY_GUIDE, effective_kind_vocab

V2_SYSTEM = "你是严谨的视觉标注引擎，只输出合法 JSON，不要解释或 Markdown。"


GEOM_GAP_FRAMES = 2


MAX_VIEWS = 3


ZOOM_MAX_ROUNDS = 2   # zoom 精看每视图自主放大轮数上限（仅低置信/兜底轨迹启用，控制成本）


MAX_GAP_CHECKS = 200  # 缺口补查预算上限：超出只查前这些帧，避免碎片轨迹触发大量串行补查


DETECT_PROMPT = (
    "你是目标检测标注员。请找出图中所有可独立计数的标注目标（物料/实体物品），"
    "输出检测框和本质属性初判，不要命名。\n"
    "什么算目标：独立存在的实体物品，例如包装物、零部件、工具、电子设备、线缆、日用品等。\n"
    "什么不算：人体和身体部位、衣物鞋帽等穿戴物、桌面/地面/墙面/门窗等固定结构、家具和场景设施、灯光、阴影、反光、残影。\n"
    "要求：\n"
    "1. 每个独立目标单独一个框，框紧贴其可见轮廓（可见部分的最小外接矩形）。"
    "并排、紧挨、堆叠或部分遮挡的多个目标要分别成框，严禁合并成一个大框。\n"
    "2. 不要框大片背景、非目标的固定结构表面、设备光源、阴影、反光或残影。\n"
    "3. 部分可见的物体也按可见部分框出；不要因为颜色深、尺寸小或被遮挡就忽略。\n"
    "4. 同一个物体不要重复输出多个框。\n"
    "5. 可独立取出的衬垫/护角（泡沫、珍珠棉、纸垫等）是独立目标，单独成框；"
    "即使颜色与背景相近、被产品部分压住，也要框出可见部分。"
    "与箱体一体成型的隔板/隔层/内衬属于箱体结构，不单独成框。\n"
    "6. box 用 0~1000 的归一化整数坐标 [x1,y1,x2,y2]（左上到右下）。\n"
    "7. 严禁框整箱内部、整张桌面、整面墙或整块设备屏幕等大范围场景；单个目标框面积一般不要超过画面的 40%。\n"
    "8. 同一物理对象只输出一个框：不得把同一台显示器/同一根线缆/同一个纸包的不同局部拆成多个框，"
    "也不得把大框和它内部的小框同时报成两个目标。\n"
    "9. 每个目标同时初判本体本质属性 meta（跨照片稳定的固有属性，各≤20字，看不清可留空不猜，但 kind 必填）：\n"
    "   kind 品类（必填；绝不能留空，绝不能写“其他”“未知”“未分类”，也不得写“物料”“物体”“物品”这类空词）："
    "从项目品类词表选最贴切的上位品类词；词表都不属于时给出一个 2~4 字的具体中文新品类词（如“支架”“纸包”“散热鳍片”）；"
    "material 材质（种类+质感）、form 形态（几何+比例+厚薄+轮廓）、"
    "structure 结构（部件/开合/连接/封装；标签类写承载内容）、function 用途（作用+对象）。\n"
    "   颜色/绝对大小/方位/姿态/数量/遮挡/光照等偶然属性不得写入 meta。\n"
    "只输出 JSON：{\"objects\":[{\"box\":[x1,y1,x2,y2],\"confidence\":\"high|low\","
    "\"meta\":{\"kind\":\"\",\"material\":\"\",\"form\":\"\",\"structure\":\"\",\"function\":\"\"}}]}；"
    "没有目标输出 {\"objects\":[]}。confidence 只表示你对“这是一个独立物体”的把握。"
)


def build_detect_prompt(existing_classes=None, auto_add=True, existing_desc=None, kinds=None):
    """在通用找框提示词后附上已有类别范围提示（只用于圈定目标，不要求本步输出类名）
    与本项目品类词表（供 meta.kind 初判选词）。"""
    base = DETECT_PROMPT
    vocab = effective_kind_vocab(kinds)
    if vocab:
        base += ("\nmeta.kind 品类必须从以下词表选最贴切的一个（绝不能留空，绝不能写“其他”“未知”“未分类”）："
                 + "、".join(vocab) + "；若词表确实都不属于，给出一个 2~4 字的具体中文新品类词（系统会收录）。")
    names = [str(x).strip() for x in (existing_classes or []) if str(x).strip()]
    if not names:
        return base
    desc = existing_desc or {}
    lines = []
    for n in names:
        d = str(desc.get(n, "") or "").strip().replace("\n", " ")[:160]
        lines.append("- " + n + ("：" + d if d else ""))
    listing = "\n".join(lines)
    if auto_add:
        return (base
                + "\n补充：本项目已有标注类别及其定义如下（只用于帮助判断目标范围，本步不要输出类别名）：\n"
                + listing
                + "\n画面中若存在清单之外、但确属独立实体物料的物体，也照常框出。")
    return (base
            + "\n补充：本项目要标注的目标类别只有以下类别及其定义（仅用于判断目标范围，"
              "本步不要输出类别名）：\n" + listing
            + "\n只框属于以上类别的独立物体；不属于以上类别的（人员衣物、家具、场景设施等）不要框。")


DETECT_MISS_PROMPT = (
    "图中红框是已标注的目标。请检查还有哪些独立存在的实体物品没有被框到。\n"
    "范围：零部件、工具、电子设备、线缆、日用品，以及包装辅材（纸包包裹、纸板、折叠纸板、泡沫、珍珠棉、"
    "衬垫、气泡膜、塑料袋、护角、纸袋等）；纸箱里的包装辅材与隔间底部的衬垫也算目标。\n"
    "不算：人体/衣物、家具、桌面/地面/墙面等固定结构、灯光/阴影/反光、与箱体一体成型的隔板/隔层。\n"
    "只输出漏掉的目标，每个独立目标一个框，框紧贴可见轮廓；并排/堆叠的多个物体分别成框；"
    "已框过的物体及其局部（例如已有显示器框时其边框/底座/表面线缆）不要以任何理由重复输出；"
    "不要框整箱内部、整块背景或大范围桌面。\n"
    "box 用 0~1000 归一化整数坐标 [x1,y1,x2,y2]（相对原图）。\n"
    "每个目标同时初判本质属性 meta（kind/material/form/structure/function，各≤20字，看不清可留空，"
    "但 kind 必填，绝不能写“其他”“未知”“未分类”或留空；kind 从项目品类词表选，或给出 2~4 字具体新品类词；"
    "不写颜色/大小/方位等偶然属性），不要命名。\n"
    "只输出 JSON：{\"objects\":[{\"box\":[x1,y1,x2,y2],\"confidence\":\"high|low\","
    "\"meta\":{\"kind\":\"\",\"material\":\"\",\"form\":\"\",\"structure\":\"\",\"function\":\"\"}}]}；"
    "没有遗漏输出 {\"objects\":[]}。"
)


DESCRIBE_PROMPT = (
    "下面是一个目标物体同一实例在若干帧的裁剪图。请为它确定一个候选类别名，并描述它的本质属性。\n"
    "先判断裁剪主体是不是标注目标：独立存在的实体物料，包括产品/零部件/工具/电子设备/线缆/日用品，"
    "以及包装辅材（纸包包裹、纸板/折叠纸板、泡沫/珍珠棉/衬垫、护角、塑料袋、纸袋等）。"
    "包装辅材是标注目标，usable 填 true 正常命名，不得当作背景或场景结构。\n"
    "只有主体是人体/身体部位、衣物鞋帽等穿戴物、门窗/桌面/墙面等固定结构、家具设施、灯光/阴影/反光、"
    "与箱体一体成型的隔板/隔层（属箱体结构），"
    "或严重模糊、遮挡看不清时，才 usable 填 false，name 留空，直接输出 JSON，不要命名。"
    "可独立取出的衬垫/护角是标注目标，不得判为非目标。\n"
    "要求：\n"
    "1. 名称 2~10 个汉字（可含字母数字），格式为[本质特征]+[品类词]；按本体属性命名，"
    "同一材质/形态/用途的同类物品必须同名，不能按观察角度、局部配件或画面差异造新类，不能只用笼统词。\n"
    "2. 依据本质属性：品类、材质、形态、结构、用途。比例、厚薄、开合/连接方式等固有结构可写入名称；"
    "颜色、画面位置、大小估计、姿态、数量、遮挡、光照、背景，以及印刷字母/数字/二维码/标签文字、"
    "表面胶带缠绕/封口方式、可拆卸配件（磁环/接头/线夹等）等偶然属性或附属特征不能用于命名"
    "（写入 aliases/属性即可，不要进入类名）。\n"
    "3. 同一类的所有实例必须同名；不同类别不能共用一个笼统名。一个框只能对应一个独立物体；"
    "禁止生成“……内物品”“……组合”“……场景”等多物体复合类名。若裁剪里明显是多件不同类物品，"
    "usable 填 false 或只按最清晰的单一主体命名并在 reason 里说明，不得把多个物体合成一个类。\n"
    "4. 看不清的属性留空，不猜。标签/小字只有在图中能辨认时才写，且不得据此给类名加字母/标签后缀。\n"
    "5. 只输出 JSON：{\"usable\":true,\"name\":\"类别名\",\"desc\":\"一句话补充\","
    "\"meta\":{\"kind\":\"\",\"material\":\"\",\"form\":\"\",\"structure\":\"\",\"function\":\"\"},"
    "\"distinguish\":\"与相似类别的区别\"}"
)


LEXICON_PROMPT = (
    "下面是从同一项目的实例观察中得到的候选类别（每条含候选名、定义、易混区别）。"
    "请把它们整编成本项目的规范类别词典。\n"
    "规则：\n"
    "1. 是否同一类看本质属性（品类、材质、形态、结构、用途）；本质属性一致或等价的同义名称合并，"
    "上述任一项明确不同则分开。颜色、位置、数量、姿态、遮挡、光照、表面胶带缠绕方式、"
    "印刷字母/二维码/标签文字、可拆卸配件等偶然差异不能作为拆分依据。\n"
    "2. 规范名 2~10 字，只保留本质特征+品类词；不得含颜色词、字母/数字标识、二维码/标签、配件词，"
    "不要用偶然属性词命名；同类只保留一个最短且准确的规范名，其余名称全部进 aliases。\n"
    "3. 每个候选名都必须且只能出现在一个结果类的 aliases 中（同名可同时作规范名）。"
    "不得新增没有依据的类，也不得生成“内物品/组合/场景”等多物体复合类。\n"
    "4. 下面的“已有类别”可按上述规则合并、改名或删除：若多个已有类本质相同，合并为一个并保留最常用/"
    "最短的规范名，其余名称列入 aliases；若已有类描述为空、名称为偶发属性或属于多物体复合类，"
    "合并到最接近的本质类或删除。候选若明显属于已有类，把候选名列入它的 aliases。\n"
    "5. 只输出 JSON：{\"classes\":[{\"name\":\"规范名\",\"definition\":\"本质定义\","
    "\"aliases\":[\"别名\"],\"confusing\":\"与易混类的区别\"}]}"
)


DESCRIBE_PROMPT = DESCRIBE_PROMPT + "\n本体论规范：\n" + ONTOLOGY_GUIDE


LEXICON_PROMPT = LEXICON_PROMPT + "\n本体论规范：\n" + ONTOLOGY_GUIDE


CLASSIFY_PROMPT = (
    "下面是本项目的规范类别词典，每行是 类别名：本质定义。\n"
    "再下面给你同一个目标物体在 1~3 个帧的裁剪图。请从词典中选出最匹配的唯一类别。\n"
    "要求：必须且只能从词典中选一个 name，逐字原样输出；按本质属性匹配，"
    "不能因为颜色、大小、位置、姿态、数量等偶然差异选错；如果确实都不属于，class 留空并在 reason 说明。\n"
    "包装辅材（纸包包裹、纸板、泡沫/珍珠棉/衬垫、护角、塑料袋等）属于目标，按词典中最匹配的类选择，"
    "不得因是包装而留空。\n"
    "如果裁剪主体是人体部位、衣物鞋帽、门窗/桌面/墙面等固定结构、家具或背景，或者看不清，class 留空并在 reason 说明。\n"
    "只输出 JSON：{\"class\":\"词典中的规范名或空字符串\",\"confidence\":\"high|low\",\"reason\":\"...\"}"
)


CLASS_CONFIRM_PROMPT = (
    "第 1 张图是待定类轨迹的裁剪，第 2 张是词典中物料类「{name}」的参考图。"
    "请判断是否同一种物料：按本质属性（品类/材质/形态/结构/用途）匹配，"
    "允许颜色/大小/姿态/遮挡等个体差异；本质属性明确不同则不同类。\n"
    "只输出 JSON：{\"same_kind\":true|false,\"reason\":\"...\"}"
)


GAP_CHECK_PROMPT = (
    "前 {nr} 张图是同一个目标物体的参考裁剪；最后 1 张是待检查帧的原图。"
    "请确认参考中的同一个物体是否在待检查帧中可见。\n"
    "可见：给它在该帧中的框 [x1,y1,x2,y2]，0~1000 归一化整数坐标（相对待检查帧原图）；"
    "不可见：present=false。只找参考中的同一个物体，不要找其他同类。\n"
    "只输出 JSON：{\"present\":true|false,\"box\":[x1,y1,x2,y2],\"confidence\":\"high|low\"}"
)


# 找框结果中 kind 缺失/写成“其他”等兜底词时的定向修复提示词
KIND_REPAIR_PROMPT = (
    "你是物料品类判定员。下面每个待定项的裁剪图按顺序给出（第1张图对应第1项，以此类推），"
    "这些目标在找框阶段的 kind 缺失或写成了兜底词（如“其他”“未知”“未分类”），需要你重新判定品类。\n"
    "要求：\n"
    "1. 每一项都必须给出一个具体品类词 kind，绝不能留空，绝不能写“其他”“未知”“未分类”，"
    "不得用“物料”“物体”“物品”“目标”“组件”这类空泛词，不得含颜色/方位/大小。\n"
    "2. 优先从下面的品类词表选最贴切的上位品类词；词表都没有合适词时，给出一个 2~4 字的具体中文新品类词"
    "（如“支架”“纸包”“纸板”“散热鳍片”，系统会收录）。\n"
    "3. 按本质属性（材质、形态、结构、用途）判断，参考每项初判属性摘要与裁剪图。\n"
    "品类词表：{vocab}\n"
    "{items}\n"
    "只输出 JSON：{\"kinds\":[\"品类1\",\"品类2\",...]}，数量必须与待定项数量一致。"
)


def build_kind_repair_prompt(kinds, items_meta=None):
    vocab = "、".join(effective_kind_vocab(kinds))
    items_meta = list(items_meta or [])
    lines = ["待定项（共%d项）：" % len(items_meta)]
    for i, mt in enumerate(items_meta, 1):
        mt = mt or {}
        parts = [("%s=%s" % (k, mt.get(k))) for k in ("material", "form", "structure", "function")
                 if str(mt.get(k) or "").strip()]
        lines.append("%d. 初判属性：%s" % (i, "；".join(parts) if parts else "无"))
    return (KIND_REPAIR_PROMPT.replace("{vocab}", vocab)
            .replace("{items}", "\n".join(lines)))


# 同一品类内：按属性 + 图片把候选组归并/划分为规范物料类别
KIND_MERGE_PROMPT = (
    "下面第 1~{nr} 张裁剪图分别对应同一品类「{kind}」的 {nr} 个候选实例组（第 i 张图 = 组 i），"
    "每组候选由属性与图片聚类得到，并附样本数与属性摘要：\n{candidates}\n{extra}"
    "请根据本质属性（material/form/structure/function）和图片外观，把这些候选组合并/划分为本项目的规范物料类别。\n"
    "规则：\n"
    "1. 同一类看本质属性一致且外观一致；颜色、画面位置、数量、姿态、遮挡、光照、表面胶带缠绕方式、"
    "印刷字母/数字/二维码/标签文字、可拆卸配件等偶然或附属差异不能作为拆分依据；"
    "但形态比例/厚薄/轮廓/结构部件/材质软硬等本质属性明显不同的必须拆成不同类别，不能为凑数硬合并"
    "（同一品类下允许有多个类别，如形态明显不同的纸包、单根线缆与线缆束）。\n"
    "2. 每个候选组必须且只能归入一个类别（groups 列出组编号）；每个类别至少包含一个组；"
    "不要输出没有分到组的类别。\n"
    "3. 规范名 name 2~10 字，格式为[本质区分特征]+[品类词/类别词]，保留品类词；"
    "不得含颜色词、方位/大小词、字母/数字标识、二维码/标签文字、胶带缠绕等偶发词；"
    "不得用“物料”“物体”“物品”等空词；不得生成“……内物品”“……组合”“……场景”等多物体复合类名；"
    "标签/贴纸类必须按承载内容命名（叉号标签、字母标签、文字标签、数字标签、条码标签、二维码标签、图案标签等）。\n"
    "4. 每个类别给出 desc（一句话补充）、meta（必须填全 kind/material/form/structure/function，"
    "其中 kind 必须是「{kind}」）、aliases（该类别其他叫法）。\n"
    "5. 不要新增没有候选组支撑的类别；同一类别尽量沿用本项目已有规范名。\n"
    "只输出 JSON：{\"classes\":[{\"name\":\"规范名\",\"desc\":\"...\","
    "\"meta\":{\"kind\":\"{kind}\",\"material\":\"\",\"form\":\"\",\"structure\":\"\",\"function\":\"\"},"
    "\"groups\":[1,2],\"aliases\":[\"别名\"]}]}"
)


def build_kind_merge_prompt(kind, candidate_lines, existing_names=None,
                            existing_desc=None, auto_add=True):
    cands = "\n".join(candidate_lines)
    names = [str(x).strip() for x in (existing_names or []) if str(x).strip()]
    if names:
        desc = existing_desc or {}
        listing = []
        for n in names:
            d = str(desc.get(n, "") or "").strip().replace("\n", " ")[:120]
            listing.append("- " + n + ("：" + d if d else ""))
        if auto_add:
            extra = ("\n本项目已有类别（仅作命名参考，可按本质规则合并/改名/忽略）：\n"
                     + "\n".join(listing) + "\n")
        else:
            extra = ("\n本项目只允许使用以下已有类别：name 必须逐字取自以下清单，"
                     "可把多个候选组归入同一已有类别，不得新增类别名：\n"
                     + "\n".join(listing) + "\n")
    else:
        extra = ""
    return (KIND_MERGE_PROMPT.replace("{nr}", str(len(candidate_lines)))
            .replace("{kind}", str(kind)).replace("{candidates}", cands)
            .replace("{extra}", extra))


def pipeline_signature_v2(cfg=None):
    """v2 提示词/流程指纹（用于识别旧状态）。提示词变更即失效旧状态。"""
    raw = "\n".join([DETECT_PROMPT, DETECT_MISS_PROMPT, KIND_REPAIR_PROMPT,
                      KIND_MERGE_PROMPT, DESCRIBE_PROMPT, LEXICON_PROMPT,
                      CLASSIFY_PROMPT, CLASS_CONFIRM_PROMPT, GAP_CHECK_PROMPT,
                      str((cfg or {}).get("model", ""))])
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]
