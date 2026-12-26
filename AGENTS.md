# Agent 开发规范（aisop 仓库 · 强制）

版本：2026-12-23 v2。适用对象：所有在本仓库执行编码任务的 Agent 与开发者。
适用目录：全仓库；`code/trainer`（标注训练器）为本文重点约束对象。
效力：本文条款为默认强制约定。仅当用户以明确指令临时豁免时方可偏离，
且豁免只对该次任务生效，不得沉淀为惯例。

---

## 1. 术语与计量

- **物理行**：文件按 `\n` 切分的行数，含空行、注释、docstring。计量命令见附录 A。
- **模块**：一个 `.py` 文件。**包**：含 `__init__.py` 的目录。
- **职责**：模块对外承诺完成的一类工作（如「找框与品类确认」「跨品类归并」）。
  一个模块只允许一个主职责；辅助函数服务于该主职责。
- **对外出口**：包 `__init__.py` 中显式 re-export 的符号集合，是其他包唯一允许依赖的面。
- **行为改动**：任何可被测试或真实运行观测到的输出/流程变化（含阈值、提示词、日志文案以外的逻辑）。
- **纯移动**：仅改变符号所在文件与 import 关系，符号体逐字不变。

## 2. 文件规模红线

| 级别 | 阈值 | 处置 |
| --- | --- | --- |
| 红线 | 单 `.py` > 1000 行 | 禁止提交；禁止在该文件新增任何逻辑 |
| 预警 | 单 `.py` ≥ 800 行 | 本次改动若需新增逻辑，必须先拆分到 < 800 行再新增 |
| 豁免 | 无 | 数据文件、生成物不适用本表；`.py` 一律适用，含测试 |

执行细则：

1. 动手前先计量目标文件行数（附录 A）。已超红线者，第一动作是拆分，不是写新功能。
2. 拆分完成后每个产物模块必须 < 1000 行，且主职责模块建议 ≤ 800 行留余量。
3. 测试文件按被测主题拆分：`tests/test_<模块>_<主题>.py`；共享夹具放
   `tests/<模块>_fixtures.py`（不含 `Test*` 类，不被 discover 误收）。
4. 每次提交前运行附录 A 命令，输出必须为空；不为空即视为验证失败，不得提交。
5. 行数不得靠「删空行/压注释/合并语句」规避；拆分必须按第 3 节职责切分。

## 3. 拆分规程（纯移动，七步）

1. **盘点**：列出目标文件全部顶层符号（常量/函数/类）及其调用方（含测试中的
   `模块._私有名` 直接引用），形成「符号 → 去向」清单后再动手。
2. **分组**：按职责把符号分到新模块；被 ≥2 个新模块共用的符号放入既有公共模块
   （`geometry.py` / `imaging.py` / `kindmerge.py` / `dictionary.py` 等）或新建
   `<包>/_shared.py`；禁止新模块之间互相 import 私有符号形成环。
3. **逐字移动**：符号体（含 docstring/注释）原样搬运；不改名、不改签名、不改逻辑、
   不顺手修 bug、不调整常量值。
4. **修 import**：新模块补齐自身依赖；原模块删除已移走符号的定义。
5. **保出口**：
   - 包 `__init__.py` 的既有 re-export 全部保持可用；
   - 原模块对「被外部以 `原模块.符号` 方式引用」的符号（尤其测试里的
     `pipeline._xxx`）以 `from .新模块 import 符号` 形式保留可访问性；
   - mixin 类拆分时保留原类名，改为组合子类（如
     `class MaterialMixin(MaterialCrudMixin, MaterialArtifactsMixin): pass`），
     使 `from ... import MaterialMixin` 与 App 基类列表均不需改动。
6. **验证**：全量测试绿（第 5 节）+ 附录 A 行数为空 + `py_compile` 全部改动文件。
7. **独立提交**：拆分单独一次 commit（message 前缀 `refactor(...)`），
   不得与行为改动混在同一次提交；行为改动另起 commit。

禁止事项：兼容 shim、改名后保留的旧别名变量、「已迁移」注释、为拆分而新增的
抽象层/转发函数（re-export 与 mixin 组合除外）、拆分期间顺手重构。

## 4. 架构边界与依赖方向

依赖只允许沿下列方向，反向与跨层直连一律禁止：

```
trainer_ui (Tk)  ──>  ltcore.llm_v2 / ltcore.llm / ltcore.media / ltcore.db
ltcore.llm_v2    ──>  ltcore.llm / ltcore.config / ltcore.paths
ltcore.*         ──X  trainer_ui、Tkinter、sqlite 直连
```

1. `ltcore` 不 import Tk、不直接打开数据库；存储/缓存以参数对象传入
   （`cache`、`project_store` 等），由 UI 层注入。
2. `trainer_ui/mixins/*` 不持有独立状态：全部状态经 `self` 共享 App；
   一个 mixin 一个功能域；mixin 之间不互相 import，组合发生在 App 基类或 mixin 组合类。
3. 提示词文本只允许出现在 `ltcore/llm_v2/prompts.py`（及 `ltcore/config.py` 的
   预制提示词常量）；流程代码禁止内联多行提示词。
4. 阈值/上限/开关常量集中于模块头部或 `ltcore/config.py`；流程中禁止魔数。
5. v2 标注：类别命名与 `kind` 品类判定只依据每个框自身的属性与裁剪图，禁止把轨迹或
   跨帧实例关联特征本身作为命名/归类依据；允许基于几何连续性 + 旋转鲁棒外观特征（感知哈希、
   ReID 旋转平均原型等）做跨帧实例关联，用于候选多视图聚合、同一性取证与最终类别一致性校正
   （同实例多框类别冲突时并入主导类或转复核）；也允许以框自身外观/属性为主证据、时间不重叠与
   小间隔为约束的图扩散聚类，用于归并同类物料与续接展示轨迹。`kind` 必须为具体品类，禁止空与
   「其他/未知/未分类/物料/物体」占位；品类词表只保留最终在用 kind。
6. 私有符号（`_` 前缀）只允许本模块与同包测试访问；跨包使用必须提升为包出口。

## 5. 测试与验证门禁

1. 命令（唯一全量入口）：

   ```powershell
   D:\app\anaconda\python.exe -m unittest discover -s D:\diy\aisop\code\trainer\tests
   ```

2. 门禁顺序：`py_compile` 改动文件 → 全量测试绿 → 行数自查为空 → 才允许谈「完成」。
3. 行为修复必须附回归测试：先复现失败、再修复、再绿；测试命名
   `test_<行为>_<期望>`，断言具体值而非仅「不报错」。
4. 标注算法/提示词/阈值改动：单元测试绿之外必须真实批量重跑
   （复用找框缓存的无头脚本或 UI 批量），核对类别清单、各类框数/帧数、
   复核清单与样例图后才算验证通过。
5. 汇报必须区分「已验证」（附数据）与「未验证」（附原因）；禁止把推断写成实测。
6. 测试不得依赖网络/真实大模型：LLM 调用一律 mock（既有 `_patch_llm` 模式）。
7. **PRD 同步门禁**：任何代码、算法、提示词、界面、数据模型、配置或架构改动完成后，
   必须同步更新 `docs/视觉标准化系统_标注训练_PRD.md`（受影响流程/功能/数据模型/决策/术语，
   并递增文档版本号、日期与变更记录），再进行 commit；PRD 未更新视为门禁未通过。
   仅是 PRD 自身修订时单独提交 `docs(prd): …`。

## 6. 编码风格

1. 注释、docstring、日志、UI 文案、commit message、对用户的回复一律中文。
2. 注释只写不自明的逻辑（ why ），不复述代码；不给未改动代码补注释/类型标注。
3. 命名沿用既有风格：私有辅助 `_snake_case`，mixin `XxxMixin`，常量 `UPPER_SNAKE`。
4. 错误处理只在系统边界（用户输入、外部 API、文件/DB IO）做；内部信任框架保证，
   不为不可能场景加防御分支。
5. 死代码即删：重构后不再被引用的函数/常量/导入立即删除，不留「以后可能用」。
6. 不新增一次性 helper/抽象；最小复杂度优先。

## 7. 部署与运行

1. 源码唯一位置 `code/trainer`；`output/windows/trainer` 是部署副本。
   **禁止直接编辑部署副本**；改源码 → 同步 → 核对 → 重启。
2. 同步后逐文件 `Get-FileHash`（MD5 即可）核对源/部署一致，输出 same=True 才算同步完成。
3. 重启训练器：先确认无残留 `pythonw` 训练器进程，再经 WMI 启动：

   ```powershell
   Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
     CommandLine='"D:\app\anaconda\pythonw.exe" "label_trainer.py"';
     CurrentDirectory='D:\diy\aisop\output\windows\trainer' }
   ```

   确认返回 ReturnValue=0、PID 存活、`trainer.log` 出现项目加载与「系统就绪」。
4. `trainer.db` 含用户数据：排查用只读连接；写入只经既有 Store API；
   禁止手工 SQL 改业务表（缓存表清理除外且需说明）。
5. 临时脚本/调试输出/拼图/日志放系统临时目录（`$env:TEMP`），不进仓库、
   不进 `output/projects`；交付物才落 `d:\diy\aisop` 下用户指定位置。

## 8. Git

1. 提交粒度：一次提交一个意图。拆分=`refactor(范围): …`；修复=`fix(范围): …`；
   功能=`feat(范围): …`；正文中文列要点。
2. 顺序：验证门禁全过（含 PRD 同步更新）→ commit → push。未过门禁禁止提交。
3. 不绕过 hooks；不 force-push main/master；不提交临时脚本与数据产物。
4. 未经用户要求不新建 `*.md`（本规范本身除外）。

## 9. 违规处置

1. 发现红线违规（含遗留）：停止新增逻辑，先按第 3 节拆分；当次任务内完成。
2. 无法当次拆完（如跨包牵连过大）：向用户说明牵连面与拆分方案，取得明确豁免后
   方可继续，且豁免记录写入 commit message 正文。
3. 任何「先堆上以后再拆」的提议默认拒绝。

---

## 附录 A · 行数自查命令

```powershell
Get-ChildItem code\trainer -Recurse -Filter *.py |
  Where-Object { $_.FullName -notmatch '__pycache__' } |
  ForEach-Object { [pscustomobject]@{
      Lines=(Get-Content $_.FullName | Measure-Object -Line).Lines
      Path =$_.FullName.Replace('D:\diy\aisop\code\trainer\','') } } |
  Where-Object Lines -gt 1000 | Sort-Object Lines -Descending
```

## 附录 B · 遗留欠账台账

2026-12-23 四项欠账已全部按第 3 节纯移动拆清（111 项测试全绿、行数自查为空）：

| 原文件 | 拆前行数 | 状态 | 产物模块（拆后行数） |
| --- | --- | --- | --- |
| `ltcore/llm_v2/pipeline.py` | 2238 | 已拆清 | `pipeline.py`(539，仅编排)、`confirm.py`(218)、`bucketjob.py`(171)、`detect.py`(137)、`kindbucket.py`(287)、`globalmerge.py`(422)、`recheck.py`(357，替代 paper.py)、`entity.py`(148)、`writeback.py`(170)、`_shared.py`(116)；共用工具追加至 `geometry.py`/`imaging.py` |
| `trainer_ui/mixins/ai_mixin.py` | 1501 | 已拆清 | `ai_mixin.py`(13，组合类)、`ai_settings_mixin.py`(352)、`ai_manifest_mixin.py`(284)、`ai_batch_mixin.py`(435)、`ai_review_mixin.py`(543) |
| `trainer_ui/mixins/material_mixin.py` | 1049 | 已拆清 | `material_mixin.py`(12，组合类)、`material_tree_mixin.py`(274)、`material_crud_mixin.py`(537)、`material_io_mixin.py`(298) |
| `tests/test_llm_v2.py` | 1402 | 已拆清 | `test_llm_v2_pipeline.py`(539)、`test_llm_v2_detect.py`(260)、`test_llm_v2_ontology.py`(180)、`test_llm_v2_kindmerge.py`(173)、`test_llm_v2_postprocess.py`(153)、`test_llm_v2_dictionary.py`(121)、共享夹具 `v2_fixtures.py`(66) |
| `trainer_ui/dialogs.py` | 1024 | 已拆清 | `dialogs.py`(236，目录选择及原出口)、`video_frame_dialog.py`(201)、`project_dialog.py`(295)、`version_dialog.py`(321) |
| `trainer_ui/mixins/library_mixin.py` | 844 | 已拆清 | `library_mixin.py`(763，图片列表与原出口)、`library_keyframe_mixin.py`(88，关键帧选择与标记) |

备注：`pipeline.py` 已于 2026-12-23 第二轮按阶段抽离辅助逻辑降至 539 行（编排函数保留在
`pipeline.py`，`confirm.py`/`bucketjob.py`/`recheck.py`/`entity.py` 承担阶段职责）；
后续若需向其新增逻辑，仍须按第 2 节预警规则保持单文件 < 800 行。

拆分完成后必须更新本台账（状态改「已拆清」并记录产物模块），台账不清零不销项。
