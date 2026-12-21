package com.aisop.scanner

import android.util.Log
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/** 场景参数库中的一条记录（已解析为类型化参数） */
data class ScenarioEntry(val profile: ScenarioProfile, val updatedAt: String)

/** 应用场景后的完整运行期配置 */
data class AppliedScenario(
    val profile: ScenarioProfile,
    val settings: AppSettings,
    val llm: LlmConfig
)

/**
 * 场景参数仓库：统一负责场景的加载、应用、保存与版本迁移。
 * 所有磁盘操作在 IO 线程完成，调用方只拿到结果后更新 UI 状态。
 */
class ScenarioRepository(
    private val store: ScenarioStore,
    private val settingsStore: SettingsStore,
    private val llmStore: LlmConfigStore
) {
    private val tag = "AISOP"

    /** 首次运行写入预制场景；旧版场景统一补齐字段并迁移到当前 schema */
    suspend fun seedAndMigrate(settings: AppSettings, llm: LlmConfig): List<ScenarioEntry> =
        withContext(Dispatchers.IO) {
            val now = nowStamp()
            val base = ScenarioProfile.fromRuntime(ScanProfile.DEFAULT_NAME, settings, llm)
            val defaults = defaultProfiles(base)
            val existingNames = HashSet<String>()
            for (row in store.list()) {
                existingNames.add(row.name)
                val profile = migrateRow(row, base, defaults)
                store.upsert(row.name, profile.toJson(), row.updatedAt.ifBlank { now })
            }
            for (p in defaults) {
                if (p.name !in existingNames) {
                    store.upsert(p.name, p.toJson(), now)
                }
            }
            listInternal(base)
        }

    suspend fun listEntries(): List<ScenarioEntry> = withContext(Dispatchers.IO) {
        val settings = settingsStore.load()
        val base = ScenarioProfile.fromRuntime(
            settings.scenarioName, settings, llmStore.load()
        )
        listInternal(base)
    }

    suspend fun get(name: String): ScenarioProfile? = withContext(Dispatchers.IO) {
        val row = store.getByName(name) ?: return@withContext null
        ScenarioProfile.fromJson(row.name, row.config)
            ?.copy(name = row.name)?.sanitized()
    }

    /** 应用场景：把参数写入设置与大模型配置，返回完整运行期配置 */
    suspend fun apply(name: String): AppliedScenario? = withContext(Dispatchers.IO) {
        val row = store.getByName(name) ?: return@withContext null
        val profile = ScenarioProfile.fromJson(row.name, row.config)
            ?.copy(name = row.name)?.sanitized()
            ?: return@withContext null
        val newSettings = profile.toAppSettings(settingsStore.load())
        val llm = profile.toLlmConfig()
        settingsStore.save(newSettings)
        llmStore.save(llm)
        AppliedScenario(profile, newSettings, llm)
    }

    /** 把当前运行参数保存到指定场景（同名覆盖） */
    suspend fun saveCurrent(
        name: String,
        settings: AppSettings,
        llm: LlmConfig
    ): ScenarioEntry = withContext(Dispatchers.IO) {
        val profile = ScenarioProfile.fromRuntime(name, settings, llm)
        val now = nowStamp()
        store.upsert(name, profile.toJson(), now)
        ScenarioEntry(profile, now)
    }

    private fun migrateRow(
        row: Scenario,
        base: ScenarioProfile,
        defaults: List<ScenarioProfile>
    ): ScenarioProfile {
        val root = runCatching { JSONObject(row.config) }.getOrNull()
        var profile = ScenarioProfile.fromJson(row.name, row.config)
        if (profile == null) {
            Log.w(tag, "scenario '${row.name}' config corrupted, restoring default")
            profile = defaults.firstOrNull { it.name == row.name } ?: base.copy(name = row.name)
        }
        // 预制场景的取景/横屏行为是产品约束，升级时统一校正，避免旧版本缺字段导致语义漂移
        profile = when (row.name) {
            "通用" -> profile.copy(roiEnabled = false, forceLandscape = false)
            "条码识别" -> profile.copy(roiEnabled = true, forceLandscape = false)
            ScanProfile.DEFAULT_NAME -> profile.copy(roiEnabled = true, forceLandscape = true)
            else -> {
                if (root != null && !root.has("forceLandscape") &&
                    row.name == ScanProfile.DEFAULT_NAME
                ) {
                    profile.copy(forceLandscape = true)
                } else {
                    profile
                }
            }
        }
        // schema v1 → v2：通用/条码识别不需要 1mm 细节，降为 1080p、1× 以减少单帧耗时；
        // 线缆场景保持 4096×2296 + 3×。迁移只做一次，之后以用户保存的场景参数为准
        val oldSchema = root?.optInt("schema", 1) ?: 1
        if (oldSchema < 2 && row.name in setOf("通用", "条码识别")) {
            profile = profile.copy(
                width = ScanProfile.FAST_WIDTH,
                height = ScanProfile.FAST_HEIGHT,
                zoom = 1f
            )
        }
        // schema v2 → v3：自动取景（铜线定位→放大→对焦→稳定自动拍）只在线缆场景默认开启
        if (oldSchema < 3) {
            profile = profile.copy(autoAim = row.name == ScanProfile.DEFAULT_NAME)
        }
        // schema v3 → v4：线缆场景默认提示词改为「只输出一次长码 + 一次短码」
        if (oldSchema < 4 && row.name == ScanProfile.DEFAULT_NAME) {
            profile = profile.copy(llmPrompt = LlmClient.CABLE_PROMPT)
        }
        // schema v4 → v5：线缆场景本地 OCR 效果差，默认关闭（只走大模型，仍可手动打开）
        if (oldSchema < 5 && row.name == ScanProfile.DEFAULT_NAME) {
            profile = profile.copy(ocrEnabled = false)
        }
        // schema v5 → v6：线缆场景预制接口切换到新 API + qwen4-35b-a3b（提示词保留用户自己的）
        if (oldSchema < 6 && row.name == ScanProfile.DEFAULT_NAME) {
            profile = profile.copy(
                llmUrl = ScanProfile.LLM_URL,
                llmModel = ScanProfile.LLM_MODEL,
                llmToken = TokenCipher.decrypt(ScanProfile.LLM_TOKEN_ENC)
            )
        }
        // schema v6 → v7：线缆场景默认分辨率降为 2K（2560×1440）。4K 实际落到 4:3 12.6MP，
        // 大模型输入统一缩到 1600 长边没有画质收益，转换与内存开销却大得多
        if (oldSchema < 7 && row.name == ScanProfile.DEFAULT_NAME) {
            profile = profile.copy(
                width = ScanProfile.HIGH_WIDTH,
                height = ScanProfile.HIGH_HEIGHT
            )
        }
        // schema v7 → v8：本机 OCR 在真机上单次耗时约 1.4s，预制场景默认关闭（仍可手动打开）
        if (oldSchema < 8 && row.name in ScanProfile.PRESET_NAMES) {
            profile = profile.copy(ocrEnabled = false)
        }
        // 预制接口下发到旧设备：只补空白的地址/模型/令牌，已配置的值一律不动
        if (row.name == ScanProfile.DEFAULT_NAME) {
            profile = profile.copy(
                llmUrl = profile.llmUrl.ifBlank { ScanProfile.LLM_URL },
                llmModel = profile.llmModel.ifBlank { ScanProfile.LLM_MODEL },
                llmToken = profile.llmToken.ifBlank {
                    TokenCipher.decrypt(ScanProfile.LLM_TOKEN_ENC)
                }
            )
        }
        return profile.copy(name = row.name).sanitized()
    }

    private fun listInternal(base: ScenarioProfile): List<ScenarioEntry> =
        store.list().mapNotNull { row ->
            val profile = ScenarioProfile.fromJson(row.name, row.config)
                ?.copy(name = row.name)?.sanitized()
                ?: base.copy(name = row.name).sanitized()
            ScenarioEntry(profile, row.updatedAt)
        }.sortedBy {
            val i = ScanProfile.PRESET_NAMES.indexOf(it.profile.name)
            if (i < 0) Int.MAX_VALUE else i
        }

    private fun defaultProfiles(base: ScenarioProfile): List<ScenarioProfile> = listOf(
        base.copy(
            name = "通用",
            llmEnabled = false,
            ocrEnabled = false,
            barcodeEnabled = true,
            roiEnabled = false,
            forceLandscape = false,
            width = ScanProfile.FAST_WIDTH,
            height = ScanProfile.FAST_HEIGHT,
            zoom = 1f,
            autoAim = false,
            llmPrompt = ""
        ),
        base.copy(
            name = "条码识别",
            llmEnabled = false,
            ocrEnabled = false,
            barcodeEnabled = true,
            roiEnabled = true,
            forceLandscape = false,
            width = ScanProfile.FAST_WIDTH,
            height = ScanProfile.FAST_HEIGHT,
            zoom = 1f,
            autoAim = false,
            llmPrompt = ""
        ),
        base.copy(
            name = ScanProfile.DEFAULT_NAME,
            llmEnabled = true,
            llmUrl = ScanProfile.LLM_URL,
            llmModel = ScanProfile.LLM_MODEL,
            llmToken = TokenCipher.decrypt(ScanProfile.LLM_TOKEN_ENC),
            ocrEnabled = false,
            barcodeEnabled = true,
            roiEnabled = true,
            forceLandscape = true,
            zoom = ScanProfile.ZOOM,
            width = ScanProfile.HIGH_WIDTH,
            height = ScanProfile.HIGH_HEIGHT,
            autoAim = true,
            llmPrompt = LlmClient.CABLE_PROMPT
        )
    ).map { it.sanitized() }

    private fun nowStamp(): String =
        SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US).format(Date())
}