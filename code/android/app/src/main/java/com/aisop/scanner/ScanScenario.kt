package com.aisop.scanner

import org.json.JSONArray
import org.json.JSONObject

/**
 * 一个识别场景的完整参数（类型化模型）。
 *
 * 场景参数同时决定：本机 OCR/条码、是否启用大模型、待识别区域、变焦、
 * 分辨率、取景框比例以及是否强制横屏。新增场景只需构造一份 Profile，
 * 不再依赖散落的布尔开关或场景名称判断。
 */
data class ScenarioProfile(
    val schema: Int = CURRENT_SCHEMA,
    val name: String,
    val llmEnabled: Boolean,
    val llmUrl: String,
    val llmModel: String,
    val llmToken: String,
    val llmTimeoutSec: Int,
    val llmEnableThinking: Boolean,
    val llmPrompt: String = "",
    val ocrEnabled: Boolean,
    val barcodeEnabled: Boolean,
    val symbologies: Set<String>,
    val roiEnabled: Boolean,
    val forceLandscape: Boolean,
    val width: Int,
    val height: Int,
    val zoom: Float,
    val stripW: Float,
    val stripH: Float,
    val autoAim: Boolean = false
) {
    /** 大模型配置完整时才真正走大模型，否则回退本机识别 */
    val llmReady: Boolean
        get() = llmEnabled && llmUrl.isNotBlank() && llmModel.isNotBlank()

    /** 当前至少有一种识别方式可用 */
    val hasRecognizer: Boolean
        get() = ocrEnabled || barcodeEnabled || llmReady

    fun toLlmConfig(): LlmConfig = LlmConfig(
        enabled = llmEnabled,
        url = llmUrl,
        model = llmModel,
        token = llmToken,
        timeoutSec = llmTimeoutSec,
        prompt = llmPrompt
    )

    /** 应用到运行期设置（保留相机、演示模式等设备级字段） */
    fun toAppSettings(base: AppSettings): AppSettings = base.copy(
        scenarioName = name,
        width = width,
        height = height,
        zoom = zoom,
        ocrEnabled = ocrEnabled,
        barcodeEnabled = barcodeEnabled,
        symbologies = symbologies,
        roiEnabled = roiEnabled,
        forceLandscape = forceLandscape,
        stripW = stripW,
        stripH = stripH,
        autoAim = autoAim
    )

    /** 参数越界或损坏时收敛到安全范围，保证生产环境不会因配置异常启动失败 */
    fun sanitized(): ScenarioProfile {
        val safeName = name.trim().ifEmpty { ScanProfile.DEFAULT_NAME }
        val syms = symbologies.map { it.trim() }.filter { it in ALL_SYMBOLOGIES }.toSet()
            .ifEmpty { ALL_SYMBOLOGIES.toSet() }
        return copy(
            schema = CURRENT_SCHEMA,
            name = safeName,
            llmUrl = llmUrl.trim(),
            llmModel = llmModel.trim(),
            llmToken = llmToken.trim(),
            llmTimeoutSec = llmTimeoutSec.coerceIn(5, 300),
            llmPrompt = llmPrompt.trim(),
            symbologies = syms,
            width = width.coerceIn(320, 8192),
            height = height.coerceIn(240, 8192),
            zoom = zoom.coerceIn(0.5f, 20f),
            stripW = stripW.coerceIn(0.2f, 1f),
            stripH = stripH.coerceIn(0.05f, 0.9f)
        )
    }

    fun toJson(): String = JSONObject()
        .put("schema", CURRENT_SCHEMA)
        .put("name", name)
        .put(
            "llm", JSONObject()
                .put("enabled", llmEnabled)
                .put("url", llmUrl)
                .put("model", llmModel)
                .put("token", TokenCipher.encrypt(llmToken))
                .put("timeoutSec", llmTimeoutSec)
                .put("enableThinking", llmEnableThinking)
                .put("prompt", llmPrompt)
        )
        .put("ocrEnabled", ocrEnabled)
        .put("barcodeEnabled", barcodeEnabled)
        .put("roiEnabled", roiEnabled)
        .put("forceLandscape", forceLandscape)
        .put("autoAim", autoAim)
        .put("symbologies", JSONArray(symbologies.sorted()))
        .put(
            "camera", JSONObject()
                .put("width", width)
                .put("height", height)
                .put("zoom", zoom.toDouble())
        )
        .put(
            "strip", JSONObject()
                .put("widthRatio", (stripW * 1000f).toInt() / 1000.0)
                .put("heightRatio", (stripH * 1000f).toInt() / 1000.0)
        )
        .toString()

    /** 写入识别记录参数快照时使用：不落令牌 */
    fun auditJson(): String = JSONObject(toJson()).apply {
        optJSONObject("llm")?.put("token", "")
    }.toString()

    companion object {
        const val CURRENT_SCHEMA = 8

        fun fromRuntime(name: String, settings: AppSettings, llm: LlmConfig): ScenarioProfile =
            ScenarioProfile(
                name = name,
                llmEnabled = llm.enabled,
                llmUrl = llm.url,
                llmModel = llm.model,
                llmToken = llm.token,
                llmTimeoutSec = llm.timeoutSec,
                llmEnableThinking = ScanProfile.LLM_ENABLE_THINKING,
                llmPrompt = llm.prompt,
                ocrEnabled = settings.ocrEnabled,
                barcodeEnabled = settings.barcodeEnabled,
                symbologies = settings.symbologies,
                roiEnabled = settings.roiEnabled,
                forceLandscape = settings.forceLandscape,
                width = settings.width,
                height = settings.height,
                zoom = settings.zoom,
                stripW = settings.stripW,
                stripH = settings.stripH,
                autoAim = settings.autoAim
            ).sanitized()

        /**
         * 兼容旧版场景 JSON：缺字段用默认值补齐，损坏时返回 null 由上层回退。
         * 旧版没有 schema 字段，按 v1 读取。
         */
        fun fromJson(name: String, json: String): ScenarioProfile? {
            val root = runCatching { JSONObject(json) }.getOrNull() ?: return null
            val llm = root.optJSONObject("llm")
            val camera = root.optJSONObject("camera")
            val strip = root.optJSONObject("strip")
            val syms = root.optJSONArray("symbologies")
            val symSet = if (syms != null && syms.length() > 0) {
                val set = LinkedHashSet<String>()
                for (i in 0 until syms.length()) {
                    val s = syms.optString(i)
                    if (s.isNotBlank()) set.add(s)
                }
                set
            } else {
                ALL_SYMBOLOGIES.toSet()
            }
            return ScenarioProfile(
                schema = root.optInt("schema", CURRENT_SCHEMA),
                name = root.optString("name", name).ifBlank { name },
                llmEnabled = llm?.optBoolean("enabled", false) ?: false,
                llmUrl = llm?.optString("url", "") ?: "",
                llmModel = llm?.optString("model", "") ?: "",
                llmToken = TokenCipher.decrypt(llm?.optString("token", "") ?: ""),
                llmTimeoutSec = llm?.optInt("timeoutSec", 60) ?: 60,
                llmEnableThinking = llm?.optBoolean(
                    "enableThinking", ScanProfile.LLM_ENABLE_THINKING
                ) ?: ScanProfile.LLM_ENABLE_THINKING,
                llmPrompt = llm?.optString("prompt", "") ?: "",
                ocrEnabled = root.optBoolean("ocrEnabled", false),
                barcodeEnabled = root.optBoolean("barcodeEnabled", true),
                symbologies = symSet,
                roiEnabled = root.optBoolean("roiEnabled", true),
                forceLandscape = root.optBoolean("forceLandscape", false),
                width = camera?.optInt("width", 4096) ?: 4096,
                height = camera?.optInt("height", 2296) ?: 2296,
                zoom = camera?.optDouble("zoom", ScanProfile.ZOOM.toDouble())?.toFloat()
                    ?: ScanProfile.ZOOM,
                stripW = strip?.optDouble("widthRatio", ScanProfile.STRIP_W.toDouble())
                    ?.toFloat() ?: ScanProfile.STRIP_W,
                stripH = strip?.optDouble("heightRatio", ScanProfile.STRIP_H.toDouble())
                    ?.toFloat() ?: ScanProfile.STRIP_H,
                autoAim = root.optBoolean("autoAim", false)
            ).sanitized()
        }
    }
}