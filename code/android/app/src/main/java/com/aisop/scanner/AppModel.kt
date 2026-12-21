package com.aisop.scanner

import android.content.Context
import android.graphics.Bitmap
import android.provider.Settings
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

class AppModel(private val context: Context) {
    private val store = SettingsStore(context)

    var settings by mutableStateOf(store.load())
        private set
    var license by mutableStateOf(LicenseInfo())
        private set
    var page by mutableStateOf(Page.Start)
    var modelsReady by mutableStateOf(false)
        private set
    var startupError by mutableStateOf("")
        private set

    val baseDir: String =
        (context.getExternalFilesDir(null) ?: context.filesDir).absolutePath
    val modelDir: String get() = File(baseDir, "models").absolutePath

    // 历史记录本地库（支持删除 / 同步状态）与同步接口配置
    val recordsStore = RecordsStore(context, baseDir)
    val syncConfigStore = SyncConfigStore(context)
    // 大模型识别配置
    val llmConfigStore = LlmConfigStore(context)
    // 场景参数库（按场景名称保存一份识别参数）
    val scenarioStore = ScenarioStore(context)
    val scenarioRepository = ScenarioRepository(scenarioStore, store, llmConfigStore)

    suspend fun initialize() {
        withContext(Dispatchers.IO) {
            try {
                val androidId = Settings.Secure.getString(
                    context.contentResolver,
                    Settings.Secure.ANDROID_ID
                ) ?: "unknown"
                NativeBridge.nativeSetBaseDir(baseDir, androidId)
                prepareModels()
                // 把已有审计清单回填进历史记录库（升级前的记录也能看到/删除/同步）
                recordsStore.backfill()
                // 首次运行写入预制场景，并把旧版场景迁移到当前 schema
                scenarioRepository.seedAndMigrate(settings, llmConfigStore.load())
                // 旧版默认开启本地 OCR；升级后一次性默认关闭（之后用户可手动再打开）
                if (!store.isOcrDefaultMigrated()) {
                    if (settings.ocrEnabled) {
                        withContext(Dispatchers.Main) {
                            update { it.copy(ocrEnabled = false) }
                        }
                    }
                    store.markOcrDefaultMigrated()
                }
                // 条码识别恢复默认开启（一次性；之后用户可手动关闭）
                if (!store.isBarcodeDefaultMigrated()) {
                    if (!settings.barcodeEnabled) {
                        withContext(Dispatchers.Main) {
                            update { it.copy(barcodeEnabled = true) }
                        }
                    }
                    store.markBarcodeDefaultMigrated()
                }
                // 升级/启动时同步当前场景里影响取景的字段，避免旧配置残留
                val selected = scenarioRepository.get(settings.scenarioName)
                if (selected != null) {
                    // 运行期大模型配置为空白时采纳当前场景的预制接口（只补空白，不覆盖已配置）
                    val llmNow = llmConfigStore.load()
                    if (selected.llmReady && llmNow.url.isBlank() && llmNow.model.isBlank()) {
                        llmConfigStore.save(selected.toLlmConfig())
                    } else if (settings.scenarioName == ScanProfile.DEFAULT_NAME &&
                        selected.llmReady && !llmConfigStore.isPresetQwen35Migrated()
                    ) {
                        // 线缆场景预制切换到新接口 + qwen4-35b-a3b：旧设备一次性覆盖地址/模型/令牌
                        // （保留用户自己的提示词与开关）
                        llmConfigStore.save(
                            llmNow.copy(
                                url = selected.llmUrl,
                                model = selected.llmModel,
                                token = selected.llmToken
                            )
                        )
                    }
                    if (!llmConfigStore.isPresetQwen35Migrated()) {
                        llmConfigStore.markPresetQwen35Migrated()
                    }
                    val needSync = selected.roiEnabled != settings.roiEnabled ||
                        selected.forceLandscape != settings.forceLandscape ||
                        selected.stripW != settings.stripW ||
                        selected.stripH != settings.stripH ||
                        selected.width != settings.width ||
                        selected.height != settings.height ||
                        selected.zoom != settings.zoom ||
                        selected.autoAim != settings.autoAim
                    if (needSync) {
                        withContext(Dispatchers.Main) {
                            update {
                                it.copy(
                                    roiEnabled = selected.roiEnabled,
                                    forceLandscape = selected.forceLandscape,
                                    stripW = selected.stripW,
                                    stripH = selected.stripH,
                                    width = selected.width,
                                    height = selected.height,
                                    zoom = selected.zoom,
                                    autoAim = selected.autoAim
                                )
                            }
                        }
                    }
                }
                val lic = parseLicense(NativeBridge.nativeLicenseJson())
                withContext(Dispatchers.Main) {
                    license = lic
                    modelsReady = true
                }
            } catch (t: Throwable) {
                withContext(Dispatchers.Main) {
                    startupError = t.message ?: "初始化失败"
                }
            }
        }
    }

    private fun prepareModels() {
        val dir = File(baseDir, "models")
        if (!dir.exists()) dir.mkdirs()
        val names = listOf(
            "PP-OCRv6_det_small.onnx",
            "PP-OCRv6_rec_small.onnx",
            "ppocrv6_keys.txt"
        )
        for (name in names) {
            val target = File(dir, name)
            if (target.exists() && target.length() > 0L) continue
            context.assets.open("models/$name").use { input ->
                target.outputStream().use { output -> input.copyTo(output, 64 * 1024) }
            }
        }
    }

    fun update(block: (AppSettings) -> AppSettings) {
        settings = block(settings)
        store.save(settings)
    }

    fun refreshLicense() {
        // 原生调用失败（异常/OOM）不能影响界面，退回默认状态
        license = runCatching { parseLicense(NativeBridge.nativeLicenseJson()) }
            .getOrElse { LicenseInfo(message = "授权状态读取失败") }
    }

    fun activate(code: String): Pair<Boolean, String> {
        return try {
            val o = JSONObject(NativeBridge.nativeActivate(code))
            if (o.optBoolean("ok")) {
                refreshLicense()
                true to o.optString("message", "注册成功")
            } else {
                false to o.optString("error", "注册失败")
            }
        } catch (t: Throwable) {
            false to (t.message ?: "注册失败")
        }
    }

    /** 当前运行参数（未保存的场景快照） */
    fun currentProfile(): ScenarioProfile =
        ScenarioProfile.fromRuntime(settings.scenarioName, settings, llmConfigStore.load())

    /** 应用场景；磁盘操作在仓库内切 IO，状态更新回到主线程 */
    suspend fun applyScenario(name: String): ScenarioProfile? {
        val applied = scenarioRepository.apply(name) ?: return null
        settings = applied.settings
        return applied.profile
    }

    /** 把当前参数保存到指定场景（同名覆盖） */
    suspend fun saveScenario(name: String = settings.scenarioName): ScenarioEntry? =
        scenarioRepository.saveCurrent(name, settings, llmConfigStore.load())

    /** 读取全部场景（已解析、排序） */
    suspend fun scenarioEntries(): List<ScenarioEntry> = scenarioRepository.listEntries()

    /** 保存识别结果（本机条码/OCR 与大模型文字可合并）：截图 + 历史记录 + 按配置自动上报 */
    /** 导出全部历史记录为 xlsx（含截图缩略图与用时），返回保存位置 */
    suspend fun exportRecordsXlsx(records: List<StoredRecord>): String? =
        withContext(Dispatchers.IO) {
            try {
                val bytes = XlsxExporter.build(records)
                val name = "aisop_records_" +
                    SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date()) + ".xlsx"
                XlsxExporter.save(context, name, bytes)
            } catch (e: Exception) {
                null
            }
        }

    suspend fun saveRecognitionResult(
        text: String,
        codes: List<BarcodeBox> = emptyList(),
        ocr: List<OcrBox> = emptyList(),
        bitmap: Bitmap?,
        focusMs: Long = 0,
        ocrMs: Long = 0,
        totalMs: Long = 0
    ): Boolean {
        val profile = currentProfile()
        val scenarioName = profile.name
        val profileSnapshot = profile.auditJson()
        return withContext(Dispatchers.IO) {
            val stamp = SimpleDateFormat("yyyyMMdd_HHmmssSSS", Locale.US).format(Date())
            val dir = File(baseDir, "captures/$stamp")
            dir.mkdirs()
            val merged = codes.isNotEmpty() || ocr.isNotEmpty()
            val file = File(dir, if (merged) "snap_001_merge.jpg" else "snap_001_llm.jpg")
            if (bitmap != null) {
                runCatching {
                    FileOutputStream(file).use { out ->
                        bitmap.compress(Bitmap.CompressFormat.JPEG, 92, out)
                    }
                }
            }
            val time = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US).format(Date())
            val codesArr = JSONArray()
            codes.forEach { c ->
                codesArr.put(JSONObject().put("type", c.type).put("data", c.data))
            }
            val ocrArr = JSONArray()
            ocr.forEach { o ->
                ocrArr.put(JSONObject().put("text", o.text).put("score", o.score.toDouble()))
            }
            val dataObj = JSONObject().put("codes", codesArr).put("ocr", ocrArr)
            val llmExtra = llmExtraLines(text, ocr.map { it.text }, codes.map { it.data })
            if (llmExtra.isNotBlank()) dataObj.put("llm", llmExtra)
            val data = dataObj.toString()
            val type = if (merged) "识别" else "文字"
            val source = when {
                merged && text.isNotBlank() -> "merge"
                merged -> "local"
                else -> "llm"
            }
            val id = recordsStore.insert(
                stamp, time, type, data, file.absolutePath,
                scenarioName, source, profileSnapshot, focusMs, ocrMs, totalMs
            )
            if (id > 0) {
                val cfg = syncConfigStore.load()
                if (cfg.url.isNotBlank()) {
                    val rec = StoredRecord(
                        id = id,
                        taskCode = stamp,
                        time = time,
                        type = type,
                        data = data,
                        snapshot = file.absolutePath,
                        synced = false,
                        syncedAt = "",
                        scenario = scenarioName,
                        source = source,
                        profile = profileSnapshot,
                        focusMs = focusMs,
                        ocrMs = ocrMs,
                        totalMs = totalMs
                    )
                    if (SyncClient.push(cfg, rec)) {
                        recordsStore.markSynced(listOf(id), SyncClient.nowStamp())
                    }
                }
            }
            id > 0
        }
    }
}