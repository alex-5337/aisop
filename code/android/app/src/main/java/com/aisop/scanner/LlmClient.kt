package com.aisop.scanner

import android.content.Context
import android.util.Base64
import android.util.Log
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL

/** 大模型（视觉）识别配置：OpenAI 兼容 chat/completions 接口 */
data class LlmConfig(
    val enabled: Boolean = false,
    val url: String = "",
    val model: String = "",
    val token: String = "",
    val timeoutSec: Int = 60,
    /** 识别提示词；为空时使用内置默认（线缆场景有专用默认） */
    val prompt: String = ""
)

class LlmConfigStore(context: Context) {
    private val prefs = context.getSharedPreferences("aisop_llm", Context.MODE_PRIVATE)

    fun load(): LlmConfig = LlmConfig(
        enabled = prefs.getBoolean("enabled", false),
        url = prefs.getString("url", "") ?: "",
        model = prefs.getString("model", "") ?: "",
        token = TokenCipher.decrypt(prefs.getString("token", "") ?: ""),
        timeoutSec = prefs.getInt("timeoutSec", 60),
        prompt = prefs.getString("prompt", "") ?: ""
    )

    fun isPresetQwen35Migrated(): Boolean = prefs.getBoolean("presetQwen35V6", false)

    fun markPresetQwen35Migrated() {
        prefs.edit().putBoolean("presetQwen35V6", true).apply()
    }

    fun save(c: LlmConfig) {
        prefs.edit()
            .putBoolean("enabled", c.enabled)
            .putString("url", c.url)
            .putString("model", c.model)
            .putString("token", TokenCipher.encrypt(c.token))
            .putInt("timeoutSec", c.timeoutSec)
            .putString("prompt", c.prompt)
            .apply()
    }
}

/**
 * 多次识别多数表决结果。
 * text 为空表示未形成多数（votes 列出各候选及票数）；全部请求失败时 error 非空。
 */
data class LlmVoteResult(
    val text: String,
    val votes: List<Pair<String, Int>>,
    val total: Int,
    val error: String = ""
)

/**
 * 大模型识别：图片以 base64 放进 OpenAI 兼容的多模态消息里发送，
 * 要求模型只返回 JSON：{"text":"识别到的全部文字"}，界面只取 text 字段。
 */
object LlmClient {
    private const val PROMPT =
        "你是工业OCR识别引擎。只输出JSON，格式：{\"text\":\"图片中的全部文字，按原样输出并保留换行；" +
            "没有文字时为空字符串\"}。每行只输出一段识别到的文字，不要加编号、项目符号、重复行、" +
            "解释、Markdown代码块或任何其他字段。"

    /**
     * 线缆场景默认提示词：铜缆上同一个短码沿线重复出现，中间夹一串唯一长码，
     * 只让模型各输出一次，避免把重复短码刷屏，也便于后续按格式纠错。
     */
    const val CABLE_PROMPT =
        "你是工业OCR识别引擎，识别铜缆表面的激光刻字。" +
            "线上会重复出现同一个短码（英文字母+数字，最多 4 位，如 H5、P13、A1、J9），" +
            "中间夹着一串唯一的长码。长码由字母和数字组成，格式不唯一：" +
            "常见的是「1位字母+3位数字+2位字母+4位数字」（如 S221ZL2109），" +
            "也可能是纯数字的长编号（如 1234567890），一律以图片实际内容为准。" +
            "只输出JSON，格式：{\"text\":\"长码\\n短码\"}。" +
            "要求：第一行输出完整长码，只输出一次；第二行输出短码，只输出一次，" +
            "不要重复沿线出现的多次。只输出这两行，不要解释、" +
            "Markdown代码块或任何其他字段。"

    /** 界面展示/编辑用的默认提示词（配置里留空时实际生效的那一条） */
    fun defaultPrompt(cable: Boolean): String = if (cable) CABLE_PROMPT else PROMPT

    suspend fun recognize(cfg: LlmConfig, jpeg: ByteArray): Result<String> =
        withContext(Dispatchers.IO) {
            if (cfg.url.isBlank() || cfg.model.isBlank()) {
                return@withContext Result.failure(IllegalStateException("请先配置大模型接口地址和模型名"))
            }
            val systemPrompt = cfg.prompt.ifBlank { PROMPT }
            val timeout = cfg.timeoutSec.coerceIn(5, 180) * 1000
            val conn = try {
                (URL(cfg.url).openConnection() as HttpURLConnection).apply {
                    requestMethod = "POST"
                    connectTimeout = timeout
                    readTimeout = timeout
                    doOutput = true
                    setRequestProperty("Content-Type", "application/json; charset=utf-8")
                    if (cfg.token.isNotBlank()) {
                        setRequestProperty("Authorization", "Bearer ${cfg.token}")
                    }
                }
            } catch (e: Exception) {
                Log.w("AISOP", "llm url invalid: ${cfg.url}", e)
                return@withContext Result.failure(e)
            }
            try {
                val b64 = Base64.encodeToString(jpeg, Base64.NO_WRAP)
                val parts = JSONArray()
                    .put(JSONObject().put("type", "text").put("text", "识别图片中的全部文字，只返回JSON。"))
                    .put(
                        JSONObject().put("type", "image_url")
                            .put("image_url", JSONObject().put("url", "data:image/jpeg;base64,$b64"))
                    )
                val messages = JSONArray()
                    .put(JSONObject().put("role", "system").put("content", systemPrompt))
                    .put(JSONObject().put("role", "user").put("content", parts))
                val body = JSONObject().apply {
                    put("model", cfg.model)
                    put("messages", messages)
                    put("temperature", 0)
                    put("stream", false)
                    // 关闭思考过程，避免几十秒的推理等待；不支持的接口会忽略该字段
                    put("enable_thinking", ScanProfile.LLM_ENABLE_THINKING)
                }
                conn.outputStream.use { it.write(body.toString().toByteArray(Charsets.UTF_8)) }
                val code = conn.responseCode
                val stream = if (code in 200..299) conn.inputStream else conn.errorStream
                val text = stream?.bufferedReader()?.use { it.readText() } ?: ""
                if (code !in 200..299) {
                    Log.w("AISOP", "llm http $code: ${text.take(200)}")
                    return@withContext Result.failure(
                        IllegalStateException("接口返回 $code：${text.take(200)}")
                    )
                }
                val content = try {
                    JSONObject(text).optJSONArray("choices")?.optJSONObject(0)
                        ?.optJSONObject("message")?.optString("content") ?: text
                } catch (e: Exception) {
                    text
                }
                Log.i("AISOP", "llm ok ${content.length} chars")
                Result.success(extractText(content))
            } catch (e: Exception) {
                Log.w("AISOP", "llm request failed", e)
                Result.failure(e)
            } finally {
                conn.disconnect()
            }
        }

    private val linePrefix = Regex("^\\s*(?:[-*•·]\\s+|\\d+[.、)]\\s*)")
    private val spaces = Regex("[\\s\\u3000]+")
    private val alnumToken = Regex("[A-Za-z0-9]+")
    private val longCodeRe = Regex("^[A-Za-z0-9]{8,}$")
    private val shortCodeRe = Regex("^[A-Za-z0-9]{1,4}$")

    /** 单行归一化：去掉项目符号/编号/包裹符号，压缩空白，减少纯格式差异导致的投票不一致 */
    private fun normalizeLine(raw: String): String {
        var s = raw.trim()
        if (s.startsWith("```")) return ""
        s = s.replace(linePrefix, "")
        if (s.length >= 4 && s.startsWith("**") && s.endsWith("**")) {
            s = s.substring(2, s.length - 2).trim()
        }
        s = s.trim('"', '\'', '“', '”').trim()
        return s.replace(spaces, " ").trim()
    }

    private fun normalizeVoteText(text: String): String =
        text.lineSequence()
            .map(::normalizeLine)
            .filter { it.isNotEmpty() }
            .joinToString("\n")

    private data class CableFields(val longCode: String, val shortCode: String) {
        fun text(): String = "$longCode\n$shortCode"
    }

    /**
     * 从一路大模型输出中提取线缆关键字段：长码（≥8 位字母数字）和短码（字母+数字，最多 4 位）。
     * 线缆图里短码会沿线重复出现，模型每次可能输出不同次数、夹带额外行或标签前缀；
     * 投票只看提取出的（长码、短码）字段，而不是整段文本逐字相等。
     */
    private fun extractCableFields(text: String): CableFields? {
        val longs = LinkedHashMap<String, Int>()
        val shorts = LinkedHashMap<String, Int>()
        for (rawLine in text.lineSequence()) {
            val line = normalizeLine(rawLine)
            if (line.isEmpty()) continue
            val compact = line.replace(spaces, "")
            if (longCodeRe.matches(compact)) {
                longs[compact] = (longs[compact] ?: 0) + 1
                continue
            }
            for (m in alnumToken.findAll(line)) {
                val tok = m.value
                when {
                    longCodeRe.matches(tok) -> longs[tok] = (longs[tok] ?: 0) + 1
                    shortCodeRe.matches(tok) && tok.any { it.isDigit() } && tok.any { it.isLetter() } ->
                        shorts[tok] = (shorts[tok] ?: 0) + 1
                }
            }
        }
        val long = longs.maxByOrNull { it.value }?.key ?: return null
        val short = shorts.entries.filter { it.key != long }.maxByOrNull { it.value }?.key ?: return null
        return CableFields(long, short)
    }

    /**
     * 长文本按行汇总共识：单路经常多一行/少一行或格式不同，不能要求整段逐字相等。
     * 只有出现在至少 threshold 路结果里的行才保留；并取与共识最贴合的一路作为行顺序基准。
     * 如果共识行覆盖不到各路输出行数的 60%，说明各路差异过大，返回 null（判不确定）。
     */
    private fun consensusByLines(votes: List<String>, threshold: Int): String? {
        if (votes.isEmpty()) return null
        val lineLists = votes.map { v ->
            v.split("\n").map { it.trim() }.filter { it.isNotEmpty() }.distinct()
        }
        val support = HashMap<String, Int>()
        for (lines in lineLists) {
            for (line in lines) support[line] = (support[line] ?: 0) + 1
        }
        val keep = support.filterValues { it >= threshold }.keys
        if (keep.isEmpty()) return null

        val totalHits = lineLists.sumOf { it.size }
        val keptHits = lineLists.sumOf { lines -> lines.count { it in keep } }
        if (totalHits <= 0 || keptHits * 5 < totalHits * 3) return null

        val ref = lineLists.maxByOrNull { lines -> lines.count { it in keep } } ?: lineLists.first()
        val ordered = ArrayList<String>()
        for (line in ref) {
            if (line in keep && line !in ordered) ordered.add(line)
        }
        val extra = keep.filter { it !in ordered }.sortedBy { line ->
            val positions = lineLists.mapNotNull { lines ->
                val i = lines.indexOf(line)
                if (i < 0) null else i.toDouble() / lines.size.coerceAtLeast(1)
            }
            positions.average()
        }
        ordered.addAll(extra)
        return if (ordered.isEmpty()) null else ordered.joinToString("\n")
    }

    /**
     * 同一张图并行识别 3 次并多数表决（≥2 票），不做补投。
     * cableMode=true 时按线缆字段（长码/短码）分别表决并输出规范两行；
     * 其他长文本先尝试整串一致，再按行共识合并，兼容每路“有多有少/格式不同”。
     */
    suspend fun recognizeConsensus(
        cfg: LlmConfig,
        jpeg: ByteArray,
        cableMode: Boolean = false
    ): LlmVoteResult = coroutineScope {
        val texts = ArrayList<String>()
        var lastError = ""

        suspend fun runBatch(n: Int) {
            val results = coroutineScope {
                List(n) { async { recognize(cfg, jpeg) } }.awaitAll()
            }
            for (r in results) {
                r.onSuccess { t ->
                    val norm = normalizeVoteText(t)
                    if (norm.isNotEmpty()) texts.add(norm)
                }.onFailure { e ->
                    lastError = e.message ?: "大模型识别失败"
                }
            }
        }

        fun summary(threshold: Int): Pair<String, List<Pair<String, Int>>> {
            val exact = texts.groupingBy { it }.eachCount().entries
                .sortedByDescending { it.value }
                .map { it.key to it.value }
            if (cableMode) {
                val fields = texts.mapNotNull(::extractCableFields)
                val pairCounts = fields.groupingBy { it.text() }.eachCount().entries
                    .sortedByDescending { it.value }
                    .map { it.key to it.value }
                val longCounts = fields.groupingBy { it.longCode }.eachCount()
                val shortCounts = fields.groupingBy { it.shortCode }.eachCount()
                val bestLong = longCounts.entries.filter { it.value >= threshold }
                    .maxByOrNull { it.value }?.key
                val bestShort = shortCounts.entries.filter { it.value >= threshold }
                    .maxByOrNull { it.value }?.key
                val accepted = if (bestLong != null && bestShort != null) {
                    "$bestLong\n$bestShort"
                } else {
                    ""
                }
                return accepted to pairCounts.ifEmpty { exact }
            }
            if (exact.isNotEmpty() && exact[0].second >= threshold) {
                return exact[0].first to exact
            }
            val merged = consensusByLines(texts, threshold) ?: ""
            return merged to exact
        }

        runBatch(3)
        val result = summary(2)
        if (result.first.isNotEmpty()) {
            return@coroutineScope LlmVoteResult(result.first, result.second, texts.size)
        }
        LlmVoteResult(
            text = "",
            votes = result.second,
            total = texts.size,
            error = if (texts.isEmpty()) lastError.ifEmpty { "大模型识别失败" } else ""
        )
    }

    /** 从模型回复里取出 text 字段；模型偶尔带 ```json 代码块也能兼容 */
    private fun extractText(content: String): String {
        var s = content.trim()
        if (s.startsWith("```")) {
            s = s.removePrefix("```json").removePrefix("```").removeSuffix("```").trim()
        }
        val a = s.indexOf('{')
        val b = s.lastIndexOf('}')
        if (a >= 0 && b > a) {
            try {
                val o = JSONObject(s.substring(a, b + 1))
                if (o.has("text")) return o.optString("text").trim()
            } catch (_: Exception) {
            }
        }
        return s
    }
}