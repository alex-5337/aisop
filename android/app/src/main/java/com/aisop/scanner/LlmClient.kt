package com.aisop.scanner

import android.content.Context
import android.util.Base64
import android.util.Log
import kotlinx.coroutines.Dispatchers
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
        token = prefs.getString("token", "") ?: "",
        timeoutSec = prefs.getInt("timeoutSec", 60),
        prompt = prefs.getString("prompt", "") ?: ""
    )

    fun save(c: LlmConfig) {
        prefs.edit()
            .putBoolean("enabled", c.enabled)
            .putString("url", c.url)
            .putString("model", c.model)
            .putString("token", c.token)
            .putInt("timeoutSec", c.timeoutSec)
            .putString("prompt", c.prompt)
            .apply()
    }
}

/**
 * 大模型识别：图片以 base64 放进 OpenAI 兼容的多模态消息里发送，
 * 要求模型只返回 JSON：{"text":"识别到的全部文字"}，界面只取 text 字段。
 */
object LlmClient {
    private const val PROMPT =
        "你是工业OCR识别引擎。只输出JSON，格式：{\"text\":\"图片中的全部文字，按原样输出并保留换行；" +
            "没有文字时为空字符串\"}。不要输出解释、Markdown代码块或任何其他字段。"

    /**
     * 线缆场景默认提示词：铜缆上同一个短码沿线重复出现，中间夹一串唯一长码，
     * 只让模型各输出一次，避免把重复短码刷屏，也便于后续按格式纠错。
     */
    const val CABLE_PROMPT =
        "你是工业OCR识别引擎，识别铜缆表面的激光刻字。" +
            "线上会重复出现同一个短码（英文字母+数字，如 H5、P13、A1、J9），" +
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