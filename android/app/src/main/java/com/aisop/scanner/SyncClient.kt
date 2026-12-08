package com.aisop.scanner

import android.content.Context
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.File
import java.net.HttpURLConnection
import java.net.URL
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/** 同步接口配置（地址 / 令牌 / 超时） */
data class SyncConfig(
    val url: String = "",
    val token: String = "",
    val timeoutSec: Int = 10
)

class SyncConfigStore(context: Context) {
    private val prefs = context.getSharedPreferences("aisop_sync", Context.MODE_PRIVATE)

    fun load(): SyncConfig = SyncConfig(
        url = prefs.getString("url", "") ?: "",
        token = prefs.getString("token", "") ?: "",
        timeoutSec = prefs.getInt("timeoutSec", 10)
    )

    fun save(c: SyncConfig) {
        prefs.edit()
            .putString("url", c.url)
            .putString("token", c.token)
            .putInt("timeoutSec", c.timeoutSec)
            .apply()
    }
}

/** 把单条记录以 JSON POST 到配置的服务器接口，2xx 视为同步成功 */
object SyncClient {
    fun nowStamp(): String =
        SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US).format(Date())

    suspend fun push(cfg: SyncConfig, rec: StoredRecord): Boolean = withContext(Dispatchers.IO) {
        if (cfg.url.isBlank()) return@withContext false
        val timeout = cfg.timeoutSec.coerceIn(3, 60) * 1000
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
            return@withContext false
        }
        try {
            val body = JSONObject().apply {
                put("taskCode", rec.taskCode)
                put("time", rec.time)
                put("type", rec.type)
                put("snapshot", File(rec.snapshot).name)
                if (rec.scenario.isNotBlank()) put("scenario", rec.scenario)
                if (rec.source.isNotBlank()) put("source", rec.source)
                if (rec.profile.isNotBlank()) {
                    runCatching { JSONObject(rec.profile) }.getOrNull()?.let { put("profile", it) }
                }
                val dataObj = runCatching { JSONObject(rec.data) }.getOrNull()
                put("data", dataObj ?: rec.data)
            }
            conn.outputStream.use { it.write(body.toString().toByteArray(Charsets.UTF_8)) }
            conn.responseCode in 200..299
        } catch (e: Exception) {
            false
        } finally {
            conn.disconnect()
        }
    }
}