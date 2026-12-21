package com.aisop.scanner

import android.graphics.PointF
import org.json.JSONArray
import org.json.JSONObject

object NativeBridge {
    init {
        System.loadLibrary("aisop")
    }

    external fun nativeSetBaseDir(baseDir: String, deviceId: String)
    external fun nativeStartSession(
        width: Int,
        height: Int,
        fps: Int,
        deviceLabel: String,
        ocrEnabled: Boolean,
        roiEnabled: Boolean,
        roiW: Float,
        roiH: Float,
        barcodeEnabled: Boolean,
        symbologiesCsv: String
    ): String

    external fun nativePushFrame(data: ByteArray, width: Int, height: Int, rotationDegrees: Int)
    external fun nativePushFrameDirect(
        data: java.nio.ByteBuffer,
        width: Int,
        height: Int,
        rotationDegrees: Int
    )
    /** 自动取景定位：低分辨率帧找铜线本体，返回归一化坐标 JSON */
    external fun nativeLocateFrame(data: java.nio.ByteBuffer, width: Int, height: Int): String
    /** 动态识别区：只对下一次手动拍摄生效（归一化坐标，w<=0 取消） */
    external fun nativeSetCaptureRoi(x: Float, y: Float, w: Float, h: Float)
    external fun nativeStateJson(): String
    external fun nativeHistoryJson(): String
    external fun nativeRequestManual()
    external fun nativePump()
    external fun nativeCommitReview()
    external fun nativeDiscardReview()
    external fun nativeCloseSession()
    external fun nativeLicenseJson(): String
    external fun nativeActivate(code: String): String
    external fun nativeShutdown()
}

enum class Page { Start, Detect, Records }

data class AppSettings(
    val cameraId: String? = null,
    val width: Int = ScanProfile.HIGH_WIDTH,
    val height: Int = ScanProfile.HIGH_HEIGHT,
    val ocrEnabled: Boolean = false,
    val symbologies: Set<String> = ALL_SYMBOLOGIES.toSet(),
    val demoMode: Boolean = false,
    val zoom: Float = ScanProfile.ZOOM,
    val scenarioName: String = ScanProfile.DEFAULT_NAME,
    val roiEnabled: Boolean = true,
    val barcodeEnabled: Boolean = true,
    val forceLandscape: Boolean = false,
    val stripW: Float = ScanProfile.STRIP_W,
    val stripH: Float = ScanProfile.STRIP_H,
    val autoAim: Boolean = false
)

val ALL_SYMBOLOGIES = listOf(
    "CODE-128", "CODE-39", "CODE-93", "CODABAR", "I2/5",
    "EAN-13", "EAN-8", "UPC-A", "UPC-E", "QR-Code", "PDF417"
)

fun symbologyLabel(name: String): String = when (name) {
    "CODE-128" -> "Code 128"
    "CODE-39" -> "Code 39"
    "CODE-93" -> "Code 93"
    "CODABAR" -> "Codabar"
    "I2/5" -> "ITF (I2/5)"
    "EAN-13" -> "EAN-13"
    "EAN-8" -> "EAN-8"
    "UPC-A" -> "UPC-A"
    "UPC-E" -> "UPC-E"
    "QR-Code" -> "QR 二维码"
    "PDF417" -> "PDF417"
    else -> name
}

data class BarcodeBox(
    val type: String,
    val data: String,
    val fresh: Boolean,
    val points: List<PointF>
)

data class OcrBox(
    val text: String,
    val score: Float,
    val fresh: Boolean,
    val points: List<PointF>
)

/** 自动取景定位结果（坐标归一化到转正帧） */
data class LocateResult(
    val ok: Boolean = false,
    val found: Boolean = false,
    val cx: Float = 0.5f,
    val cy: Float = 0.5f,
    val w: Float = 0f,
    val h: Float = 0f,
    val angle: Float = 0f,
    val sharp: Float = -1f,
    val ms: Int = 0
)

fun parseLocateResult(json: String): LocateResult = try {
    val o = JSONObject(json)
    LocateResult(
        ok = o.optBoolean("ok"),
        found = o.optBoolean("found"),
        cx = o.optDouble("cx", 0.5).toFloat(),
        cy = o.optDouble("cy", 0.5).toFloat(),
        w = o.optDouble("w", 0.0).toFloat(),
        h = o.optDouble("h", 0.0).toFloat(),
        angle = o.optDouble("angle", 0.0).toFloat(),
        sharp = o.optDouble("sharp", -1.0).toFloat(),
        ms = o.optInt("ms")
    )
} catch (e: Exception) {
    LocateResult()
}

data class NativeState(
    val open: Boolean = false,
    val running: Boolean = false,
    val paused: Boolean = false,
    val stopped: Boolean = false,
    val fps: Float = 0f,
    val ocrStatus: String = "",
    val ocrBusy: Boolean = false,
    val scanBusy: Boolean = false,
    val manualBusy: Boolean = false,
    val reviewDone: Boolean = false,
    val taskCode: String = "",
    val captureDir: String = "",
    val recordError: String = "",
    val codes: List<BarcodeBox> = emptyList(),
    val ocr: List<OcrBox> = emptyList()
)

data class HistoryEntryModel(
    val time: String,
    val type: String,
    val data: String,
    val snapshot: String
)

data class NativeHistory(
    val taskCode: String = "",
    val captureDir: String = "",
    val recordSeq: Long = 0,
    val entries: List<HistoryEntryModel> = emptyList()
)

data class LicenseInfo(
    val machineCode: String = "",
    val disabled: Boolean = false,
    val registered: Boolean = false,
    val expired: Boolean = false,
    val daysLeft: Int = -1,
    val expiresAt: String = "",
    val message: String = "未注册"
)

private fun parsePoints(arr: JSONArray?): List<PointF> {
    if (arr == null) return emptyList()
    val out = ArrayList<PointF>(arr.length())
    for (i in 0 until arr.length()) {
        val xy = arr.optJSONArray(i) ?: continue
        out.add(PointF(xy.optDouble(0).toFloat(), xy.optDouble(1).toFloat()))
    }
    return out
}

fun parseNativeState(json: String): NativeState = try {
    val o = JSONObject(json)
    val codes = ArrayList<BarcodeBox>()
    o.optJSONArray("codes")?.let { arr ->
        for (i in 0 until arr.length()) {
            val c = arr.getJSONObject(i)
            codes.add(
                BarcodeBox(
                    c.optString("type"),
                    c.optString("data"),
                    c.optBoolean("fresh"),
                    parsePoints(c.optJSONArray("pts"))
                )
            )
        }
    }
    val ocr = ArrayList<OcrBox>()
    o.optJSONArray("ocr")?.let { arr ->
        for (i in 0 until arr.length()) {
            val c = arr.getJSONObject(i)
            ocr.add(
                OcrBox(
                    c.optString("text"),
                    c.optDouble("score").toFloat(),
                    c.optBoolean("fresh"),
                    parsePoints(c.optJSONArray("pts"))
                )
            )
        }
    }
    NativeState(
        open = o.optBoolean("open"),
        running = o.optBoolean("running"),
        paused = o.optBoolean("paused"),
        stopped = o.optBoolean("stopped"),
        fps = o.optDouble("fps").toFloat(),
        ocrStatus = o.optString("ocrStatus"),
        ocrBusy = o.optBoolean("ocrBusy"),
        scanBusy = o.optBoolean("scanBusy"),
        manualBusy = o.optBoolean("manualBusy"),
        reviewDone = o.optBoolean("reviewDone"),
        taskCode = o.optString("taskCode"),
        captureDir = o.optString("captureDir"),
        recordError = o.optString("recordError"),
        codes = codes,
        ocr = ocr
    )
} catch (e: Exception) {
    NativeState()
}

fun parseNativeHistory(json: String): NativeHistory = try {
    val o = JSONObject(json)
    val list = ArrayList<HistoryEntryModel>()
    o.optJSONArray("entries")?.let { arr ->
        for (i in 0 until arr.length()) {
            val e = arr.getJSONObject(i)
            list.add(
                HistoryEntryModel(
                    e.optString("time"),
                    e.optString("type"),
                    e.optString("data"),
                    e.optString("snapshot")
                )
            )
        }
    }
    NativeHistory(
        taskCode = o.optString("taskCode"),
        captureDir = o.optString("captureDir"),
        recordSeq = o.optLong("recordSeq"),
        entries = list
    )
} catch (e: Exception) {
    NativeHistory()
}

fun parseLicense(json: String): LicenseInfo = try {
    val o = JSONObject(json)
    LicenseInfo(
        machineCode = o.optString("machineCode"),
        disabled = o.optBoolean("licenseDisabled"),
        registered = o.optBoolean("registered"),
        expired = o.optBoolean("expired"),
        daysLeft = o.optInt("daysLeft", -1),
        expiresAt = o.optString("expiresAt"),
        message = o.optString("message")
    )
} catch (e: Exception) {
    LicenseInfo(message = "授权状态读取失败")
}

/** 识别记录 data 是 JSON：{"codes":[...],"ocr":[...]} */
data class RecognitionView(
    val codes: List<Pair<String, String>>,
    val ocr: List<String>
)

/** 大模型文字与本机 OCR/条码合并时，去掉重复的行，只保留本机没识别到的内容 */
fun llmExtraLines(llmText: String, ocrTexts: List<String>, codes: List<String>): String {
    if (llmText.isBlank()) return ""
    val seen = HashSet<String>()
    ocrTexts.forEach { if (it.isNotBlank()) seen.add(it.trim().lowercase()) }
    codes.forEach { if (it.isNotBlank()) seen.add(it.trim().lowercase()) }
    return llmText.lineSequence()
        .map { it.trim() }
        .filter { it.isNotEmpty() && seen.add(it.lowercase()) }
        .joinToString("\n")
}

fun parseRecognitionJson(data: String): RecognitionView? {
    if (!data.startsWith("{")) return null
    return try {
        val o = JSONObject(data)
        val codes = ArrayList<Pair<String, String>>()
        o.optJSONArray("codes")?.let { arr ->
            for (i in 0 until arr.length()) {
                val c = arr.getJSONObject(i)
                codes.add(c.optString("type") to c.optString("data"))
            }
        }
        val ocr = ArrayList<String>()
        o.optJSONArray("ocr")?.let { arr ->
            for (i in 0 until arr.length()) {
                ocr.add(arr.getJSONObject(i).optString("text"))
            }
        }
        // 合并记录里的大模型文字
        val llm = o.optString("llm")
        if (llm.isNotBlank()) ocr.add(llm)
        if (codes.isEmpty() && ocr.isEmpty()) null else RecognitionView(codes, ocr)
    } catch (e: Exception) {
        null
    }
}