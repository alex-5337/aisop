package com.aisop.scanner

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper

/** 固定识别场景参数（与取景框、原生 OCR 裁剪、默认变焦保持一致） */
object ScanProfile {
    const val DEFAULT_NAME = "线缆激光标签识别"
    val PRESET_NAMES = listOf("通用", "条码识别", DEFAULT_NAME)
    const val ZOOM = 3.0f
    // 通用/条码场景不需要 1mm 级细节，用 1080p 降低单帧处理耗时
    const val FAST_WIDTH = 1920
    const val FAST_HEIGHT = 1080
    // 线缆场景：2K 是性能与识别率的平衡点（大模型输入统一缩到 1600 长边，4K 无画质收益）
    const val HIGH_WIDTH = 2560
    const val HIGH_HEIGHT = 1440
    const val STRIP_W = 0.90f
    const val STRIP_H = 0.18f
    const val LLM_ENABLE_THINKING = false
    // 线缆场景预制大模型接口；令牌只以密文常量进包，运行期由 TokenCipher 解密
    const val LLM_URL =
        "https://maas.qianwenaiapi.com/compatible-mode/v1/chat/completions"
    const val LLM_MODEL = "qwen4-35b-a3b"
    const val LLM_TOKEN_ENC =
        "enc:v1:hdcFPcJd1g/ToSBQD0zdePcldOXNRTNviDqsZIG3mwDU/XznlnplXRjbE+ghnVhKqR6XXlWwexTY/3fSJpM4JV1yjkdxvF3bjMnGVlJTYODhNYUv/XGavkzxxnyKVPLvfhz4NOcxOiRHfCsMoE9aBxQlPAxUMVtKtb1VM4d5P7VDWzQL8FBuWXLSWkQtR5aP"
}

/** 一条场景参数配置（config 为 JSON 文本） */
data class Scenario(
    val id: Long,
    val name: String,
    val config: String,
    val updatedAt: String
)

/**
 * 识别场景参数库：按场景名称保存一份参数配置（JSON），
 * 当前包含大模型接口、分辨率、变焦和长条识别区域比例。
 */
class ScenarioStore(context: Context) :
    SQLiteOpenHelper(context.applicationContext, "aisop_scenarios.db", null, 1) {

    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL(
            "CREATE TABLE scenarios(" +
                "id INTEGER PRIMARY KEY AUTOINCREMENT," +
                "name TEXT NOT NULL UNIQUE," +
                "config TEXT NOT NULL," +
                "updated_at TEXT NOT NULL)"
        )
    }

    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {}

    /** 按场景名新增或覆盖参数，返回该场景的主键 */
    fun upsert(name: String, config: String, updatedAt: String): Long {
        val values = ContentValues().apply {
            put("name", name)
            put("config", config)
            put("updated_at", updatedAt)
        }
        writableDatabase.insertWithOnConflict(
            "scenarios", null, values, SQLiteDatabase.CONFLICT_REPLACE
        )
        return readableDatabase.rawQuery(
            "SELECT id FROM scenarios WHERE name=?", arrayOf(name)
        ).use { c -> if (c.moveToFirst()) c.getLong(0) else -1L }
    }

    fun getByName(name: String): Scenario? {
        readableDatabase.rawQuery(
            "SELECT id,name,config,updated_at FROM scenarios WHERE name=?", arrayOf(name)
        ).use { c ->
            if (c.moveToFirst()) {
                return Scenario(c.getLong(0), c.getString(1), c.getString(2), c.getString(3))
            }
        }
        return null
    }

    fun list(): List<Scenario> {
        val out = ArrayList<Scenario>()
        readableDatabase.rawQuery(
            "SELECT id,name,config,updated_at FROM scenarios ORDER BY id", null
        ).use { c ->
            while (c.moveToNext()) {
                out.add(Scenario(c.getLong(0), c.getString(1), c.getString(2), c.getString(3)))
            }
        }
        return out
    }
}