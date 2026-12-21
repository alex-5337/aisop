package com.aisop.scanner

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper
import org.json.JSONObject
import java.io.File

/** 一条可管理的历史识别记录（本地库） */
data class StoredRecord(
    val id: Long,
    val taskCode: String,
    val time: String,
    val type: String,
    val data: String,
    val snapshot: String,
    val synced: Boolean,
    val syncedAt: String,
    val scenario: String = "",
    val source: String = "",
    val profile: String = "",
    /** 对焦/取帧用时（ms） */
    val focusMs: Long = 0,
    /** 本机识别用时（ms） */
    val ocrMs: Long = 0,
    /** 从快门到结果的总用时（ms） */
    val totalMs: Long = 0
)

/**
 * 历史记录本地库：保存识别内容、截图路径和同步状态。
 * 审核日志（audit/ session.json）保持不动，删除只影响本库与对应截图。
 */
class RecordsStore(context: Context, private val baseDir: String) :
    SQLiteOpenHelper(context.applicationContext, "aisop_records.db", null, 3) {

    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL(
            "CREATE TABLE records(" +
                "id INTEGER PRIMARY KEY AUTOINCREMENT," +
                "task_code TEXT NOT NULL," +
                "time TEXT NOT NULL," +
                "type TEXT NOT NULL," +
                "data TEXT NOT NULL," +
                "snapshot TEXT NOT NULL DEFAULT ''," +
                "synced INTEGER NOT NULL DEFAULT 0," +
                "synced_at TEXT NOT NULL DEFAULT ''," +
                "deleted INTEGER NOT NULL DEFAULT 0," +
                "scenario TEXT NOT NULL DEFAULT ''," +
                "source TEXT NOT NULL DEFAULT ''," +
                "profile TEXT NOT NULL DEFAULT ''," +
                "focus_ms INTEGER NOT NULL DEFAULT 0," +
                "ocr_ms INTEGER NOT NULL DEFAULT 0," +
                "total_ms INTEGER NOT NULL DEFAULT 0," +
                "UNIQUE(task_code, snapshot))"
        )
        db.execSQL("CREATE INDEX idx_records_synced ON records(synced)")
    }

    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {
        // v2：补充场景、来源与参数快照，便于生产追溯
        if (oldVersion < 2) {
            db.execSQL("ALTER TABLE records ADD COLUMN scenario TEXT NOT NULL DEFAULT ''")
            db.execSQL("ALTER TABLE records ADD COLUMN source TEXT NOT NULL DEFAULT ''")
            db.execSQL("ALTER TABLE records ADD COLUMN profile TEXT NOT NULL DEFAULT ''")
        }
        // v3：记录对焦/识别/总用时，供导出统计
        if (oldVersion < 3) {
            db.execSQL("ALTER TABLE records ADD COLUMN focus_ms INTEGER NOT NULL DEFAULT 0")
            db.execSQL("ALTER TABLE records ADD COLUMN ocr_ms INTEGER NOT NULL DEFAULT 0")
            db.execSQL("ALTER TABLE records ADD COLUMN total_ms INTEGER NOT NULL DEFAULT 0")
        }
    }

    /** 返回新插入行的 id；已存在或参数为空时返回 -1 */
    fun insert(
        taskCode: String,
        time: String,
        type: String,
        data: String,
        snapshotPath: String,
        scenario: String = "",
        source: String = "",
        profile: String = "",
        focusMs: Long = 0,
        ocrMs: Long = 0,
        totalMs: Long = 0
    ): Long {
        if (snapshotPath.isEmpty()) return -1
        val values = ContentValues().apply {
            put("task_code", taskCode)
            put("time", time)
            put("type", type)
            put("data", data)
            put("snapshot", snapshotPath)
            put("scenario", scenario)
            put("source", source)
            put("profile", profile)
            put("focus_ms", focusMs)
            put("ocr_ms", ocrMs)
            put("total_ms", totalMs)
        }
        return writableDatabase.insertWithOnConflict(
            "records", null, values, SQLiteDatabase.CONFLICT_IGNORE
        )
    }

    fun list(): List<StoredRecord> {
        val out = ArrayList<StoredRecord>()
        readableDatabase.rawQuery(
            "SELECT id,task_code,time,type,data,snapshot,synced,synced_at,scenario,source,profile," +
                "focus_ms,ocr_ms,total_ms " +
                "FROM records WHERE deleted=0 ORDER BY time DESC, id DESC",
            null
        ).use { c ->
            while (c.moveToNext()) {
                out.add(
                    StoredRecord(
                        id = c.getLong(0),
                        taskCode = c.getString(1),
                        time = c.getString(2),
                        type = c.getString(3),
                        data = c.getString(4),
                        snapshot = c.getString(5),
                        synced = c.getInt(6) != 0,
                        syncedAt = c.getString(7),
                        scenario = c.getString(8),
                        source = c.getString(9),
                        profile = c.getString(10),
                        focusMs = c.getLong(11),
                        ocrMs = c.getLong(12),
                        totalMs = c.getLong(13)
                    )
                )
            }
        }
        return out
    }

    fun markSynced(ids: Collection<Long>, at: String) {
        if (ids.isEmpty()) return
        val placeholders = ids.joinToString(",") { "?" }
        val bind = ArrayList<Any>()
        bind.add(at)
        ids.forEach { bind.add(it) }
        writableDatabase.execSQL(
            "UPDATE records SET synced=1, synced_at=? WHERE deleted=0 AND id IN ($placeholders)",
            bind.toTypedArray()
        )
    }

    fun delete(ids: Collection<Long>) {
        if (ids.isEmpty()) return
        val placeholders = ids.joinToString(",") { "?" }
        val args = ids.map { it.toString() }.toTypedArray()
        val files = ArrayList<String>()
        readableDatabase.rawQuery(
            "SELECT snapshot FROM records WHERE id IN ($placeholders)", args
        ).use { c ->
            while (c.moveToNext()) {
                val p = c.getString(0)
                if (p.isNotEmpty()) files.add(p)
            }
        }
        writableDatabase.execSQL(
            "UPDATE records SET deleted=1 WHERE id IN ($placeholders)", args
        )
        files.forEach { runCatching { File(it).delete() } }
    }

    /** 从各任务的 session.json 回填历史记录（覆盖升级前生成的老记录）。 */
    fun backfill() {
        val captures = File(baseDir, "captures")
        val dirs = captures.listFiles { f -> f.isDirectory } ?: return
        for (dir in dirs) {
            val session = File(dir, "session.json")
            if (!session.isFile) continue
            val json = runCatching { JSONObject(session.readText()) }.getOrNull() ?: continue
            val taskCode = json.optString("taskCode").ifEmpty { dir.name }
            val arr = json.optJSONArray("records") ?: continue
            for (i in 0 until arr.length()) {
                val r = arr.optJSONObject(i) ?: continue
                val snap = r.optString("snapshot")
                if (snap.isEmpty()) continue
                val snapFile = File(snap)
                val snapName = snapFile.name
                val snapPath = if (snapFile.isAbsolute) snap else File(dir, snap).absolutePath
                var time = r.optString("loggedAt")
                if (time.isBlank()) {
                    time = r.optString("time")
                    // 只有 HH:mm:ss 时用任务号里的日期补全
                    if (time.length <= 8 && taskCode.length >= 8) {
                        time = "${taskCode.substring(0, 4)}-${taskCode.substring(4, 6)}-" +
                            "${taskCode.substring(6, 8)} $time"
                    }
                }
                // 修正历史回填造成的错误路径，保留原行（含同步状态），避免重复记录
                val correctExists = android.database.DatabaseUtils.longForQuery(
                    writableDatabase,
                    "SELECT COUNT(*) FROM records WHERE task_code=? AND snapshot=?",
                    arrayOf(taskCode, snapPath)
                ) > 0
                if (correctExists) {
                    writableDatabase.delete(
                        "records",
                        "task_code=? AND snapshot<>? AND snapshot LIKE ?",
                        arrayOf(taskCode, snapPath, "%/$snapName")
                    )
                } else {
                    val values = ContentValues().apply { put("snapshot", snapPath) }
                    val updated = writableDatabase.update(
                        "records", values,
                        "task_code=? AND snapshot<>? AND snapshot LIKE ?",
                        arrayOf(taskCode, snapPath, "%/$snapName")
                    )
                    if (updated == 0) {
                        insert(
                            taskCode = taskCode,
                            time = time,
                            type = r.optString("type"),
                            data = r.optString("data"),
                            snapshotPath = snapPath
                        )
                    }
                }
                // 已有行是短时间的话顺手补全
                writableDatabase.execSQL(
                    "UPDATE records SET time=? WHERE task_code=? AND snapshot=? AND length(time)<=8",
                    arrayOf(time, taskCode, snapPath)
                )
            }
        }
    }
}