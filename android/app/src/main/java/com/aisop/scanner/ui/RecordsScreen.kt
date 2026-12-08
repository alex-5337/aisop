package com.aisop.scanner.ui

import android.graphics.Bitmap
import androidx.activity.compose.BackHandler
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Checkbox
import androidx.compose.material3.CheckboxDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.aisop.scanner.AppModel
import com.aisop.scanner.Page
import com.aisop.scanner.StoredRecord
import com.aisop.scanner.SyncClient
import com.aisop.scanner.SyncConfig
import com.aisop.scanner.parseRecognitionJson
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * 历史记录页：勾选 / 批量删除 / 同步状态 / 批量同步 / 同步接口设置。
 * 数据来自本地历史库（RecordsStore），截图随记录一起删除。
 */
@Composable
fun RecordsScreen(model: AppModel) {
    var items by remember { mutableStateOf<List<StoredRecord>>(emptyList()) }
    var selected by remember { mutableStateOf<Set<Long>>(emptySet()) }
    var refreshKey by remember { mutableIntStateOf(0) }
    var busy by remember { mutableStateOf(false) }
    var message by remember { mutableStateOf("") }
    var confirmDelete by remember { mutableStateOf(false) }
    var confirmSyncAll by remember { mutableStateOf(false) }
    var showSyncSettings by remember { mutableStateOf(false) }
    var syncConfig by remember { mutableStateOf(model.syncConfigStore.load()) }
    var fullSnapshot by remember { mutableStateOf<String?>(null) }
    val scope = rememberCoroutineScope()

    BackHandler { model.page = Page.Start }

    LaunchedEffect(refreshKey) {
        // 数据库/文件异常只提示，不让历史页崩溃
        val loaded = withContext(Dispatchers.IO) {
            runCatching {
                model.recordsStore.backfill()
                model.recordsStore.list()
            }.getOrNull()
        }
        if (loaded == null) {
            message = "读取历史记录失败，请点刷新重试"
            return@LaunchedEffect
        }
        items = loaded
        val ids = items.map { it.id }.toSet()
        selected = selected.intersect(ids)
    }

    fun toggle(id: Long) {
        selected = if (id in selected) selected - id else selected + id
    }

    fun startSync(targets: List<StoredRecord>) {
        if (targets.isEmpty()) return
        busy = true
        message = ""
        scope.launch {
            // 网络请求（每次最长 60s）和数据库写入都不能在 UI 线程做
            val (ok, fail) = withContext(Dispatchers.IO) {
                var okCount = 0
                var failCount = 0
                for (rec in targets) {
                    val pushed = runCatching { SyncClient.push(syncConfig, rec) }
                        .getOrDefault(false)
                    if (pushed) {
                        // 同步成功但本地标记失败时，下次可重试（不会丢数据）
                        runCatching {
                            model.recordsStore.markSynced(listOf(rec.id), SyncClient.nowStamp())
                        }
                        okCount++
                    } else {
                        failCount++
                    }
                }
                okCount to failCount
            }
            busy = false
            message = "同步完成：成功 $ok 条，失败 $fail 条"
            refreshKey++
        }
    }

    val unsyncedCount = items.count { !it.synced }
    val selectedUnsynced = items.filter { it.id in selected && !it.synced }

    Column(Modifier.fillMaxSize().background(Bg)) {
        Surface(color = Surface) {
            Row(
                Modifier.fillMaxWidth().padding(horizontal = 4.dp, vertical = 4.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                IconButton(onClick = { model.page = Page.Start }) {
                    Icon(
                        Icons.AutoMirrored.Filled.ArrowBack,
                        contentDescription = "返回",
                        tint = TextMain
                    )
                }
                Column(Modifier.weight(1f)) {
                    Text("历史记录", color = TextMain, fontSize = 16.sp, fontWeight = FontWeight.SemiBold)
                    Text("共 ${items.size} 条 · 未同步 $unsyncedCount 条", color = TextDim, fontSize = 11.sp)
                }
                IconButton(onClick = { showSyncSettings = true }) {
                    Icon(Icons.Default.Settings, contentDescription = "同步设置", tint = TextDim)
                }
                IconButton(onClick = { refreshKey++ }) {
                    Icon(Icons.Default.Refresh, contentDescription = "刷新", tint = TextDim)
                }
            }
        }

        if (items.isNotEmpty()) {
            Row(
                Modifier.fillMaxWidth().padding(horizontal = 8.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(2.dp)
            ) {
                TextButton(onClick = {
                    selected = if (selected.size == items.size) emptySet() else items.map { it.id }.toSet()
                }) {
                    Text(if (selected.size == items.size) "取消全选" else "全选", color = GreenBright)
                }
                TextButton(enabled = selected.isNotEmpty() && !busy, onClick = { confirmDelete = true }) {
                    Text("删除(${selected.size})", color = if (selected.isEmpty()) TextDim else Red)
                }
                TextButton(enabled = unsyncedCount > 0 && !busy, onClick = {
                    if (syncConfig.url.isBlank()) {
                        message = "请先配置同步接口"
                        showSyncSettings = true
                    } else if (selectedUnsynced.isEmpty()) {
                        confirmSyncAll = true
                    } else {
                        startSync(selectedUnsynced)
                    }
                }) {
                    Text(
                        if (selectedUnsynced.isNotEmpty()) "同步(${selectedUnsynced.size})"
                        else "同步未同步($unsyncedCount)",
                        color = if (unsyncedCount == 0) TextDim else GreenBright
                    )
                }
                TextButton(enabled = items.isNotEmpty() && !busy, onClick = {
                    busy = true
                    message = "正在导出…"
                    scope.launch {
                        val where = model.exportRecordsXlsx(items)
                        busy = false
                        message = if (where != null) "已导出到 $where" else "导出失败"
                    }
                }) {
                    Text("导出", color = if (items.isEmpty() || busy) TextDim else GreenBright)
                }
                if (busy) {
                    Spacer(Modifier.width(4.dp))
                    CircularProgressIndicator(color = Green, modifier = Modifier.size(16.dp))
                }
            }
            if (message.isNotEmpty()) {
                Text(
                    message,
                    color = Yellow,
                    fontSize = 11.sp,
                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 2.dp)
                )
            }
        }

        if (items.isEmpty()) {
            Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                Column(horizontalAlignment = Alignment.CenterHorizontally) {
                    Text("还没有历史记录", color = TextDim, fontSize = 15.sp)
                    Text(
                        "拍照并确认保存后会自动记录到这里",
                        color = TextDim,
                        fontSize = 12.sp,
                        modifier = Modifier.padding(top = 6.dp)
                    )
                }
            }
        } else {
            LazyColumn(
                Modifier.fillMaxSize().padding(horizontal = 8.dp),
                verticalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                items(items, key = { it.id }) { rec ->
                    RecordRow(
                        rec = rec,
                        checked = rec.id in selected,
                        onToggle = { toggle(rec.id) },
                        onSnapshot = { fullSnapshot = it }
                    )
                }
            }
        }
    }

    if (confirmDelete) {
        AlertDialog(
            onDismissRequest = { confirmDelete = false },
            title = { Text("删除记录") },
            text = { Text("删除选中的 ${selected.size} 条记录及其截图？此操作不可恢复。") },
            confirmButton = {
                TextButton(onClick = {
                    val ids = selected
                    confirmDelete = false
                    busy = true
                    scope.launch {
                        val ok = withContext(Dispatchers.IO) {
                            runCatching { model.recordsStore.delete(ids) }.isSuccess
                        }
                        busy = false
                        selected = emptySet()
                        if (ok) {
                            message = "已删除 ${ids.size} 条记录"
                        } else {
                            message = "删除失败，请重试"
                        }
                        refreshKey++
                    }
                }) { Text("删除", color = Red) }
            },
            dismissButton = { TextButton(onClick = { confirmDelete = false }) { Text("取消") } }
        )
    }
    if (confirmSyncAll) {
        AlertDialog(
            onDismissRequest = { confirmSyncAll = false },
            title = { Text("批量同步") },
            text = { Text("同步全部 $unsyncedCount 条未同步记录？") },
            confirmButton = {
                TextButton(onClick = {
                    confirmSyncAll = false
                    startSync(items.filter { !it.synced })
                }) { Text("开始同步", color = GreenBright) }
            },
            dismissButton = { TextButton(onClick = { confirmSyncAll = false }) { Text("取消") } }
        )
    }
    if (showSyncSettings) {
        SyncSettingsDialog(
            initial = syncConfig,
            onDismiss = { showSyncSettings = false },
            onSave = {
                model.syncConfigStore.save(it)
                syncConfig = it
                showSyncSettings = false
                message = "同步接口已保存"
            }
        )
    }

    fullSnapshot?.let { path -> SnapshotDialog(path) { fullSnapshot = null } }
}

@Composable
private fun RecordRow(
    rec: StoredRecord,
    checked: Boolean,
    onToggle: () -> Unit,
    onSnapshot: (String) -> Unit
) {
    Surface(
        color = if (checked) Green.copy(alpha = 0.15f) else SurfaceHigh,
        shape = RoundedCornerShape(10.dp),
        modifier = Modifier.fillMaxWidth().clickable { onToggle() }
    ) {
        Row(Modifier.padding(8.dp), verticalAlignment = Alignment.CenterVertically) {
            Checkbox(
                checked = checked,
                onCheckedChange = { onToggle() },
                colors = CheckboxDefaults.colors(checkedColor = Green)
            )
            RecordThumb(rec.snapshot) { if (rec.snapshot.isNotEmpty()) onSnapshot(rec.snapshot) }
            Column(Modifier.weight(1f).padding(start = 8.dp)) {
                Text(
                    shortTime(rec.time),
                    color = TextMain,
                    fontSize = 12.sp,
                    fontFamily = FontFamily.Monospace,
                    maxLines = 1
                )
                Text(
                    recordSummary(rec),
                    color = TextDim,
                    fontSize = 11.sp,
                    maxLines = 2,
                    overflow = TextOverflow.Ellipsis
                )
            }
            Spacer(Modifier.width(6.dp))
            SyncBadge(rec.synced)
        }
    }
}

@Composable
private fun RecordThumb(path: String, onClick: () -> Unit) {
    val bitmap by produceState<Bitmap?>(initialValue = null, path) {
        value = if (path.isEmpty()) null else withContext(Dispatchers.IO) {
            decodeSampledBitmap(path, 220)
        }
    }
    Surface(
        color = SurfaceHigh,
        shape = RoundedCornerShape(6.dp),
        modifier = Modifier.size(76.dp, 57.dp).clickable(enabled = path.isNotEmpty(), onClick = onClick)
    ) {
        val bmp = bitmap
        if (bmp != null) {
            Image(
                bitmap = bmp.asImageBitmap(),
                contentDescription = null,
                modifier = Modifier.fillMaxSize().padding(2.dp),
                contentScale = ContentScale.Crop
            )
        }
    }
}

@Composable
private fun SyncBadge(synced: Boolean) {
    Surface(
        color = if (synced) Green.copy(alpha = 0.22f) else Yellow.copy(alpha = 0.18f),
        shape = RoundedCornerShape(10.dp)
    ) {
        Text(
            if (synced) "已同步" else "未同步",
            color = if (synced) GreenBright else Yellow,
            fontSize = 10.sp,
            modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp)
        )
    }
}

/** "2026-12-06 00:48:22.122" → "12-06 00:48:22"，保证一行内放得下 */
private fun shortTime(t: String): String {
    val parts = t.trim().split(" ")
    if (parts.size == 2 && parts[0].length >= 10) {
        return parts[0].substring(5) + " " + parts[1].take(8)
    }
    return t
}

private fun recordSummary(rec: StoredRecord): String {
    val view = parseRecognitionJson(rec.data)
    if (view != null) {
        val parts = ArrayList<String>()
        view.codes.take(2).forEach { parts.add("[${it.first}] ${it.second}") }
        view.ocr.take(2).forEach { parts.add(it) }
        if (parts.isNotEmpty()) return parts.joinToString(" ｜ ")
    }
    return rec.data.take(60)
}

@Composable
private fun SyncSettingsDialog(
    initial: SyncConfig,
    onDismiss: () -> Unit,
    onSave: (SyncConfig) -> Unit
) {
    var url by remember { mutableStateOf(initial.url) }
    var token by remember { mutableStateOf(initial.token) }
    var timeout by remember { mutableStateOf(initial.timeoutSec.toString()) }

    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("同步接口设置") },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                OutlinedTextField(
                    value = url,
                    onValueChange = { url = it },
                    label = { Text("接口地址") },
                    placeholder = { Text("https://example.com/api/records") },
                    singleLine = true,
                    modifier = Modifier.fillMaxWidth()
                )
                OutlinedTextField(
                    value = token,
                    onValueChange = { token = it },
                    label = { Text("令牌（可选）") },
                    singleLine = true,
                    modifier = Modifier.fillMaxWidth()
                )
                OutlinedTextField(
                    value = timeout,
                    onValueChange = { v -> timeout = v.filter { it.isDigit() } },
                    label = { Text("超时（秒）") },
                    singleLine = true,
                    keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
                    modifier = Modifier.fillMaxWidth()
                )
                Text(
                    "POST JSON：taskCode / time / type / data / snapshot；" +
                        "填写令牌时使用 Bearer 认证；不上传图片。" +
                        "配置后，拍照确认保存的新记录会自动上报；历史记录可手动补同步。",
                    color = TextDim,
                    fontSize = 11.sp
                )
            }
        },
        confirmButton = {
            TextButton(onClick = {
                onSave(
                    SyncConfig(
                        url = url.trim(),
                        token = token.trim(),
                        timeoutSec = timeout.toIntOrNull()?.coerceIn(3, 60) ?: 10
                    )
                )
            }) { Text("保存", color = GreenBright) }
        },
        dismissButton = { TextButton(onClick = onDismiss) { Text("取消") } }
    )
}