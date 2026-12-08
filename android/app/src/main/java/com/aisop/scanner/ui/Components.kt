package com.aisop.scanner.ui

import android.graphics.Bitmap
import android.graphics.BitmapFactory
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
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Close
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import com.aisop.scanner.ALL_SYMBOLOGIES
import com.aisop.scanner.AppModel
import com.aisop.scanner.symbologyLabel
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File

@Composable
fun SplashScreen(error: String) {
    Box(Modifier.fillMaxSize().background(Bg), contentAlignment = Alignment.Center) {
        Column(horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(16.dp)) {
            Text("AISOP 视觉识别", color = GreenBright, fontSize = 24.sp, fontWeight = FontWeight.Bold)
            if (error.isEmpty()) {
                CircularProgressIndicator(color = Green, modifier = Modifier.size(32.dp))
                Text("正在准备识别引擎…", color = TextDim)
            } else {
                Text("启动失败：$error", color = Red)
            }
        }
    }
}

@Composable
fun SectionCard(title: String, modifier: Modifier = Modifier, content: @Composable () -> Unit) {
    Surface(
        modifier = modifier.fillMaxWidth(),
        color = Surface,
        shape = RoundedCornerShape(14.dp)
    ) {
        Column(Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Text(title, color = GreenBright, fontSize = 15.sp, fontWeight = FontWeight.SemiBold)
            content()
        }
    }
}

@Composable
fun SimpleDropdown(
    label: String,
    value: String,
    options: List<Pair<String, String>>,
    enabled: Boolean = true,
    onSelect: (String) -> Unit
) {
    var expanded by remember { mutableStateOf(false) }
    Column {
        if (label.isNotBlank()) {
            Text(label, color = if (enabled) TextDim else Outline, fontSize = 12.sp)
        }
        Box {
            Surface(
                color = SurfaceHigh,
                shape = RoundedCornerShape(10.dp),
                modifier = Modifier.fillMaxWidth().clickable(enabled) { expanded = true }
            ) {
                Row(
                    Modifier.fillMaxWidth().padding(horizontal = 12.dp, vertical = 12.dp),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(value, color = if (enabled) TextMain else TextDim, fontSize = 14.sp)
                    Text("▾", color = TextDim, fontSize = 14.sp)
                }
            }
            DropdownMenu(expanded = expanded, onDismissRequest = { expanded = false }) {
                options.forEach { (id, text) ->
                    DropdownMenuItem(
                        text = { Text(text, color = TextMain) },
                        onClick = {
                            expanded = false
                            onSelect(id)
                        }
                    )
                }
            }
        }
    }
}

@Composable
fun StatChip(text: String, color: Color = TextDim) {
    Surface(color = SurfaceHigh, shape = RoundedCornerShape(20.dp)) {
        Text(
            text,
            color = color,
            fontSize = 12.sp,
            maxLines = 1,
            softWrap = false,
            modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp)
        )
    }
}

fun formatStamp(name: String): String {
    if (name.length >= 18 && name.getOrNull(8) == '_') {
        return "${name.substring(0, 4)}-${name.substring(4, 6)}-${name.substring(6, 8)} " +
            "${name.substring(9, 11)}:${name.substring(11, 13)}:${name.substring(13, 15)}.${name.substring(15, 18)}"
    }
    if (name.length >= 15 && name.getOrNull(8) == '_') {
        return "${name.substring(0, 4)}-${name.substring(4, 6)}-${name.substring(6, 8)} " +
            "${name.substring(9, 11)}:${name.substring(11, 13)}:${name.substring(13, 15)}"
    }
    return name
}

fun decodeSampledBitmap(path: String, maxSize: Int = 2048): Bitmap? {
    return try {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeFile(path, bounds)
        var sample = 1
        while (bounds.outWidth / sample > maxSize || bounds.outHeight / sample > maxSize) sample *= 2
        BitmapFactory.decodeFile(path, BitmapFactory.Options().apply { inSampleSize = sample })
    } catch (e: Exception) {
        null
    }
}

@Composable
fun SnapshotDialog(path: String, onDismiss: () -> Unit) {
    val bitmap by produceState<Bitmap?>(initialValue = null, path) {
        value = withContext(Dispatchers.IO) { decodeSampledBitmap(path, 2560) }
    }
    Dialog(onDismissRequest = onDismiss, properties = DialogProperties(usePlatformDefaultWidth = false)) {
        Box(Modifier.fillMaxSize().background(Color.Black.copy(alpha = 0.96f)).clickable { onDismiss() }) {
            val bmp = bitmap
            if (bmp != null) {
                Image(
                    bitmap = bmp.asImageBitmap(),
                    contentDescription = "识别截图",
                    modifier = Modifier.fillMaxSize().padding(8.dp),
                    contentScale = ContentScale.Fit
                )
            } else {
                CircularProgressIndicator(color = Green, modifier = Modifier.align(Alignment.Center))
            }
            IconButton(
                onClick = onDismiss,
                modifier = Modifier.align(Alignment.TopEnd).padding(8.dp)
            ) {
                Icon(Icons.Default.Close, contentDescription = "关闭", tint = Color.White)
            }
            Text(
                File(path).name,
                color = Color.White.copy(alpha = 0.7f),
                fontSize = 12.sp,
                fontFamily = FontFamily.Monospace,
                modifier = Modifier.align(Alignment.BottomStart).padding(16.dp)
            )
        }
    }
}

@Composable
fun ConfirmDialog(title: String, message: String, onDismiss: () -> Unit) {
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text(title) },
        text = { Text(message) },
        confirmButton = { TextButton(onClick = onDismiss) { Text("知道了") } }
    )
}

/** 检测页浮层里的识别设置弹窗（原设置页内容迁移至此）。 */
@Composable
fun RecognitionSettingsDialog(model: AppModel, onDismiss: () -> Unit) {
    val settings = model.settings
    val llmCfg = remember { model.llmConfigStore.load() }
    val llmReady = llmCfg.enabled && llmCfg.url.isNotBlank() && llmCfg.model.isNotBlank()
    var showSymbologies by remember { mutableStateOf(false) }
    val totalTypes = ALL_SYMBOLOGIES.size
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("识别设置") },
        text = {
            Column(
                Modifier.verticalScroll(rememberScrollState()),
                verticalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                Text("参数在下次开始检测时生效", color = TextDim, fontSize = 12.sp)

                Row(verticalAlignment = Alignment.CenterVertically) {
                    Column(Modifier.weight(1f)) {
                        Text("本机文字识别", color = TextMain, fontSize = 14.sp)
                        Text(
                            when {
                                !settings.ocrEnabled && llmReady ->
                                    "本机识别已关闭；大模型文字仍会识别"
                                !settings.ocrEnabled -> "本机识别已关闭"
                                settings.autoAim && llmReady ->
                                    "与大模型并行；只识别自动锁定的铜线区域"
                                settings.autoAim -> "只识别自动锁定的铜线区域"
                                llmReady && settings.roiEnabled ->
                                    "与大模型并行；只识别取景框内文字"
                                llmReady -> "与大模型并行；识别整幅画面"
                                settings.roiEnabled -> "只识别长条取景框内文字"
                                else -> "识别整幅画面文字"
                            },
                            color = TextDim,
                            fontSize = 12.sp
                        )
                    }
                    Switch(
                        checked = settings.ocrEnabled,
                        onCheckedChange = { model.update { s -> s.copy(ocrEnabled = it) } },
                        colors = SwitchDefaults.colors(checkedTrackColor = Green)
                    )
                }

                Row(verticalAlignment = Alignment.CenterVertically) {
                    Column(Modifier.weight(1f)) {
                        Text("条码识别", color = TextMain, fontSize = 14.sp)
                        Text(
                            if (settings.barcodeEnabled) "扫描条码 / 二维码" else "已关闭，不扫描条码",
                            color = TextDim,
                            fontSize = 12.sp
                        )
                    }
                    OutlinedButton(
                        onClick = { showSymbologies = true },
                        enabled = settings.barcodeEnabled
                    ) {
                        Text(
                            "${settings.symbologies.size}/$totalTypes",
                            color = if (settings.barcodeEnabled) GreenBright else TextDim
                        )
                    }
                    Spacer(Modifier.width(8.dp))
                    Switch(
                        checked = settings.barcodeEnabled,
                        onCheckedChange = { model.update { s -> s.copy(barcodeEnabled = it) } },
                        colors = SwitchDefaults.colors(checkedTrackColor = Green)
                    )
                }

                Row(verticalAlignment = Alignment.CenterVertically) {
                    Column(Modifier.weight(1f)) {
                        Text("自动取景", color = TextMain, fontSize = 14.sp)
                        Text(
                            if (settings.autoAim) {
                                "自动找铜线 → 放大 → 对焦 → 稳定后自动拍摄"
                            } else {
                                "关闭；手动对齐取景框后按快门"
                            },
                            color = TextDim,
                            fontSize = 12.sp
                        )
                    }
                    Switch(
                        checked = settings.autoAim,
                        onCheckedChange = { model.update { s -> s.copy(autoAim = it) } },
                        colors = SwitchDefaults.colors(checkedTrackColor = Green)
                    )
                }
            }
        },
        confirmButton = { TextButton(onClick = onDismiss) { Text("完成", color = GreenBright) } }
    )
    if (showSymbologies) {
        SymbologyDialog(model) { showSymbologies = false }
    }
}

@Composable
fun SymbologyDialog(model: AppModel, onDismiss: () -> Unit) {
    val settings = model.settings
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("条码识别") },
        text = {
            Column(Modifier.verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                Text("勾选需要识别的码制，条码至少保留一种", color = TextDim, fontSize = 12.sp)
                ALL_SYMBOLOGIES.forEach { name ->
                    val checked = name in settings.symbologies
                    val canToggle = !checked || settings.symbologies.size > 1
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Switch(
                            checked = checked,
                            enabled = canToggle,
                            onCheckedChange = { on ->
                                model.update { s ->
                                    if (on) s.copy(symbologies = s.symbologies + name)
                                    else s.copy(symbologies = s.symbologies - name)
                                }
                            },
                            colors = SwitchDefaults.colors(checkedTrackColor = Green),
                            modifier = Modifier.size(42.dp)
                        )
                        Text(symbologyLabel(name), color = TextMain, fontSize = 14.sp, modifier = Modifier.padding(start = 10.dp))
                    }
                }
            }
        },
        confirmButton = { TextButton(onClick = onDismiss) { Text("完成", color = GreenBright) } }
    )
}