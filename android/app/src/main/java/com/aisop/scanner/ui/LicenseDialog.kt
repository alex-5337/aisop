package com.aisop.scanner.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.ContentCopy
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.aisop.scanner.AppModel
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

@Composable
fun LicenseDialog(model: AppModel, onDismiss: () -> Unit) {
    var code by remember { mutableStateOf("") }
    var error by remember { mutableStateOf("") }
    var busy by remember { mutableStateOf(false) }
    val clipboard = LocalClipboardManager.current
    val scope = rememberCoroutineScope()
    val license = model.license

    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("软件注册") },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                val statusColor = when {
                    license.registered -> GreenBright
                    license.expired -> Red
                    else -> Yellow
                }
                Text(
                    if (license.registered) license.message
                    else if (license.expired) "授权已过期，请重新注册"
                    else "软件未注册：请将下方机器码提供给管理员获取注册码",
                    color = statusColor,
                    fontSize = 14.sp
                )

                Text("本机机器码", color = TextDim, fontSize = 12.sp)
                Surface(color = SurfaceHigh, shape = RoundedCornerShape(8.dp)) {
                    Row(
                        Modifier.fillMaxWidth().padding(start = 12.dp, end = 4.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        Text(
                            license.machineCode.ifEmpty { "—" },
                            color = Blue,
                            fontFamily = FontFamily.Monospace,
                            fontSize = 15.sp,
                            fontWeight = FontWeight.SemiBold
                        )
                        IconButton(
                            onClick = {
                                clipboard.setText(AnnotatedString(license.machineCode))
                            }
                        ) {
                            Icon(Icons.Default.ContentCopy, contentDescription = "复制", tint = TextDim)
                        }
                    }
                }
                Text("机器码与本机绑定，更换设备后需要重新发码", color = TextDim, fontSize = 11.sp)

                OutlinedTextField(
                    value = code,
                    onValueChange = {
                        code = it
                        error = ""
                    },
                    label = { Text("注册码") },
                    singleLine = true,
                    modifier = Modifier.fillMaxWidth()
                )
                if (error.isNotEmpty()) {
                    Text(error, color = Red, fontSize = 12.sp)
                }
            }
        },
        confirmButton = {
            TextButton(
                enabled = !busy && code.isNotBlank(),
                onClick = {
                    busy = true
                    scope.launch {
                        val (ok, msg) = withContext(Dispatchers.IO) { model.activate(code.trim()) }
                        busy = false
                        if (ok) {
                            onDismiss()
                        } else {
                            error = msg
                        }
                    }
                }
            ) {
                Text(if (busy) "激活中…" else "激活", color = GreenBright)
            }
        },
        dismissButton = {
            TextButton(onClick = onDismiss) { Text("关闭", color = TextDim) }
        }
    )
}