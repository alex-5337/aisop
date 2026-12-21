package com.aisop.scanner.ui

import android.hardware.camera2.CameraCharacteristics
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.aisop.scanner.ALL_SYMBOLOGIES
import com.aisop.scanner.AppModel
import com.aisop.scanner.LlmClient
import com.aisop.scanner.LlmConfig
import com.aisop.scanner.Page
import com.aisop.scanner.ScenarioEntry
import com.aisop.scanner.findSize
import com.aisop.scanner.listCameras
import com.aisop.scanner.nearestSize
import com.aisop.scanner.resolutionLabel
import com.aisop.scanner.supportedSizes
import com.aisop.scanner.ui.Bg
import com.aisop.scanner.ui.Blue
import com.aisop.scanner.ui.Green
import com.aisop.scanner.ui.GreenBright
import com.aisop.scanner.ui.Red
import com.aisop.scanner.ui.TextDim
import com.aisop.scanner.ui.TextMain
import com.aisop.scanner.ui.Yellow
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

@Composable
fun StartScreen(
    model: AppModel,
    cameraGranted: Boolean,
    onRequestPermission: () -> Unit
) {
    val context = LocalContext.current
    var cameras by remember { mutableStateOf(listCameras(context)) }
    var showLicense by remember { mutableStateOf(false) }
    var showLlm by remember { mutableStateOf(false) }
    var showSymbologies by remember { mutableStateOf(false) }
    var llmCfg by remember { mutableStateOf(model.llmConfigStore.load()) }
    var scenarios by remember { mutableStateOf<List<ScenarioEntry>>(emptyList()) }
    var selectedScenario by remember { mutableStateOf(model.settings.scenarioName) }
    var scenarioTip by remember { mutableStateOf("") }
    var error by remember { mutableStateOf("") }
    val scope = rememberCoroutineScope()

    val settings = model.settings
    val license = model.license
    val llmReady = llmCfg.enabled && llmCfg.url.isNotBlank() && llmCfg.model.isNotBlank()

    val effectiveCamera = cameras.firstOrNull { it.id == settings.cameraId }
        ?: cameras.firstOrNull { it.facing == CameraCharacteristics.LENS_FACING_BACK }
        ?: cameras.firstOrNull()
    val sizes = remember(effectiveCamera?.id) { supportedSizes(context, effectiveCamera?.id) }
    val currentSize = findSize(sizes, settings.width, settings.height)
        ?: nearestSize(sizes, settings.width, settings.height)

    LaunchedEffect(Unit) {
        scenarios = model.scenarioEntries()
        if (scenarios.none { it.profile.name == selectedScenario }) {
            selectedScenario = scenarios.firstOrNull()?.profile?.name ?: selectedScenario
        }
    }

    LaunchedEffect(effectiveCamera?.id, sizes.size, settings.demoMode, settings.width, settings.height) {
        if (settings.demoMode) return@LaunchedEffect
        val size = findSize(sizes, settings.width, settings.height)
            ?: nearestSize(sizes, settings.width, settings.height)
        if (size != null && (settings.width != size.width || settings.height != size.height)) {
            model.update { it.copy(width = size.width, height = size.height) }
        }
        if (effectiveCamera != null && settings.cameraId != effectiveCamera.id) {
            model.update { it.copy(cameraId = effectiveCamera.id) }
        }
    }

    fun startDetection() {
        error = ""
        val llmReady = llmCfg.enabled && llmCfg.url.isNotBlank() && llmCfg.model.isNotBlank()
        if (!settings.ocrEnabled && !settings.barcodeEnabled && !llmReady) {
            error = "请至少开启一种识别方式（文字 / 条码 / 大模型）"
            return
        }
        // 授权校验要读原生状态（可能与识别线程抢锁），放 IO 线程避免点击卡顿
        scope.launch {
            withContext(Dispatchers.IO) { model.refreshLicense() }
            if (!model.license.registered) {
                showLicense = true
                error = if (model.license.expired) "授权已过期，请重新注册" else "软件未注册，请先完成注册"
                return@launch
            }
            if (settings.demoMode) {
                // 演示模式用内置 1280×960 画面，但不覆盖真实相机分辨率配置
                model.page = Page.Detect
                return@launch
            }
            if (!cameraGranted) {
                error = "请先授予相机权限"
                return@launch
            }
            val cam = effectiveCamera
            if (cam == null) {
                error = "没有可用的摄像头"
                return@launch
            }
            val size = currentSize
            if (size != null) {
                model.update { it.copy(cameraId = cam.id, width = size.width, height = size.height) }
            } else {
                model.update { it.copy(cameraId = cam.id) }
            }
            model.page = Page.Detect
        }
    }

    Box(Modifier.fillMaxSize().background(Bg), contentAlignment = Alignment.TopCenter) {
        Column(
            Modifier.widthIn(max = 900.dp).fillMaxHeight()
                .verticalScroll(rememberScrollState()).padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            Column {
                Text("视觉标准化管理系统", color = GreenBright, fontSize = 23.sp, fontWeight = FontWeight.Bold)
                Text("工业条码 / 文字识别", color = TextDim, fontSize = 12.sp)
            }
            Spacer(Modifier.weight(1f))
            StatChip(
                if (license.disabled) "测试版" else if (license.registered) "已授权" else "未注册",
                if (license.disabled) Yellow else if (license.registered) GreenBright else Red
            )
        }

        // 测试版只保留顶部的“测试版”标签；正式授权版才显示机器码/授权入口
        if (!license.disabled) {
            Surface(color = Surface, shape = RoundedCornerShape(14.dp)) {
                Row(
                    Modifier.fillMaxWidth().padding(horizontal = 14.dp, vertical = 10.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    val color = if (license.expired) Red else if (license.registered) GreenBright else Yellow
                    Column(Modifier.weight(1f)) {
                        Text(license.message, color = color, fontSize = 13.sp)
                        Text(
                            "机器码  ${license.machineCode.ifEmpty { "—" }}",
                            color = Blue,
                            fontFamily = FontFamily.Monospace,
                            fontSize = 11.sp
                        )
                    }
                    TextButton(onClick = { showLicense = true }) {
                        Text(if (license.registered) "授权信息" else "注册 / 激活", color = GreenBright)
                    }
                }
            }
        }

        if (!cameraGranted && !settings.demoMode) {
            Surface(color = Red.copy(alpha = 0.16f), shape = RoundedCornerShape(12.dp)) {
                Row(
                    Modifier.fillMaxWidth().padding(12.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text("需要相机权限才能进行检测", color = Red, fontSize = 13.sp, modifier = Modifier.weight(1f))
                    TextButton(onClick = onRequestPermission) { Text("去授权", color = Red) }
                }
            }
        }

        // 场景放在最上面：下面的摄像头/识别参数/识别方式都会随场景切换
        SectionCard("识别场景") {
            SimpleDropdown(
                label = "",
                value = selectedScenario,
                options = scenarios.map { it.profile.name to it.profile.name },
                enabled = scenarios.isNotEmpty()
            ) { name ->
                scope.launch {
                    val applied = model.applyScenario(name)
                    if (applied != null) {
                        selectedScenario = name
                        llmCfg = applied.toLlmConfig()
                        scenarioTip = "已应用「$name」参数"
                    } else {
                        scenarioTip = "应用场景失败"
                    }
                }
            }
            Row(verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    val updated = scenarios.firstOrNull {
                        it.profile.name == selectedScenario
                    }?.updatedAt
                    Text(
                        scenarioTip.ifEmpty {
                            updated?.let { "参数已保存 · ${it.takeLast(8)}" } ?: "尚未保存"
                        },
                        color = TextDim,
                        fontSize = 12.sp
                    )
                }
                TextButton(onClick = {
                    scope.launch {
                        val saved = model.saveScenario(selectedScenario)
                        scenarios = model.scenarioEntries()
                        scenarioTip = if (saved != null) "已保存当前参数" else "保存失败"
                    }
                }) {
                    Text("保存当前参数", color = GreenBright)
                }
            }
        }

        
            SectionCard("识别参数") {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text("大模型识别", color = TextMain, fontSize = 14.sp)
                    Text(
                        when {
                            !llmCfg.enabled -> "关闭时使用本机识别"
                            llmCfg.url.isBlank() -> "接口未配置"
                            llmCfg.model.isNotBlank() -> "已启用（${llmCfg.model}）"
                            else -> "已启用"
                        },
                        color = TextDim,
                        fontSize = 12.sp,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                }
                TextButton(onClick = { showLlm = true }) {
                    Text("接口设置", color = GreenBright)
                }
                Switch(
                    checked = llmCfg.enabled,
                    onCheckedChange = { on ->
                        llmCfg = llmCfg.copy(enabled = on)
                        model.llmConfigStore.save(llmCfg)
                    },
                    colors = SwitchDefaults.colors(checkedTrackColor = Green)
                )
            }
            if (llmCfg.enabled && (llmCfg.url.isBlank() || llmCfg.model.isBlank())) {
                Text(
                    "大模型接口未配置，检测时将回退本机识别",
                    color = Yellow,
                    fontSize = 11.sp
                )
            }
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
                        if (settings.barcodeEnabled) {
                            "${settings.symbologies.size}/${ALL_SYMBOLOGIES.size} 种码制"
                        } else {
                            "已关闭，不扫描条码"
                        },
                        color = TextDim,
                        fontSize = 12.sp
                    )
                }
                TextButton(
                    onClick = { showSymbologies = true },
                    enabled = settings.barcodeEnabled
                ) {
                    Text(
                        "选择码制",
                        color = if (settings.barcodeEnabled) GreenBright else TextDim
                    )
                }
                Switch(
                    checked = settings.barcodeEnabled,
                    onCheckedChange = { model.update { s -> s.copy(barcodeEnabled = it) } },
                    colors = SwitchDefaults.colors(checkedTrackColor = Green)
                )
            }
        }

        SectionCard("摄像头") {
            SimpleDropdown(
                label = "设备",
                value = if (settings.demoMode) "内置测试画面" else (effectiveCamera?.label ?: "(未发现摄像头)"),
                options = cameras.map { it.id to it.label },
                enabled = cameras.isNotEmpty() && !settings.demoMode
            ) { id ->
                val list = supportedSizes(context, id)
                val size = nearestSize(list, settings.width, settings.height)
                    ?: list.firstOrNull()
                model.update {
                    it.copy(
                        cameraId = id,
                        width = size?.width ?: it.width,
                        height = size?.height ?: it.height
                    )
                }
                error = ""
            }
            SimpleDropdown(
                label = "分辨率（识别与预览共用，高清优先）",
                value = if (settings.demoMode) "1280 × 960" else (currentSize?.let { resolutionLabel(it) } ?: "设备默认"),
                options = sizes.map { "${it.width}x${it.height}" to resolutionLabel(it) },
                enabled = sizes.isNotEmpty() && !settings.demoMode
            ) { value ->
                val parts = value.split("x")
                if (parts.size == 2) {
                    val w = parts[0].toIntOrNull() ?: return@SimpleDropdown
                    val h = parts[1].toIntOrNull() ?: return@SimpleDropdown
                    model.update { it.copy(width = w, height = h) }
                }
            }
            Row(verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text("演示输入（内置测试画面）", color = TextMain, fontSize = 14.sp)
                    Text("用内置条码/文字图片验证识别，无需真实摄像头", color = TextDim, fontSize = 12.sp)
                }
                Switch(
                    checked = settings.demoMode,
                    onCheckedChange = { model.update { s -> s.copy(demoMode = it) } },
                    colors = SwitchDefaults.colors(checkedTrackColor = Green)
                )
            }
        }

        if (error.isNotEmpty()) {
            Text(error, color = Red, fontSize = 13.sp)
        }
        if (model.startupError.isNotEmpty()) {
            Text("启动错误：${model.startupError}", color = Red, fontSize = 12.sp)
        }
        Spacer(Modifier.height(84.dp))
        }

        // 底部固定操作栏：开始检测始终可见，不用滚到最下面
        Surface(color = Bg, modifier = Modifier.align(Alignment.BottomCenter).fillMaxWidth()) {
            Column {
                Box(Modifier.fillMaxWidth().height(1.dp).background(SurfaceHigh))
                Box(Modifier.fillMaxWidth(), contentAlignment = Alignment.TopCenter) {
                    Row(
                        Modifier.widthIn(max = 900.dp).fillMaxWidth()
                            .padding(horizontal = 16.dp, vertical = 12.dp),
                        horizontalArrangement = Arrangement.spacedBy(12.dp)
                    ) {
                        Button(
                            onClick = { startDetection() },
                            enabled = model.modelsReady && (settings.demoMode || (cameraGranted && cameras.isNotEmpty())),
                            modifier = Modifier.weight(1.4f).height(52.dp),
                            colors = ButtonDefaults.buttonColors(containerColor = Green, contentColor = Bg),
                            shape = RoundedCornerShape(12.dp)
                        ) {
                            Text(if (model.modelsReady) "开始检测" else "模型准备中…", fontSize = 16.sp, fontWeight = FontWeight.SemiBold)
                        }
                        OutlinedButton(
                            onClick = { model.page = Page.Records },
                            modifier = Modifier.weight(1f).height(52.dp),
                            shape = RoundedCornerShape(12.dp)
                        ) {
                            Text("查看记录", color = TextMain, fontSize = 15.sp)
                        }
                    }
                }
            }
        }
    }

    if (showLicense) {
        LicenseDialog(model) { showLicense = false }
    }
    if (showLlm) {
        LlmSettingsDialog(
            initial = llmCfg,
            defaultPrompt = LlmClient.defaultPrompt(settings.autoAim),
            onDismiss = { showLlm = false },
            onSave = {
                model.llmConfigStore.save(it)
                llmCfg = it
                showLlm = false
            }
        )
    }
    if (showSymbologies) {
        SymbologyDialog(model) { showSymbologies = false }
    }
}

@Composable
private fun LlmSettingsDialog(
    initial: LlmConfig,
    defaultPrompt: String,
    onDismiss: () -> Unit,
    onSave: (LlmConfig) -> Unit
) {
    var url by remember { mutableStateOf(initial.url) }
    var model by remember { mutableStateOf(initial.model) }
    var token by remember { mutableStateOf(initial.token) }
    var timeout by remember { mutableStateOf(initial.timeoutSec.toString()) }
    // 配置里没存过提示词时，直接把当前场景的默认提示词填出来，方便查看和修改
    var prompt by remember { mutableStateOf(initial.prompt.ifBlank { defaultPrompt }) }

    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("大模型识别设置") },
        text = {
            Column(
                verticalArrangement = Arrangement.spacedBy(8.dp),
                modifier = Modifier.verticalScroll(rememberScrollState())
            ) {
                OutlinedTextField(
                    value = url,
                    onValueChange = { url = it },
                    label = { Text("接口地址（chat/completions）") },
                    placeholder = { Text("https://example.com/v1/chat/completions") },
                    singleLine = true,
                    modifier = Modifier.fillMaxWidth()
                )
                OutlinedTextField(
                    value = model,
                    onValueChange = { model = it },
                    label = { Text("模型名称") },
                    singleLine = true,
                    modifier = Modifier.fillMaxWidth()
                )
                OutlinedTextField(
                    value = token,
                    onValueChange = { token = it },
                    label = { Text("令牌（可选，掩码显示）") },
                    singleLine = true,
                    // 令牌不落明文界面：掩码显示，全选后粘贴新值即可替换
                    visualTransformation = PasswordVisualTransformation(),
                    keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Password),
                    modifier = Modifier.fillMaxWidth()
                )
                OutlinedTextField(
                    value = timeout,
                    onValueChange = { v -> timeout = v.filter { it.isDigit() } },
                    label = { Text("超时（秒）") },
                    singleLine = true,
                    modifier = Modifier.fillMaxWidth()
                )
                OutlinedTextField(
                    value = prompt,
                    onValueChange = { prompt = it },
                    label = { Text("识别提示词（可留空）") },
                    placeholder = {
                        Text("可直接修改；清空后回到内置默认（线缆场景：只输出一次长码和一次短码）")
                    },
                    minLines = 4,
                    maxLines = 8,
                    modifier = Modifier.fillMaxWidth()
                )
            }
        },
        confirmButton = {
            TextButton(onClick = {
                onSave(
                    initial.copy(
                        url = url.trim(),
                        model = model.trim(),
                        token = token.trim(),
                        timeoutSec = timeout.toIntOrNull()?.coerceIn(5, 180) ?: 60,
                        prompt = prompt.trim()
                    )
                )
            }) { Text("保存", color = GreenBright) }
        },
        dismissButton = { TextButton(onClick = onDismiss) { Text("取消", color = TextDim) } }
    )
}