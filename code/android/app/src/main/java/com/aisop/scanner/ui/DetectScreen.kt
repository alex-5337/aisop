package com.aisop.scanner.ui

import android.content.pm.ActivityInfo
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CaptureRequest
import android.hardware.display.DisplayManager
import android.media.AudioManager
import android.media.ToneGenerator
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.util.Log
import android.util.Size
import android.view.WindowManager
import androidx.activity.compose.BackHandler
import androidx.camera.camera2.interop.Camera2CameraControl
import androidx.camera.camera2.interop.Camera2CameraInfo
import androidx.camera.camera2.interop.CaptureRequestOptions
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.FocusMeteringAction
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.TorchState
import androidx.camera.core.UseCase
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.gestures.detectTransformGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.filled.CenterFocusStrong
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.FlashOff
import androidx.compose.material.icons.filled.FlashOn
import androidx.compose.material.icons.filled.List
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.runtime.snapshotFlow
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.Size as ComposeSize
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.asAndroidBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.layout
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight

import androidx.compose.ui.unit.Constraints
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.aisop.scanner.AppModel
import com.aisop.scanner.LlmClient
import com.aisop.scanner.LlmVoteResult
import com.aisop.scanner.LocateResult
import com.aisop.scanner.NativeBridge
import com.aisop.scanner.NativeHistory
import com.aisop.scanner.NativeState
import com.aisop.scanner.Page
import com.aisop.scanner.StoredRecord
import com.aisop.scanner.SyncClient
import com.aisop.scanner.cameraLabel
import com.aisop.scanner.llmExtraLines
import com.aisop.scanner.parseNativeHistory
import com.aisop.scanner.parseNativeState
import com.aisop.scanner.parseLocateResult
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.flow.filterNotNull
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.ByteBuffer
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

private const val TAG = "AISOP"
/** 自动取景的最大变焦倍数：实测 4× 左右 1mm 字符识别率最高，再放大反而下降 */
private const val AUTO_MAX_ZOOM = 4.0f

/** 文字里是否含 ≥8 位连续字母数字的长码候选，供裁剪漏码时整幅兜底判断 */
private fun hasLongCode(text: String): Boolean =
    Regex("[A-Za-z0-9]{8,}").containsMatchIn(text)

/** 线缆识别结果格式校验：至少两行（长码 + 短码），且有一行是 ≥8 位字母数字的长码 */
private fun isValidCableText(text: String): Boolean {
    val lines = text.lineSequence()
        .map { it.trim().replace(" ", "") }
        .filter { it.isNotEmpty() }
        .toList()
    return lines.size >= 2 && lines.any { Regex("[A-Za-z0-9]{8,}").matches(it) }
}

/**
 * 送大模型的图像：直接使用当前分辨率原图（不缩放、不旋转/摆正），仅做 JPEG95 编码。
 * 识别精度优先：历史 A/B 实测旋转/放大插值会破坏点阵刻字字形，而缩到长边 1600
 * 会把 1mm 小字细节压糊；网络传输多花点流量换取更高识别率。
 */
private suspend fun encodeForLlm(src: Bitmap): ByteArray =
    withContext(Dispatchers.IO) {
        ByteArrayOutputStream().use { out ->
            src.compress(Bitmap.CompressFormat.JPEG, 95, out)
            val bytes = out.toByteArray()
            Log.i(TAG, "llm img %dx%d jpeg=%dKB".format(src.width, src.height, bytes.size / 1024))
            bytes
        }
    }

@OptIn(ExperimentalCamera2Interop::class)
@Composable
fun DetectScreen(model: AppModel) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val activity = context as? android.app.Activity

    // 屏幕旋转时（configChanges 不重建 Activity）同步相机目标方向。
    // 横屏的两个方向 LocalConfiguration 完全相同，不能靠它判断，否则手机原地掉转 180° 时
    // 预览/分析帧会停在旧角度，画面与 UI 反向。这里直接监听 Display 的物理旋转。
    var displayRotation by remember {
        mutableIntStateOf(activity?.windowManager?.defaultDisplay?.rotation
            ?: android.view.Surface.ROTATION_0)
    }
    DisposableEffect(activity) {
        val dm = context.getSystemService(DisplayManager::class.java)
        val display = activity?.windowManager?.defaultDisplay
        val listener = object : DisplayManager.DisplayListener {
            override fun onDisplayAdded(displayId: Int) = Unit
            override fun onDisplayRemoved(displayId: Int) = Unit
            override fun onDisplayChanged(displayId: Int) {
                if (display != null && displayId == display.displayId) {
                    val r = display.rotation
                    if (r != displayRotation) {
                        Log.i(TAG, "display rotation -> $r")
                        displayRotation = r
                    }
                }
            }
        }
        dm?.registerDisplayListener(listener, Handler(Looper.getMainLooper()))
        onDispose { dm?.unregisterDisplayListener(listener) }
    }

    val settings = model.settings
    val previewView = remember {
        PreviewView(context).apply {
            scaleType = PreviewView.ScaleType.FILL_CENTER
            implementationMode = PreviewView.ImplementationMode.COMPATIBLE
        }
    }

    var state by remember { mutableStateOf(NativeState()) }
    var history by remember { mutableStateOf(NativeHistory()) }
    var startError by remember { mutableStateOf("") }
    var camera by remember { mutableStateOf<Camera?>(null) }
    var previewRef by remember { mutableStateOf<Preview?>(null) }
    var analysisRef by remember { mutableStateOf<ImageAnalysis?>(null) }
    var zoom by remember { mutableFloatStateOf(1f) }
    var zoomMin by remember { mutableFloatStateOf(1f) }
    var zoomMax by remember { mutableFloatStateOf(4f) }
    var hasFlash by remember { mutableStateOf(false) }
    var torchOn by remember { mutableStateOf(false) }
    var showRecords by remember { mutableStateOf(false) }
    var showSettings by remember { mutableStateOf(false) }
    var snapshotPath by remember { mutableStateOf<String?>(null) }
    // 本次拍摄实际使用的识别区（归一化到照片），确认页按它裁剪显示
    var captureRoi by remember { mutableStateOf<Rect?>(null) }

    // 自动取景：采样门控 + 状态机对外状态（候选框/阶段/提示）
    val aimGate = remember { AimGate() }
    var aimPhase by remember { mutableStateOf("idle") }
    var aimBox by remember { mutableStateOf<LocateResult?>(null) }
    var aimHint by remember { mutableStateOf("") }

    // 拍照模式：平时不处理视频流，只有按下拍摄按钮后才取下一帧识别一次
    val pendingCapture = remember { java.util.concurrent.atomic.AtomicBoolean(false) }
    val scope = rememberCoroutineScope()
    // 照片识别确认页：拍下后先给用户看照片和识别结果，确认才保存
    var reviewing by remember { mutableStateOf(false) }
    var reviewPhoto by remember { mutableStateOf<ImageBitmap?>(null) }
    var reviewPhotoSize by remember { mutableStateOf<Pair<Int, Int>?>(null) }
    var reviewTimedOut by remember { mutableStateOf(false) }
    var reviewElapsed by remember { mutableStateOf(0) }
    // 用时统计（ms）：快门 → 照片就绪（对焦/取帧） → 本机结果就绪（识别）
    var captureStartMs by remember { mutableLongStateOf(0L) }
    var photoReadyMs by remember { mutableLongStateOf(0L) }
    var resultReadyMs by remember { mutableLongStateOf(0L) }
    // 大模型识别（可选）：开启后拍照只走大模型，不再跑本机 OCR
    val llmCfg = remember { model.llmConfigStore.load() }
    // 接口地址/模型缺失时回退本机识别，避免拍照后一直失败
    val llmMode = llmCfg.enabled && llmCfg.url.isNotBlank() && llmCfg.model.isNotBlank()
    var llmDone by remember { mutableStateOf(false) }
    var llmText by remember { mutableStateOf("") }
    var llmError by remember { mutableStateOf("") }
    // 多次识别未形成多数/格式不合格：禁止确认保存，提示重拍
    var llmUncertain by remember { mutableStateOf(false) }
    // 历史库去重：同一任务只在记录序号变化时写入
    var lastDbTask by remember { mutableStateOf("") }
    var lastDbSeq by remember { mutableStateOf(-1L) }

    // 线缆等场景：取景时强制横屏；照片拍好后解除强制，恢复系统方向
    val forceLandscape = settings.forceLandscape
    LaunchedEffect(forceLandscape, reviewPhoto != null) {
        val act = activity ?: return@LaunchedEffect
        if (!forceLandscape) return@LaunchedEffect
        act.requestedOrientation = if (reviewPhoto == null) {
            ActivityInfo.SCREEN_ORIENTATION_SENSOR_LANDSCAPE
        } else {
            ActivityInfo.SCREEN_ORIENTATION_FULL_SENSOR
        }
    }
    DisposableEffect(forceLandscape) {
        onDispose {
            if (forceLandscape) {
                activity?.requestedOrientation = ActivityInfo.SCREEN_ORIENTATION_FULL_SENSOR
            }
        }
    }

    // 手动对焦：focusMax 为镜头最近对焦屈光度，0 表示定焦镜头（不支持手动对焦）
    var manualFocus by remember { mutableStateOf(false) }
    var focusMax by remember { mutableFloatStateOf(0f) }
    var focusValue by remember { mutableFloatStateOf(0f) }
    var focusTap by remember { mutableStateOf<Offset?>(null) }

    val demoMode = settings.demoMode
    val demoScene = remember(demoMode, settings.forceLandscape) {
        if (!demoMode) null else try {
            val opts = BitmapFactory.Options().apply {
                inPreferredConfig = Bitmap.Config.ARGB_8888
            }
            // 演示用真实历史照片：线缆场景用 H5/S221ZL2109 难例，其余场景用 P13/2610110535 电缆照
            val asset = if (settings.forceLandscape) "demo_copper.jpg" else "demo_scene.jpg"
            try {
                context.assets.open(asset).use {
                    BitmapFactory.decodeStream(it, null, opts)
                }
            } catch (e: Exception) {
                context.assets.open("demo_scene.jpg").use {
                    BitmapFactory.decodeStream(it, null, opts)
                }
            }
        } catch (e: Exception) {
            Log.e(TAG, "demo scene load failed", e)
            null
        }
    }
    // 自动取景定位用的低分辨率演示帧
    val demoAim = remember(demoScene) {
        demoScene?.let {
            if (it.width > 960) {
                Bitmap.createScaledBitmap(it, 960, (it.height * 960f / it.width).toInt(), true)
            } else it
        }
    }
    val demoFrame = remember(demoScene) {
        demoScene?.let { bmp ->
            val w = bmp.width
            val h = bmp.height
            val bytes = ByteArray(w * h * 4)
            bmp.copyPixelsToBuffer(ByteBuffer.wrap(bytes))
            Triple(w, h, bytes)
        }
    }

    val tone = remember { ToneGenerator(AudioManager.STREAM_MUSIC, 70) }
    DisposableEffect(Unit) {
        onDispose { tone.release() }
    }

    fun beep(type: Int, ms: Int) {
        try {
            tone.startTone(type, ms)
        } catch (e: Exception) {
            Log.w(TAG, "tone failed", e)
        }
    }

    // 对铜线（或画面中心）做 AF/AE；自动取景在变焦过程中就会提前调用，
// 让镜头在稳定判定前收敛，抓拍时不必再等。
    fun focusAt(box: LocateResult?) {
        if (demoMode) return
        runCatching {
            val cam = camera ?: return@runCatching
            if (previewView.width <= 0 || previewView.height <= 0) return@runCatching
            val vw = previewView.width.toFloat()
            val vh = previewView.height.toFloat()
            val point = if (box != null) {
                // 归一化帧坐标 → FILL_CENTER 裁剪后的预览坐标
                val portrait = vh > vw
                val fw = (if (portrait) settings.height else settings.width).toFloat()
                val fh = (if (portrait) settings.width else settings.height).toFloat()
                val s = max(vw / fw, vh / fh)
                previewView.meteringPointFactory.createPoint(
                    box.cx * fw * s + (vw - fw * s) / 2f,
                    box.cy * fh * s + (vh - fh * s) / 2f
                )
            } else {
                previewView.meteringPointFactory.createPoint(vw / 2f, vh / 2f)
            }
            val action = FocusMeteringAction.Builder(
                point,
                FocusMeteringAction.FLAG_AF or FocusMeteringAction.FLAG_AE
            ).setAutoCancelDuration(2, TimeUnit.SECONDS).build()
            cam.cameraControl.startFocusAndMetering(action)
        }.onFailure {
            Log.w(TAG, "focus failed", it)
        }
    }

    // 固定中心长条识别区（归一化坐标）：用于非自动取景，以及自动取景还没定位到铜线时的兜底识别区
    fun centerStripRect(): Rect = Rect(
        (1f - settings.stripW) / 2f,
        (1f - settings.stripH) / 2f,
        (1f + settings.stripW) / 2f,
        (1f + settings.stripH) / 2f
    )

    // 手动快门与自动取景共用同一条拍摄链路：请求原生 → AF/AE → 取帧。
    // preFocused=true 表示自动取景已在变焦/稳定阶段对好焦，跳过等待直接抓拍。
    fun triggerCapture(preFocused: Boolean = false) {
        Log.i(TAG, "triggerCapture preFocused=%b reviewing=%b".format(preFocused, reviewing))
        if (reviewing) return
        captureStartMs = SystemClock.elapsedRealtime()
        photoReadyMs = 0
        resultReadyMs = 0
        reviewPhoto = null
        reviewPhotoSize = null
        reviewTimedOut = false
        reviewing = true
        llmDone = false
        llmText = ""
        llmError = ""
        llmUncertain = false
        beep(ToneGenerator.TONE_PROP_BEEP, 90)
        // 自动取景：按锁定的铜线位置生成一次性识别区，不再需要固定长条对齐。
        // 定位框外扩一点，避免线径边缘/字符上下沿被切掉。
        val roi = if (settings.autoAim) {
            val b = aimBox
            if (b == null) {
                // 还没定位到铜线：只按画面中央固定长条拍摄（预览上同步显示蓝色长条框），
                // 不再回落整幅画面，避免把整幅图发给大模型/本机 OCR
                centerStripRect()
            } else {
                val padX = max(0.03f, b.w * 0.03f)
                val padY = max(0.03f, b.h * 0.5f)
                Rect(
                    (b.cx - b.w / 2f - padX).coerceIn(0f, 1f),
                    (b.cy - b.h / 2f - padY).coerceIn(0f, 1f),
                    (b.cx + b.w / 2f + padX).coerceIn(0f, 1f),
                    (b.cy + b.h / 2f + padY).coerceIn(0f, 1f)
                )
            }
        } else null
        captureRoi = roi
        scope.launch {
            // 并行：本机识别和大模型同时触发
            val ok = runCatching {
                withContext(Dispatchers.IO) {
                    if (roi != null) {
                        NativeBridge.nativeSetCaptureRoi(
                            roi.left, roi.top, roi.width, roi.height
                        )
                    } else {
                        NativeBridge.nativeSetCaptureRoi(0f, 0f, 0f, 0f) // 清除上一次的
                    }
                    NativeBridge.nativeRequestManual()
                }
            }.isSuccess
            if (ok) {
                if (!preFocused) {
                    // 手动快门：来不及等太久，用 180ms 让 AF/AE 快速收敛
                    val b = if (settings.autoAim) aimBox else null
                    focusAt(b)
                    if (!demoMode) delay(180)
                }
                pendingCapture.set(true)
            } else {
                reviewing = false
                reviewPhoto = null
                startError = "拍摄请求失败，请重试"
            }
        }
    }

    DisposableEffect(Unit) {
        activity?.window?.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        onDispose {
            activity?.window?.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        }
    }

    /** 大模型识别：多次并行识别多数表决 + 格式校验，结果不确定时不自动保存 */
    fun startLlmRecognition(photo: Bitmap) {
        llmDone = false
        llmText = ""
        llmError = ""
        llmUncertain = false
        scope.launch {
            try {
                val cfg0 = model.llmConfigStore.load()
                // 提示词留空时按场景取默认：线缆场景用「只输出一次长码+短码」的专用提示词
                val cfg = if (cfg0.prompt.isBlank() && settings.autoAim) {
                    cfg0.copy(prompt = LlmClient.CABLE_PROMPT)
                } else {
                    cfg0
                }
                // 识别区：自动取景按铜线位置裁剪；否则固定长条；都没有则发整幅
                // 识别区：自动取景按铜线位置裁剪；否则固定长条；都没有则发整幅
                val roiNow = captureRoi ?: if (settings.roiEnabled) centerStripRect() else null
                val cropped = if (roiNow != null) {
                    val left = (roiNow.left * photo.width).roundToInt()
                        .coerceIn(0, photo.width - 1)
                    val top = (roiNow.top * photo.height).roundToInt()
                        .coerceIn(0, photo.height - 1)
                    val cw = (roiNow.width * photo.width).roundToInt()
                        .coerceIn(1, photo.width - left)
                    val ch = (roiNow.height * photo.height).roundToInt()
                        .coerceIn(1, photo.height - top)
                    if (cw < photo.width || ch < photo.height) {
                        Bitmap.createBitmap(photo, left, top, cw, ch)
                    } else {
                        photo
                    }
                } else {
                    photo
                }
                val jpeg = encodeForLlm(cropped)
                if (cropped !== photo) cropped.recycle()

                // 线缆场景要求输出「长码 + 短码」两行且含合法长码；投票时按关键字段归并
                val cableMode = settings.autoAim || cfg.prompt == LlmClient.CABLE_PROMPT
                fun candidatesText(v: LlmVoteResult): String =
                    v.votes.take(3).joinToString("；") {
                        val s = it.first.replace("\n", "/")
                        (if (s.length > 48) s.take(48) + "…" else s) + "（${it.second}票）"
                    }
                fun failText(v: LlmVoteResult): String =
                    if (v.total == 0) v.error.ifEmpty { "大模型识别失败" }
                    else "识别结果不一致，请重拍确认：${candidatesText(v)}"

                val vote = LlmClient.recognizeConsensus(cfg, jpeg, cableMode = cableMode)
                var accepted = vote.text
                var failMsg = if (accepted.isEmpty()) failText(vote) else ""
                var uncertain = accepted.isEmpty() && vote.total > 0

                if (accepted.isNotEmpty() && cableMode && !isValidCableText(accepted)) {
                    // 线缆场景只发送裁剪区、不回落整幅；缺合法长码时不自动保存，避免把缺码/错码结果写进记录
                    accepted = ""
                    uncertain = vote.total > 0
                    failMsg = "未识别到有效长码，请重拍确认：${candidatesText(vote)}"
                }
                llmDone = true
                if (accepted.isNotEmpty()) {
                    llmText = accepted
                } else {
                    llmText = ""
                    llmError = failMsg.ifEmpty { "大模型识别失败" }
                    llmUncertain = uncertain
                }
            } catch (t: Throwable) {
                llmDone = true
                llmError = t.message ?: "大模型识别失败"
            }
        }
    }

    if (!demoMode) {
        DisposableEffect(Unit) {
            val executor = Executors.newSingleThreadExecutor()
            var provider: ProcessCameraProvider? = null
            var analysis: ImageAnalysis? = null
            var analyzer: RgbaFrameAnalyzer? = null

            val future = ProcessCameraProvider.getInstance(context)
            future.addListener({
                try {
                    val p = future.get()
                    provider = p
                    p.unbindAll()

                    val resSelector = ResolutionSelector.Builder()
                        .setResolutionStrategy(
                            ResolutionStrategy(
                                Size(settings.width, settings.height),
                                ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER
                            )
                        )
                        // 不指定时 CameraX 默认按 4:3 选，16:9 的目标会落到 4:3 帧（如 1920×1080 → 1920×1440）
                        .setAspectRatioStrategy(AspectRatioStrategy.RATIO_16_9_FALLBACK_AUTO_STRATEGY)
                        .build()

                    val preview = Preview.Builder()
                        .setResolutionSelector(resSelector)
                        .build()
                        .also { it.setSurfaceProvider(previewView.surfaceProvider) }
                    preview.targetRotation = displayRotation
                    previewRef = preview

                    // 高清优先：识别与预览共用同一分辨率（1mm 目标需要原始清晰度）
                    val a = ImageAnalysis.Builder()
                        .setResolutionSelector(resSelector)
                        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                        .build()
                    a.targetRotation = displayRotation
                    analysis = a
                    val an = RgbaFrameAnalyzer(pendingCapture, aimGate) { photo ->
                        if (reviewing) {
                            photoReadyMs = SystemClock.elapsedRealtime()
                            reviewPhoto = photo.asImageBitmap()
                            reviewPhotoSize = photo.width to photo.height
                            if (llmMode) startLlmRecognition(photo)
                        }
                    }
                    analyzer = an
                    a.setAnalyzer(executor, an)

                    val selector = if (settings.cameraId != null) {
                        CameraSelector.Builder().addCameraFilter { infos ->
                            infos.filter { Camera2CameraInfo.from(it).cameraId == settings.cameraId }
                        }.build()
                    } else {
                        CameraSelector.DEFAULT_BACK_CAMERA
                    }

                    val useCases = mutableListOf<UseCase>(preview, a)
                    val bound = p.bindToLifecycle(lifecycleOwner, selector, *useCases.toTypedArray())
                    camera = bound
                    analysisRef = a
                    val z = bound.cameraInfo.zoomState.value
                    if (z != null) {
                        zoomMin = z.minZoomRatio
                        zoomMax = z.maxZoomRatio
                        // 默认 3x：1mm 字符在整幅画面里太小，3x 能让字符占更多像素；
                        // 若设备保留上次变焦，也统一回到这个默认值
                        val base = settings.zoom.coerceIn(z.minZoomRatio, max(z.minZoomRatio, z.maxZoomRatio))
                        zoom = base
                        bound.cameraControl.setZoomRatio(base)
                    }
                    hasFlash = bound.cameraInfo.hasFlashUnit()
                    torchOn = bound.cameraInfo.torchState.value == TorchState.ON
                    focusMax = Camera2CameraInfo.from(bound.cameraInfo)
                        .getCameraCharacteristic(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE) ?: 0f
                } catch (e: Exception) {
                    Log.e(TAG, "camera bind failed", e)
                    startError = "相机启动失败：${e.message}"
                }
            }, ContextCompat.getMainExecutor(context))

            onDispose {
                analyzer?.close()
                analysis?.clearAnalyzer()
                provider?.unbindAll()
                executor.shutdown()
                camera = null
                analysisRef = null
            }
        }
    }

    // 横竖屏切换后更新预览/分析目标方向（相机不重建）
    LaunchedEffect(camera, displayRotation) {
        previewRef?.targetRotation = displayRotation
        analysisRef?.targetRotation = displayRotation
    }

    // 自动对焦优化：显式启用连续拍照对焦；手动模式关闭 AF 并写入镜头屈光度。
    // 节流：拖动只更新界面状态，每 100ms 最多向相机写一次 CaptureRequest，
    // 避免高频请求灌满模拟相机管线导致预览卡死（松手后的终值也会在下一拍写入）
    LaunchedEffect(camera, manualFocus, focusMax) {
        val cam = camera ?: return@LaunchedEffect
        val control = Camera2CameraControl.from(cam.cameraControl)
        fun applyFocus(value: Float) {
            val builder = CaptureRequestOptions.Builder()
            if (manualFocus && focusMax > 0f) {
                builder.setCaptureRequestOption(
                    CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_OFF
                )
                builder.setCaptureRequestOption(
                    CaptureRequest.LENS_FOCUS_DISTANCE, value.coerceIn(0f, focusMax)
                )
            } else {
                builder.setCaptureRequestOption(
                    CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE
                )
            }
            control.setCaptureRequestOptions(builder.build())
        }
        applyFocus(focusValue)
        if (manualFocus && focusMax > 0f) {
            var last = focusValue
            while (isActive) {
                delay(100)
                val v = focusValue
                if (v != last) {
                    applyFocus(v)
                    last = v
                }
            }
        }
    }

    // 变焦同样节流：拖动只改状态，每 100ms 轮询应用一次
    LaunchedEffect(camera) {
        val cam = camera ?: return@LaunchedEffect
        var last = zoom
        while (isActive) {
            delay(100)
            val z = zoom
            if (z != last) {
                cam.cameraControl.setZoomRatio(z.coerceIn(zoomMin, zoomMax))
                last = z
            }
        }
    }

    // 自动取景状态机：铜线定位 → 居中引导 → 闭环变焦 → 稳定判定 → 自动快门。
    // 每 250ms 消费最新定位样本；变焦写入复用上面的 100ms 节流循环。
    LaunchedEffect(camera, settings.autoAim, settings.roiEnabled, settings.stripH) {
        aimGate.enabled = false
        aimGate.sample.set(null)
        if (!settings.autoAim) {
            aimPhase = "idle"; aimBox = null; aimHint = ""
            return@LaunchedEffect
        }
        val baseZoom = settings.zoom
        // 自动变焦上限 4×：实测倍数再高时 1mm 字符反而更难认（插值模糊、景深变浅、
        // 铜线占满画面后形态门限判丢）。这里用绝对上限，不跟场景基准倍率叠加。
        val zCap = min(zoomMax, AUTO_MAX_ZOOM).coerceAtLeast(baseZoom)
        var phase = "search"
        var stableCount = 0
        var lastCx = 0.5f
        var lastCy = 0.5f
        var lastH = 0f
        var sharpMax = 0f
        var zoomSettleUntil = 0L
        var lostCount = 0
        var searchStart = SystemClock.elapsedRealtime()
        var stableStart = 0L
        var cooldownUntil = 0L
        var lastSampleAt = 0L
        var slowCount = 0
        var lastFocusZoom = -1f
        var focusAtMs = 0L
        var prevReviewing = reviewing
        while (isActive) {
            delay(120)
            val now = SystemClock.elapsedRealtime()
            // 确认页关闭（确认/重拍）后冷却 1.5s，防止对同一目标连拍
            if (prevReviewing && !reviewing) {
                // 确认页关闭后等一下再允许自动拍摄：让相机从确认页状态恢复
                cooldownUntil = now + 1500
            }
            prevReviewing = reviewing
            // 确认页/设置弹窗打开时暂停自动取景，避免在弹窗背后自动拍摄
            if (reviewing || showSettings) {
                aimGate.enabled = false
                phase = "idle"; stableCount = 0; sharpMax = 0f; stableStart = 0L
                aimBox = null; aimHint = ""; aimPhase = phase
                continue
            }
            if (now < cooldownUntil) {
                aimGate.enabled = false
                aimPhase = "cooldown"; aimHint = ""
                continue
            }
            aimGate.enabled = true
            val s = aimGate.sample.get() ?: continue
            if (s.atMs <= lastSampleAt) continue
            lastSampleAt = s.atMs
            if (s.atMs < zoomSettleUntil) continue // 在途帧还带着旧倍率，丢弃
            val r = s.result
            if (r.ms > 120) slowCount++ else slowCount = 0
            aimGate.intervalMs = if (slowCount >= 5) 600L else 200L
            if (!r.ok) continue
            if (!r.found) {
                lostCount++
                stableCount = 0; sharpMax = 0f; stableStart = 0L; aimBox = null
                // 变焦后目标丢失：逐步回退倍率重新寻找
                if (lostCount >= 3 && zoom > baseZoom + 0.05f) {
                    zoom = max(baseZoom, zoom * 0.7f)
                    zoomSettleUntil = now + 700
                    lostCount = 0
                }
                phase = "search"
                aimHint = if (now - searchStart > 10000) "未找到铜线，可按中间长条拍摄" else "寻找铜线…"
                aimPhase = phase
                continue
            }
            lostCount = 0
            searchStart = now
            aimBox = r
            if (r.sharp > sharpMax) sharpMax = r.sharp
            val dy = abs(r.cy - 0.5f)
            val level = abs(r.angle) <= 15f
            // 只要求铜线大致放平即可；不再强制居中——识别区直接取定位框，
            // 居中只在变焦会推出画面时才需要（见下方变焦分支）。
            if (!level) {
                stableCount = 0; stableStart = 0L
                phase = "align"
                aimHint = "旋转手机，把铜线放平"
                aimPhase = phase
                lastCx = r.cx; lastCy = r.cy; lastH = r.h
                continue
            }
            // 目标倍率：线径放大到约 13% 帧高（外扩 15% 后仍在 0.18 取景框内）
            var zt = (zoom * (0.13f / r.h.coerceAtLeast(0.005f)))
                .coerceIn(baseZoom, zCap)
            // 缩小方向加迟滞：手抖/运动模糊会让测得的线径忽大忽小，
            // 小幅回落不跟随，避免倍率来回拉锯、一直拍不下去。
            if (zt < zoom && zt > zoom * 0.85f) zt = zoom
            if (abs(zt - zoom) > zoom * 0.05f) {
                val zNext = zoom + 0.5f * (zt - zoom)
                // 数字变焦围绕画面中心裁剪：放大后铜线不能跑出画面
                if ((dy + r.h / 2) * (zNext / zoom) <= 0.48f) {
                    Log.i(TAG, "aim zoom %.2f -> %.2f (target %.2f cap %.2f, h=%.3f)"
                        .format(zoom, zNext, zt, zCap, r.h))
                    zoom = zNext
                    zoomSettleUntil = now + 300
                    stableCount = 0; stableStart = 0L
                    phase = "zoom"
                    aimHint = "放大中…"
                } else {
                    phase = "align"
                    aimHint = if (r.cy < 0.5f) "向上移一点" else "向下移一点"
                }
                aimPhase = phase
                lastCx = r.cx; lastCy = r.cy; lastH = r.h
                continue
            }
            // 倍率到位：先对焦，再快速稳定判定（防手抖，但只等约 0.4s）
            val needFocus = lastFocusZoom < 0f ||
                abs(zoom - lastFocusZoom) > 0.02f * zoom
            if (needFocus) {
                focusAt(r) // 提前收敛，抓拍时不再等待
                lastFocusZoom = zoom
                focusAtMs = now
            }
            if (stableStart == 0L) stableStart = now
            val moved = hypot(r.cx - lastCx, r.cy - lastCy)
            val hChange = if (lastH > 0f) abs(r.h - lastH) / lastH else 1f
            lastCx = r.cx; lastCy = r.cy; lastH = r.h
            if (moved > 0.06f) {
                stableCount = 0
                phase = "align"
                aimHint = "稳住…"
                aimPhase = phase
                continue
            }
            val sharpOk = r.sharp > 0f && r.sharp >= 0.85f * sharpMax
            if (moved < 0.03f && hChange < 0.12f && sharpOk) {
                stableCount++
                phase = "stable"
                aimHint = "稳住…自动拍摄"
                if (stableCount >= 2) {
                    phase = "fired"
                    aimHint = "自动拍摄"
                    aimPhase = phase
                    Log.i(TAG, "aim fire zoom=%.2f stable=%dms".format(zoom, now - stableStart))
                    stableCount = 0; sharpMax = 0f; stableStart = 0L
                    // 刚对过焦且倍率未变：直接抓拍，不再多等 180ms
                    val fresh = abs(zoom - lastFocusZoom) <= 0.02f * zoom &&
                        now - focusAtMs < 1500
                    triggerCapture(preFocused = fresh)
                    continue
                }
            } else {
                stableCount = 0
                phase = "stable"
                aimHint = when {
                    !sharpOk -> "对焦中…"
                    else -> "稳住…"
                }
                if (now - stableStart > 8000) {
                    aimHint = "自动拍摄未触发，可手动按快门"
                }
            }
            aimPhase = phase
        }
    }

    LaunchedEffect(focusTap) {
        if (focusTap != null) {
            delay(900)
            focusTap = null
        }
    }

    LaunchedEffect(Unit) {
        startError = ""
        if (!demoMode) {
            repeat(50) {
                if (camera != null) return@repeat
                delay(100)
            }
            if (camera == null) {
                startError = "相机启动超时，请返回重试"
                return@LaunchedEffect
            }
        }
        // 启动会话要加载识别模型（高分辨率下耗时较长），放 IO 线程避免主线程卡死
        val result = withContext(Dispatchers.IO) {
            NativeBridge.nativeStartSession(
                settings.width,
                settings.height,
                30,
                if (demoMode) "内置测试画面" else cameraLabel(context, settings.cameraId),
                settings.ocrEnabled,
                settings.roiEnabled,
                settings.stripW,
                settings.stripH,
                settings.barcodeEnabled,
                settings.symbologies.sorted().joinToString(",")
            )
        }
        val ok = try { JSONObject(result).optBoolean("ok") } catch (e: Exception) { false }
        if (!ok) {
            val err = try { JSONObject(result).optString("error") } catch (e: Exception) { "" }
            startError = err.ifEmpty { "识别会话启动失败，请查看日志" }
        }
    }

    LaunchedEffect(demoMode) {
        if (!demoMode) return@LaunchedEffect
        val frame = demoFrame ?: return@LaunchedEffect
        var demoLocateBuf: ByteBuffer? = null
        while (isActive) {
            // 自动取景：演示画面也按节拍抽帧定位（不变焦，仅验证定位/稳定/自动快门链路）
            if (aimGate.enabled) {
                val now = SystemClock.elapsedRealtime()
                if (now >= aimGate.nextAt) {
                    aimGate.nextAt = now + aimGate.intervalMs
                    val aim = demoAim
                    if (aim != null) {
                        try {
                            val r = withContext(Dispatchers.IO) {
                                val need = aim.width * aim.height * 4
                                var buf = demoLocateBuf
                                if (buf == null || buf.capacity() < need) {
                                    buf = ByteBuffer.allocateDirect(need)
                                    demoLocateBuf = buf
                                }
                                buf.rewind()
                                aim.copyPixelsToBuffer(buf)
                                buf.rewind()
                                parseLocateResult(
                                    NativeBridge.nativeLocateFrame(buf, aim.width, aim.height)
                                )
                            }
                            aimGate.sample.set(LocateSample(r, SystemClock.elapsedRealtime()))
                        } catch (t: Throwable) {
                            Log.w(TAG, "demo locate failed", t)
                        }
                    }
                }
            }
            // 拍照模式：只有按下拍摄按钮后才推送一帧，其余时间不做处理
            if (pendingCapture.compareAndSet(true, false)) {
                // 识别与截图编码较重，放 IO 线程，避免阻塞主线程导致界面卡死
                try {
                    // 并行：本机条码/OCR 与大模型都要用这一帧
                    withContext(Dispatchers.IO) {
                        NativeBridge.nativePushFrame(frame.third, frame.first, frame.second, 0)
                    }
                    if (reviewing) {
                        val bmp = Bitmap.createBitmap(
                            frame.first, frame.second, Bitmap.Config.ARGB_8888
                        )
                        bmp.copyPixelsFromBuffer(ByteBuffer.wrap(frame.third))
                        photoReadyMs = SystemClock.elapsedRealtime()
                        reviewPhoto = bmp.asImageBitmap()
                        reviewPhotoSize = bmp.width to bmp.height
                        if (llmMode) startLlmRecognition(bmp)
                    }
                } catch (t: Throwable) {
                    Log.e(TAG, "demo push failed", t)
                }
            }
            delay(30)
        }
    }

    LaunchedEffect(Unit) {
        var tick = 0
        while (isActive) {
            // 单次轮询失败（数据库/网络/原生异常）只记录日志，不能让界面循环崩掉
            try {
                // 拍完还没有真正送入原生（照片还没显示）时不要泵帧，
                // 否则会拿上一张缓存帧把这次的手动识别请求提前消费掉
                val needPump = reviewing && !state.reviewDone && reviewPhoto != null &&
                    (!reviewTimedOut || tick % 10 == 0)
                val (s, h) = withContext(Dispatchers.IO) {
                    // 确认页期间持续驱动识别流水线：真机高分辨率/首次加载模型可能超过几秒，
                    // 只喂固定次数的帧会导致结果永远取不回来（表现为“识别超时”）
                    if (needPump) NativeBridge.nativePump()
                    val st = parseNativeState(NativeBridge.nativeStateJson())
                    val hi = parseNativeHistory(NativeBridge.nativeHistoryJson())
                    st to hi
                }
                // 新记录写入历史库（删除 / 同步状态在历史页管理）
                if (h.taskCode.isNotEmpty() &&
                    (h.taskCode != lastDbTask || h.recordSeq != lastDbSeq)
                ) {
                    lastDbTask = h.taskCode
                    lastDbSeq = h.recordSeq
                    val profileSnapshot = model.currentProfile().auditJson()
                    val scenarioName = settings.scenarioName
                    withContext(Dispatchers.IO) {
                        val cfg = model.syncConfigStore.load()
                        h.entries.forEach { e ->
                            if (e.type != "INFO" && e.snapshot.isNotEmpty()) {
                                // 历史里的 snapshot 可能是绝对路径，也可能只是文件名
                                val snapFile = File(e.snapshot)
                                val path = if (snapFile.isAbsolute) {
                                    e.snapshot
                                } else {
                                    File(
                                        model.baseDir,
                                        "captures/${h.taskCode}/${e.snapshot}"
                                    ).absolutePath
                                }
                                // 历史条目的 time 只有 HH:mm:ss 时，用任务号里的日期补全
                                val recTime = if (e.time.length <= 8 && h.taskCode.length >= 8) {
                                    "${h.taskCode.substring(0, 4)}-${h.taskCode.substring(4, 6)}-" +
                                        "${h.taskCode.substring(6, 8)} ${e.time}"
                                } else {
                                    e.time
                                }
                                val id = model.recordsStore.insert(
                                    taskCode = h.taskCode,
                                    time = recTime,
                                    type = e.type,
                                    data = e.data,
                                    snapshotPath = path,
                                    scenario = scenarioName,
                                    source = "local",
                                    profile = profileSnapshot,
                                    focusMs = if (photoReadyMs > captureStartMs) photoReadyMs - captureStartMs else 0,
                                    ocrMs = if (resultReadyMs > photoReadyMs) resultReadyMs - photoReadyMs else 0,
                                    totalMs = if (resultReadyMs > captureStartMs) resultReadyMs - captureStartMs else 0
                                )
                                // 已配置接口：确认保存的新记录立即上报服务器
                                if (id > 0 && cfg.url.isNotBlank()) {
                                    val rec = StoredRecord(
                                        id = id,
                                        taskCode = h.taskCode,
                                        time = recTime,
                                        type = e.type,
                                        data = e.data,
                                        snapshot = path,
                                        synced = false,
                                        syncedAt = "",
                                        scenario = scenarioName,
                                        source = "local",
                                        profile = profileSnapshot
                                    )
                                    if (SyncClient.push(cfg, rec)) {
                                        model.recordsStore.markSynced(
                                            listOf(id), SyncClient.nowStamp()
                                        )
                                    }
                                }
                            }
                        }
                    }
                }
                // 只在点拍摄时提示一次；自动识别结果不再蜂鸣，避免连续“嘀嘀嘀”
                if (!state.reviewDone && s.reviewDone && photoReadyMs > 0L) {
                    resultReadyMs = SystemClock.elapsedRealtime()
                }
                state = s
                history = h
            } catch (t: Throwable) {
                Log.e(TAG, "state poll failed", t)
            }
            tick++
            delay(200)
        }
    }

    // 计时显示：拍摄/识别共用，便于真机判断卡在哪个阶段
    LaunchedEffect(reviewing) {
        if (!reviewing) {
            reviewElapsed = 0
            return@LaunchedEffect
        }
        reviewElapsed = 0
        while (isActive) {
            delay(1000)
            reviewElapsed++
        }
    }

    // 超时保护：拍下后 20s 还没拿到照片（相机异常）自动退出；
    // 用 snapshotFlow 监听照片到达，避免长驻协程读到旧的 reviewPhoto 状态误超时。
    // 照片显示后，如果 60s 仍无结果但识别线程明显在忙（大图 OCR 很慢），
    // 不误报超时，继续等并显示进度；硬上限 3 分钟。
    LaunchedEffect(reviewing, reviewPhoto) {
        if (!reviewing) return@LaunchedEffect
        if (reviewPhoto == null) {
            val arrived = withTimeoutOrNull(20000) {
                snapshotFlow { reviewPhoto }.filterNotNull().first()
            }
            if (arrived == null) {
                if (reviewing) {
                    reviewing = false
                    startError = "拍照超时，请重试"
                }
                return@LaunchedEffect
            }
        }
        // 大模型请求有自己的 HTTP 超时；这里同时兜底本机条码/OCR 的超时
        delay(60000)
        if (!state.reviewDone && !state.manualBusy && !state.ocrBusy) {
            reviewTimedOut = true
        }
        delay(120000)
        if (!state.reviewDone) reviewTimedOut = true
    }

    DisposableEffect(Unit) {
        onDispose {
            // 关闭会话要抢原生锁，放到后台线程，避免退出页面时主线程被阻塞（ANR）
            Thread({
                try {
                    NativeBridge.nativeCloseSession()
                } catch (t: Throwable) {
                    Log.w(TAG, "close session failed", t)
                }
            }, "aisop-close").start()
        }
    }

    BackHandler { model.page = Page.Start }

    // 确认页打开时，返回键等于“重拍”，不直接退出检测页
    BackHandler(enabled = reviewing) {
        scope.launch {
            // 无论原生取消是否成功，都必须关掉确认页，不能把用户困在这里
            // 无论哪个模式，都要清掉原生挂起的识别结果
            runCatching {
                withContext(Dispatchers.IO) { NativeBridge.nativeDiscardReview() }
            }.onFailure { Log.w(TAG, "discard review failed", it) }
            reviewing = false
            reviewPhoto = null
            reviewPhotoSize = null
        }
    }

    val statusText = when {
        startError.isNotEmpty() -> "相机异常"
        !state.open -> "未打开"
        state.running -> "拍照模式"
        else -> "就绪"
    }
    val statusColor = when {
        startError.isNotEmpty() -> Red
        state.running -> GreenBright
        else -> Blue
    }
    // 手动识别走独立线程并可中断自动识别：不再用 manualBusy 禁用快门，
    // 否则真机上识别卡住/超时后按钮会一直灰着，无法重拍
    val canManual = state.open
    val resultCount = state.codes.size + state.ocr.size

    Box(
        Modifier
            .fillMaxSize()
            .background(Color.Black)
            .pointerInput(demoMode, manualFocus) {
                detectTapGestures { offset ->
                    val cam = camera ?: return@detectTapGestures
                    if (demoMode || manualFocus) return@detectTapGestures
                    val point = previewView.meteringPointFactory.createPoint(offset.x, offset.y)
                    val action = FocusMeteringAction
                        .Builder(point, FocusMeteringAction.FLAG_AF or FocusMeteringAction.FLAG_AE)
                        .setAutoCancelDuration(3, TimeUnit.SECONDS)
                        .build()
                    cam.cameraControl.startFocusAndMetering(action)
                    focusTap = offset
                }
            }
    ) {
        if (demoMode) {
            val bmp = demoScene
            if (bmp != null) {
                Image(
                    bitmap = bmp.asImageBitmap(),
                    contentDescription = "演示画面",
                    modifier = Modifier.fillMaxSize(),
                    contentScale = ContentScale.Crop
                )
            }
        } else {
            AndroidView(factory = { previewView }, modifier = Modifier.fillMaxSize())
        }

        OverlayCanvas(
            focusTap = focusTap,
            // 识别区框：自动取景已定位到铜线时画绿框（识别区跟着铜线走）；
            // 还没定位到铜线时画将要用于兜底拍摄的中心长条蓝框，让用户知道当前拍哪里
            roiEnabled = if (settings.autoAim) aimBox == null else settings.roiEnabled,
            stripW = settings.stripW,
            stripH = settings.stripH,
            aimBox = if (settings.autoAim) aimBox else null,
            aimAlign = settings.autoAim && aimPhase == "align",
            modifier = Modifier.fillMaxSize()
        )

        Column(Modifier.fillMaxSize()) {
            Row(
                Modifier.fillMaxWidth().padding(horizontal = 10.dp, vertical = 8.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                OverlayIconButton(onClick = { model.page = Page.Start }) {
                    Icon(
                        Icons.AutoMirrored.Filled.ArrowBack,
                        contentDescription = "返回设置",
                        tint = Color.White,
                        modifier = Modifier.size(22.dp)
                    )
                }
                Spacer(Modifier.weight(1f))
                if (!demoMode && hasFlash) {
                    OverlayIconButton(onClick = {
                        val next = !torchOn
                        torchOn = next
                        camera?.cameraControl?.enableTorch(next)
                    }) {
                        Icon(
                            if (torchOn) Icons.Default.FlashOn else Icons.Default.FlashOff,
                            contentDescription = "闪光灯",
                            tint = if (torchOn) Yellow else Color.White,
                            modifier = Modifier.size(22.dp)
                        )
                    }
                    Spacer(Modifier.width(8.dp))
                }
                if (!demoMode && focusMax > 0f) {
                    OverlayIconButton(onClick = {
                        manualFocus = !manualFocus
                        if (!manualFocus) focusValue = 0f
                    }) {
                        Icon(
                            Icons.Default.CenterFocusStrong,
                            contentDescription = if (manualFocus) "切换自动对焦" else "切换手动对焦",
                            tint = if (manualFocus) Yellow else Color.White,
                            modifier = Modifier.size(22.dp)
                        )
                    }
                    Spacer(Modifier.width(8.dp))
                }
                OverlayIconButton(onClick = { showSettings = true }) {
                    Icon(
                        Icons.Default.Settings,
                        contentDescription = "识别设置",
                        tint = Color.White,
                        modifier = Modifier.size(22.dp)
                    )
                }
                Spacer(Modifier.width(8.dp))
                OverlayIconButton(onClick = { model.page = Page.Records }) {
                    Icon(
                        Icons.Default.List,
                        contentDescription = "识别记录",
                        tint = Color.White,
                        modifier = Modifier.size(22.dp)
                    )
                }
            }

            Row(
                Modifier.fillMaxWidth().padding(horizontal = 10.dp),
                horizontalArrangement = Arrangement.spacedBy(6.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                OverlayChip(statusText, statusColor)
                OverlayChip("结果 $resultCount", GreenBright, onClick = { showRecords = !showRecords })
                if (settings.autoAim && aimHint.isNotEmpty()) {
                    OverlayChip(
                        aimHint,
                        when (aimPhase) {
                            "stable", "fired" -> GreenBright
                            "align" -> Yellow
                            else -> Blue
                        }
                    )
                }
            }

            if (state.recordError.isNotEmpty()) {
                Surface(
                    color = Red.copy(alpha = 0.75f),
                    shape = RoundedCornerShape(8.dp),
                    modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp)
                ) {
                    Text(
                        state.recordError,
                        color = Color.White,
                        fontSize = 11.sp,
                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp)
                    )
                }
            }

            // 变焦/对焦：左右边缘竖直滑杆（音量调节式），拇指可达，不遮挡预览画面
            Row(
                Modifier.fillMaxWidth().weight(1f),
                verticalAlignment = Alignment.CenterVertically
            ) {
                if (!demoMode && zoomMax > zoomMin + 0.01f) {
                    VerticalSliderPill(
                        label = "变焦",
                        valueText = "${"%.1f".format(zoom)}×",
                        value = zoom,
                        valueRange = zoomMin..zoomMax,
                        onValueChange = { zoom = it },
                        modifier = Modifier.padding(start = 4.dp)
                    )
                }
                Spacer(Modifier.weight(1f))
                if (!demoMode && manualFocus && focusMax > 0f) {
                    VerticalSliderPill(
                        label = "对焦",
                        valueText = if (focusValue < 0.05f) "∞" else "%.1f".format(focusValue),
                        value = focusValue,
                        valueRange = 0f..focusMax,
                        onValueChange = { focusValue = it },
                        modifier = Modifier.padding(end = 4.dp)
                    )
                }
            }

            if (showRecords) {
                RecordsPane(
                    state = state,
                    history = history,
                    roiEnabled = settings.roiEnabled,
                    onSnapshot = { snapshotPath = it },
                    onClose = { showRecords = false },
                    modifier = Modifier.fillMaxWidth().fillMaxHeight(0.38f).padding(horizontal = 8.dp)
                )
            }

            // 底部只保留拍摄按钮，居中排列
            Row(
                Modifier.fillMaxWidth().padding(horizontal = 10.dp, vertical = 10.dp),
                horizontalArrangement = Arrangement.Center,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Box(
                    Modifier
                        .size(74.dp)
                        .clip(CircleShape)
                        .border(3.dp, Color.White.copy(alpha = 0.9f), CircleShape)
                        .background(Color.White.copy(alpha = 0.18f))
                        .clickable(enabled = canManual && !reviewing) {
                            triggerCapture()
                        },
                    contentAlignment = Alignment.Center
                ) {
                    Box(
                        Modifier
                            .size(56.dp)
                            .clip(CircleShape)
                            .background(if (canManual) Color.White else Color.White.copy(alpha = 0.4f))
                    )
                }
            }
        }

        if (startError.isNotEmpty()) {
            Surface(
                color = Color.Black.copy(alpha = 0.7f),
                shape = RoundedCornerShape(12.dp),
                modifier = Modifier.align(Alignment.Center).padding(24.dp)
            ) {
                Text(startError, color = Red, fontSize = 14.sp, modifier = Modifier.padding(16.dp))
            }
        }

        // 照片识别确认页：不再往实时画面上回写识别框
        if (reviewing) {
            ReviewOverlay(
                photo = reviewPhoto,
                photoSize = reviewPhotoSize,
                // 识别区：优先用本次拍摄的动态区域；未启用自动取景时退回固定长条
                cropRect = captureRoi ?: if (settings.roiEnabled) centerStripRect() else null,
                state = state,
                timedOut = reviewTimedOut,
                elapsedSec = reviewElapsed,
                llmMode = llmMode,
                llmDone = llmDone,
                llmText = llmText,
                llmError = llmError,
                llmUncertain = llmUncertain,
                onRetake = {
                    scope.launch {
                        runCatching {
                            withContext(Dispatchers.IO) { NativeBridge.nativeDiscardReview() }
                        }.onFailure { Log.w(TAG, "discard review failed", it) }
                        reviewing = false
                        reviewPhoto = null
                        reviewPhotoSize = null
                    }
                },
                onConfirm = {
                    if (llmMode) {
                        // 并行模式：本机条码/OCR + 大模型文字合并成一条记录
                        val text = llmText.trim()
                        val codes = state.codes
                        val ocr = state.ocr
                        if (text.isNotEmpty() || codes.isNotEmpty() || ocr.isNotEmpty()) {
                            val bmp = reviewPhoto?.asAndroidBitmap()
                            scope.launch {
                                val ok = runCatching {
                                    withContext(Dispatchers.IO) { NativeBridge.nativeDiscardReview() }
                                    model.saveRecognitionResult(
                                        text, codes, ocr, bmp,
                                        focusMs = if (photoReadyMs > captureStartMs) photoReadyMs - captureStartMs else 0,
                                        ocrMs = if (resultReadyMs > photoReadyMs) resultReadyMs - photoReadyMs else 0,
                                        totalMs = if (resultReadyMs > captureStartMs) resultReadyMs - captureStartMs else 0
                                    )
                                }.getOrElse {
                                    Log.e(TAG, "save merged record failed", it)
                                    false
                                }
                                reviewing = false
                                reviewPhoto = null
                                reviewPhotoSize = null
                                if (!ok) startError = "保存失败，请检查存储空间后重试"
                            }
                        }
                    } else {
                        scope.launch {
                            val ok = runCatching {
                                withContext(Dispatchers.IO) { NativeBridge.nativeCommitReview() }
                            }.onFailure { Log.w(TAG, "commit review failed", it) }.isSuccess
                            reviewing = false
                            reviewPhoto = null
                            reviewPhotoSize = null
                            if (!ok) startError = "保存失败，请查看日志后重试"
                        }
                    }
                }
            )
        }
    }

    snapshotPath?.let { path -> SnapshotDialog(path) { snapshotPath = null } }
    if (showSettings) {
        RecognitionSettingsDialog(model) { showSettings = false }
    }
}

@Composable
private fun OverlayIconButton(
    onClick: () -> Unit,
    enabled: Boolean = true,
    content: @Composable () -> Unit
) {
    Surface(
        color = Color.Black.copy(alpha = if (enabled) 0.35f else 0.2f),
        shape = CircleShape,
        modifier = Modifier.size(40.dp)
    ) {
        Box(
            Modifier.fillMaxSize().clickable(enabled = enabled, onClick = onClick),
            contentAlignment = Alignment.Center
        ) { content() }
    }
}

@Composable
private fun OverlayChip(text: String, color: Color, onClick: (() -> Unit)? = null) {
    Surface(
        color = Color.Black.copy(alpha = 0.4f),
        shape = RoundedCornerShape(14.dp),
        modifier = if (onClick != null) Modifier.clickable(onClick = onClick) else Modifier
    ) {
        Text(
            text,
            color = color,
            fontSize = 11.sp,
            maxLines = 1,
            softWrap = false,
            modifier = Modifier.padding(horizontal = 9.dp, vertical = 4.dp)
        )
    }
}

@Composable
private fun overlaySliderColors() = SliderDefaults.colors(
    thumbColor = GreenBright,
    activeTrackColor = Green,
    inactiveTrackColor = Color.White.copy(alpha = 0.3f)
)

// 竖直滑杆（音量调节式）：横向 Slider 旋转 -90°，layout 交换宽高，
// 触摸坐标由 graphicsLayer 自动换算，最大值在顶端
@Composable
private fun VerticalSliderPill(
    label: String,
    valueText: String,
    value: Float,
    valueRange: ClosedFloatingPointRange<Float>,
    onValueChange: (Float) -> Unit,
    modifier: Modifier = Modifier
) {
    Surface(
        color = Color.Black.copy(alpha = 0.35f),
        shape = RoundedCornerShape(22.dp),
        modifier = modifier
    ) {
        Column(
            Modifier.padding(horizontal = 2.dp, vertical = 10.dp),
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            Text(label, color = Color.White, fontSize = 10.sp, maxLines = 1, softWrap = false)
            Spacer(Modifier.height(4.dp))
            Box(Modifier.width(36.dp).height(250.dp), contentAlignment = Alignment.Center) {
                Slider(
                    value = value,
                    onValueChange = onValueChange,
                    valueRange = valueRange,
                    colors = overlaySliderColors(),
                    modifier = Modifier
                        .graphicsLayer { rotationZ = -90f }
                        .layout { measurable, constraints ->
                            val placeable = measurable.measure(
                                Constraints.fixed(constraints.maxHeight, constraints.maxWidth)
                            )
                            layout(constraints.maxWidth, constraints.maxHeight) {
                                placeable.placeRelative(
                                    x = (constraints.maxWidth - placeable.width) / 2,
                                    y = (constraints.maxHeight - placeable.height) / 2
                                )
                            }
                        }
                )
            }
            Spacer(Modifier.height(4.dp))
            Text(
                valueText,
                color = GreenBright,
                fontSize = 10.sp,
                fontFamily = FontFamily.Monospace,
                maxLines = 1,
                softWrap = false
            )
        }
    }
}

@Composable
private fun RecordsPane(
    state: NativeState,
    history: NativeHistory,
    roiEnabled: Boolean,
    onSnapshot: (String) -> Unit,
    onClose: () -> Unit,
    modifier: Modifier = Modifier
) {
    Surface(color = Color.Black.copy(alpha = 0.62f), shape = RoundedCornerShape(12.dp), modifier = modifier) {
        Column(Modifier.fillMaxSize()) {
            Row(
                Modifier.fillMaxWidth().padding(horizontal = 10.dp, vertical = 4.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text("识别结果", color = GreenBright, fontSize = 13.sp, fontWeight = FontWeight.SemiBold)
                Spacer(Modifier.width(8.dp))
                Text(
                    "任务 ${history.taskCode.ifEmpty { "—" }}",
                    color = TextDim,
                    fontSize = 10.sp,
                    fontFamily = FontFamily.Monospace,
                    maxLines = 1,
                    modifier = Modifier.weight(1f)
                )
                IconButton(onClick = onClose, modifier = Modifier.size(28.dp)) {
                    Icon(Icons.Default.Close, contentDescription = "收起结果", tint = TextDim, modifier = Modifier.size(16.dp))
                }
            }
            LazyColumn(
                Modifier.fillMaxSize().padding(horizontal = 8.dp, vertical = 4.dp),
                verticalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                if (state.codes.isEmpty() && state.ocr.isEmpty() && history.entries.isEmpty()) {
                    item {
                        Text(
                            if (roiEnabled) {
                                "将字符放入中间长条取景框\n识别成功后自动保存截图"
                            } else {
                                "整幅画面识别\n识别成功后自动保存截图"
                            },
                            color = TextDim,
                            fontSize = 12.sp,
                            modifier = Modifier.padding(16.dp)
                        )
                    }
                }
                items(state.codes) { code ->
                    RecordEntry(
                        title = "[${code.type}] ${code.data}",
                        subtitle = if (code.fresh) "新识别" else "已确认",
                        snapshot = "",
                        isNew = code.fresh,
                        onSnapshot = onSnapshot
                    )
                }
                items(state.ocr) { line ->
                    RecordEntry(
                        title = "[文字] ${line.text}",
                        subtitle = "置信 ${"%.2f".format(line.score)}",
                        snapshot = "",
                        isNew = line.fresh,
                        onSnapshot = onSnapshot
                    )
                }
                if (history.entries.isNotEmpty()) {
                    item {
                        Text(
                            "本次任务历史（${history.entries.size}）",
                            color = TextDim,
                            fontSize = 11.sp,
                            modifier = Modifier.padding(top = 6.dp, bottom = 2.dp)
                        )
                    }
                    items(history.entries) { e ->
                        RecordEntry(
                            title = "[${if (e.type == "OCR") "文字" else e.type}] ${e.data}",
                            subtitle = e.time,
                            snapshot = e.snapshot,
                            isNew = false,
                            onSnapshot = onSnapshot
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun RecordEntry(
    title: String,
    subtitle: String,
    snapshot: String,
    isNew: Boolean,
    onSnapshot: (String) -> Unit
) {
    Row(
        Modifier
            .fillMaxWidth()
            .background(Color.White.copy(alpha = 0.08f), RoundedCornerShape(8.dp))
            .padding(8.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Column(Modifier.weight(1f)) {
            Text(
                title,
                color = if (isNew) GreenBright else TextMain,
                fontSize = 13.sp,
                fontWeight = if (isNew) FontWeight.SemiBold else FontWeight.Normal,
                maxLines = 2
            )
            Text(subtitle, color = TextDim, fontSize = 10.sp, fontFamily = FontFamily.Monospace)
        }
        if (snapshot.isNotEmpty()) {
            Spacer(Modifier.width(6.dp))
            Surface(
                color = Color.White.copy(alpha = 0.12f),
                shape = RoundedCornerShape(6.dp),
                modifier = Modifier.size(46.dp).clickable { onSnapshot(snapshot) }
            ) {
                Box(contentAlignment = Alignment.Center) {
                    Icon(Icons.Default.List, contentDescription = "查看截图", tint = Green, modifier = Modifier.size(18.dp))
                }
            }
        }
    }
}

@Composable
private fun OverlayCanvas(
    focusTap: Offset?,
    roiEnabled: Boolean,
    stripW: Float,
    stripH: Float,
    aimBox: LocateResult? = null,
    aimAlign: Boolean = false,
    modifier: Modifier = Modifier
) {
    val yellow = Yellow
    val blue = Blue
    val green = GreenBright
    Canvas(modifier = modifier) {
        // 长条取景区域：通用场景整幅识别时不显示
        if (roiEnabled) {
            val w = size.width * stripW
            val h = size.height * stripH
            drawRect(
                color = blue.copy(alpha = 0.65f),
                topLeft = Offset((size.width - w) / 2f, (size.height - h) / 2f),
                size = ComposeSize(w, h),
                style = Stroke(width = 1.5.dp.toPx())
            )
        }
        // 自动取景：铜线候选框 + 居中引导箭头（箭头指向手机应移动的方向）
        aimBox?.let { b ->
            val bw = b.w * size.width
            val bh = b.h * size.height
            val bx = b.cx * size.width - bw / 2f
            val by = b.cy * size.height - bh / 2f
            drawRect(
                color = green.copy(alpha = 0.85f),
                topLeft = Offset(bx, by),
                size = ComposeSize(bw, bh),
                style = Stroke(width = 2.dp.toPx())
            )
            if (aimAlign) {
                val dx = b.cx - 0.5f
                val dy = b.cy - 0.5f
                val len = hypot(dx, dy)
                if (len > 0.02f) {
                    val ux = dx / len
                    val uy = dy / len
                    val c = Offset(size.width / 2f, size.height / 2f)
                    val tip = Offset(c.x + ux * 60.dp.toPx(), c.y + uy * 60.dp.toPx())
                    val tail = Offset(c.x + ux * 24.dp.toPx(), c.y + uy * 24.dp.toPx())
                    drawLine(
                        color = yellow,
                        start = tail,
                        end = tip,
                        strokeWidth = 4.dp.toPx()
                    )
                    // 箭头两翼
                    val px = -uy
                    val py = ux
                    val wing = 12.dp.toPx()
                    val back = 14.dp.toPx()
                    drawLine(
                        color = yellow,
                        start = tip,
                        end = Offset(tip.x - ux * back + px * wing, tip.y - uy * back + py * wing),
                        strokeWidth = 4.dp.toPx()
                    )
                    drawLine(
                        color = yellow,
                        start = tip,
                        end = Offset(tip.x - ux * back - px * wing, tip.y - uy * back - py * wing),
                        strokeWidth = 4.dp.toPx()
                    )
                }
            }
        }
        focusTap?.let { p ->
            drawCircle(color = yellow, radius = 42.dp.toPx(), center = p, style = Stroke(width = 2.dp.toPx()))
            drawCircle(color = yellow, radius = 3.dp.toPx(), center = p)
        }
    }
}

/** 照片识别确认页：只显示参与识别的取景区域，支持双指缩放；确认后才写入记录 */
@Composable
private fun ReviewOverlay(
    photo: ImageBitmap?,
    photoSize: Pair<Int, Int>?,
    // 识别区（归一化到照片，null = 整幅）
    cropRect: Rect?,
    state: NativeState,
    timedOut: Boolean,
    elapsedSec: Int,
    llmMode: Boolean,
    llmDone: Boolean,
    llmText: String,
    llmError: String,
    llmUncertain: Boolean,
    onRetake: () -> Unit,
    onConfirm: () -> Unit
) {
    val green = GreenBright
    val yellow = Yellow
    val resultCount = state.codes.size + state.ocr.size
    val llmHas = llmText.isNotBlank()
    val done = if (llmMode) {
        llmDone && (state.reviewDone || timedOut)
    } else {
        state.reviewDone
    }
    val stage = when {
        llmMode -> "识别中（本机 + 大模型）"
        state.ocrStatus.startsWith("加载") -> "文字模型加载中"
        state.ocrBusy -> "文字识别中"
        state.scanBusy -> "条码扫描中"
        else -> "识别中"
    }
    // 只显示实际参与识别的区域；null 表示整幅
    val crop: Rect = remember(photo, cropRect) {
        val p = photo ?: return@remember Rect(0f, 0f, 1f, 1f)
        val r = cropRect ?: Rect(0f, 0f, 1f, 1f)
        Rect(
            r.left * p.width,
            r.top * p.height,
            r.right * p.width,
            r.bottom * p.height
        )
    }
    val cropped = photo != null && cropRect != null &&
        (crop.width < photo.width - 1f || crop.height < photo.height - 1f)
    // 双指缩放：换照片时自动复位
    var zoomScale by remember(photo) { mutableFloatStateOf(1f) }
    var zoomPan by remember(photo) { mutableStateOf(Offset.Zero) }
    var viewport by remember { mutableStateOf(IntSize.Zero) }
    val fitScale = if (viewport.width > 0 && viewport.height > 0) {
        min(viewport.width / crop.width, viewport.height / crop.height)
    } else 0f
    // 平移边界：放大后画面不能被拖出可视区
    fun clampPan(p: Offset, scale: Float): Offset {
        if (viewport.width <= 0 || viewport.height <= 0) return Offset.Zero
        val maxX = max(0f, (crop.width * fitScale * scale - viewport.width) / 2f)
        val maxY = max(0f, (crop.height * fitScale * scale - viewport.height) / 2f)
        return Offset(p.x.coerceIn(-maxX, maxX), p.y.coerceIn(-maxY, maxY))
    }

    Box(
        Modifier
            .fillMaxSize()
            .background(Color.Black)
            .pointerInput(Unit) { detectTapGestures { } }
    ) {
        Column(Modifier.fillMaxSize().padding(14.dp)) {
            Text(
                if (photo != null) {
                    "照片识别确认 · ${crop.width.roundToInt()}×${crop.height.roundToInt()}" +
                        if (cropped) "（识别区域）" else ""
                } else if (photoSize != null) {
                    "照片识别确认 · ${photoSize.first}×${photoSize.second}"
                } else {
                    "照片识别确认"
                },
                color = Color.White,
                fontSize = 16.sp,
                fontWeight = FontWeight.SemiBold
            )
            Spacer(Modifier.height(10.dp))
            Box(
                Modifier
                    .weight(1f)
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(12.dp))
                    .background(Color.Black)
            ) {
                if (photo == null) {
                    Text(
                        if (timedOut) "拍摄失败，请点“重拍”重试" else "拍摄中… ${elapsedSec}s",
                        color = if (timedOut) Yellow else TextDim,
                        modifier = Modifier.align(Alignment.Center)
                    )
                } else {
                    Canvas(
                        Modifier
                            .fillMaxSize()
                            .onSizeChanged { viewport = it }
                            // 双指缩放（1×~8×）：以双指中心为锚点，单指可拖动查看
                            .pointerInput(photo, crop, viewport) {
                                detectTransformGestures { centroid, pan, gestureZoom, _ ->
                                    val newScale = (zoomScale * gestureZoom).coerceIn(1f, 8f)
                                    if (newScale <= 1.001f) {
                                        zoomScale = 1f
                                        zoomPan = Offset.Zero
                                    } else {
                                        val center = Offset(
                                            viewport.width / 2f,
                                            viewport.height / 2f
                                        )
                                        val ratio = newScale / zoomScale
                                        val d = centroid - center
                                        zoomScale = newScale
                                        zoomPan = clampPan(
                                            d - (d - zoomPan) * ratio + pan,
                                            newScale
                                        )
                                    }
                                }
                            }
                    ) {
                        // 按 Fit 等比显示取景区域，识别框换算到同一坐标系
                        val scale = min(size.width / crop.width, size.height / crop.height) *
                            zoomScale
                        val dw = crop.width * scale
                        val dh = crop.height * scale
                        val ox = (size.width - dw) / 2f + zoomPan.x
                        val oy = (size.height - dh) / 2f + zoomPan.y
                        drawImage(
                            image = photo,
                            srcOffset = IntOffset(
                                crop.left.roundToInt(),
                                crop.top.roundToInt()
                            ),
                            srcSize = IntSize(
                                crop.width.roundToInt(),
                                crop.height.roundToInt()
                            ),
                            dstOffset = IntOffset(ox.roundToInt(), oy.roundToInt()),
                            dstSize = IntSize(dw.roundToInt(), dh.roundToInt())
                        )
                        fun mx(x: Float) = ox + (x - crop.left) * scale
                        fun my(y: Float) = oy + (y - crop.top) * scale
                        state.codes.forEach { code ->
                            val pts = code.points.map { Offset(mx(it.x), my(it.y)) }
                            if (pts.size >= 4) {
                                val path = Path().apply {
                                    moveTo(pts[0].x, pts[0].y)
                                    for (i in 1 until pts.size) lineTo(pts[i].x, pts[i].y)
                                    close()
                                }
                                drawPath(path, green, style = Stroke(width = 3f))
                            }
                        }
                        state.ocr.forEach { line ->
                            val pts = line.points.map { Offset(mx(it.x), my(it.y)) }
                            if (pts.size >= 4) {
                                val path = Path().apply {
                                    moveTo(pts[0].x, pts[0].y)
                                    for (i in 1 until pts.size) lineTo(pts[i].x, pts[i].y)
                                    close()
                                }
                                drawPath(path, yellow, style = Stroke(width = 2f))
                            }
                        }
                    }
                    // 缩放状态提示：未放大时提示手势，放大后显示倍数
                    Surface(
                        color = Color.Black.copy(alpha = 0.45f),
                        shape = RoundedCornerShape(10.dp),
                        modifier = Modifier
                            .align(Alignment.TopEnd)
                            .padding(8.dp)
                    ) {
                        Text(
                            if (zoomScale > 1.01f) "%1.1f×".format(zoomScale) else "双指缩放",
                            color = Color.White.copy(alpha = 0.85f),
                            fontSize = 11.sp,
                            modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp)
                        )
                    }
                    if (!done) {
                        Box(
                            Modifier.fillMaxSize().background(Color.Black.copy(alpha = 0.45f)),
                            contentAlignment = Alignment.Center
                        ) {
                            Text(
                                when {
                                    timedOut ->
                                        "识别超时（已等待 ${elapsedSec}s），可重拍；结果晚到仍会显示"
                                    llmMode && llmError.isNotEmpty() && !state.reviewDone ->
                                        "本机识别中… ${elapsedSec}s"
                                    else -> "$stage… ${elapsedSec}s"
                                },
                                color = Color.White,
                                fontSize = 15.sp
                            )
                        }
                    }
                }
            }
            Spacer(Modifier.height(10.dp))
            val summary = if (llmMode) {
                val llmExtra = if (llmHas) {
                    llmExtraLines(
                        llmText,
                        state.ocr.map { it.text },
                        state.codes.map { it.data }
                    )
                } else ""
                buildString {
                    state.codes.forEach { append("[${it.type}] ${it.data}\n") }
                    state.ocr.forEach { append(it.text).append('\n') }
                    if (llmExtra.isNotBlank()) append(llmExtra)
                }.trim().ifEmpty {
                    when {
                        llmError.isNotEmpty() -> llmError
                        done -> "未识别到文字或条码"
                        else -> "正在识别…"
                    }
                }
            } else {
                buildString {
                    state.codes.forEach { append("[${it.type}] ${it.data}\n") }
                    state.ocr.forEach { append(it.text).append('\n') }
                }.trim().ifEmpty { if (state.reviewDone) "未识别到条码或文字" else "正在识别…" }
            }
            // 结果超出高度时限制在约 5 行内并支持上下滚动，避免把预览和按钮顶出屏幕
            Box(
                Modifier
                    .fillMaxWidth()
                    .heightIn(max = 92.dp)
                    .verticalScroll(rememberScrollState())
            ) {
                Text(
                    summary,
                    color = if (
                        (llmMode && done && state.codes.isEmpty() && state.ocr.isEmpty() && !llmHas) ||
                        (!llmMode && state.reviewDone && resultCount == 0)
                    ) Yellow else TextDim,
                    fontSize = 12.sp
                )
            }
            Spacer(Modifier.height(12.dp))
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.Center) {
                ReviewAction("重拍", Color.White.copy(alpha = 0.18f), onRetake)
                val canSave = if (llmMode) {
                    // 多次识别结果不一致/缺合法长码时不给出“确认保存”，只能重拍
                    done && !llmUncertain && (llmHas || resultCount > 0)
                } else {
                    state.reviewDone && resultCount > 0
                }
                if (canSave) {
                    Spacer(Modifier.width(18.dp))
                    ReviewAction("确认保存", Green.copy(alpha = 0.8f), onConfirm)
                }
            }
        }
    }
}

@Composable
private fun ReviewAction(text: String, color: Color, onClick: () -> Unit) {
    Surface(
        color = color,
        shape = RoundedCornerShape(22.dp),
        modifier = Modifier.clickable(onClick = onClick)
    ) {
        Text(
            text,
            color = Color.White,
            fontSize = 14.sp,
            fontWeight = FontWeight.SemiBold,
            modifier = Modifier.padding(horizontal = 26.dp, vertical = 11.dp)
        )
    }
}

/** CameraX 分析帧 → JNI。快门帧全分辨率送识别；自动取景开启时另按节拍抽低分辨率帧定位铜线。 */
private class RgbaFrameAnalyzer(
    private val pendingCapture: java.util.concurrent.atomic.AtomicBoolean,
    private val aimGate: AimGate,
    private val onPhoto: (Bitmap) -> Unit
) : ImageAnalysis.Analyzer {
    // 直接缓冲区：5K 帧约 78MB，用堆外内存避免再拷一份到 Java 堆触发 OOM
    private var direct: ByteBuffer? = null
    // 定位帧常驻小缓冲区（960 宽约 2MB），与快门大缓冲区分开
    private var locateBuf: ByteBuffer? = null

    override fun analyze(image: ImageProxy) {
        try {
            // 快门绝对优先；没按拍摄键的帧默认直接丢弃，不做像素转换
            if (!pendingCapture.compareAndSet(true, false)) {
                // 自动取景采样支路：每 intervalMs 抽一帧缩到 960 宽定位铜线
                if (aimGate.enabled) {
                    val now = SystemClock.elapsedRealtime()
                    if (now >= aimGate.nextAt) {
                        aimGate.nextAt = now + aimGate.intervalMs
                        try {
                            locateSample(image)
                        } catch (t: Throwable) {
                            Log.w(TAG, "locate sample failed", t)
                        }
                    }
                }
                return
            }

            // 只对拍下的这一帧做 YUV→ARGB 转换（保持原始分辨率）
            val bmp = image.toBitmap()
            val w = bmp.width
            val h = bmp.height
            val rot = image.imageInfo.rotationDegrees
            Log.i(TAG, "capture frame ${w}x$h rot=$rot")

            // 先在 Java 侧转正：确认页要显示，原生就不必再分配一张同尺寸大图旋转
            val upright = if (rot == 0) bmp else Bitmap.createBitmap(
                bmp, 0, 0, w, h, Matrix().apply { postRotate(rot.toFloat()) }, true
            )
            if (upright !== bmp) bmp.recycle()

            val uw = upright.width
            val uh = upright.height
            val need = uw * uh * 4
            var db = direct
            if (db == null || db.capacity() != need) {
                db = ByteBuffer.allocateDirect(need)
                direct = db
            }
            db.rewind()
            upright.copyPixelsToBuffer(db)

            NativeBridge.nativePushFrameDirect(db, uw, uh, 0)
            direct = null // 帧已送入原生识别，立即释放这 78MB，给确认页大图让出内存
            onPhoto(upright)
        } catch (e: Throwable) {
            // 兜底：任何异常都不允许把分析线程搞崩，否则相机就此卡死
            Log.e(TAG, "analyze failed", e)
        } finally {
            try {
                image.close()
            } catch (e: Throwable) {
                Log.w(TAG, "image close failed", e)
            }
        }
    }

    /** 低分辨率定位帧：转正+缩放合并成一次 Matrix 变换，全尺寸图立即释放 */
    private fun locateSample(image: ImageProxy) {
        val bmp = image.toBitmap()
        val rot = image.imageInfo.rotationDegrees
        val scale = if (bmp.width > 960) 960f / bmp.width else 1f
        val m = Matrix()
        if (rot != 0) m.postRotate(rot.toFloat())
        if (scale != 1f) m.postScale(scale, scale)
        val small = if (rot == 0 && scale == 1f) bmp else Bitmap.createBitmap(
            bmp, 0, 0, bmp.width, bmp.height, m, true
        )
        if (small !== bmp) bmp.recycle()
        val need = small.width * small.height * 4
        var lb = locateBuf
        if (lb == null || lb.capacity() < need) {
            lb = ByteBuffer.allocateDirect(need)
            locateBuf = lb
        }
        lb.rewind()
        small.copyPixelsToBuffer(lb)
        val json = NativeBridge.nativeLocateFrame(lb, small.width, small.height)
        small.recycle()
        aimGate.sample.set(LocateSample(parseLocateResult(json), SystemClock.elapsedRealtime()))
    }

    fun close() {
        direct = null
        locateBuf = null
    }
}

/** 自动取景采样门控：分析线程读、主线程写，全部 volatile/原子 */
private class AimGate {
    @Volatile var enabled = false
    @Volatile var nextAt = 0L
    @Volatile var intervalMs = 200L
    val sample = java.util.concurrent.atomic.AtomicReference<LocateSample?>(null)
}

private class LocateSample(val result: com.aisop.scanner.LocateResult, val atMs: Long)


