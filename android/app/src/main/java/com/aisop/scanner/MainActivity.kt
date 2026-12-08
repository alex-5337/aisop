package com.aisop.scanner

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.platform.LocalContext
import androidx.core.content.ContextCompat
import com.aisop.scanner.ui.AisopTheme
import com.aisop.scanner.ui.DetectScreen
import com.aisop.scanner.ui.RecordsScreen
import com.aisop.scanner.ui.SplashScreen
import com.aisop.scanner.ui.StartScreen

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            AisopTheme {
                val model = remember { AppModel(applicationContext) }
                var ready by remember { mutableStateOf(false) }
                LaunchedEffect(Unit) {
                    model.initialize()
                    ready = true
                }
                if (!ready) {
                    SplashScreen(model.startupError)
                } else {
                    AisopRoot(model)
                }
            }
        }
    }

    override fun onDestroy() {
        // 关闭会话/审计落盘可能等待识别线程释放原生锁，放后台线程，避免退出时主线程卡死
        Thread({
            try {
                NativeBridge.nativeShutdown()
            } catch (t: Throwable) {
                android.util.Log.w("AISOP", "native shutdown failed", t)
            }
        }, "aisop-shutdown").start()
        super.onDestroy()
    }
}

@Composable
private fun AisopRoot(model: AppModel) {
    val context = LocalContext.current
    var granted by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) ==
                PackageManager.PERMISSION_GRANTED
        )
    }
    val launcher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted = it }

    LaunchedEffect(Unit) {
        if (!granted) launcher.launch(Manifest.permission.CAMERA)
    }

    when (model.page) {
        Page.Start -> StartScreen(
            model = model,
            cameraGranted = granted,
            onRequestPermission = { launcher.launch(Manifest.permission.CAMERA) }
        )
        Page.Detect -> DetectScreen(model)
        Page.Records -> RecordsScreen(model)
    }
}