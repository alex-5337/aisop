package com.aisop.scanner

import android.content.Context

class SettingsStore(context: Context) {
    private val prefs = context.getSharedPreferences("aisop_settings", Context.MODE_PRIVATE)

    fun isOcrDefaultMigrated(): Boolean = prefs.getBoolean("ocrDefaultOffV5", false)

    fun markOcrDefaultMigrated() {
        prefs.edit().putBoolean("ocrDefaultOffV5", true).apply()
    }

    fun isBarcodeDefaultMigrated(): Boolean = prefs.getBoolean("barcodeDefaultOnV6", false)

    fun markBarcodeDefaultMigrated() {
        prefs.edit().putBoolean("barcodeDefaultOnV6", true).apply()
    }

    fun load(): AppSettings {
        val defaults = AppSettings()
        val sym = prefs.getStringSet("symbologies", null)?.toSet() ?: defaults.symbologies
        return AppSettings(
            cameraId = prefs.getString("cameraId", null),
            width = prefs.getInt("width", defaults.width),
            height = prefs.getInt("height", defaults.height),
            ocrEnabled = prefs.getBoolean("ocrEnabled", defaults.ocrEnabled),
            symbologies = if (sym.isEmpty()) defaults.symbologies else sym,
            demoMode = prefs.getBoolean("demoMode", defaults.demoMode),
            zoom = prefs.getFloat("zoom", defaults.zoom),
            scenarioName = prefs.getString("scenarioName", defaults.scenarioName)
                ?: defaults.scenarioName,
            roiEnabled = prefs.getBoolean("roiEnabled", defaults.roiEnabled),
            barcodeEnabled = prefs.getBoolean("barcodeEnabled", defaults.barcodeEnabled),
            forceLandscape = prefs.getBoolean("forceLandscape", defaults.forceLandscape),
            stripW = prefs.getFloat("stripW", defaults.stripW),
            stripH = prefs.getFloat("stripH", defaults.stripH),
            autoAim = prefs.getBoolean("autoAim", defaults.autoAim)
        )
    }

    fun save(s: AppSettings) {
        prefs.edit()
            .putString("cameraId", s.cameraId)
            .putInt("width", s.width)
            .putInt("height", s.height)
            .putBoolean("ocrEnabled", s.ocrEnabled)
            .putStringSet("symbologies", s.symbologies)
            .putBoolean("demoMode", s.demoMode)
            .putFloat("zoom", s.zoom)
            .putString("scenarioName", s.scenarioName)
            .putBoolean("roiEnabled", s.roiEnabled)
            .putBoolean("barcodeEnabled", s.barcodeEnabled)
            .putBoolean("forceLandscape", s.forceLandscape)
            .putFloat("stripW", s.stripW)
            .putFloat("stripH", s.stripH)
            .putBoolean("autoAim", s.autoAim)
            .apply()
    }
}