package com.aisop.scanner

import android.content.Context
import android.graphics.ImageFormat
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.util.Size
import kotlin.math.abs

data class CameraChoice(val id: String, val label: String, val facing: Int)

fun listCameras(context: Context): List<CameraChoice> {
    val manager = context.getSystemService(Context.CAMERA_SERVICE) as? CameraManager ?: return emptyList()
    val ids = try {
        manager.cameraIdList
    } catch (e: Exception) {
        emptyArray()
    }
    val out = ArrayList<CameraChoice>()
    for (id in ids) {
        val ch = try {
            manager.getCameraCharacteristics(id)
        } catch (e: Exception) {
            continue
        }
        val facing = ch.get(CameraCharacteristics.LENS_FACING) ?: -1
        val base = when (facing) {
            CameraCharacteristics.LENS_FACING_BACK -> "后置摄像头"
            CameraCharacteristics.LENS_FACING_FRONT -> "前置摄像头"
            else -> "摄像头 $id"
        }
        val label = if (ids.size > 2) "$base（$id）" else base
        out.add(CameraChoice(id, label, facing))
    }
    return out
}

fun supportedSizes(context: Context, cameraId: String?): List<Size> {
    val manager = context.getSystemService(Context.CAMERA_SERVICE) as? CameraManager ?: return emptyList()
    val id = cameraId ?: return emptyList()
    val ch = try {
        manager.getCameraCharacteristics(id)
    } catch (e: Exception) {
        return emptyList()
    }
    val map = ch.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP) ?: return emptyList()
    val sizes = try {
        map.getOutputSizes(ImageFormat.YUV_420_888)
    } catch (e: Exception) {
        null
    } ?: return emptyList()

    val out = ArrayList<Size>()
    for (s in sizes) {
        if (s.width < 320 || s.height < 240) continue
        if (s.width > 4096 || s.height > 4096) continue
        val ratio = s.width.toFloat() / s.height.toFloat()
        if (ratio < 0.5f || ratio > 2.0f) continue
        if (out.none { it.width == s.width && it.height == s.height }) out.add(s)
    }
    out.sortByDescending { it.width.toLong() * it.height.toLong() }
    return out
}

fun resolutionLabel(s: Size): String {
    val short = when {
        s.width >= 3840 -> "4K"
        s.width >= 2560 -> "2K"
        s.width >= 1920 -> "1080P"
        s.width >= 1280 -> "720P"
        s.width >= 640 -> "VGA"
        else -> ""
    }
    return if (short.isEmpty()) "${s.width} × ${s.height}" else "${s.width} × ${s.height}  $short"
}

fun findSize(sizes: List<Size>, width: Int, height: Int): Size? =
    sizes.firstOrNull { it.width == width && it.height == height }

fun nearestSize(sizes: List<Size>, width: Int, height: Int): Size? {
    if (sizes.isEmpty()) return null
    val target = width.toLong() * height.toLong()
    return sizes.minByOrNull { abs(it.width.toLong() * it.height.toLong() - target) }
}

fun cameraLabel(context: Context, id: String?): String {
    if (id == null) return "默认摄像头"
    return listCameras(context).firstOrNull { it.id == id }?.label ?: "摄像头 $id"
}