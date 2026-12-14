package com.silvereye.app.engine

import android.graphics.Bitmap
import com.silvereye.app.model.VisionQualityMetrics
import kotlin.math.abs
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * 纯 Kotlin 视觉预处理与 5 维质量向量 q_v 提取器。
 * 100% 复现 Python 训练端与推理端的 5 维质量指标（Laplacian 方差、8x8 块效应、亮度、对比度、64-bin 熵）
 * 以及 V2 双视角（整图缩放 224 + 中心原生高清裁切 224）张量生成。
 */
object VisionQuality {
    private val MEAN_RGB = floatArrayOf(0.485f, 0.456f, 0.406f)
    private val STD_RGB = floatArrayOf(0.229f, 0.224f, 0.225f)

    data class QualityOutput(
        val qVec: FloatArray,
        val metrics: VisionQualityMetrics,
    )

    fun computeQuality(bitmap: Bitmap): QualityOutput {
        val w = bitmap.width
        val h = bitmap.height
        val scaled = if (max(w, h) > 384) {
            val sc = 384f / max(w, h).toFloat()
            Bitmap.createScaledBitmap(bitmap, max(64, (w * sc).roundToInt()), max(64, (h * sc).roundToInt()), true)
        } else {
            bitmap
        }
        val gw = scaled.width
        val gh = scaled.height
        val pixels = IntArray(gw * gh)
        scaled.getPixels(pixels, 0, gw, 0, 0, gw, gh)
        if (scaled !== bitmap) scaled.recycle()

        val gray = FloatArray(gw * gh)
        val hist = IntArray(64)
        var sum = 0.0
        for (i in pixels.indices) {
            val c = pixels[i]
            val r = (c shr 16) and 0xFF
            val g = (c shr 8) and 0xFF
            val b = c and 0xFF
            val y = 0.299f * r + 0.587f * g + 0.114f * b
            gray[i] = y
            sum += y
            val bin = min(63, max(0, (y / 4.0f).toInt()))
            hist[bin]++
        }
        val n = gray.size.toDouble().coerceAtLeast(1.0)
        val mean = sum / n
        var varSum = 0.0
        for (v in gray) {
            val d = v - mean
            varSum += d * d
        }
        val brightness = (mean / 255.0).toFloat()
        val contrast = (sqrt(varSum / n) / 255.0).toFloat()

        // 1. 4-邻域离散 Laplacian 方差（与 cv2.Laplacian 保持同量纲）
        var lapSum = 0.0
        var lapSqSum = 0.0
        var lapCnt = 0
        for (y in 1 until gh - 1) {
            val row = y * gw
            for (x in 1 until gw - 1) {
                val idx = row + x
                val lap = gray[idx - gw] + gray[idx + gw] + gray[idx - 1] + gray[idx + 1] - 4.0f * gray[idx]
                lapSum += lap
                lapSqSum += lap * lap
                lapCnt++
            }
        }
        val lapMean = if (lapCnt > 0) lapSum / lapCnt else 0.0
        val lapVar = if (lapCnt > 0) max(0.0, lapSqSum / lapCnt - lapMean * lapMean).toFloat() else 0f

        // 2. 8x8 JPEG 块效应指标
        val blockiness = if (gw >= 16 && gh >= 16) {
            var vDiff = 0.0
            var vCnt = 0
            var inV = 0.0
            var inVCnt = 0
            for (y in 0 until gh) {
                val row = y * gw
                for (x in 0 until gw - 1) {
                    val d = abs(gray[row + x] - gray[row + x + 1]).toDouble()
                    inV += d
                    inVCnt++
                    if (x % 8 == 7 && x + 1 < gw) {
                        vDiff += d
                        vCnt++
                    }
                }
            }
            var hDiff = 0.0
            var hCnt = 0
            var inH = 0.0
            var inHCnt = 0
            for (y in 0 until gh - 1) {
                val row = y * gw
                val nextRow = (y + 1) * gw
                for (x in 0 until gw) {
                    val d = abs(gray[row + x] - gray[nextRow + x]).toDouble()
                    inH += d
                    inHCnt++
                    if (y % 8 == 7 && y + 1 < gh) {
                        hDiff += d
                        hCnt++
                    }
                }
            }
            val rv = (vDiff / max(1, vCnt)) / ((inV / max(1, inVCnt)) + 1e-6)
            val rh = (hDiff / max(1, hCnt)) / ((inH / max(1, inHCnt)) + 1e-6)
            (0.5 * (rv + rh)).toFloat()
        } else {
            1.0f
        }

        // 3. 64-bin 信息熵
        var entropy = 0.0
        val invLn2 = 1.0 / ln(2.0)
        for (c in hist) {
            if (c > 0) {
                val p = c.toDouble() / n
                entropy -= p * ln(p) * invLn2
            }
        }

        val q = floatArrayOf(
            (ln(1.0 + max(0f, lapVar).toDouble()) / 8.0).toFloat().coerceIn(0f, 2f),
            (min(3f, max(0f, blockiness)) / 3f).coerceIn(0f, 2f),
            brightness.coerceIn(0f, 2f),
            contrast.coerceIn(0f, 2f),
            (entropy / 6.0).toFloat().coerceIn(0f, 2f),
        )
        return QualityOutput(
            qVec = q,
            metrics = VisionQualityMetrics(
                sharpnessLap = lapVar,
                blockiness = blockiness,
                brightness = brightness,
                contrast = contrast,
                entropy = entropy.toFloat(),
            ),
        )
    }

    /** 将 Bitmap 缩放并标准化为 NCHW [1, 3, 224, 224] FloatArray。 */
    fun bitmapToChwTensor(bitmap: Bitmap, imgSize: Int = 224): FloatArray {
        val resized = if (bitmap.width == imgSize && bitmap.height == imgSize) {
            bitmap
        } else {
            Bitmap.createScaledBitmap(bitmap, imgSize, imgSize, true)
        }
        val pixels = IntArray(imgSize * imgSize)
        resized.getPixels(pixels, 0, imgSize, 0, 0, imgSize, imgSize)
        if (resized !== bitmap) resized.recycle()

        val plane = imgSize * imgSize
        val out = FloatArray(3 * plane)
        for (i in 0 until plane) {
            val c = pixels[i]
            val r = ((c shr 16) and 0xFF) / 255.0f
            val g = ((c shr 8) and 0xFF) / 255.0f
            val b = (c and 0xFF) / 255.0f
            out[i] = (r - MEAN_RGB[0]) / STD_RGB[0]
            out[plane + i] = (g - MEAN_RGB[1]) / STD_RGB[1]
            out[2 * plane + i] = (b - MEAN_RGB[2]) / STD_RGB[2]
        }
        return out
    }

    /** 提取 V2 中心偏上原生高清局部裁切（与 Python inference.py 对齐）。 */
    fun extractNativeCenterCrop(bitmap: Bitmap): Bitmap? {
        val w = bitmap.width
        val h = bitmap.height
        if (min(w, h) < 320) return null
        val side = max(224, (min(w, h) * 0.55f).toInt()).coerceAtMost(min(w, h))
        val x0 = max(0, (w - side) / 2)
        val y0 = max(0, ((h - side) * 0.42f).toInt())
        return Bitmap.createBitmap(bitmap, x0, y0, side, side)
    }

    /** 计算 32x32 缩略灰度签名，用于极速判断画面变化度（驱动 OCR 按变化触发去重）。 */
    fun computeFrameSignature(bitmap: Bitmap): FloatArray {
        val tiny = Bitmap.createScaledBitmap(bitmap, 32, 32, true)
        val px = IntArray(32 * 32)
        tiny.getPixels(px, 0, 32, 0, 0, 32, 32)
        tiny.recycle()
        val sig = FloatArray(32 * 32)
        for (i in px.indices) {
            val c = px[i]
            sig[i] = (0.299f * ((c shr 16) and 0xFF) + 0.587f * ((c shr 8) and 0xFF) + 0.114f * (c and 0xFF)) / 255f
        }
        return sig
    }

    fun signatureDiff(a: FloatArray?, b: FloatArray): Float {
        if (a == null || a.size != b.size) return 1.0f
        var s = 0f
        for (i in a.indices) s += abs(a[i] - b[i])
        return s / a.size
    }
}
