package com.silvereye.app.engine

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Rect
import com.silvereye.app.config.ExecutionBackend
import com.silvereye.app.model.OcrResult
import com.silvereye.app.model.ScreenTextBox
import java.nio.FloatBuffer
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * 端侧开源中文屏幕文字 OCR 引擎（PP-OCRv4 Mobile ONNX，det 4.5MB + rec 10.3MB）。
 * 100% 复用唯一一份 onnxruntime-android，零 PaddleLite C++ 依赖，支持按画面变化触发与去重。
 */
class PaddleOcrEngine(
    private val context: Context,
    private val coreEngine: SilverEyeOrtEngine,
) {
    companion object {
        private const val DET_ASSET = "models/ocr/ch_PP-OCRv4_det_infer.onnx"
        private const val REC_ASSET = "models/ocr/ch_PP-OCRv4_rec_infer.onnx"
        private const val KEYS_ASSET = "models/ocr/ppocr_keys_v1.txt"
        private val DET_MEAN = floatArrayOf(0.485f, 0.456f, 0.406f)
        private val DET_STD = floatArrayOf(0.229f, 0.224f, 0.225f)
        private val DET_LUT_B = FloatArray(256) { ((it / 255f) - DET_MEAN[0]) / DET_STD[0] }
        private val DET_LUT_G = FloatArray(256) { ((it / 255f) - DET_MEAN[1]) / DET_STD[1] }
        private val DET_LUT_R = FloatArray(256) { ((it / 255f) - DET_MEAN[2]) / DET_STD[2] }
        private val REC_LUT = FloatArray(256) { ((it / 255f) - 0.5f) / 0.5f }
    }

    private var detSess: OrtSession? = null
    private var recSess: OrtSession? = null
    private var detInputName: String = "x"
    private var recInputName: String = "x"
    private var keys: List<String> = emptyList()
    private var loadedThreads: Int = -1
    private var loadedBackend: ExecutionBackend? = null

    @Synchronized
    fun ensureLoaded(threads: Int, backend: ExecutionBackend) {
        if (detSess != null && loadedThreads == threads && loadedBackend == backend) return
        close()
        if (keys.isEmpty()) {
            keys = context.assets.open(KEYS_ASSET).bufferedReader(Charsets.UTF_8).readLines()
        }
        val opts = coreEngine.buildSessionOptions(threads, backend, preferXnnpack = false)
        val env = coreEngine.env
        detSess = env.createSession(coreEngine.copyAssetToFile(DET_ASSET).absolutePath, opts)
        recSess = env.createSession(coreEngine.copyAssetToFile(REC_ASSET).absolutePath, opts)
        detInputName = detSess!!.inputNames.firstOrNull() ?: "x"
        recInputName = recSess!!.inputNames.firstOrNull() ?: "x"
        opts.close()
        loadedThreads = threads
        loadedBackend = backend
    }

    /**
     * 对单帧执行 PP-OCRv4 文本检测（DBNet 联通框）+ 文本识别（CTC Greedy 解码）。
     */
    fun recognizeBitmap(bitmap: Bitmap, maxBoxes: Int = 10): OcrResult {
        val t0 = System.currentTimeMillis()
        val det = detSess ?: return OcrResult(false, emptyList(), "", 0, 0, "OCR 引擎未初始化")
        val rec = recSess ?: return OcrResult(false, emptyList(), "", 0, 0, "OCR 识别器未初始化")

        val boxes = detectTextBoxes(det, bitmap, maxBoxes)
        if (boxes.isEmpty()) {
            return OcrResult(true, emptyList(), "", 0, System.currentTimeMillis() - t0, "当前画面未检出清晰字幕/文字")
        }

        val lines = LinkedHashSet<String>()
        val textBoxes = mutableListOf<ScreenTextBox>()
        val bw = bitmap.width.toFloat().coerceAtLeast(1f)
        val bh = bitmap.height.toFloat().coerceAtLeast(1f)
        for (rect in boxes) {
            val crop = runCatching {
                Bitmap.createBitmap(bitmap, rect.left, rect.top, rect.width(), rect.height())
            }.getOrNull() ?: continue
            val text = recognizeCrop(rec, crop)
            crop.recycle()
            val cleaned = text.trim()
            if (cleaned.length >= 2) {
                lines.add(cleaned)
                textBoxes.add(
                    ScreenTextBox(
                        text = cleaned,
                        normLeft = (rect.left / bw).coerceIn(0f, 1f),
                        normTop = (rect.top / bh).coerceIn(0f, 1f),
                        normRight = (rect.right / bw).coerceIn(0f, 1f),
                        normBottom = (rect.bottom / bh).coerceAtLeast((rect.top / bh) + 0.01f).coerceAtMost(1f),
                        source = "ocr",
                    ),
                )
            }
        }
        val list = lines.toList()
        return OcrResult(
            ran = true,
            lines = list,
            mergedText = list.joinToString(" "),
            boxCount = boxes.size,
            elapsedMs = System.currentTimeMillis() - t0,
            textBoxes = textBoxes,
        )
    }

    /**
     * 对多帧视频去重提取核心屏幕文字（默认首/中/尾或变化最大帧，防止每帧重复 OCR 耗电）。
     */
    fun recognizeFramesDeduplicated(frames: List<Bitmap>, maxFramesToOcr: Int = 2): OcrResult {
        val t0 = System.currentTimeMillis()
        if (frames.isEmpty()) return OcrResult(false, emptyList(), "", 0, 0, "无视频帧")
        val picked = if (frames.size <= maxFramesToOcr) {
            frames
        } else {
            val res = mutableListOf<Bitmap>()
            val step = (frames.size - 1).toFloat() / max(1, maxFramesToOcr - 1)
            for (i in 0 until maxFramesToOcr) {
                res.add(frames[(i * step).roundToInt().coerceIn(0, frames.lastIndex)])
            }
            res
        }

        val allLines = LinkedHashSet<String>()
        var totalBoxes = 0
        for (bmp in picked) {
            val r = recognizeBitmap(bmp, maxBoxes = 8)
            totalBoxes += r.boxCount
            allLines.addAll(r.lines)
        }
        val list = allLines.toList()
        return OcrResult(
            ran = true,
            lines = list,
            mergedText = list.joinToString(" "),
            boxCount = totalBoxes,
            elapsedMs = System.currentTimeMillis() - t0,
        )
    }

    private fun detectTextBoxes(det: OrtSession, bitmap: Bitmap, maxBoxes: Int): List<Rect> {
        val srcW = bitmap.width
        val srcH = bitmap.height
        val maxSide = 448f
        val ratio = (maxSide / max(srcW, srcH).toFloat()).coerceAtMost(1.0f)
        val dstW = max(32, ((srcW * ratio).roundToInt() / 32) * 32)
        val dstH = max(32, ((srcH * ratio).roundToInt() / 32) * 32)

        val resized = Bitmap.createScaledBitmap(bitmap, dstW, dstH, true)
        val pixels = IntArray(dstW * dstH)
        resized.getPixels(pixels, 0, dstW, 0, 0, dstW, dstH)
        resized.recycle()

        val plane = dstW * dstH
        val input = FloatArray(3 * plane)
        // PaddleOCR det 使用 BGR 通道 + ImageNet 均值方差（LUT 零除法）
        for (i in 0 until plane) {
            val c = pixels[i]
            input[i] = DET_LUT_B[c and 0xFF]
            input[plane + i] = DET_LUT_G[(c shr 8) and 0xFF]
            input[2 * plane + i] = DET_LUT_R[(c shr 16) and 0xFF]
        }

        val tensor = OnnxTensor.createTensor(coreEngine.env, FloatBuffer.wrap(input), longArrayOf(1, 3, dstH.toLong(), dstW.toLong()))
        val probMap: Array<FloatArray> = tensor.use { t ->
            det.run(mapOf(detInputName to t)).use { res ->
                @Suppress("UNCHECKED_CAST")
                val arr4d = res[0].value as Array<Array<Array<FloatArray>>>
                arr4d[0][0]
            }
        }

        // 快速 2x 下采样联通区域扫描（比逐像素快 4 倍且天然平滑字符间隙）
        val mapH = probMap.size
        val mapW = if (mapH > 0) probMap[0].size else 0
        val sh = max(1, mapH / 2)
        val sw = max(1, mapW / 2)
        val mask = BooleanArray(sw * sh)
        for (y in 0 until sh) {
            val py = min(mapH - 1, y * 2)
            for (x in 0 until sw) {
                val px = min(mapW - 1, x * 2)
                if (probMap[py][px] > 0.30f) mask[y * sw + x] = true
            }
        }

        val visited = BooleanArray(sw * sh)
        val queue = IntArray(sw * sh)
        val rawBoxes = mutableListOf<Pair<Float, Rect>>()
        val scaleX = srcW.toFloat() / sw.toFloat()
        val scaleY = srcH.toFloat() / sh.toFloat()

        for (i in mask.indices) {
            if (!mask[i] || visited[i]) continue
            var head = 0
            var tail = 0
            queue[tail++] = i
            visited[i] = true
            var minX = i % sw
            var maxX = minX
            var minY = i / sw
            var maxY = minY
            var cnt = 0

            while (head < tail) {
                val cur = queue[head++]
                val cx = cur % sw
                val cy = cur / sw
                cnt++
                if (cx < minX) minX = cx
                if (cx > maxX) maxX = cx
                if (cy < minY) minY = cy
                if (cy > maxY) maxY = cy

                // 横向略放宽 2 步合并同一行字幕相邻字块
                for (dx in -2..2) {
                    val nx = cx + dx
                    if (nx in 0 until sw) {
                        val ni = cy * sw + nx
                        if (mask[ni] && !visited[ni]) { visited[ni] = true; queue[tail++] = ni }
                    }
                }
                for (dy in -1..1) {
                    val ny = cy + dy
                    if (ny in 0 until sh) {
                        val ni = ny * sw + cx
                        if (mask[ni] && !visited[ni]) { visited[ni] = true; queue[tail++] = ni }
                    }
                }
            }

            if (cnt < 6) continue
            val bw = ((maxX - minX + 1) * scaleX)
            val bh = ((maxY - minY + 1) * scaleY)
            if (bw < 18f || bh < 10f) continue

            // DBNet 收缩框外扩（横向 +14%，纵向 +24%）还原完整汉字笔画
            val padX = (bh * 0.32f).roundToInt().coerceAtLeast(4)
            val padY = (bh * 0.28f).roundToInt().coerceAtLeast(3)
            val left = max(0, (minX * scaleX).roundToInt() - padX)
            val top = max(0, (minY * scaleY).roundToInt() - padY)
            val right = min(srcW, ((maxX + 1) * scaleX).roundToInt() + padX)
            val bottom = min(srcH, ((maxY + 1) * scaleY).roundToInt() + padY)
            if (right - left >= 16 && bottom - top >= 10) {
                rawBoxes.add(Pair(bw * bh, Rect(left, top, right, bottom)))
            }
        }

        // 按画面面积选前 maxBoxes 个主要文本框，再按从上到下顺序排列还原阅读语序
        return rawBoxes
            .sortedByDescending { it.first }
            .take(maxBoxes)
            .map { it.second }
            .sortedWith(compareBy<Rect> { it.top / 24 }.thenBy { it.left })
    }

    private fun recognizeCrop(rec: OrtSession, crop: Bitmap): String {
        val targetH = 48
        val aspect = crop.width.toFloat() / max(1, crop.height).toFloat()
        val targetW = (targetH * aspect).roundToInt().coerceIn(32, 384)
        val resized = Bitmap.createScaledBitmap(crop, targetW, targetH, true)
        val pixels = IntArray(targetW * targetH)
        resized.getPixels(pixels, 0, targetW, 0, 0, targetW, targetH)
        resized.recycle()

        val plane = targetW * targetH
        val input = FloatArray(3 * plane)
        for (i in 0 until plane) {
            val c = pixels[i]
            input[i] = REC_LUT[c and 0xFF]
            input[plane + i] = REC_LUT[(c shr 8) and 0xFF]
            input[2 * plane + i] = REC_LUT[(c shr 16) and 0xFF]
        }

        val tensor = OnnxTensor.createTensor(coreEngine.env, FloatBuffer.wrap(input), longArrayOf(1, 3, targetH.toLong(), targetW.toLong()))
        val logits: Array<FloatArray> = tensor.use { t ->
            rec.run(mapOf(recInputName to t)).use { res ->
                @Suppress("UNCHECKED_CAST")
                (res[0].value as Array<Array<FloatArray>>)[0]
            }
        }

        // CTC Greedy 解码：index 0 = blank，1..keys.size 对应 ppocr_keys_v1.txt，keys.size+1 = 空格
        val sb = StringBuilder()
        var prevIdx = -1
        var confSum = 0f
        var charCnt = 0
        for (step in logits) {
            var bestIdx = 0
            var bestVal = step[0]
            for (k in 1 until step.size) {
                if (step[k] > bestVal) {
                    bestVal = step[k]
                    bestIdx = k
                }
            }
            if (bestIdx != 0 && bestIdx != prevIdx) {
                if (bestIdx - 1 in keys.indices) {
                    sb.append(keys[bestIdx - 1])
                    confSum += bestVal
                    charCnt++
                } else if (bestIdx == keys.size + 1) {
                    sb.append(' ')
                }
            }
            prevIdx = bestIdx
        }
        val avgConf = if (charCnt > 0) confSum / charCnt else 0f
        return if (avgConf >= 0.45f) sb.toString() else ""
    }

    @Synchronized
    fun close() {
        runCatching { detSess?.close() }
        runCatching { recSess?.close() }
        detSess = null
        recSess = null
    }
}
