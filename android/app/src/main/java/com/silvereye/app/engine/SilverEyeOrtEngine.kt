package com.silvereye.app.engine

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import com.google.gson.Gson
import com.silvereye.app.config.ExecutionBackend
import com.silvereye.app.config.PerformanceTier
import com.silvereye.app.model.AudioResult
import com.silvereye.app.model.AudioWindowDetail
import com.silvereye.app.model.CalibrationConfig
import com.silvereye.app.model.FusionVerdict
import com.silvereye.app.model.MediaElementBox
import com.silvereye.app.model.PageElementScore
import com.silvereye.app.model.TextResult
import com.silvereye.app.model.VerdictLevel
import com.silvereye.app.model.VisionFrameDetail
import com.silvereye.app.model.VisionResult
import java.io.File
import java.nio.FloatBuffer
import java.nio.LongBuffer
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min

/**
 * 银龄慧眼（SilverEye-Base v2）端侧统一 ONNX Runtime 推理引擎。
 * 加载并统一调度 4 个端侧子图：
 *   - vision_branch.onnx  (ConvNeXt-Atto + Multi-Scale NPR + 质量门控 + 双视角高清局部)
 *   - audio_branch.onnx   (LiteSpecResNet-V2 抗 AAC 有损压缩 + 质量门控)
 *   - text_branch.onnx    (轻量中文共享 Transformer：5 类场景 / AI 文案 / 诈骗风险，物理隔离)
 *   - fusion_gate.onnx    (V2 轻量有界残差质量门控融合 + 缺失模态真跳过)
 */
class SilverEyeOrtEngine(private val context: Context) {

    companion object {
        private val SCENE_LABELS = arrayOf("新闻资讯", "带货消费", "医疗健康", "金融财经", "娱乐生活")
        private const val ASSET_DIR = "models/silvereye"
        // 高置信文案风险红线（宁可严格把关高危诱导话术，绝不误报正常新闻/科普/带货）
        private const val TEXT_RISK_THRESHOLD = 0.85f
        private val HIGH_RISK_CLUE_WORDS = listOf(
            "根治", "断根", "包治百病", "祖传秘方", "特效药", "一疗程", "停药", "偏方",
            "稳赚不赔", "内幕消息", "内部消息", "涨停板", "高息返利", "翻倍收益", "带单", "VIP群", "免费领股",
            "中奖", "手续费", "保证金", "解冻费", "验证码", "安全账户", "公检法", "通缉", "涉嫌洗钱",
            "加微信", "加V", "私信领", "免费领钱", "补贴申领", "点击下方链接", "下载指定", "扫码领",
        )
    }

    val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    var calibration: CalibrationConfig = CalibrationConfig()
        private set

    var activeBackendDesc: String = "CPU 多线程"
        private set
    var qnnDriverDetected: Boolean = false
        private set

    private var sessV: OrtSession? = null
    private var sessA: OrtSession? = null
    private var sessT: OrtSession? = null
    private var sessF: OrtSession? = null

    private var loadedThreads: Int = -1
    private var loadedBackend: ExecutionBackend? = null

    @Synchronized
    fun ensureLoaded(threads: Int, backend: ExecutionBackend) {
        if (sessV != null && loadedThreads == threads && loadedBackend == backend) return
        closeSessions()
        loadCalibration()
        qnnDriverDetected = detectQnnDriver()

        val optsVision = buildSessionOptions(threads, backend, preferXnnpack = true)
        val optsGeneral = buildSessionOptions(threads, backend, preferXnnpack = false)
        sessV = env.createSession(copyAssetToFile("$ASSET_DIR/vision_branch.onnx").absolutePath, optsVision)
        sessA = env.createSession(copyAssetToFile("$ASSET_DIR/audio_branch.onnx").absolutePath, optsGeneral)
        sessT = env.createSession(copyAssetToFile("$ASSET_DIR/text_branch.onnx").absolutePath, optsGeneral)
        sessF = env.createSession(copyAssetToFile("$ASSET_DIR/fusion_gate.onnx").absolutePath, optsGeneral)
        optsVision.close()
        optsGeneral.close()

        loadedThreads = threads
        loadedBackend = backend
    }

    /**
     * 按真机实测结果构建最优 ORT SessionOptions：
     * - 根治高通 8 Elite 等异构超大核上 ORT 默认 4T 自旋锁导致 ConvInteger 跨核踩踏（2150ms -> 16.8ms）；
     * - 视觉分支默认优先走 XNNPACK-2T，其余分支默认走 CPU-2T 零自旋（锁住双 5GHz 超大核）。
     */
    fun buildSessionOptions(
        threads: Int,
        backend: ExecutionBackend,
        preferXnnpack: Boolean = false,
    ): OrtSession.SessionOptions {
        val opts = OrtSession.SessionOptions()
        opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        // 关闭忙等自旋锁，彻底杜绝异构大小核上的线程调度雪崩与发热
        runCatching { opts.addConfigEntry("session.intra_op.allow_spinning", "0") }
        val optimalThreads = threads.coerceIn(1, 2)

        when (backend) {
            ExecutionBackend.CPU -> {
                if (preferXnnpack) {
                    opts.setIntraOpNumThreads(1)
                    val okXnn = runCatching {
                        opts.addXnnpack(mapOf("intra_op_num_threads" to optimalThreads.toString()))
                    }.isSuccess
                    if (okXnn) {
                        activeBackendDesc = "XNNPACK+CPU 混编 (${optimalThreads}T 零自旋)"
                    } else {
                        opts.setIntraOpNumThreads(optimalThreads)
                        activeBackendDesc = "ORT-CPU (${optimalThreads}T 零自旋)"
                    }
                } else {
                    opts.setIntraOpNumThreads(optimalThreads)
                    if (activeBackendDesc.isBlank() || activeBackendDesc == "CPU 多线程") {
                        activeBackendDesc = "XNNPACK+CPU 混编 (${optimalThreads}T 零自旋)"
                    }
                }
            }
            ExecutionBackend.NNAPI -> {
                opts.setIntraOpNumThreads(optimalThreads)
                val ok = runCatching { opts.addNnapi() }.isSuccess
                activeBackendDesc = if (ok) "ORT-NNAPI + CPU 回退 (${optimalThreads}T)" else "ORT-CPU 回退 (${optimalThreads}T)"
            }
            ExecutionBackend.QNN_PROBE -> {
                opts.setIntraOpNumThreads(1)
                val okXnn = runCatching {
                    opts.addXnnpack(mapOf("intra_op_num_threads" to optimalThreads.toString()))
                }.isSuccess
                activeBackendDesc = if (qnnDriverDetected) {
                    if (okXnn) "QNN 驱动就绪 · XNNPACK 极速 (${optimalThreads}T)" else "QNN 驱动就绪 · CPU (${optimalThreads}T)"
                } else {
                    if (okXnn) "XNNPACK 极速 (${optimalThreads}T)" else "ORT-CPU (${optimalThreads}T)"
                }
            }
        }
        return opts
    }

    private fun detectQnnDriver(): Boolean {
        val paths = listOf(
            "/vendor/lib64/libQnnHtp.so",
            "/vendor/lib64/libQnnCpu.so",
            "/system/vendor/lib64/libQnnHtp.so",
        )
        return paths.any { File(it).exists() }
    }

    private fun loadCalibration() {
        runCatching {
            val txt = context.assets.open("$ASSET_DIR/calibration_v2.json").bufferedReader().use { it.readText() }
            calibration = Gson().fromJson(txt, CalibrationConfig::class.java) ?: CalibrationConfig()
        }
    }

    fun copyAssetToFile(assetPath: String): File {
        val outFile = File(context.filesDir, assetPath)
        outFile.parentFile?.mkdirs()
        val assetLen = runCatching { context.assets.openFd(assetPath).length }.getOrDefault(-1L)
        if (!outFile.exists() || (assetLen > 0 && outFile.length() != assetLen)) {
            context.assets.open(assetPath).use { input ->
                outFile.outputStream().use { output -> input.copyTo(output) }
            }
        }
        return outFile
    }

    private fun sigmoid(x: Float): Float = (1.0 / (1.0 + exp(-x.coerceIn(-30f, 30f).toDouble()))).toFloat()

    private fun softmax(logits: FloatArray): FloatArray {
        val mx = logits.maxOrNull() ?: 0f
        val exps = FloatArray(logits.size) { exp((logits[it] - mx).toDouble()).toFloat() }
        val sum = exps.sum() + 1e-12f
        return FloatArray(logits.size) { exps[it] / sum }
    }

    private fun percentile(vals: List<Float>, p: Float): Float {
        if (vals.isEmpty()) return 0f
        val sorted = vals.sorted()
        val pos = ((sorted.size - 1) * (p / 100f)).coerceIn(0f, (sorted.size - 1).toFloat())
        val lo = pos.toInt()
        val hi = min(sorted.lastIndex, lo + 1)
        return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo)
    }

    private fun runSingleVisionBitmap(bitmap: Bitmap): Pair<VisionQuality.QualityOutput, Triple<FloatArray, Float, Float>> {
        val s = sessV ?: error("Vision session not loaded")
        val prep = VisionQuality.prepareVisionInput(bitmap, 224)
        val imgTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(prep.chwTensor), longArrayOf(1, 3, 224, 224))
        val qTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(prep.quality.qVec), longArrayOf(1, 5))
        val out = imgTensor.use { t1 ->
            qTensor.use { t2 ->
                s.run(mapOf("img" to t1, "q_v" to t2)).use { res ->
                    val feat = (res[0].value as Array<FloatArray>)[0]
                    val logit = (res[1].value as FloatArray)[0]
                    val avail = (res[2].value as FloatArray)[0]
                    Triple(feat, logit, avail)
                }
            }
        }
        return Pair(prep.quality, out)
    }

    /**
     * 双擎页面多元素精细拆解与显著度加权视觉鉴伪引擎（无障碍 DOM + 纯视觉多连通块切割）：
     * - 当无障碍仅捕获 0-1 个容器框时，自动融合 VisionQuality.detectVisualMediaBlocks 切出双列瀑布流/九宫格全部独立图块；
     * - 支持接入 RealTimeElementTracker 的 64-bit dHash 内容指纹缓存，列表滚动中已评过分的静态图 0ms 复用缓存免重复推理；
     * - 显著度权重 w_i ∝ 可视面积 × 中心权重 × 画面清晰度，采用「加权均值 45% + 显著主体峰值 55%」输出总分，
     *   同时保留全部元素的独立概率、stableKey 与 dHash，供开发者层只圈选所有 >= 50% 元素并实时跟踪！
     */
    fun inferPageElements(
        frame: Bitmap,
        mediaElements: List<MediaElementBox>,
        dualViewMode: PerformanceTier.DualViewMode,
        maxElements: Int = 8,
        tracker: RealTimeElementTracker? = null,
    ): VisionResult {
        // 双擎融合：优先保留无障碍 DOM 元素（带 stableKey 支持 30Hz 路线 A 追踪），并用纯视觉多连通块切割补齐漏检多图
        val mergedBoxes = mergeDomAndVisualBlocks(frame, mediaElements, maxElements)
        val croppedList = mutableListOf<Triple<VisionQuality.CroppedRoi, MediaElementBox, String>>()

        for (elem in mergedBoxes) {
            val roi = VisionQuality.cropElementWithRefinedBounds(frame, elem)
            if (roi != null) {
                val tag = when {
                    elem.classHint.contains("Video", true) || elem.classHint.contains("Surface", true) ||
                        elem.classHint.contains("Texture", true) || elem.classHint.contains("Player", true) -> "视频"
                    elem.classHint == "VisualBlock" -> "图块"
                    else -> "图片"
                }
                croppedList.add(Triple(roi, elem, tag))
            }
        }

        // 双擎均为空时，尝试全屏方差/梯度裁边兜底；若整屏无有效纹理媒体则真跳过，绝不强送纯色区！
        if (croppedList.isEmpty()) {
            val fallback = VisionQuality.extractFallbackRoiWithBounds(frame)
            if (fallback != null) {
                val fbElem = MediaElementBox(
                    fallback.normLeft, fallback.normTop, fallback.normRight, fallback.normBottom,
                    ((fallback.normRight - fallback.normLeft) * (fallback.normBottom - fallback.normTop)).coerceIn(0.05f, 1f),
                    1.0f, "Fallback", "fb_main",
                )
                croppedList.add(Triple(fallback, fbElem, "画面"))
            } else {
                return VisionResult(false, FloatArray(192), 0f, 0f, 0f, false, emptyList(), "当前画面无有效纹理媒体区域，视觉分支真跳过")
            }
        }

        val feats = mutableListOf<FloatArray>()
        val logits = mutableListOf<Float>()
        val avails = mutableListOf<Float>()
        val rawWeights = mutableListOf<Float>()
        val details = mutableListOf<VisionFrameDetail>()
        val elemMeta = mutableListOf<Triple<VisionQuality.CroppedRoi, MediaElementBox, String>>()
        val dHashes = mutableListOf<Long>()
        var anyDualView = false
        val isMultiElementFeed = croppedList.size >= 2

        try {
            croppedList.forEachIndexed { idx, (roi, srcElem, label) ->
                val bmp = roi.bitmap
                val dHash = VisionQuality.computePatchDHash(bmp)
                val cached = if (isMultiElementFeed) tracker?.lookupCachedScore(dHash) else null

                val lvFinal: Float
                val featFinal: FloatArray
                val avFinal: Float
                val pFull: Float
                var pCrop: Float? = null
                val metrics: com.silvereye.app.model.VisionQualityMetrics

                if (cached != null) {
                    // 多图信息流中滚动未变的静态图块：0ms 命中 dHash 缓存直接复用概率，彻底提速且防闪烁
                    lvFinal = cached.logit
                    featFinal = FloatArray(192)
                    avFinal = cached.availWeight
                    pFull = cached.prob
                    metrics = com.silvereye.app.model.VisionQualityMetrics(0f, 1f, 0.5f, 0.2f, 4f)
                } else {
                    val (qFull, fullOut) = runSingleVisionBitmap(bmp)
                    val (fFull, lvFull, avFull) = fullOut
                    pFull = sigmoid(lvFull / calibration.T_vs)
                    metrics = qFull.metrics

                    var curLv = lvFull
                    var curFeat = fFull
                    var curAv = avFull

                    val shouldCrop = (croppedList.size == 1) && when (dualViewMode) {
                        PerformanceTier.DualViewMode.ALWAYS_ON -> true
                        PerformanceTier.DualViewMode.ADAPTIVE -> pFull >= 0.28f
                        PerformanceTier.DualViewMode.OFF -> false
                    }
                    if (shouldCrop) {
                        val cropBmp = VisionQuality.extractNativeCenterCrop(bmp)
                        if (cropBmp != null) {
                            val (_, cropOut) = runSingleVisionBitmap(cropBmp)
                            val (fCrop, lvCrop, avCrop) = cropOut
                            cropBmp.recycle()
                            pCrop = sigmoid(lvCrop / calibration.T_vs)
                            curLv = 0.45f * lvFull + 0.55f * max(lvFull, lvCrop)
                            curFeat = FloatArray(192) { i -> 0.5f * (fFull[i] + fCrop[i]) }
                            curAv = 0.5f * (avFull + avCrop)
                            anyDualView = true
                        }
                    }
                    lvFinal = curLv
                    featFinal = curFeat
                    avFinal = curAv
                }

                val areaRatio = ((roi.normRight - roi.normLeft) * (roi.normBottom - roi.normTop)).coerceIn(0.01f, 1.0f)
                val wRaw = areaRatio * srcElem.centerWeight * max(0.25f, avFinal)

                feats.add(featFinal)
                logits.add(lvFinal)
                avails.add(avFinal)
                rawWeights.add(wRaw)
                elemMeta.add(Triple(roi, srcElem, label))
                dHashes.add(dHash)

                details.add(
                    VisionFrameDetail(
                        index = idx + 1,
                        timeSec = 0f,
                        probSingle = sigmoid(lvFinal / calibration.T_vs),
                        probFull = pFull,
                        probCrop = pCrop,
                        quality = metrics,
                        thumbnail = null,
                    ),
                )
            }
        } finally {
            for ((roi, _, _) in croppedList) {
                if (roi.bitmap !== frame) roi.bitmap.recycle()
            }
        }

        if (logits.isEmpty()) {
            return VisionResult(false, FloatArray(192), 0f, 0f, 0f, false, emptyList(), "未获取到有效画面元素")
        }

        val wSum = rawWeights.sum().coerceAtLeast(1e-6f)
        val normWeights = FloatArray(rawWeights.size) { i -> rawWeights[i] / wSum }

        val weightedFeat = FloatArray(192)
        var weightedLogit = 0f
        var weightedAvail = 0f
        var maxSignificantLogit = -1e9f
        var maxGlobalLogit = -1e9f

        val pageScores = mutableListOf<PageElementScore>()
        for (i in logits.indices) {
            val w = normWeights[i]
            val l = logits[i]
            val (roi, srcElem, label) = elemMeta[i]
            val areaRatio = ((roi.normRight - roi.normLeft) * (roi.normBottom - roi.normTop)).coerceIn(0.01f, 1.0f)
            for (d in 0 until 192) weightedFeat[d] += feats[i][d] * w
            weightedLogit += l * w
            weightedAvail += avails[i] * w
            if (l > maxGlobalLogit) maxGlobalLogit = l
            if ((areaRatio >= 0.05f || w >= 0.20f) && l > maxSignificantLogit) {
                maxSignificantLogit = l
            }
            pageScores.add(
                PageElementScore(
                    index = i + 1,
                    normLeft = roi.normLeft,
                    normTop = roi.normTop,
                    normRight = roi.normRight,
                    normBottom = roi.normBottom,
                    areaRatio = areaRatio,
                    weight = w,
                    prob = sigmoid(l / calibration.T_vs),
                    logit = l,
                    label = label,
                    stableKey = srcElem.stableKey,
                    dHash = dHashes[i],
                    availWeight = avails[i],
                ),
            )
        }

        val peakLogit = if (maxSignificantLogit > -1e8f) maxSignificantLogit else maxGlobalLogit
        val aggLogit = if (logits.size == 1) {
            logits[0]
        } else {
            0.45f * weightedLogit + 0.55f * max(weightedLogit, peakLogit)
        }

        return VisionResult(
            available = true,
            featV = weightedFeat,
            logitV = aggLogit,
            probSingle = sigmoid(aggLogit / calibration.T_vs),
            availWeight = weightedAvail,
            usedDualView = anyDualView,
            frames = details,
            pageElements = pageScores,
        )
    }

    /**
     * 双擎候选框融合去重：
     * - 优先保留无障碍 DOM 提取的精确控件框（带 stableKey 支持 30Hz 路线 A 跟随）；
     * - 始终结合纯视觉多连通块切割（攻克小红书双列瀑布流、朋友圈九宫格、Compose/自绘列表），补齐无障碍漏抓的独立图块！
     */
    private fun mergeDomAndVisualBlocks(
        frame: Bitmap,
        domBoxes: List<MediaElementBox>,
        maxElements: Int,
    ): List<MediaElementBox> {
        val visualBlocks = VisionQuality.detectVisualMediaBlocks(frame, maxBlocks = maxElements)
        // 如果 DOM 只抓到一个覆盖全屏的容器，而纯视觉明确切出了 >=2 个独立多图块（如双列瀑布流），优先采用多块切割结果
        val domIsSingleHugeWrapper = domBoxes.size == 1 && domBoxes[0].areaRatio >= 0.72f && visualBlocks.size >= 2
        val base = if (domIsSingleHugeWrapper) mutableListOf<MediaElementBox>() else domBoxes.toMutableList()

        for (vb in visualBlocks) {
            var overlapped = false
            for (existing in base) {
                val ix = (min(vb.normRight, existing.normRight) - max(vb.normLeft, existing.normLeft)).coerceAtLeast(0f)
                val iy = (min(vb.normBottom, existing.normBottom) - max(vb.normTop, existing.normTop)).coerceAtLeast(0f)
                val inter = ix * iy
                if (inter > 0f) {
                    val union = vb.areaRatio + existing.areaRatio - inter
                    val iou = if (union > 1e-6f) inter / union else 0f
                    val contain = inter / max(1e-6f, min(vb.areaRatio, existing.areaRatio))
                    if (iou > 0.55f || contain > 0.78f) {
                        overlapped = true
                        break
                    }
                }
            }
            if (!overlapped) base.add(vb)
        }

        return base
            .sortedByDescending { it.areaRatio * it.centerWeight }
            .take(maxElements)
    }

    /**
     * 对一组视频帧（或单图）执行视觉鉴伪，自动按性能档位控制 V2 双视角高清局部裁切。
     */
    fun inferVisionFrames(
        frames: List<Pair<Float, Bitmap>>,
        dualViewMode: PerformanceTier.DualViewMode,
        keepThumbs: Boolean = true,
    ): VisionResult {
        if (frames.isEmpty()) {
            return VisionResult(false, FloatArray(192), 0f, 0f, 0f, false, emptyList(), "未获取到有效画面帧，视觉分支真跳过")
        }
        val feats = mutableListOf<FloatArray>()
        val logits = mutableListOf<Float>()
        val avails = mutableListOf<Float>()
        val details = mutableListOf<VisionFrameDetail>()
        var anyDualView = false

        frames.forEachIndexed { idx, (timeSec, bmp) ->
            val (qFull, fullOut) = runSingleVisionBitmap(bmp)
            val (fFull, lvFull, avFull) = fullOut
            val pFull = sigmoid(lvFull / calibration.T_vs)

            val shouldCrop = when (dualViewMode) {
                PerformanceTier.DualViewMode.ALWAYS_ON -> true
                PerformanceTier.DualViewMode.ADAPTIVE -> pFull >= 0.28f
                PerformanceTier.DualViewMode.OFF -> false
            }

            var lvFinal = lvFull
            var featFinal = fFull
            var avFinal = avFull
            var pCrop: Float? = null

            if (shouldCrop) {
                val cropBmp = VisionQuality.extractNativeCenterCrop(bmp)
                if (cropBmp != null) {
                    val (_, cropOut) = runSingleVisionBitmap(cropBmp)
                    val (fCrop, lvCrop, avCrop) = cropOut
                    cropBmp.recycle()
                    pCrop = sigmoid(lvCrop / calibration.T_vs)
                    lvFinal = 0.45f * lvFull + 0.55f * max(lvFull, lvCrop)
                    featFinal = FloatArray(192) { i -> 0.5f * (fFull[i] + fCrop[i]) }
                    avFinal = 0.5f * (avFull + avCrop)
                    anyDualView = true
                }
            }

            feats.add(featFinal)
            logits.add(lvFinal)
            avails.add(avFinal)

            val thumb = if (keepThumbs) {
                val sc = 180f / max(bmp.width, bmp.height).toFloat().coerceAtLeast(1f)
                Bitmap.createScaledBitmap(bmp, max(48, (bmp.width * sc).toInt()), max(48, (bmp.height * sc).toInt()), true)
            } else null

            details.add(
                VisionFrameDetail(
                    index = idx + 1,
                    timeSec = timeSec,
                    probSingle = sigmoid(lvFinal / calibration.T_vs),
                    probFull = pFull,
                    probCrop = pCrop,
                    quality = qFull.metrics,
                    thumbnail = thumb,
                ),
            )
        }

        val meanFeat = FloatArray(192) { d ->
            var s = 0f
            for (f in feats) s += f[d]
            s / feats.size
        }
        val aggLogit = percentile(logits, 75f)
        val meanAvail = avails.average().toFloat()
        return VisionResult(
            available = true,
            featV = meanFeat,
            logitV = aggLogit,
            probSingle = sigmoid(aggLogit / calibration.T_vs),
            availWeight = meanAvail,
            usedDualView = anyDualView,
            frames = details,
        )
    }

    /**
     * 对已过 VAD 与 DSP 预处理的声学滑窗执行推理；无有效人声时零推理真跳过。
     */
    fun inferAudioPrepared(prep: SignalDsp.VadPreparedAudio): AudioResult {
        if (!prep.hasVoice || prep.specs.isEmpty()) {
            return AudioResult(
                available = false,
                featA = FloatArray(192),
                logitA = 0f,
                probSingle = 0f,
                availWeight = 0f,
                rawDurSec = prep.rawDurSec,
                speechDurSec = prep.speechDurSec,
                speechRatio = prep.speechRatio,
                snrDb = prep.snrDb,
                specBandwidthHz = prep.specBandwidthHz,
                windows = emptyList(),
                skipReason = prep.reason ?: "无有效人声，声学分支真跳过",
            )
        }
        val s = sessA ?: error("Audio session not loaded")
        val feats = mutableListOf<FloatArray>()
        val logits = mutableListOf<Float>()
        val avails = mutableListOf<Float>()
        val winDetails = mutableListOf<AudioWindowDetail>()

        val qTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(prep.qVec), longArrayOf(1, 5))
        qTensor.use { tq ->
            prep.specs.forEachIndexed { idx, spec ->
                val spTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(spec), longArrayOf(1, 3, 80, 300))
                spTensor.use { tsp ->
                    s.run(mapOf("spec" to tsp, "q_a" to tq)).use { res ->
                        val f = (res[0].value as Array<FloatArray>)[0]
                        val l = (res[1].value as FloatArray)[0]
                        val a = (res[2].value as FloatArray)[0]
                        feats.add(f)
                        logits.add(l)
                        avails.add(a)
                        winDetails.add(AudioWindowDetail(idx + 1, sigmoid(l / calibration.T_as)))
                    }
                }
            }
        }

        val meanFeat = FloatArray(192) { d ->
            var acc = 0f
            for (f in feats) acc += f[d]
            acc / feats.size
        }
        val aggLogit = percentile(logits, 75f)
        return AudioResult(
            available = true,
            featA = meanFeat,
            logitA = aggLogit,
            probSingle = sigmoid(aggLogit / calibration.T_as),
            availWeight = avails.average().toFloat(),
            rawDurSec = prep.rawDurSec,
            speechDurSec = prep.speechDurSec,
            speechRatio = prep.speechRatio,
            snrDb = prep.snrDb,
            specBandwidthHz = prep.specBandwidthHz,
            windows = winDetails,
        )
    }

    /**
     * 物理隔离文本与场景推理（保留 OCR / ASR / 无障碍节点来源标记）。
     */
    fun inferText(ocrText: String, asrText: String, a11yText: String, manualText: String = ""): TextResult? {
        val parts = mutableListOf<String>()
        if (manualText.isNotBlank()) parts.add(manualText.trim())
        if (ocrText.isNotBlank()) parts.add(ocrText.trim())
        if (a11yText.isNotBlank()) parts.add(a11yText.trim())
        if (asrText.isNotBlank()) parts.add(asrText.trim())
        val combined = parts.joinToString(" ").trim()
        if (combined.isEmpty()) return null

        val hasScreen = ocrText.isNotBlank() || a11yText.isNotBlank() || manualText.isNotBlank()
        val hasAsr = asrText.isNotBlank()
        val sourceType = when {
            hasScreen && hasAsr -> 2L
            hasAsr -> 1L
            else -> 0L
        }
        val srcSummary = buildList {
            if (ocrText.isNotBlank()) add("PP-OCR")
            if (a11yText.isNotBlank()) add("无障碍节点")
            if (asrText.isNotBlank()) add("Paraformer-ASR")
            if (manualText.isNotBlank()) add("手动文本")
        }.joinToString(" + ")

        val s = sessT ?: error("Text session not loaded")
        val ids = TextTokenizer.encode(combined)
        val tIds = OnnxTensor.createTensor(env, LongBuffer.wrap(ids), longArrayOf(1, TextTokenizer.MAX_LEN.toLong()))
        val tSrc = OnnxTensor.createTensor(env, LongBuffer.wrap(longArrayOf(sourceType)), longArrayOf(1))
        return tIds.use { ti ->
            tSrc.use { ts ->
                s.run(mapOf("input_ids" to ti, "source_type" to ts)).use { res ->
                    val featT = (res[0].value as Array<FloatArray>)[0]
                    val lAi = (res[1].value as FloatArray)[0]
                    val lRisk = (res[2].value as FloatArray)[0]
                    val lScene = (res[3].value as Array<FloatArray>)[0]

                    val scProbs = softmax(lScene)
                    var topSc = 0
                    for (i in 1 until scProbs.size) if (scProbs[i] > scProbs[topSc]) topSc = i
                    val tooShort = combined.length < 15
                    val pAi = if (tooShort) null else sigmoid(lAi)
                    val pRisk = sigmoid(lRisk)
                    // 双重高置信门槛：字数 >= 16 且 模型高置信（>= 0.85 或 >= 0.72 且命中明确涉诈/夸大诱导词）
                    val hasRiskClue = HIGH_RISK_CLUE_WORDS.any { combined.contains(it) }
                    val isRiskFlagged = !tooShort && (pRisk >= TEXT_RISK_THRESHOLD || (pRisk >= 0.72f && hasRiskClue))

                    TextResult(
                        available = true,
                        featT = featT,
                        sourceSummary = srcSummary,
                        rawCombinedText = combined,
                        ocrText = ocrText.trim(),
                        asrText = asrText.trim(),
                        a11yText = a11yText.trim(),
                        charLen = combined.length,
                        sceneId = topSc,
                        sceneName = SCENE_LABELS.getOrElse(topSc) { "其他" },
                        sceneConf = scProbs[topSc],
                        sceneProbs = SCENE_LABELS.indices.associate { SCENE_LABELS[it] to scProbs[it] },
                        aiTextProb = pAi,
                        aiTextNote = if (tooShort) "文本不足 15 字，依据边界规范不强判 AI 文案" else null,
                        riskProb = pRisk,
                        riskFlagged = isRiskFlagged,
                    )
                }
            }
        }
    }

    /**
     * 质量门控融合 + M1/M2/M3 对照 + 适老化分级结论与分场景核实建议（严格执行任务隔离：场景只改建议，不提高合成概率）。
     */
    fun fuseAndAdvise(vision: VisionResult?, audio: AudioResult?, text: TextResult?): FusionVerdict {
        val hasV = vision?.available == true
        val hasA = audio?.available == true

        if (!hasV && !hasA) {
            val tips = buildSceneTips(text)
            val level = if (text?.riskFlagged == true) VerdictLevel.MEDIUM else VerdictLevel.INSUFFICIENT
            val headline = if (text?.riskFlagged == true) "音画证据不足，但文案含高风险诱导话术" else "音画证据不足，暂时无法判断"
            val advice = if (text?.riskFlagged == true) {
                "检测到「${text.sceneName}」类高风险营销/诱导话术（风险分 ${(text.riskProb * 100).toInt()}%），重要信息请先与家人或官方渠道核实。"
            } else {
                "当前未采集到有效画面或足够人声，重要信息请通过权威官方渠道核实。"
            }
            return FusionVerdict(
                level = level, headline = headline, elderAdvice = advice, verifyTips = tips,
                hasVision = false, hasAudio = false,
                visionProbSingle = null, audioProbSingle = null, visionProbGated = null, audioProbGated = null, jointProb = null,
                visionThreshold = calibration.th_m3_v, audioThreshold = calibration.th_m3_a,
                visionWatchThreshold = calibration.th_m3_v_watch, audioWatchThreshold = calibration.th_m3_a_watch,
                m1SimpleAvg = null, m1Alert = false, m2SplitAlert = false, m3GatedAlert = false, visionAlert = false, audioAlert = false,
            )
        }

        val s = sessF ?: error("Fusion session not loaded")
        val fV = if (hasV) vision!!.featV else FloatArray(192)
        val fA = if (hasA) audio!!.featA else FloatArray(192)
        val fT = text?.featT ?: FloatArray(192)
        val lvIn = floatArrayOf(if (hasV) vision!!.logitV else 0f)
        val laIn = floatArrayOf(if (hasA) audio!!.logitA else 0f)
        val avIn = floatArrayOf(if (hasV) vision!!.availWeight else 0f)
        val aaIn = floatArrayOf(if (hasA) audio!!.availWeight else 0f)
        val hvIn = floatArrayOf(if (hasV) 1f else 0f)
        val haIn = floatArrayOf(if (hasA) 1f else 0f)

        val tensors = mapOf(
            "f_v" to OnnxTensor.createTensor(env, FloatBuffer.wrap(fV), longArrayOf(1, 192)),
            "f_a" to OnnxTensor.createTensor(env, FloatBuffer.wrap(fA), longArrayOf(1, 192)),
            "f_t" to OnnxTensor.createTensor(env, FloatBuffer.wrap(fT), longArrayOf(1, 192)),
            "logit_v" to OnnxTensor.createTensor(env, FloatBuffer.wrap(lvIn), longArrayOf(1)),
            "logit_a" to OnnxTensor.createTensor(env, FloatBuffer.wrap(laIn), longArrayOf(1)),
            "avail_v" to OnnxTensor.createTensor(env, FloatBuffer.wrap(avIn), longArrayOf(1)),
            "avail_a" to OnnxTensor.createTensor(env, FloatBuffer.wrap(aaIn), longArrayOf(1)),
            "has_v" to OnnxTensor.createTensor(env, FloatBuffer.wrap(hvIn), longArrayOf(1)),
            "has_a" to OnnxTensor.createTensor(env, FloatBuffer.wrap(haIn), longArrayOf(1)),
        )
        var refLv = lvIn[0]
        var refLa = laIn[0]
        var jLogit = 0f
        try {
            s.run(tensors).use { res ->
                refLv = (res[0].value as FloatArray)[0]
                refLa = (res[1].value as FloatArray)[0]
                jLogit = (res[2].value as FloatArray)[0]
            }
        } finally {
            tensors.values.forEach { it.close() }
        }

        val pvS = if (hasV) sigmoid(lvIn[0] / calibration.T_vs) else null
        val paS = if (hasA) sigmoid(laIn[0] / calibration.T_as) else null
        val pvG = if (hasV) sigmoid(refLv / calibration.T_vg) else null
        val paG = if (hasA) sigmoid(refLa / calibration.T_ag) else null
        val pJ = if (hasV && hasA) sigmoid(jLogit / calibration.T_j) else null

        val thV = calibration.th_m3_v
        val thA = calibration.th_m3_a
        val thVW = calibration.th_m3_v_watch
        val thAW = calibration.th_m3_a_watch

        val vAlert = pvG != null && pvG >= thV
        val aAlert = paG != null && paG >= thA
        val vWarn = pvG != null && pvG >= thVW && pvG < thV
        val aWarn = paG != null && paG >= thAW && paG < thA

        val m1Avg = if (pvS != null && paS != null) 0.5f * (pvS + paS) else null
        val m1Alert = m1Avg != null && m1Avg >= calibration.th_m1_avg
        val m2Alert = (pvS != null && pvS >= calibration.th_m2_v) || (paS != null && paS >= calibration.th_m2_a)

        var level: VerdictLevel
        val headline: String
        var advice: String
        when {
            vAlert && aAlert -> {
                level = VerdictLevel.HIGH
                headline = "高度疑似 AI 全合成视频（画面与配音均异常）"
                advice = "画面与配音均检出明显 AI 合成特征，请切勿轻信其中推荐的保健品、高收益理财或中奖领钱信息！"
            }
            aAlert && !vAlert -> {
                level = VerdictLevel.HIGH
                headline = "警惕：画面似实拍，但配音高度疑似 AI 合成！"
                advice = "人物画面可能来自盗用的真实素材，但声音高度疑似 AI 配音（常见于冒充专家、医生或亲友推销），转账下单前务必电话核实！"
            }
            vAlert && !aAlert -> {
                level = VerdictLevel.HIGH
                headline = "警惕：画面高度疑似 AI 生成或换脸！"
                advice = "视频画面检出明显 AI 生成或换脸痕迹，即使声音听起来像真人，也请核实发布者官方身份。"
            }
            vWarn || aWarn -> {
                level = VerdictLevel.MEDIUM
                headline = "发现轻度 AI 合成特征，建议谨慎核实"
                advice = "检出一定程度的合成、重度美颜或变声痕迹（未达高危红线），如涉及花钱、领福利或用药建议，请先和家人商量。"
            }
            else -> {
                level = VerdictLevel.LOW
                headline = "未见明显 AI 合成痕迹"
                advice = "音画特征整体符合常规实拍。但请注意：真人出镜同样可能存在夸大宣传，涉及转账与保健品仍须谨慎。"
            }
        }

        // 严格执行任务物理隔离原则：文案话术仅作补充防骗提醒，绝不越界抬高音画 AI 合成风险等级（杜绝正常实拍视频被误弹窗！）
        if (text != null && text.riskFlagged) {
            advice += " 【独立话术提醒】检测到「${text.sceneName}」类高风险诱导线索（风险分 ${(text.riskProb * 100).toInt()}%），涉及转账、用药或点击链接请务必先与家人核实。"
        }

        return FusionVerdict(
            level = level,
            headline = headline,
            elderAdvice = advice,
            verifyTips = buildSceneTips(text),
            hasVision = hasV,
            hasAudio = hasA,
            visionProbSingle = pvS,
            audioProbSingle = paS,
            visionProbGated = pvG,
            audioProbGated = paG,
            jointProb = pJ,
            visionThreshold = thV,
            audioThreshold = thA,
            visionWatchThreshold = thVW,
            audioWatchThreshold = thAW,
            m1SimpleAvg = m1Avg,
            m1Alert = m1Alert,
            m2SplitAlert = m2Alert,
            m3GatedAlert = vAlert || aAlert,
            visionAlert = vAlert,
            audioAlert = aAlert,
        )
    }

    private fun buildSceneTips(text: TextResult?): List<String> {
        val tips = mutableListOf<String>()
        // 场景置信度门控：仅当有效正文 >= 15 字且场景分类置信度 >= 0.65 时，才输出细分行业核实建议
        val reliableScene = if (text != null && text.charLen >= 15 && text.sceneConf >= 0.65f) {
            text.sceneName
        } else {
            null
        }
        when (reliableScene) {
            "新闻资讯" -> tips.add("转发前请先核对原发布权威媒体名称与发布日期。")
            "带货消费" -> tips.add("下单前核对商家资质、退换货保障与商品真实评价，勿轻信限时秒杀。")
            "医疗健康" -> tips.add("切勿轻信“根治”“秘方”“包治百病”，用药调理务必咨询正规医院医生。")
            "金融财经" -> tips.add("警惕“稳赚不赔”“内部消息”“高息返利”，凡要求下载陌生软件转账一律拒绝。")
            else -> tips.add("重要或涉及钱财、健康的内容，建议先截图发给家人或通过官方渠道核实。")
        }
        if (text?.riskFlagged == true) {
            tips.add("文案中出现明显诱导或紧迫话术，切忌仓促点击陌生链接或填写验证码。")
        }
        return tips
    }

    @Synchronized
    fun closeSessions() {
        runCatching { sessV?.close() }
        runCatching { sessA?.close() }
        runCatching { sessT?.close() }
        runCatching { sessF?.close() }
        sessV = null; sessA = null; sessT = null; sessF = null
    }
}
