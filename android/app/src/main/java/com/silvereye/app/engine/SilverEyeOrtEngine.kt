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
import com.silvereye.app.model.SpliceLedgerSummary
import com.silvereye.app.model.TextResult
import com.silvereye.app.model.TimelineSegmentSample
import com.silvereye.app.model.VerdictLevel
import com.silvereye.app.model.VisionFrameDetail
import com.silvereye.app.model.VisionResult
import java.io.File
import java.nio.FloatBuffer
import java.nio.LongBuffer
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * 静鉴（SilentLens v3.6 / 兼容历史 SilverEye v2–v3）端侧统一 ONNX Runtime 推理引擎。
 * v3.6 全面升级三模态多任务解耦、时序运动伪影复核与架构级双轨物理隔离：
 *   - vision_branch.onnx   (v3.5-mid DINOv2-Small FP16 + NPRLite + 16×16 局部伪造热力图：41.82MB，正常后期定心丸修复，零 ConvInteger)
 *   - video_temporal.onnx  (v3.5 Motion-Decoupled Temporal-Diff：2.16MB，<2ms，复用 feat_v + 帧间像素残差，专克 Sora/可灵 OOD，零 ConvInteger)
 *   - audio_branch.onnx    (v3.5.1-mid WavLM-6L MM8 + SpecAux + 24槽 125ms 局部伪造热力图：77.92MB，7大盲测全绿，零 ConvInteger)
 *   - text_branch.onnx     (v3.5 MiniRBT-h256 INT8 + 词级荧光笔圈词头 logit_token_risk：26.0MB，抗无标点/同音错字 ASR 字幕，零 ConvInteger)
 *   - 物理隔离决策轨：彻底移除含 f_t 的融合门控，音画真伪轨与话术风险轨绝对零串扰。
 */
class SilverEyeOrtEngine(private val context: Context) {

    companion object {
        private val SCENE_LABELS = arrayOf("新闻/反诈", "带货/商品", "医疗/养生", "金融/社保", "娱乐/生活")
        private val FRAUD_TYPE_LABELS = arrayOf(
            "正常安全",
            "冒充客服/公检法/政务补贴",
            "投资理财/荐股/黑贷提现",
            "杀猪盘/情感人设诱导",
            "虚假购物/刷单返利/传销微商",
            "神医神药/夸大养生/违禁药",
            "垃圾引流/赌博/办证黑产",
        )
        private val VISION_EFFECT_CN = arrayOf(
            "无明显后期",
            "轻度磨皮美颜",
            "中度磨皮美颜",
            "重度磨皮美颜",
            "滤镜调色",
            "贴纸装饰",
            "瘦脸变形",
            "锐化增强",
            "背景虚化",
            "字幕压损",
            "复合视觉后期",
        )
        private val VISION_STRENGTH_CN = arrayOf("轻度", "中度", "重度")
        private val AUDIO_EFFECT_CN = arrayOf(
            "无明显后期",
            "升调变声",
            "降调变声",
            "轻度降噪",
            "重度降噪",
            "背景音乐 BGM",
            "空间混响",
            "变速处理",
            "音色均衡",
            "人声增强",
            "复合音频后期",
        )
        private val AUDIO_STRENGTH_CN = arrayOf("轻度", "重度")
        private const val ASSET_DIR = "models/silvereye"
        private const val TEXT_RISK_THRESHOLD = 0.85f
        val HIGH_RISK_CLUE_WORDS = listOf(
            "根治", "断根", "包治百病", "祖传秘方", "特效药", "一疗程", "停药", "偏方", "降压药",
            "稳赚不赔", "内幕消息", "内部消息", "涨停板", "高息返利", "翻倍收益", "带单", "VIP群", "免费领股",
            "中奖", "手续费", "保证金", "解冻费", "验证码", "安全账户", "公检法", "通缉", "涉嫌洗钱",
            "加微信", "加V", "私信领", "免费领钱", "补贴申领", "点击下方链接", "下载指定", "扫码领", "限时免费领",
            "验证帐号", "验证账号", "高风险帐号", "高风险账号", "自动注销", "数据泄漏", "数据泄露",
            "非法行为", "不同IP", "异地登录", "24小时内", "账户维护", "确认您的资料", "冻结账户", "立即验证",
        )

        fun findMatchedClueWords(text: String): List<String> {
            if (text.isBlank()) return emptyList()
            return HIGH_RISK_CLUE_WORDS.filter { text.contains(it, ignoreCase = true) }.distinct()
        }

        /**
         * 解析 vision_branch v3.5-mid 输出的 `patch_risk_map [1, 16, 16]`（原始 logit），
         * 转换为长度 256 的 0..1 空间局部伪造概率图（行优先）。
         */
        fun parsePatchRiskMap16x16(v: Any?): FloatArray? {
            if (v == null) return null
            val out = FloatArray(256)
            var idx = 0
            fun sig(x: Float): Float = (1.0 / (1.0 + exp(-x.coerceIn(-30f, 30f).toDouble()))).toFloat()
            when (v) {
                is Array<*> -> {
                    val first = v.firstOrNull() ?: return null
                    if (first is Array<*>) {
                        // [B][16][16]
                        for (rowAny in first) {
                            val row = rowAny as? FloatArray ?: continue
                            for (x in row) {
                                if (idx < 256) out[idx++] = sig(x)
                            }
                        }
                    } else if (first is FloatArray) {
                        // [16][16]
                        for (rowAny in v) {
                            val row = rowAny as? FloatArray ?: continue
                            for (x in row) {
                                if (idx < 256) out[idx++] = sig(x)
                            }
                        }
                    }
                }
                is FloatArray -> {
                    for (x in v) {
                        if (idx < 256) out[idx++] = sig(x)
                    }
                }
            }
            return if (idx == 256) out else null
        }

        /**
         * 离线多帧/多窗局部连续突发聚合结果（Burst-Aware Segment Aggregation）：
         * 克服全局平均与 P75 分位数在“AI 占比 < 25% 的局部混剪视频”上严重漏检的缺陷，
         * 同时通过 >= 2 帧连续滑动均值天然压制孤立单帧转场花屏毛刺！
         */
        data class BurstAggregationResult(
            val aggLogit: Float,
            val p75Logit: Float,
            val bestBurstLogit: Float,
            val burstStartIdx: Int,
            val burstEndIdx: Int,
            val isLocalizedSplice: Boolean,
        )

        fun aggregateSegmentLogits(logits: List<Float>): BurstAggregationResult {
            if (logits.isEmpty()) return BurstAggregationResult(0f, 0f, 0f, -1, -1, false)
            if (logits.size == 1) return BurstAggregationResult(logits[0], logits[0], logits[0], 0, 0, false)

            val sorted = logits.sorted()
            val pos = ((sorted.size - 1) * 0.75f).coerceIn(0f, (sorted.size - 1).toFloat())
            val lo = pos.toInt()
            val hi = min(sorted.lastIndex, lo + 1)
            val p75 = sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo)

            // 扫描所有相邻 2 帧连续窗口，寻找最强局部连续 AI 片段（孤立单帧毛刺会被邻帧拉低，真实 2+ 帧混剪被精准捞出）
            var bestPairMean = Float.NEGATIVE_INFINITY
            var bestStart = 0
            for (i in 0 until logits.lastIndex) {
                val pairMean = 0.5f * (logits[i] + logits[i + 1])
                if (pairMean > bestPairMean) {
                    bestPairMean = pairMean
                    bestStart = i
                }
            }
            val agg = max(p75, bestPairMean)
            val localized = logits.size >= 4 && (bestPairMean - p75) >= 0.45f
            return BurstAggregationResult(
                aggLogit = agg,
                p75Logit = p75,
                bestBurstLogit = bestPairMean,
                burstStartIdx = bestStart,
                burstEndIdx = min(logits.lastIndex, bestStart + 1),
                isLocalizedSplice = localized,
            )
        }

        /**
         * v3.6.1 声学全局与 24 槽（125ms）局部峰值抗误报门控联合决策：
         * - 防止短视频中 0.25~0.5s 的突发鼓点/电音/笑声毛刺把整段正常人声强行顶破红线；
         * - 仅当满足以下任一“持续异常证据”时才允许局部峰值抬升全局分：
         *   (1) 至少连续 4 槽（0.5s）处于高位 (>=0.65) 且全局分已存在明显底噪支持 (>=0.28)；
         *   (2) 或至少连续 6 槽（0.75s）持续高危 (>=0.78，典型局部拼接 AI 语音段)；
         * - 否则以全局主分主导，仅允许微弱加权，大幅压低复杂抖音 BGM/内录真人误报率！
         */
        fun combineAudioGlobalAndLocalProb(globalProb: Float, frameRiskMap: FloatArray?): Pair<Float, Float> {
            val pG = globalProb.coerceIn(0f, 1f)
            if (frameRiskMap == null || frameRiskMap.size < 4) {
                return pG to 0f
            }
            val sorted = frameRiskMap.sortedDescending()
            val top4 = (sorted[0] + sorted[1] + sorted[2] + sorted[3]) * 0.25f

            // 扫描最长连续高位槽数（过滤孤立零散毛刺，精准识别真实连续拼接片段）
            var maxRun65 = 0
            var curRun65 = 0
            var maxRun78 = 0
            var curRun78 = 0
            for (p in frameRiskMap) {
                if (p >= 0.65f) {
                    curRun65++
                    if (curRun65 > maxRun65) maxRun65 = curRun65
                } else {
                    curRun65 = 0
                }
                if (p >= 0.78f) {
                    curRun78++
                    if (curRun78 > maxRun78) maxRun78 = curRun78
                } else {
                    curRun78 = 0
                }
            }

            val combined = when {
                maxRun78 >= 6 -> max(pG, 0.86f * top4)
                maxRun65 >= 4 && pG >= 0.28f -> max(pG, 0.78f * top4)
                else -> (0.85f * pG + 0.15f * top4)
            }.coerceIn(0f, 1f)
            return combined to top4
        }

        /**
         * 构造 Motion-Decoupled Temporal-Diff v3.5 的单帧 268 维输入特征（严格对齐 Python 端）：
         *   [0..255]   feat_v (256 维，直接复用现役视觉分支输出，零重复推理)
         *   [256]      logit_source (单帧视觉原始 logit)
         *   [257..260] patch_risk_map 4 维统计 [mean, max, top40_mean, std]
         *   [261..267] 7 维帧间像素高频残差统计
         */
        fun buildVideoTemporalFrameFeature(
            featV: FloatArray,
            logitSource: Float,
            patchRiskMap: FloatArray?,
            pixelDiffStats: FloatArray,
        ): FloatArray {
            val out = FloatArray(268)
            val fCopy = min(256, featV.size)
            for (i in 0 until fCopy) out[i] = featV[i]
            out[256] = logitSource

            if (patchRiskMap != null && patchRiskMap.isNotEmpty()) {
                val n = patchRiskMap.size
                var sum = 0.0
                var sqSum = 0.0
                var mx = 0f
                for (v in patchRiskMap) {
                    sum += v
                    sqSum += v * v
                    if (v > mx) mx = v
                }
                val mean = (sum / n).toFloat()
                val std = sqrt(max(0.0, sqSum / n - mean * mean)).toFloat()
                val sorted = patchRiskMap.sortedDescending()
                val k = min(40, sorted.size)
                var topSum = 0f
                for (i in 0 until k) topSum += sorted[i]
                out[257] = mean
                out[258] = mx
                out[259] = topSum / k
                out[260] = std
            }

            val pCopy = min(7, pixelDiffStats.size)
            for (i in 0 until pCopy) out[261 + i] = pixelDiffStats[i]
            return out
        }

        private fun topKLabels(probs: FloatArray?, labels: Array<String>, k: Int = 3): List<Pair<String, Float>> {
            if (probs == null || probs.isEmpty()) return emptyList()
            return probs.indices
                .sortedByDescending { probs[it] }
                .take(k)
                .map { idx -> labels.getOrElse(idx) { "类别$idx" } to probs[idx] }
        }
    }

    private data class VisionSingleOut(
        val feat: FloatArray,
        val logitSource: Float,
        val availWeight: Float,
        val effectProbs: FloatArray? = null,
        val strengthProbs: FloatArray? = null,
        val patchRiskMap: FloatArray? = null,
    )

    val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    var calibration: CalibrationConfig = CalibrationConfig()
        private set

    var activeBackendDesc: String = "CPU 多线程"
        private set
    var qnnDriverDetected: Boolean = false
        private set

    var isVisionV3: Boolean = false
        private set
    var isAudioWaveformV3: Boolean = false
        private set
    var isAudioFrameMapV35: Boolean = false
        private set
    var isVideoTemporalV35: Boolean = false
        private set
    var isTextV3: Boolean = false
        private set
    val isV3Isolated: Boolean
        get() = isVisionV3 || isAudioWaveformV3 || isTextV3 || sessF == null

    private var sessV: OrtSession? = null
    private var sessVT: OrtSession? = null
    private var sessA: OrtSession? = null
    private var sessT: OrtSession? = null
    private var sessF: OrtSession? = null

    data class VideoTemporalOutput(
        val logit: Float,
        val prob: Float,
        val frameAnomalyMap: FloatArray,
        val frameCount: Int,
    )

    private var loadedThreads: Int = -1
    private var loadedBackend: ExecutionBackend? = null

    @Synchronized
    fun ensureLoaded(threads: Int, backend: ExecutionBackend) {
        if (sessV != null && loadedThreads == threads && loadedBackend == backend) return
        closeSessions()
        loadCalibration()
        qnnDriverDetected = detectQnnDriver()

        // v3.2-mid 视觉采用 DINOv2-Small FP16，走 CPU-2T 零自旋更稳（避免 XNNPACK FP16 ViT 兼容回退抖动）
        val optsVision = buildSessionOptions(threads, backend, preferXnnpack = false)
        val optsGeneral = buildSessionOptions(threads, backend, preferXnnpack = false)
        val sv = env.createSession(copyAssetToFile("$ASSET_DIR/vision_branch.onnx").absolutePath, optsVision)
        val sa = env.createSession(copyAssetToFile("$ASSET_DIR/audio_branch.onnx").absolutePath, optsGeneral)
        val st = env.createSession(copyAssetToFile("$ASSET_DIR/text_branch.onnx").absolutePath, optsGeneral)
        sessV = sv
        sessA = sa
        sessT = st

        isVisionV3 = "q_v" !in sv.inputNames
        isAudioWaveformV3 = "wav" in sa.inputNames
        isAudioFrameMapV35 = "frame_risk_map" in sa.outputNames
        isTextV3 = "attention_mask" in st.inputNames
        if (isTextV3) {
            TextTokenizer.ensureWordPieceLoaded(context, "$ASSET_DIR/vocab.txt")
        }
        // v3.6 轻量化视频时序运动伪影头（2.16 MB，CPU-2T <2ms，专克 Sora/可灵 OOD）
        sessVT = runCatching {
            env.createSession(copyAssetToFile("$ASSET_DIR/video_temporal.onnx").absolutePath, optsGeneral)
        }.getOrNull()
        isVideoTemporalV35 = sessVT != null
        // v3 架构彻底物理隔离文本与音画，不再加载旧融合门控；仅旧版 v2 资产回退加载 fusion_gate.onnx
        if (!isVisionV3 && !isAudioWaveformV3) {
            runCatching {
                sessF = env.createSession(copyAssetToFile("$ASSET_DIR/fusion_gate.onnx").absolutePath, optsGeneral)
            }
        }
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
        val loadedV3 = runCatching {
            val txt = context.assets.open("$ASSET_DIR/calibration_v3.json").bufferedReader().use { it.readText() }
            Gson().fromJson(txt, CalibrationConfig::class.java)
        }.getOrNull()
        if (loadedV3 != null) {
            calibration = loadedV3
            return
        }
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

    private fun extractResultMap(res: OrtSession.Result): Map<String, Any> {
        val map = HashMap<String, Any>()
        for (entry in res) {
            val v = entry.value?.value
            if (v != null) map[entry.key] = v
        }
        return map
    }

    private fun readScalarFloat(v: Any?): Float = when (v) {
        is FloatArray -> if (v.isNotEmpty()) v[0] else 0f
        is Array<*> -> (v.firstOrNull() as? FloatArray)?.firstOrNull() ?: 0f
        is Float -> v
        else -> 0f
    }

    private fun readVectorFloat(v: Any?): FloatArray = when (v) {
        is Array<*> -> (v.firstOrNull() as? FloatArray) ?: FloatArray(0)
        is FloatArray -> v
        else -> FloatArray(0)
    }

    private fun argmaxWithConf(probs: FloatArray?): Pair<Int, Float> {
        if (probs == null || probs.isEmpty()) return Pair(0, 0f)
        var best = 0
        for (i in 1 until probs.size) if (probs[i] > probs[best]) best = i
        return Pair(best, probs[best])
    }

    private fun averageProbs(list: List<FloatArray>): FloatArray? {
        if (list.isEmpty()) return null
        val dim = list[0].size
        val out = FloatArray(dim)
        for (p in list) {
            for (i in 0 until min(dim, p.size)) out[i] += p[i]
        }
        val inv = 1f / list.size
        for (i in 0 until dim) out[i] *= inv
        return out
    }

    private fun runSingleVisionBitmap(bitmap: Bitmap): Pair<VisionQuality.QualityOutput, VisionSingleOut> {
        val s = sessV ?: error("Vision session not loaded")
        val prep = VisionQuality.prepareVisionInput(bitmap, 224)
        val imgTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(prep.chwTensor), longArrayOf(1, 3, 224, 224))
        val out = if (isVisionV3) {
            imgTensor.use { t1 ->
                s.run(mapOf("img" to t1)).use { res ->
                    val m = extractResultMap(res)
                    val feat = readVectorFloat(m["feat_v"])
                    val logit = readScalarFloat(m["logit_source"])
                    val effProbs = softmax(readVectorFloat(m["logit_effect"]))
                    val strProbs = softmax(readVectorFloat(m["logit_strength"]))
                    val patchMap = parsePatchRiskMap16x16(m["patch_risk_map"])
                    // 依据图像清晰度与对比度给出稳定权重（范围 0.55..1.0），用于多元素页面显著度聚合
                    val avail = (0.65f + 0.35f * prep.quality.metrics.contrast.coerceIn(0f, 1f)).coerceIn(0.5f, 1f)
                    VisionSingleOut(feat, logit, avail, effProbs, strProbs, patchMap)
                }
            }
        } else {
            val qTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(prep.quality.qVec), longArrayOf(1, 5))
            imgTensor.use { t1 ->
                qTensor.use { t2 ->
                    s.run(mapOf("img" to t1, "q_v" to t2)).use { res ->
                        val m = extractResultMap(res)
                        val feat = readVectorFloat(m["feat_v"] ?: res[0].value)
                        val logit = readScalarFloat(m["logit_v"] ?: res[1].value)
                        val avail = readScalarFloat(m["avail_v"] ?: res[2].value)
                        VisionSingleOut(feat, logit, avail, null, null)
                    }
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
                if (VisionQuality.isUiOrTextPoster(roi.bitmap)) {
                    if (roi.bitmap !== frame) roi.bitmap.recycle()
                    continue
                }
                val tag = when {
                    elem.classHint.contains("Video", true) || elem.classHint.contains("Surface", true) ||
                        elem.classHint.contains("Texture", true) || elem.classHint.contains("Player", true) -> "视频"
                    elem.classHint == "VisualBlock" -> "图块"
                    else -> "图片"
                }
                croppedList.add(Triple(roi, elem, tag))
            }
        }

        // 双擎均为空时，尝试全屏方差/梯度裁边兜底；若整屏为纯 UI/文字海报或无有效纹理媒体则真跳过，绝不误判！
        if (croppedList.isEmpty()) {
            val fallback = VisionQuality.extractFallbackRoiWithBounds(frame)
            if (fallback != null && !VisionQuality.isUiOrTextPoster(fallback.bitmap)) {
                val fbElem = MediaElementBox(
                    fallback.normLeft, fallback.normTop, fallback.normRight, fallback.normBottom,
                    ((fallback.normRight - fallback.normLeft) * (fallback.normBottom - fallback.normTop)).coerceIn(0.05f, 1f),
                    1.0f, "Fallback", "fb_main",
                )
                croppedList.add(Triple(fallback, fbElem, "画面"))
            } else {
                if (fallback != null && fallback.bitmap !== frame) fallback.bitmap.recycle()
                return VisionResult(false, FloatArray(if (isVisionV3) 256 else 192), 0f, 0f, 0f, false, emptyList(), "检测到纯文字/UI截图或无有效媒体，视觉分支真跳过")
            }
        }

        val feats = mutableListOf<FloatArray>()
        val logits = mutableListOf<Float>()
        val avails = mutableListOf<Float>()
        val rawWeights = mutableListOf<Float>()
        val effProbList = mutableListOf<FloatArray>()
        val strProbList = mutableListOf<FloatArray>()
        val details = mutableListOf<VisionFrameDetail>()
        val elemMeta = mutableListOf<Triple<VisionQuality.CroppedRoi, MediaElementBox, String>>()
        val dHashes = mutableListOf<Long>()
        val patchMaps = mutableListOf<FloatArray?>()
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
                var curPatchMap: FloatArray? = null
                val metrics: com.silvereye.app.model.VisionQualityMetrics

                if (cached != null) {
                    lvFinal = cached.logit
                    featFinal = FloatArray(if (isVisionV3) 256 else 192)
                    avFinal = cached.availWeight
                    pFull = cached.prob
                    curPatchMap = cached.patchRiskMap
                    metrics = com.silvereye.app.model.VisionQualityMetrics(0f, 1f, 0.5f, 0.2f, 4f)
                } else {
                    val (qFull, fullOut) = runSingleVisionBitmap(bmp)
                    val fFull = fullOut.feat
                    val lvFull = fullOut.logitSource
                    val avFull = fullOut.availWeight
                    curPatchMap = fullOut.patchRiskMap
                    fullOut.effectProbs?.let { effProbList.add(it) }
                    fullOut.strengthProbs?.let { strProbList.add(it) }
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
                            cropBmp.recycle()
                            pCrop = sigmoid(cropOut.logitSource / calibration.T_vs)
                            curLv = 0.45f * lvFull + 0.55f * max(lvFull, cropOut.logitSource)
                            val fDim = min(fFull.size, cropOut.feat.size)
                            curFeat = FloatArray(fDim) { i -> 0.5f * (fFull[i] + cropOut.feat[i]) }
                            curAv = 0.5f * (avFull + cropOut.availWeight)
                            cropOut.effectProbs?.let { effProbList.add(it) }
                            cropOut.strengthProbs?.let { strProbList.add(it) }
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
                patchMaps.add(curPatchMap)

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

        val featDim = feats.firstOrNull { it.isNotEmpty() }?.size ?: 192
        val weightedFeat = FloatArray(featDim)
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
            val fi = feats[i]
            for (d in 0 until min(featDim, fi.size)) weightedFeat[d] += fi[d] * w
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
                    patchRiskMap = patchMaps.getOrNull(i),
                ),
            )
        }

        val peakLogit = if (maxSignificantLogit > -1e8f) maxSignificantLogit else maxGlobalLogit
        val aggLogit = if (logits.size == 1) {
            logits[0]
        } else {
            0.45f * weightedLogit + 0.55f * max(weightedLogit, peakLogit)
        }
        val avgEffProbs = averageProbs(effProbList)
        val (effId, effConf) = argmaxWithConf(avgEffProbs)
        val (strId, _) = argmaxWithConf(averageProbs(strProbList))
        val effName = if (isVisionV3) VISION_EFFECT_CN.getOrElse(effId) { "无明显后期" } else "未支持(v2)"
        val strName = if (isVisionV3 && effId > 0) VISION_STRENGTH_CN.getOrElse(strId) { "" } else ""
        val topEffs = if (isVisionV3) topKLabels(avgEffProbs, VISION_EFFECT_CN, 3) else emptyList()

        return VisionResult(
            available = true,
            featV = weightedFeat,
            logitV = aggLogit,
            probSingle = sigmoid(aggLogit / calibration.T_vs),
            availWeight = weightedAvail,
            usedDualView = anyDualView,
            frames = details,
            pageElements = pageScores,
            effectId = effId,
            effectName = effName,
            effectConf = effConf,
            strengthName = strName,
            topEffects = topEffs,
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

        val sorted = base.sortedByDescending { it.areaRatio * it.centerWeight }
        // 单视频信息流优化（如抖音/小红书）：主画面占比 >= 30% 时仅扫描 1 个主框，将 DINOv2-Small 单帧耗时砍半以上
        val limit = if (sorted.isNotEmpty() && sorted[0].areaRatio >= 0.30f) 1 else maxElements
        return sorted.take(limit)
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
        val effProbList = mutableListOf<FloatArray>()
        val strProbList = mutableListOf<FloatArray>()
        val details = mutableListOf<VisionFrameDetail>()
        val temporalFeats = mutableListOf<FloatArray>()
        var prevPxFrame: VisionQuality.TemporalPixelFrame? = null
        var anyDualView = false

        frames.forEachIndexed { idx, (timeSec, bmp) ->
            val (qFull, fullOut) = runSingleVisionBitmap(bmp)
            val fFull = fullOut.feat
            val lvFull = fullOut.logitSource
            val avFull = fullOut.availWeight
            fullOut.effectProbs?.let { effProbList.add(it) }
            fullOut.strengthProbs?.let { strProbList.add(it) }
            val pFull = sigmoid(lvFull / calibration.T_vs)

            // 多帧视频同步提取轻量 7 维像素残差，拼装 268 维序列供 Temporal-Diff v3.5 复核
            if (isVideoTemporalV35 && frames.size >= 4 && fFull.size == 256) {
                val curPx = VisionQuality.extractTemporalPixelFrame(bmp)
                val pxDiff = VisionQuality.computeInterframePixelStats(prevPxFrame, curPx)
                prevPxFrame = curPx
                temporalFeats.add(buildVideoTemporalFrameFeature(fFull, lvFull, fullOut.patchRiskMap, pxDiff))
            }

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
                    cropBmp.recycle()
                    pCrop = sigmoid(cropOut.logitSource / calibration.T_vs)
                    lvFinal = 0.45f * lvFull + 0.55f * max(lvFull, cropOut.logitSource)
                    val fDim = min(fFull.size, cropOut.feat.size)
                    featFinal = FloatArray(fDim) { i -> 0.5f * (fFull[i] + cropOut.feat[i]) }
                    avFinal = 0.5f * (avFull + cropOut.availWeight)
                    cropOut.effectProbs?.let { effProbList.add(it) }
                    cropOut.strengthProbs?.let { strProbList.add(it) }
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

        val featDim = feats.firstOrNull { it.isNotEmpty() }?.size ?: 192
        val meanFeat = FloatArray(featDim) { d ->
            var s = 0f
            for (f in feats) if (d < f.size) s += f[d]
            s / feats.size
        }
        val burstAgg = aggregateSegmentLogits(logits)
        val aggLogit = burstAgg.aggLogit
        val meanAvail = avails.average().toFloat()
        val avgEffProbs = averageProbs(effProbList)
        val (effId, effConf) = argmaxWithConf(avgEffProbs)
        val (strId, _) = argmaxWithConf(averageProbs(strProbList))
        val effName = if (isVisionV3) VISION_EFFECT_CN.getOrElse(effId) { "无明显后期" } else "未支持(v2)"
        val strName = if (isVisionV3 && effId > 0) VISION_STRENGTH_CN.getOrElse(strId) { "" } else ""
        val topEffs = if (isVisionV3) topKLabels(avgEffProbs, VISION_EFFECT_CN, 3) else emptyList()
        val temporalOut = if (temporalFeats.size >= 4) inferVideoTemporal(temporalFeats) else null
        return VisionResult(
            available = true,
            featV = meanFeat,
            logitV = aggLogit,
            probSingle = sigmoid(aggLogit / calibration.T_vs),
            availWeight = meanAvail,
            usedDualView = anyDualView,
            frames = details,
            effectId = effId,
            effectName = effName,
            effectConf = effConf,
            strengthName = strName,
            topEffects = topEffs,
            temporalAvailable = temporalOut != null,
            temporalProb = temporalOut?.prob,
            temporalLogit = temporalOut?.logit,
            temporalFrameCount = temporalOut?.frameCount ?: 0,
            temporalFrameAnomalyMap = temporalOut?.frameAnomalyMap,
        )
    }

    /**
     * Motion-Decoupled Temporal-Diff v3.5 视频时序运动伪影推理（支持 4~8 帧动态长度，CPU < 2 ms）：
     * 直接复用现役视觉分支 feat_v + 帧间像素高频残差，专克 Sora / 可灵 Kling 类新一代文生视频。
     */
    fun inferVideoTemporal(seqFeats: List<FloatArray>): VideoTemporalOutput? {
        val s = sessVT ?: return null
        if (seqFeats.size < 4) return null
        val slice = if (seqFeats.size > 8) seqFeats.takeLast(8) else seqFeats
        val validLen = slice.size
        // 严格对齐训练口径：4..7 帧按尾帧重复补齐至固定 T=8，彻底兼容 Transformer 常量折叠 Reshape 节点
        val buf = FloatArray(8 * 268)
        for (t in 0 until 8) {
            val row = slice[min(t, validLen - 1)]
            val cp = min(268, row.size)
            System.arraycopy(row, 0, buf, t * 268, cp)
        }
        val inTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(buf), longArrayOf(1L, 8L, 268L))
        return inTensor.use { tin ->
            s.run(mapOf("seq_feat" to tin)).use { res ->
                val m = extractResultMap(res)
                val logit = readScalarFloat(m["logit_temporal"])
                val rawAnom = readVectorFloat(m["frame_anomaly_map"])
                val outLen = min(validLen, rawAnom.size)
                val anomProbs = FloatArray(outLen) { i -> sigmoid(rawAnom[i] / calibration.T_vt) }
                VideoTemporalOutput(
                    logit = logit,
                    prob = sigmoid(logit / calibration.T_vt),
                    frameAnomalyMap = anomProbs,
                    frameCount = validLen,
                )
            }
        }
    }

    /**
     * 对已过 VAD 与 DSP 预处理的声学滑窗执行推理；无有效人声时零推理真跳过。
     * 自动适配 v3 原始波形双流输入 (wav [1, 48000]) 与 v2 梅尔频谱输入。
     */
    fun inferAudioPrepared(
        prep: SignalDsp.VadPreparedAudio,
        captureRestricted: Boolean = false,
    ): AudioResult {
        val hasInput = if (isAudioWaveformV3) prep.rawWindows.isNotEmpty() else prep.specs.isNotEmpty()
        if (!prep.hasVoice || !hasInput) {
            return AudioResult(
                available = false,
                featA = FloatArray(if (isAudioWaveformV3) 256 else 192),
                logitA = 0f,
                probSingle = 0f,
                availWeight = 0f,
                rawDurSec = prep.rawDurSec,
                speechDurSec = prep.speechDurSec,
                speechRatio = prep.speechRatio,
                snrDb = prep.snrDb,
                specBandwidthHz = prep.specBandwidthHz,
                windows = emptyList(),
                skipReason = if (captureRestricted) {
                    "当前软件限制听声或设备静音，暂无法代偿配音检测"
                } else {
                    prep.reason ?: "无有效人声，声学分支真跳过"
                },
                vadSpeechRatio = prep.vadSpeechRatio,
                vadActiveMeanProb = prep.vadActiveMeanProb,
                captureRestricted = captureRestricted,
            )
        }
        val s = sessA ?: error("Audio session not loaded")
        val feats = mutableListOf<FloatArray>()
        val logits = mutableListOf<Float>()
        val avails = mutableListOf<Float>()
        val effProbList = mutableListOf<FloatArray>()
        val strProbList = mutableListOf<FloatArray>()
        val winDetails = mutableListOf<AudioWindowDetail>()

        var bestFrameRiskMap: FloatArray? = null
        var bestLocalPeakProb = 0f
        var bestWinCombinedProb = -1f
        var hasV35FrameMap = false

        if (isAudioWaveformV3) {
            prep.rawWindows.forEachIndexed { idx, wav ->
                val wavTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(wav), longArrayOf(1, wav.size.toLong()))
                wavTensor.use { tw ->
                    s.run(mapOf("wav" to tw)).use { res ->
                        val m = extractResultMap(res)
                        val f = readVectorFloat(m["feat_a"])
                        val lRaw = readScalarFloat(m["logit_source"])
                        val ep = softmax(readVectorFloat(m["logit_effect"]))
                        val sp = softmax(readVectorFloat(m["logit_strength"]))

                        // v3.5.1 解析第 5 输出 frame_risk_map [1, 24]（每槽 125ms）并与全局分同口径联合决策
                        val rawFrmLogits = m["frame_risk_map"]?.let { readVectorFloat(it) }
                        val frmProbs = if (rawFrmLogits != null && rawFrmLogits.size >= 4) {
                            hasV35FrameMap = true
                            FloatArray(rawFrmLogits.size) { i -> sigmoid(rawFrmLogits[i] / calibration.T_as) }
                        } else null

                        val pGlobal = sigmoid(lRaw / calibration.T_as)
                        val (pCombined, top4P) = combineAudioGlobalAndLocalProb(pGlobal, frmProbs)
                        // 将联合概率反映射回同温度有效 logit，保证下游多窗聚合与校准完全一致
                        val effLogit = if (frmProbs != null) {
                            val pc = pCombined.coerceIn(1e-5f, 1f - 1e-5f)
                            (ln((pc / (1f - pc)).toDouble()) * calibration.T_as).toFloat()
                        } else {
                            lRaw
                        }

                        if (frmProbs != null && pCombined >= bestWinCombinedProb) {
                            bestWinCombinedProb = pCombined
                            bestFrameRiskMap = frmProbs
                            bestLocalPeakProb = top4P
                        }

                        feats.add(f)
                        logits.add(effLogit)
                        avails.add(1.0f)
                        effProbList.add(ep)
                        strProbList.add(sp)
                        winDetails.add(AudioWindowDetail(idx + 1, pCombined, frmProbs))
                    }
                }
            }
        } else {
            val qTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(prep.qVec), longArrayOf(1, 5))
            qTensor.use { tq ->
                prep.specs.forEachIndexed { idx, spec ->
                    val spTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(spec), longArrayOf(1, 3, 80, 300))
                    spTensor.use { tsp ->
                        s.run(mapOf("spec" to tsp, "q_a" to tq)).use { res ->
                            val m = extractResultMap(res)
                            val f = readVectorFloat(m["feat_a"] ?: res[0].value)
                            val l = readScalarFloat(m["logit_a"] ?: res[1].value)
                            val a = readScalarFloat(m["avail_a"] ?: res[2].value)
                            feats.add(f)
                            logits.add(l)
                            avails.add(a)
                            winDetails.add(AudioWindowDetail(idx + 1, sigmoid(l / calibration.T_as)))
                        }
                    }
                }
            }
        }

        val featDim = feats.firstOrNull { it.isNotEmpty() }?.size ?: 192
        val meanFeat = FloatArray(featDim) { d ->
            var acc = 0f
            for (f in feats) if (d < f.size) acc += f[d]
            acc / feats.size
        }
        val burstAgg = aggregateSegmentLogits(logits)
        val rawAggLogit = burstAgg.aggLogit
        val avgEffProbs = averageProbs(effProbList)
        val (effId, effConf) = argmaxWithConf(avgEffProbs)
        val (strId, _) = argmaxWithConf(averageProbs(strProbList))
        val effName = if (isAudioWaveformV3) AUDIO_EFFECT_CN.getOrElse(effId) { "无明显后期" } else "未支持(v2)"
        val strName = if (isAudioWaveformV3 && effId > 0) AUDIO_STRENGTH_CN.getOrElse(strId) { "" } else ""
        val topEffs = if (isAudioWaveformV3) topKLabels(avgEffProbs, AUDIO_EFFECT_CN, 3) else emptyList()

        // v3.6.1 强 BGM / 歌唱音乐 / 嘈杂内录置信度阻尼保护（全版本生效）：
        // 端侧实测发现抖音带人声歌唱 BGM 与重混音场景下 Silero VAD 可能放行部分伴奏人声；
        // 当 VAD 活跃置信度偏低或声学后期头检出 BGM/混响/复合后期时，对正向可疑分做温和阻尼，
        // 显著压低复杂短视频真人误报，同时对清晰 AI 配音（VAD > 0.88 且 SNR >= 10dB）保持零衰减！
        var aggLogit = rawAggLogit
        if (isAudioWaveformV3 && aggLogit > 0f) {
            val isBgmOrMix = (effId == 5 || effId == 6 || effId == 10) && effConf >= 0.40f
            val lowVadConf = prep.vadActiveMeanProb < 0.84f
            val lowSnrOrSparse = prep.snrDb < 9.5f || prep.vadSpeechRatio < 0.58f
            if (lowVadConf && (isBgmOrMix || lowSnrOrSparse)) {
                aggLogit *= 0.58f
            } else if (lowVadConf || (isBgmOrMix && lowSnrOrSparse)) {
                aggLogit *= 0.74f
            } else if (isBgmOrMix) {
                aggLogit *= 0.84f
            }
        }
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
            effectId = effId,
            effectName = effName,
            effectConf = effConf,
            strengthName = strName,
            topEffects = topEffs,
            vadSpeechRatio = prep.vadSpeechRatio,
            vadActiveMeanProb = prep.vadActiveMeanProb,
            captureRestricted = false,
            frameRiskMap = bestFrameRiskMap,
            localPeakProb = bestLocalPeakProb,
        )
    }

    /**
     * 物理隔离文本与场景推理：
     * - v3 模式使用 21,128 词零碰撞 WordPiece + 长文案滑窗（max_len=256, stride=128 取最高风险段防藏尾钩），
     *   输出 风险概率 + 7类涉老具体骗局 + 5类场景 + AI文案概率；
     * - v2 模式自动回退。
     */
    /**
     * 清洗短视频平台固定 UI 控件噪声（搜索栏、点赞评论数字、底部导航与平台免责声明等），
     * 防止抖音/快手界面碎片拼接后被文本风控模型误判为“垃圾引流/黑产”。
     */
    private fun cleanShortVideoUiNoise(raw: String): String {
        if (raw.isBlank()) return ""
        var s = raw
        val uiPhrases = listOf(
            "搜你想看的", "全屏观看", "相关搜索", "发条评论，和大家一起讨论", "发条评论，说说你的感受",
            "分享你此刻的想法", "留下你的友善评论吧", "有爱评论，说点儿好听的", "有什么想法，展开说说",
            "个人观点，仅供参考", "疑似使用了 AI 生成技术，请谨慎甄别", "疑似使用了AI生成技术，请谨慎甄别",
            "屏幕共享中", "去汽水听", "听抖音", "拍同款", "查看原图", "AI处理",
            "开发者：", "版本号：", "功能 | 权限 | 隐私 | 备案",
            "团购", "商城", "首页", "消息", "展开", "章节", "下一章", "动图", "图文", "文字", "应用",
        )
        for (p in uiPhrases) {
            s = s.replace(p, " ")
        }
        // 移除孤立的 @账号名、时间标记（如 20:05、1天前、11月03日）以及纯点赞/互动数字（如 5939、1.9万）
        s = s.replace(Regex("@[\\w\\u4E00-\\u9FA5·\\-]+"), " ")
            .replace(Regex("\\b\\d{1,2}:\\d{2}\\b"), " ")
            .replace(Regex("\\b\\d+(\\.\\d+)?[万wWkK+]?\\b"), " ")
            .replace(Regex("(^|\\s)(搜索|直播|关注|推荐|体验|我|弹)(\\s|$)"), " ")
            .replace(Regex("\\s+"), " ")
            .trim()
        return s
    }

    fun inferText(ocrText: String, asrText: String, a11yText: String, manualText: String = ""): TextResult? {
        val parts = mutableListOf<String>()
        if (manualText.isNotBlank()) parts.add(manualText.trim())
        val cleanedOcr = cleanShortVideoUiNoise(ocrText)
        val cleanedA11y = cleanShortVideoUiNoise(a11yText)
        val cleanedAsr = asrText.trim()
        if (cleanedOcr.isNotBlank()) parts.add(cleanedOcr)
        if (cleanedA11y.isNotBlank()) parts.add(cleanedA11y)
        if (cleanedAsr.isNotBlank()) parts.add(cleanedAsr)
        val combined = parts.joinToString(" ").trim()
        val cnCount = combined.count { it in '\u4E00'..'\u9FA5' }
        if (combined.isEmpty() || (manualText.isBlank() && cnCount < 12)) return null

        val srcSummary = buildList {
            if (cleanedOcr.isNotBlank()) add("PP-OCR")
            if (cleanedA11y.isNotBlank()) add("无障碍节点")
            if (cleanedAsr.isNotBlank()) add("Paraformer-ASR")
            if (manualText.isNotBlank()) add("手动文本")
        }.joinToString(" + ")

        val s = sessT ?: error("Text session not loaded")
        val tooShort = combined.length < 15

        if (isTextV3 && TextTokenizer.isWordPieceReady()) {
            val windows = TextTokenizer.encodeSlidingWindows(combined, TextTokenizer.V3_MAX_LEN, TextTokenizer.V3_STRIDE)
            if (windows.isEmpty()) return null

            var bestRisk = -1f
            var bestFeat = FloatArray(192)
            var bestAi = 0f
            var bestSceneProbs = FloatArray(SCENE_LABELS.size)
            var bestFraudProbs = FloatArray(FRAUD_TYPE_LABELS.size)
            var bestWinAiPhrases: List<String> = emptyList()

            for (win in windows) {
                val tIds = OnnxTensor.createTensor(env, LongBuffer.wrap(win.inputIds), longArrayOf(1, win.inputIds.size.toLong()))
                val tMask = OnnxTensor.createTensor(env, LongBuffer.wrap(win.attentionMask), longArrayOf(1, win.attentionMask.size.toLong()))
                tIds.use { ti ->
                    tMask.use { tm ->
                        s.run(mapOf("input_ids" to ti, "attention_mask" to tm)).use { res ->
                            val m = extractResultMap(res)
                            val pr = sigmoid(readScalarFloat(m["logit_risk"]))
                            if (pr > bestRisk) {
                                bestRisk = pr
                                bestFeat = readVectorFloat(m["feat_t"])
                                bestAi = sigmoid(readScalarFloat(m["logit_ai_text"]))
                                bestSceneProbs = softmax(readVectorFloat(m["logit_scene"]))
                                bestFraudProbs = softmax(readVectorFloat(m["logit_fraud_type"]))
                                val tokLogits = m["logit_token_risk"]?.let { readVectorFloat(it) }
                                bestWinAiPhrases = if (tokLogits != null && tokLogits.isNotEmpty()) {
                                    TextTokenizer.extractAiHighlightedPhrases(
                                        inputIds = win.inputIds,
                                        attentionMask = win.attentionMask,
                                        tokenLogits = tokLogits,
                                        probThreshold = 0.56f,
                                        maxPhrases = 6,
                                    )
                                } else {
                                    emptyList()
                                }
                            }
                        }
                    }
                }
            }

            val (topSc, topScConf) = argmaxWithConf(bestSceneProbs)
            val (topFtRaw, topFtConfRaw) = argmaxWithConf(bestFraudProbs)
            val effectiveTh = max(calibration.th_text_risk, 0.78f)
            // 若命中风险但 argmax 落在第 0 类(正常安全)，则取 1..6 类里最高概率的具体诈骗套路
            var topFt = topFtRaw
            var topFtConf = topFtConfRaw
            if (bestRisk >= effectiveTh && topFt == 0 && bestFraudProbs.size > 1) {
                var bestIdx = 1
                for (i in 2 until bestFraudProbs.size) if (bestFraudProbs[i] > bestFraudProbs[bestIdx]) bestIdx = i
                topFt = bestIdx
                topFtConf = bestFraudProbs[bestIdx]
            }
            // 第 6 类（垃圾引流/赌博/办证黑产）要求更高上下文置信度；严禁仅凭零散关键词误报！
            val needTh = if (topFt == 6) max(effectiveTh, 0.88f) else effectiveTh
            val ruleClues = findMatchedClueWords(combined)
            // 仅在极端高密度强钓鱼组合（>=4 个独立强威胁词同时出现且非反诈科普）时做极严兜底
            val strongPhishConsensus = ruleClues.size >= 4 && bestRisk >= 0.45f &&
                !combined.contains("反诈") && !combined.contains("警方提醒") && !combined.contains("切勿轻信") && !combined.contains("科普")
            val isRiskFlagged = !tooShort && (bestRisk >= needTh || strongPhishConsensus)
            val effectiveRiskProb = if (strongPhishConsensus) max(bestRisk, 0.84f) else bestRisk
            if (isRiskFlagged && topFt == 0) {
                topFt = 1
                topFtConf = max(topFtConf, 0.78f)
            }

            // 严格上下文门控：未确认整段话术高风险时，绝不输出任何荧光笔圈词！
            // 确认高风险后，优先采用 v3.5 上下文注意力模型指认的 AI 短语（绝不靠静态词表乱划无关词）
            val matchedClues = if (isRiskFlagged) {
                if (bestWinAiPhrases.isNotEmpty()) {
                    bestWinAiPhrases.take(6)
                } else {
                    ruleClues.take(4)
                }
            } else {
                emptyList()
            }
            val fraudProbMap = FRAUD_TYPE_LABELS.indices.associate { idx ->
                FRAUD_TYPE_LABELS[idx] to bestFraudProbs.getOrElse(idx) { 0f }
            }

            return TextResult(
                available = true,
                featT = bestFeat,
                sourceSummary = srcSummary,
                rawCombinedText = combined,
                ocrText = ocrText.trim(),
                asrText = asrText.trim(),
                a11yText = a11yText.trim(),
                charLen = combined.length,
                sceneId = topSc,
                sceneName = SCENE_LABELS.getOrElse(topSc) { "其他" },
                sceneConf = topScConf,
                sceneProbs = SCENE_LABELS.indices.associate { SCENE_LABELS[it] to bestSceneProbs.getOrElse(it) { 0f } },
                aiTextProb = if (tooShort) null else bestAi,
                aiTextNote = if (tooShort) "文本不足 15 字，依据边界规范不强判 AI 文案" else null,
                riskProb = effectiveRiskProb,
                riskFlagged = isRiskFlagged,
                fraudTypeId = if (isRiskFlagged) topFt else 0,
                fraudTypeName = if (isRiskFlagged) FRAUD_TYPE_LABELS.getOrElse(topFt) { "疑似涉诈话术" } else "正常安全",
                fraudTypeConf = if (isRiskFlagged) topFtConf else bestFraudProbs.getOrElse(0) { 1f },
                fraudProbs = fraudProbMap,
                matchedClueWords = matchedClues,
            )
        }

        // v2 兼容文本推理
        val hasScreen = ocrText.isNotBlank() || a11yText.isNotBlank() || manualText.isNotBlank()
        val hasAsr = asrText.isNotBlank()
        val sourceType = when {
            hasScreen && hasAsr -> 2L
            hasAsr -> 1L
            else -> 0L
        }
        val ids = TextTokenizer.encode(combined)
        val tIds = OnnxTensor.createTensor(env, LongBuffer.wrap(ids), longArrayOf(1, TextTokenizer.MAX_LEN.toLong()))
        val tSrc = OnnxTensor.createTensor(env, LongBuffer.wrap(longArrayOf(sourceType)), longArrayOf(1))
        return tIds.use { ti ->
            tSrc.use { ts ->
                s.run(mapOf("input_ids" to ti, "source_type" to ts)).use { res ->
                    val m = extractResultMap(res)
                    val featT = readVectorFloat(m["feat_t"] ?: res[0].value)
                    val lAi = readScalarFloat(m["logit_ai_text"] ?: res[1].value)
                    val lRisk = readScalarFloat(m["logit_risk"] ?: res[2].value)
                    val lScene = readVectorFloat(m["logit_scene"] ?: res[3].value)

                    val scProbs = softmax(lScene)
                    val (topSc, topScConf) = argmaxWithConf(scProbs)
                    val pAi = if (tooShort) null else sigmoid(lAi)
                    val pRisk = sigmoid(lRisk)
                    val isRiskFlagged = !tooShort && (pRisk >= TEXT_RISK_THRESHOLD)
                    val matchedClues = if (isRiskFlagged) findMatchedClueWords(combined) else emptyList()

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
                        sceneConf = topScConf,
                        sceneProbs = SCENE_LABELS.indices.associate { SCENE_LABELS[it] to scProbs.getOrElse(it) { 0f } },
                        aiTextProb = pAi,
                        aiTextNote = if (tooShort) "文本不足 15 字，依据边界规范不强判 AI 文案" else null,
                        riskProb = pRisk,
                        riskFlagged = isRiskFlagged,
                        matchedClueWords = matchedClues,
                    )
                }
            }
        }
    }

    /**
     * 双轨绝对物理隔离决策 + 10 类加工解耦提示 + 7 类涉老骗局精准防骗建议：
     * - v3 模式下完全不经过含 f_t 的旧融合门控，音画真伪分与文本话术风险彻底物理隔离（偏移恒等于 0.0）；
     * - 正常真人加美颜/BGM 仅作温和后期说明，绝不误拉 AI 伪造红灯。
     */
    fun fuseAndAdvise(vision: VisionResult?, audio: AudioResult?, text: TextResult?): FusionVerdict {
        val hasV = vision?.available == true
        val hasA = audio?.available == true
        val useV3Isolated = isVisionV3 || isAudioWaveformV3 || (sessF == null)

        // 双保险门禁：低风险“正常后期定心丸”须同时满足高置信（>=0.65）且对应伪造概率远低于观察线，防止边缘假片误发定心丸
        val rawPvForGate = if (hasV) sigmoid(vision!!.logitV / calibration.T_vs) else null
        val rawPaForGate = if (hasA) sigmoid(audio!!.logitA / calibration.T_as) else null
        val vSafeForEffect = rawPvForGate != null && rawPvForGate < calibration.th_m3_v_watch * 0.88f
        val aSafeForEffect = rawPaForGate != null && rawPaForGate < calibration.th_m3_a_watch * 0.88f
        val vEffectNote = if (hasV && isVisionV3 && vision!!.effectId > 0 &&
            (vision.effectConf >= 0.65f || (!vSafeForEffect && vision.effectConf >= 0.55f))
        ) {
            val st = if (vision.strengthName.isNotBlank()) "${vision.strengthName}" else ""
            "画面后期：${st}${vision.effectName}"
        } else null
        val aEffectNote = if (hasA && isAudioWaveformV3 && audio!!.effectId > 0 &&
            (audio.effectConf >= 0.65f || (!aSafeForEffect && audio.effectConf >= 0.55f))
        ) {
            val st = if (audio.strengthName.isNotBlank()) "${audio.strengthName}" else ""
            "声音后期：${st}${audio.effectName}"
        } else null
        val fraudLabel = if (text?.riskFlagged == true) text.fraudTypeName else null

        if (!hasV && !hasA) {
            val tips = buildSceneTips(text)
            val level = if (text?.riskFlagged == true) VerdictLevel.MEDIUM else VerdictLevel.INSUFFICIENT
            val headline = if (text?.riskFlagged == true) {
                "警惕：检测到【${text.fraudTypeName}】高危话术！"
            } else {
                "音画证据不足，暂时无法判断"
            }
            val advice = if (text?.riskFlagged == true) {
                "虽然未采集到音画，但文案命中「${text.fraudTypeName}」高风险特征（风险分 ${(text.riskProb * 100).toInt()}%），切勿轻信、转账或私加微信，务必先与家人核实！"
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
                visionEffectNote = null, audioEffectNote = null,
                textRiskFlagged = text?.riskFlagged == true, textFraudTypeName = fraudLabel,
                textRiskProb = text?.riskProb, isV3Isolated = useV3Isolated,
                visionRawLogit = null, audioRawLogit = null,
                visionTemp = calibration.T_vs, audioTemp = calibration.T_as,
            )
        }

        val pvS: Float?
        val paS: Float?
        val pvG: Float?
        val paG: Float?
        val pJ: Float?

        if (useV3Isolated) {
            pvS = if (hasV) sigmoid(vision!!.logitV / calibration.T_vs) else null
            paS = if (hasA) sigmoid(audio!!.logitA / calibration.T_as) else null
            // v3 架构级无 f_t 隔离：音画概率直接来自独立校准分支，绝不受文本干扰
            pvG = pvS
            paG = paS
            pJ = if (pvS != null && paS != null) 1f - (1f - pvS) * (1f - paS) else (pvS ?: paS)
        } else {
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
            pvS = if (hasV) sigmoid(lvIn[0] / calibration.T_vs) else null
            paS = if (hasA) sigmoid(laIn[0] / calibration.T_as) else null
            pvG = if (hasV) sigmoid(refLv / calibration.T_vg) else null
            paG = if (hasA) sigmoid(refLa / calibration.T_ag) else null
            pJ = if (hasV && hasA) sigmoid(jLogit / calibration.T_j) else null
        }

        val thV = calibration.th_m3_v
        val thA = calibration.th_m3_a
        val thVW = calibration.th_m3_v_watch
        val thAW = calibration.th_m3_a_watch

        // v3.6.1 Motion-Decoupled Temporal-Diff v3.5 保守复核门控：
        // 禁止时序头单次误报一票否决极度确信的实拍画面（pvSingle < 0.15 时仅允许温和观察，绝不强拉红灯）！
        val vtProb = if (hasV && vision!!.temporalAvailable) vision.temporalProb else null
        val vtFrames = if (hasV && vision!!.temporalAvailable) vision.temporalFrameCount else 0
        val singleNotStronglyReal = pvS == null || pvS >= 0.15f
        val vtAlert = vtProb != null && vtProb >= calibration.th_vt_alert && singleNotStronglyReal
        val vtWatch = vtProb != null && !vtAlert && vtProb >= calibration.th_vt_watch

        val effectivePvG = if (pvG != null && vtProb != null && vtAlert) {
            max(pvG, vtProb)
        } else if (pvG != null && vtProb != null && vtWatch) {
            max(pvG, min(thV - 0.03f, max(thVW, 0.5f * (pvG + vtProb))))
        } else {
            pvG
        }

        val vAlert = (pvG != null && pvG >= thV) || vtAlert
        val aAlert = paG != null && paG >= thA
        val vWarn = !vAlert && ((pvG != null && pvG >= thVW) || vtWatch)
        val aWarn = paG != null && paG >= thAW && paG < thA

        val m1Avg = if (pvS != null && paS != null) 0.5f * (pvS + paS) else null
        val m1Alert = m1Avg != null && m1Avg >= calibration.th_m1_avg
        val m2Alert = (pvS != null && pvS >= calibration.th_m2_v) || (paS != null && paS >= calibration.th_m2_a) || vtAlert

        val effectSummary = listOfNotNull(vEffectNote, aEffectNote).joinToString(" · ")
        val level: VerdictLevel
        var headline: String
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
                val onlyTemporalTriggered = (pvG == null || pvG < thV) && vtAlert
                headline = if (onlyTemporalTriggered) {
                    "警惕：跨帧运动时序检出高度疑似 AI 生成视频！"
                } else {
                    "警惕：画面高度疑似 AI 生成或换脸！"
                }
                advice = if (onlyTemporalTriggered) {
                    "单帧画质虽逼真，但跨 $vtFrames 帧运动差分复核检出显著 AI 文生视频伪影（时序风险 ${(vtProb!! * 100).toInt()}%，常见于新一代 Sora/可灵类生成视频），请务必核实官方来源。"
                } else {
                    "视频画面检出明显 AI 生成或换脸痕迹，即使声音听起来像真人，也请核实发布者官方身份。"
                }
            }
            vWarn || aWarn -> {
                level = VerdictLevel.MEDIUM
                headline = if (vtWatch && (pvG == null || pvG < thVW) && !aWarn) {
                    "跨帧运动略存疑，建议谨慎核实"
                } else {
                    "发现轻度 AI 合成特征，建议谨慎核实"
                }
                advice = if (vtWatch && (pvG == null || pvG < thVW) && !aWarn) {
                    "单帧画面正常，但连续 $vtFrames 帧时序运动检出轻度闪烁/漂移线索（时序复核 ${(vtProb!! * 100).toInt()}%），尚未达高危红线，涉及关键事实请多方核实。"
                } else if (effectSummary.isNotBlank()) {
                    "检测到一定程度的异常与后期痕迹（$effectSummary），尚未达到高危 AI 伪造红线；如涉及花钱或用药，请先和家人商量。"
                } else {
                    "检出一定程度的合成、重度美颜或变声痕迹（未达高危红线），如涉及花钱、领福利或用药建议，请先和家人商量。"
                }
            }
            else -> {
                level = VerdictLevel.LOW
                headline = if (effectSummary.isNotBlank()) "未见 AI 伪造（仅检测到正常后期）" else "未见明显 AI 合成痕迹"
                advice = if (effectSummary.isNotBlank()) {
                    "已识别为正常真人后期修饰（$effectSummary），未见 AI 换脸或克隆特征。涉及转账与保健品仍须谨慎。"
                } else {
                    "音画特征整体符合常规实拍。但请注意：真人出镜同样可能存在夸大宣传，涉及转账与保健品仍须谨慎。"
                }
            }
        }

        // 严格物理隔离：话术风险独立提醒，绝不篡改音画 AI 真伪等级与分数
        if (text != null && text.riskFlagged) {
            val fTag = if (text.fraudTypeName.isNotBlank() && text.fraudTypeName != "正常安全") text.fraudTypeName else text.sceneName
            advice += "\n【独立话术预警】命中「$fTag」（风险分 ${(text.riskProb * 100).toInt()}%）：切勿私加微信、透露验证码或轻信神效包治，请务必先找家人核实！"
        }

        // 若为离线多帧视频检测，自动构建片段级时间轴账本，精准标注混剪 AI 片段占比与起止时间
        val offlineSplice = buildOfflineSpliceSummary(vision, audio, thV, thA, thVW, thAW)
        if (offlineSplice != null && offlineSplice.hasMixedSplice) {
            if (level == VerdictLevel.HIGH) {
                headline = "警惕：检测到局部 AI 混剪片段！"
                advice = "${offlineSplice.spliceNote}。整条视频虽包含实拍画面，但夹带了高危 AI 合成片段，切勿将拼接内容当作真实记录！\n$advice"
            } else if (level == VerdictLevel.MEDIUM) {
                advice = "${offlineSplice.spliceNote}。\n$advice"
            }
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
            visionProbGated = effectivePvG,
            audioProbGated = paG,
            jointProb = if (effectivePvG != null && paG != null) 1f - (1f - effectivePvG) * (1f - paG) else (effectivePvG ?: paG ?: pJ),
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
            visionEffectNote = vEffectNote,
            audioEffectNote = aEffectNote,
            textRiskFlagged = text?.riskFlagged == true,
            textFraudTypeName = fraudLabel,
            textRiskProb = text?.riskProb,
            isV3Isolated = useV3Isolated,
            visionRawLogit = if (hasV) vision!!.logitV else null,
            audioRawLogit = if (hasA) audio!!.logitA else null,
            visionTemp = calibration.T_vs,
            audioTemp = calibration.T_as,
            spliceSummary = offlineSplice,
            temporalProb = vtProb,
            temporalAlert = vtAlert,
            temporalWatch = vtWatch,
            temporalFrameCount = vtFrames,
            audioFrameRiskMap = if (hasA) audio!!.frameRiskMap else null,
        )
    }

    private fun buildOfflineSpliceSummary(
        vision: VisionResult?,
        audio: AudioResult?,
        thV: Float,
        thA: Float,
        thVW: Float,
        thAW: Float,
    ): SpliceLedgerSummary? {
        val frames = vision?.frames.orEmpty()
        if (frames.size < 3) return null
        val timeline = mutableListOf<TimelineSegmentSample>()
        var aiFrames = 0
        var safeFrames = 0
        var aiSegments = 0
        var inAi = false
        var peakV = 0f
        var firstAiSec: Float? = null
        var lastAiSec: Float? = null

        frames.forEachIndexed { idx, f ->
            val p = f.probSingle
            if (p > peakV) peakV = p
            val lv = when {
                p >= thV -> VerdictLevel.HIGH
                p >= thVW -> VerdictLevel.MEDIUM
                else -> VerdictLevel.LOW
            }
            if (lv == VerdictLevel.HIGH) {
                aiFrames++
                if (firstAiSec == null) firstAiSec = f.timeSec
                lastAiSec = f.timeSec
                if (!inAi) {
                    inAi = true
                    aiSegments++
                }
            } else if (lv == VerdictLevel.LOW) {
                safeFrames++
                inAi = false
            }
            timeline.add(
                TimelineSegmentSample(
                    shotId = idx + 1,
                    visionProb = p,
                    audioProb = audio?.probSingle?.takeIf { audio.available },
                    level = lv,
                    isShotCut = false,
                ),
            )
        }

        val peakA = if (audio?.available == true) audio.windows.maxOfOrNull { it.probSingle } ?: audio.probSingle else 0f
        val hasMixed = aiSegments >= 1 && safeFrames >= 1
        val ratioPct = ((aiFrames * 100f) / frames.size).toInt().coerceIn(1, 100)
        val peakPct = (max(peakV, peakA) * 100f).toInt().coerceIn(0, 99)
        val rangeStr = if (firstAiSec != null && lastAiSec != null && lastAiSec!! > 0f) {
            "（约 ${firstAiSec!!.toInt()}s–${max(firstAiSec!!.toInt() + 1, lastAiSec!!.toInt())}s）"
        } else {
            ""
        }
        val note = when {
            hasMixed -> "检测到 ${aiSegments} 段 AI 混剪片段$rangeStr（占比 ${ratioPct}% · 峰值 ${peakPct}%）"
            aiSegments >= 1 -> "全片持续检出 AI 特征（峰值 ${peakPct}%）"
            else -> ""
        }
        return SpliceLedgerSummary(
            totalShots = frames.size,
            currentShotId = frames.size,
            shotCutJustHappened = false,
            aiSegmentCount = aiSegments,
            aiFrameCount = aiFrames,
            totalFrameCount = frames.size,
            peakVisionProb = peakV,
            peakAudioProb = peakA,
            hasMixedSplice = hasMixed,
            currentShotIsSafe = timeline.lastOrNull()?.level == VerdictLevel.LOW,
            spliceNote = note,
            timeline = timeline,
        )
    }

    private fun buildSceneTips(text: TextResult?): List<String> {
        val tips = mutableListOf<String>()
        if (text?.riskFlagged == true) {
            when (text.fraudTypeId) {
                1 -> tips.add("【防冒充公检法/客服】国家机关与正规客服绝不会要求转账至“安全账户”或索要短信验证码！")
                2 -> tips.add("【防理财荐股】凡承诺“稳赚不赔”“内部消息”“高息返利”或要求下载陌生理财 App，一律是诈骗！")
                3 -> tips.add("【防情感诱导】网络陌生人嘘寒问暖后一旦提到借钱、投资或代收款，请立即联系子女核实！")
                4 -> tips.add("【防刷单/虚假购物】切勿参与垫资刷单返利，网购下单请走正规平台售后保障，勿私下转账！")
                5 -> tips.add("【防神医神药】切勿轻信“根治”“秘方”“七天停降压药”，任何停药或买药决定必须咨询三甲医院医生！")
                6 -> tips.add("【防黑产引流】切勿扫描陌生二维码、添加私域微信号或点击不明“领补贴/中奖”链接！")
                else -> tips.add("文案中出现明显诱导或紧迫话术，切忌仓促点击陌生链接、转账或填写验证码。")
            }
        }
        val reliableScene = if (text != null && text.charLen >= 15 && text.sceneConf >= 0.65f) {
            text.sceneName
        } else {
            null
        }
        when (reliableScene) {
            "新闻/反诈", "新闻资讯" -> tips.add("转发前请先核对原发布权威媒体名称与发布日期。")
            "带货/商品", "带货消费" -> tips.add("下单前核对商家资质、退换货保障与商品真实评价，勿轻信限时秒杀。")
            "医疗/养生", "医疗健康" -> tips.add("健康科普仅供参考，切勿用网红偏方替代正规医院处方药。")
            "金融/社保", "金融财经" -> tips.add("涉及养老金、社保补贴或银行卡业务，请拨打官方热线或去线下网点办理。")
            else -> if (tips.isEmpty()) tips.add("重要或涉及钱财、健康的内容，建议先截图发给家人或通过官方渠道核实。")
        }
        return tips
    }

    @Synchronized
    fun closeSessions() {
        runCatching { sessV?.close() }
        runCatching { sessVT?.close() }
        runCatching { sessA?.close() }
        runCatching { sessT?.close() }
        runCatching { sessF?.close() }
        sessV = null; sessVT = null; sessA = null; sessT = null; sessF = null
    }
}
