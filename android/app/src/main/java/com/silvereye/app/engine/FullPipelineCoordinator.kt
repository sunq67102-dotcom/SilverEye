package com.silvereye.app.engine

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.BatteryManager
import android.os.Debug
import com.google.gson.GsonBuilder
import com.silvereye.app.config.AppSettingsRepository
import com.silvereye.app.config.ComputeMode
import com.silvereye.app.config.PerformanceTier
import com.silvereye.app.model.AsrResult
import com.silvereye.app.model.FullDetectionReport
import com.silvereye.app.model.FusionVerdict
import com.silvereye.app.model.MediaElementBox
import com.silvereye.app.model.OcrResult
import com.silvereye.app.model.PerfTelemetry
import com.silvereye.app.model.ScreenKeywordHighlight
import com.silvereye.app.model.ScreenTextBox
import com.silvereye.app.model.VerdictLevel
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.File
import java.util.UUID
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

/**
 * 银龄慧眼 Android 全链路协调引擎：
 * 统一编排：媒体解码 -> SilverEye 视觉双视角 -> PP-OCRv4 屏幕文字 -> VAD 筛人声 ->
 * SilverEye 声学抗压缩 -> Paraformer-zh-small ASR -> 物理隔离文本与场景 -> 质量门控融合，
 * 并记录 6 阶段精确毫秒耗时、实时 PSS 内存与电池温度供开发者模式基准评测与 JSON 导出。
 */
class FullPipelineCoordinator(
    private val context: Context,
    private val settingsRepo: AppSettingsRepository,
) {
    val ortEngine = SilverEyeOrtEngine(context)
    val ocrEngine = PaddleOcrEngine(context, ortEngine)
    val asrEngine = ParaformerAsrEngine(context, ortEngine)
    val vadEngine = SileroVadEngine(context, ortEngine)
    val cloudClient = CloudInferenceClient()

    private val cloudSessionId = "android_" + UUID.randomUUID().toString().take(8)
    private val pendingCloudReset = AtomicBoolean(false)
    private var cloudLiveFrameSeq = 0L

    private val inferMutex = Mutex()
    private val _history = MutableStateFlow<List<FullDetectionReport>>(emptyList())
    val history: StateFlow<List<FullDetectionReport>> = _history.asStateFlow()

    private val _isWarm = MutableStateFlow(false)
    val isWarm: StateFlow<Boolean> = _isWarm.asStateFlow()

    // 跨应用实时模式：快慢双通道解耦状态（慢通道 OCR / ASR 在后台独立协程并发，绝不阻塞主鉴伪帧）
    private val auxScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private val ocrBusy = AtomicBoolean(false)
    private val asrBusy = AtomicBoolean(false)
    private val lastOcrTimeMs = AtomicLong(0L)
    private val lastAsrTimeMs = AtomicLong(0L)
    private val liveEpoch = AtomicLong(0L)
    @Volatile private var lastOcrFrameSig: FloatArray? = null
    @Volatile private var lastShotSig: FloatArray? = null
    @Volatile private var cachedOcrResult: OcrResult = OcrResult(false, emptyList(), "", 0, 0L, "后台异步 OCR 就绪")
    @Volatile private var cachedAsrResult: AsrResult = AsrResult(false, "", 0f, 0L, "后台异步 ASR 就绪")
    private val rollingSubtitleLock = Any()
    private val rollingSubtitleSegments = ArrayDeque<String>()
    @Volatile private var rollingSubtitleText: String = ""

    private val liveSmoother = LiveTemporalSmoother()
    val elementTracker = RealTimeElementTracker(alertMinProb = 0.50f)

    // v3.6 同镜头 4~8 帧视频时序特征环形队列（遇镜头硬切或切视频自动清空，防跨镜头污染）
    private val liveTemporalQueue = ArrayDeque<FloatArray>(8)
    private var prevTemporalPixelFrame: VisionQuality.TemporalPixelFrame? = null
    private var temporalHighStreak = 0

    /** 切换页面或切全屏视频时清空慢通道缓存、滚动字幕、时序防抖、视频时序队列与实时追踪框，防止旧内容残留串台。 */
    fun resetLiveContext() {
        liveEpoch.incrementAndGet()
        liveSmoother.reset()
        elementTracker.resetAll()
        liveTemporalQueue.clear()
        prevTemporalPixelFrame = null
        temporalHighStreak = 0
        lastOcrFrameSig = null
        lastShotSig = null
        lastOcrTimeMs.set(0L)
        lastAsrTimeMs.set(0L)
        cachedOcrResult = OcrResult(false, emptyList(), "", 0, 0L, "切视频已重置 OCR")
        cachedAsrResult = AsrResult(false, "", 0f, 0L, "切视频已重置 ASR")
        synchronized(rollingSubtitleLock) {
            rollingSubtitleSegments.clear()
            rollingSubtitleText = ""
        }
        cloudLiveFrameSeq = 0L
        // 切视频不发额外阻塞 /v1/reset 往返，改为打原子标记随下一帧 /v1/analyze 顺路重置，消灭多余 RTT 与并发竞态！
        pendingCloudReset.set(true)
    }

    /** 主动探测并预热云端 Modal GPU 推理容器（供设置页一键测速按钮调用）。 */
    suspend fun testCloudHealth(): CloudInferenceClient.CloudHealthResult = withContext(Dispatchers.IO) {
        val st = settingsRepo.state.value
        cloudClient.pingHealth(st.cloudEndpointUrl, st.cloudApiToken)
    }

    private fun readDevicePssAndTemp(): Pair<Float, Float> {
        val memInfo = Debug.MemoryInfo()
        Debug.getMemoryInfo(memInfo)
        val pssMb = memInfo.totalPss / 1024f
        val batIntent = context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val tempC = (batIntent?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 300) ?: 300) / 10f
        return pssMb to tempC
    }

    private fun buildCloudErrorReport(mediaType: String, sourceLabel: String, errMsg: String, elapsedMs: Long): FullDetectionReport {
        val (pssMb, tempC) = readDevicePssAndTemp()
        return FullDetectionReport(
            id = UUID.randomUUID().toString().take(8),
            timestampMs = System.currentTimeMillis(),
            sourceLabel = sourceLabel,
            mediaType = mediaType,
            verdict = FusionVerdict(
                level = VerdictLevel.INSUFFICIENT,
                headline = "云端 GPU 连接中或暂不可达",
                elderAdvice = "当前已启用「云端 Modal GPU 模式」（本地零推理），但请求云端失败：$errMsg。请检查网络，或在设置中开启「断网自动回退本地」/切回本地全离线模式。",
                verifyTips = listOf("可随时在设置页切换回「本地全离线模式」继续无网守护。"),
                hasVision = false, hasAudio = false,
                visionProbSingle = null, audioProbSingle = null, visionProbGated = null, audioProbGated = null, jointProb = null,
                visionThreshold = 0.913f, audioThreshold = 0.72f, visionWatchThreshold = 0.76f, audioWatchThreshold = 0.52f,
                m1SimpleAvg = null, m1Alert = false, m2SplitAlert = false, m3GatedAlert = false, visionAlert = false, audioAlert = false,
                isV3Isolated = true,
            ),
            vision = null, audio = null, ocr = null, asr = null, text = null,
            telemetry = PerfTelemetry(
                totalMs = elapsedMs, decodeMs = elapsedMs, visionMs = 0L, audioMs = 0L,
                ocrMs = 0L, asrMs = 0L, textMs = 0L, fusionMs = 0L,
                pssMemoryMb = pssMb, batteryTempC = tempC,
                activeTierName = "云端 GPU 极速",
                activeBackendLabel = "Modal Cloud 连接异常",
                qnnDriverDetected = false,
                modelVersion = "SilentLens v3.7 Cloud",
            ),
        )
    }

    /** 将最新离线 ASR 片段做后缀重叠去重并拼接为连续可读的滚动字幕流（静鉴听觉代偿专用）。 */
    private fun appendRollingSubtitle(chunk: String): String {
        val clean = chunk.trim()
        if (clean.length < 2) return rollingSubtitleText
        synchronized(rollingSubtitleLock) {
            val last = rollingSubtitleSegments.lastOrNull()
            if (last != null) {
                if (last == clean || last.endsWith(clean)) {
                    return rollingSubtitleText
                }
                if (clean.contains(last)) {
                    rollingSubtitleSegments.removeLast()
                    rollingSubtitleSegments.addLast(clean)
                } else {
                    // 寻找首尾重叠字数（1..12 字）避免重复拼接
                    val maxOv = minOf(12, last.length, clean.length)
                    var overlap = 0
                    for (len in maxOv downTo 2) {
                        if (last.endsWith(clean.substring(0, len))) {
                            overlap = len
                            break
                        }
                    }
                    val appended = if (overlap > 0) clean.substring(overlap) else clean
                    if (appended.isNotBlank()) {
                        rollingSubtitleSegments.addLast(if (overlap > 0) appended else "，$appended")
                    }
                }
            } else {
                rollingSubtitleSegments.addLast(clean)
            }
            while (rollingSubtitleSegments.size > 4) {
                rollingSubtitleSegments.removeFirst()
            }
            val joined = rollingSubtitleSegments.joinToString("").trimStart('，', ' ')
            rollingSubtitleText = if (joined.length > 96) "…${joined.takeLast(95)}" else joined
            return rollingSubtitleText
        }
    }

    suspend fun warmupModels() = withContext(Dispatchers.Default) {
        val st = settingsRepo.state.value
        if (st.computeMode == ComputeMode.CLOUD_MODAL) {
            // 云端模式下完全跳过本地 ONNX 加载，静默预热 Modal Serverless GPU 容器即可
            _isWarm.value = true
            auxScope.launch(Dispatchers.IO) {
                runCatching { cloudClient.pingHealth(st.cloudEndpointUrl, st.cloudApiToken) }
            }
            return@withContext
        }
        inferMutex.withLock {
            val cur = settingsRepo.state.value
            val t = cur.effectiveTier.ortThreads
            ortEngine.ensureLoaded(t, cur.backend)
            vadEngine.ensureLoaded(t, cur.backend)
            ocrEngine.ensureLoaded(t, cur.backend)
            asrEngine.ensureLoaded(t, cur.backend)
            _isWarm.value = true
        }
    }

    private fun ensureAllLoadedLocked() {
        val st = settingsRepo.state.value
        val t = st.effectiveTier.ortThreads
        ortEngine.ensureLoaded(t, st.backend)
        vadEngine.ensureLoaded(t, st.backend)
        ocrEngine.ensureLoaded(t, st.backend)
        asrEngine.ensureLoaded(t, st.backend)
        _isWarm.value = true
    }

    /** 本地 MP4/MOV/MKV 视频全链路检测（自动按设置走本地全离线或 Modal 云端 L4 GPU）。 */
    suspend fun analyzeVideoUri(uri: Uri, manualText: String = "", sourceLabel: String = "本地短视频"): FullDetectionReport =
        withContext(Dispatchers.Default) {
            inferMutex.withLock {
                val tStart = System.currentTimeMillis()
                val st = settingsRepo.state.value
                val tier = st.effectiveTier

                val tDec0 = System.currentTimeMillis()
                val (extractedFrames, _) = MediaDecoder.extractVideoFrames(context, uri, maxFrames = maxOf(8, tier.maxVideoFrames))
                val decodedAudio = MediaDecoder.decodeAudioTo16kPcm(context, uri, maxSec = 22f)
                val decodeMs = System.currentTimeMillis() - tDec0

                if (st.computeMode == ComputeMode.CLOUD_MODAL) {
                    val visPairs = extractedFrames.map { Pair(it.timeSec, it.bitmap) }
                    val (pssMb, tempC) = readDevicePssAndTemp()
                    val cloudRes = runCatching {
                        withContext(Dispatchers.IO) {
                            cloudClient.analyze(
                                endpointUrl = st.cloudEndpointUrl,
                                token = st.cloudApiToken,
                                sessionId = cloudSessionId,
                                mediaType = "video",
                                sourceLabel = sourceLabel,
                                frames = visPairs,
                                pcm16k = decodedAudio?.pcm16k,
                                maxAudioSec = 9.0f,
                                manualText = manualText,
                                runOcr = true,
                                runAsr = true,
                                pssMb = pssMb,
                                batteryTempC = tempC,
                                keepThumbs = true,
                                readTimeoutMs = 60_000,
                            ).report
                        }
                    }
                    if (cloudRes.isSuccess) {
                        extractedFrames.forEach { it.bitmap.recycle() }
                        val rep = cloudRes.getOrThrow()
                        recordHistory(rep)
                        return@withLock rep
                    }
                    if (!st.cloudFallbackToLocal) {
                        extractedFrames.forEach { it.bitmap.recycle() }
                        return@withLock buildCloudErrorReport("video", sourceLabel, cloudRes.exceptionOrNull()?.message ?: "未知错误", System.currentTimeMillis() - tStart)
                    }
                }

                ensureAllLoadedLocked()

                // 1. 视觉推理
                val tVis0 = System.currentTimeMillis()
                val visPairs = extractedFrames.map { Pair(it.timeSec, it.bitmap) }
                val visRes = ortEngine.inferVisionFrames(visPairs, tier.dualViewMode, keepThumbs = true)
                val visionMs = System.currentTimeMillis() - tVis0

                // 2. PP-OCRv4 屏幕字幕/标题提取
                val tOcr0 = System.currentTimeMillis()
                val ocrFrames = if (tier == PerformanceTier.ECO) 1 else 2
                val ocrRes = ocrEngine.recognizeFramesDeduplicated(extractedFrames.map { it.bitmap }, maxFramesToOcr = ocrFrames)
                val ocrMs = System.currentTimeMillis() - tOcr0
                extractedFrames.forEach { it.bitmap.recycle() }

                // 3. VAD + SilverEye 声学推理
                val tAud0 = System.currentTimeMillis()
                val prepAudio = if (decodedAudio != null) {
                    val dspPrep = SignalDsp.prepareAudioForSilverEye(
                        decodedAudio.pcm16k,
                        maxWindows = tier.maxAudioWindows,
                        computeMelSpecs = !ortEngine.isAudioWaveformV3,
                    )
                    vadEngine.filterPreparedAudio(
                        dspPrep,
                        maxWindows = tier.maxAudioWindows,
                        computeMelSpecs = !ortEngine.isAudioWaveformV3,
                    )
                } else {
                    SignalDsp.VadPreparedAudio(hasVoice = false, reason = "视频无音轨，声学与 ASR 真跳过")
                }
                val audRes = ortEngine.inferAudioPrepared(prepAudio)
                val audioMs = System.currentTimeMillis() - tAud0

                // 4. Paraformer-zh-small 离线中文口播转写（静鉴开启常开字幕时，只要有人声即优先转写，保证静音观看也有完整字幕）
                val tAsr0 = System.currentTimeMillis()
                val alwaysSub = settingsRepo.state.value.alwaysOnSubtitles
                val shouldRunAsr = prepAudio.hasVoice && (alwaysSub || when (tier.asrStrategy) {
                    PerformanceTier.AsrTriggerStrategy.ALWAYS_ON_VOICE -> true
                    PerformanceTier.AsrTriggerStrategy.VOICE_SUMMARY -> prepAudio.speechDurSec >= 1.0f
                    PerformanceTier.AsrTriggerStrategy.ON_DEMAND_ONLY ->
                        (audRes.probSingle >= 0.40f) || ocrRes.mergedText.length < 10
                })
                val asrRes = if (shouldRunAsr) {
                    asrEngine.transcribe(prepAudio.trimmedPcm, maxSeconds = maxOf(tier.asrMaxSeconds, 6.0f))
                } else {
                    AsrResult(false, "", prepAudio.speechDurSec, 0L, if (!prepAudio.hasVoice) "无有效人声跳过 ASR" else "省电档按需跳过 ASR")
                }
                val asrMs = System.currentTimeMillis() - tAsr0

                // 5. 物理隔离文本与场景分析
                val tTxt0 = System.currentTimeMillis()
                val txtRes = ortEngine.inferText(ocrRes.mergedText, asrRes.transcript, "", manualText)
                val textMs = System.currentTimeMillis() - tTxt0

                // 6. 质量门控融合与适老分级建议
                val tFus0 = System.currentTimeMillis()
                val verdict = ortEngine.fuseAndAdvise(visRes, audRes, txtRes).copy(
                    rollingSubtitle = asrRes.transcript.trim(),
                )
                val fusionMs = System.currentTimeMillis() - tFus0

                val report = FullDetectionReport(
                    id = UUID.randomUUID().toString().take(8),
                    timestampMs = System.currentTimeMillis(),
                    sourceLabel = sourceLabel,
                    mediaType = "video",
                    verdict = verdict,
                    vision = visRes,
                    audio = audRes,
                    ocr = ocrRes,
                    asr = asrRes,
                    text = txtRes,
                    telemetry = buildTelemetry(
                        totalMs = System.currentTimeMillis() - tStart,
                        decodeMs = decodeMs, visionMs = visionMs, audioMs = audioMs,
                        ocrMs = ocrMs, asrMs = asrMs, textMs = textMs, fusionMs = fusionMs,
                    ),
                )
                recordHistory(report)
                report
            }
        }

    /** 本地图片全链路检测（支持本地全离线 / Modal 云端 GPU 双模）。 */
    suspend fun analyzeImageUri(uri: Uri, manualText: String = "", sourceLabel: String = "本地图片"): FullDetectionReport =
        withContext(Dispatchers.Default) {
            inferMutex.withLock {
                val tStart = System.currentTimeMillis()
                val st = settingsRepo.state.value
                val tier = st.effectiveTier

                val tDec0 = System.currentTimeMillis()
                val bmp = context.contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it) }
                    ?: error("无法解码图片")
                val decodeMs = System.currentTimeMillis() - tDec0

                if (st.computeMode == ComputeMode.CLOUD_MODAL) {
                    val (pssMb, tempC) = readDevicePssAndTemp()
                    val cloudRes = runCatching {
                        withContext(Dispatchers.IO) {
                            cloudClient.analyze(
                                endpointUrl = st.cloudEndpointUrl,
                                token = st.cloudApiToken,
                                sessionId = cloudSessionId,
                                mediaType = "image",
                                sourceLabel = sourceLabel,
                                frames = listOf(0f to bmp),
                                manualText = manualText,
                                runOcr = true,
                                runAsr = false,
                                pssMb = pssMb,
                                batteryTempC = tempC,
                                keepThumbs = true,
                                readTimeoutMs = 45_000,
                            ).report
                        }
                    }
                    if (cloudRes.isSuccess) {
                        bmp.recycle()
                        val rep = cloudRes.getOrThrow()
                        recordHistory(rep)
                        return@withLock rep
                    }
                    if (!st.cloudFallbackToLocal) {
                        bmp.recycle()
                        return@withLock buildCloudErrorReport("image", sourceLabel, cloudRes.exceptionOrNull()?.message ?: "未知错误", System.currentTimeMillis() - tStart)
                    }
                }

                ensureAllLoadedLocked()

                val tVis0 = System.currentTimeMillis()
                val visRes = ortEngine.inferVisionFrames(listOf(Pair(0f, bmp)), tier.dualViewMode, keepThumbs = true)
                val visionMs = System.currentTimeMillis() - tVis0

                val tOcr0 = System.currentTimeMillis()
                val ocrRes = ocrEngine.recognizeBitmap(bmp, maxBoxes = 10)
                val ocrMs = System.currentTimeMillis() - tOcr0
                bmp.recycle()

                val tTxt0 = System.currentTimeMillis()
                val txtRes = ortEngine.inferText(ocrRes.mergedText, "", "", manualText)
                val textMs = System.currentTimeMillis() - tTxt0

                val tFus0 = System.currentTimeMillis()
                val verdict = ortEngine.fuseAndAdvise(visRes, null, txtRes)
                val fusionMs = System.currentTimeMillis() - tFus0

                val report = FullDetectionReport(
                    id = UUID.randomUUID().toString().take(8),
                    timestampMs = System.currentTimeMillis(),
                    sourceLabel = sourceLabel,
                    mediaType = "image",
                    verdict = verdict,
                    vision = visRes,
                    audio = null,
                    ocr = ocrRes,
                    asr = null,
                    text = txtRes,
                    telemetry = buildTelemetry(
                        totalMs = System.currentTimeMillis() - tStart,
                        decodeMs = decodeMs, visionMs = visionMs, audioMs = 0L,
                        ocrMs = ocrMs, asrMs = 0L, textMs = textMs, fusionMs = fusionMs,
                    ),
                )
                recordHistory(report)
                report
            }
        }

    /** 本地音频全链路检测（支持本地全离线 / Modal 云端 GPU 双模）。 */
    suspend fun analyzeAudioUri(uri: Uri, manualText: String = "", sourceLabel: String = "本地音频"): FullDetectionReport =
        withContext(Dispatchers.Default) {
            inferMutex.withLock {
                val tStart = System.currentTimeMillis()
                val st = settingsRepo.state.value
                val tier = st.effectiveTier

                val tDec0 = System.currentTimeMillis()
                val decoded = MediaDecoder.decodeAudioTo16kPcm(context, uri, maxSec = 25f)
                val decodeMs = System.currentTimeMillis() - tDec0

                if (st.computeMode == ComputeMode.CLOUD_MODAL) {
                    val (pssMb, tempC) = readDevicePssAndTemp()
                    val cloudRes = runCatching {
                        withContext(Dispatchers.IO) {
                            cloudClient.analyze(
                                endpointUrl = st.cloudEndpointUrl,
                                token = st.cloudApiToken,
                                sessionId = cloudSessionId,
                                mediaType = "audio",
                                sourceLabel = sourceLabel,
                                pcm16k = decoded?.pcm16k,
                                maxAudioSec = 9.0f,
                                manualText = manualText,
                                runOcr = false,
                                runAsr = true,
                                pssMb = pssMb,
                                batteryTempC = tempC,
                                readTimeoutMs = 45_000,
                            ).report
                        }
                    }
                    if (cloudRes.isSuccess) {
                        val rep = cloudRes.getOrThrow()
                        recordHistory(rep)
                        return@withLock rep
                    }
                    if (!st.cloudFallbackToLocal) {
                        return@withLock buildCloudErrorReport("audio", sourceLabel, cloudRes.exceptionOrNull()?.message ?: "未知错误", System.currentTimeMillis() - tStart)
                    }
                }

                ensureAllLoadedLocked()

                val tAud0 = System.currentTimeMillis()
                val prep = if (decoded != null) {
                    val dspPrep = SignalDsp.prepareAudioForSilverEye(
                        decoded.pcm16k,
                        maxWindows = tier.maxAudioWindows,
                        computeMelSpecs = !ortEngine.isAudioWaveformV3,
                    )
                    vadEngine.filterPreparedAudio(
                        dspPrep,
                        maxWindows = tier.maxAudioWindows,
                        computeMelSpecs = !ortEngine.isAudioWaveformV3,
                    )
                } else {
                    SignalDsp.VadPreparedAudio(hasVoice = false, reason = "音频解码失败")
                }
                val audRes = ortEngine.inferAudioPrepared(prep)
                val audioMs = System.currentTimeMillis() - tAud0

                val tAsr0 = System.currentTimeMillis()
                val asrRes = if (prep.hasVoice) {
                    asrEngine.transcribe(prep.trimmedPcm, maxSeconds = tier.asrMaxSeconds)
                } else {
                    AsrResult(false, "", prep.speechDurSec, 0L, "无有效人声跳过 ASR")
                }
                val asrMs = System.currentTimeMillis() - tAsr0

                val tTxt0 = System.currentTimeMillis()
                val txtRes = ortEngine.inferText("", asrRes.transcript, "", manualText)
                val textMs = System.currentTimeMillis() - tTxt0

                val tFus0 = System.currentTimeMillis()
                val verdict = ortEngine.fuseAndAdvise(null, audRes, txtRes)
                val fusionMs = System.currentTimeMillis() - tFus0

                val report = FullDetectionReport(
                    id = UUID.randomUUID().toString().take(8),
                    timestampMs = System.currentTimeMillis(),
                    sourceLabel = sourceLabel,
                    mediaType = "audio",
                    verdict = verdict,
                    vision = null,
                    audio = audRes,
                    ocr = null,
                    asr = asrRes,
                    text = txtRes,
                    telemetry = buildTelemetry(
                        totalMs = System.currentTimeMillis() - tStart,
                        decodeMs = decodeMs, visionMs = 0L, audioMs = audioMs,
                        ocrMs = 0L, asrMs = asrMs, textMs = textMs, fusionMs = fusionMs,
                    ),
                )
                recordHistory(report)
                report
            }
        }

    /** 纯文案/字幕/话术物理隔离检测（支持本地全离线 / Modal 云端 GPU 双模）。 */
    suspend fun analyzeTextOnly(manualText: String): FullDetectionReport =
        withContext(Dispatchers.Default) {
            inferMutex.withLock {
                val tStart = System.currentTimeMillis()
                val st = settingsRepo.state.value
                if (st.computeMode == ComputeMode.CLOUD_MODAL) {
                    val (pssMb, tempC) = readDevicePssAndTemp()
                    val cloudRes = runCatching {
                        withContext(Dispatchers.IO) {
                            cloudClient.analyze(
                                endpointUrl = st.cloudEndpointUrl,
                                token = st.cloudApiToken,
                                sessionId = cloudSessionId,
                                mediaType = "text",
                                sourceLabel = "云端文案话术检测",
                                manualText = manualText,
                                runOcr = false,
                                runAsr = false,
                                pssMb = pssMb,
                                batteryTempC = tempC,
                                readTimeoutMs = 30_000,
                            ).report
                        }
                    }
                    if (cloudRes.isSuccess) {
                        val rep = cloudRes.getOrThrow()
                        recordHistory(rep)
                        return@withLock rep
                    }
                    if (!st.cloudFallbackToLocal) {
                        return@withLock buildCloudErrorReport("text", "云端文案话术检测", cloudRes.exceptionOrNull()?.message ?: "未知错误", System.currentTimeMillis() - tStart)
                    }
                }
                ensureAllLoadedLocked()
                val tTxt0 = System.currentTimeMillis()
                val txtRes = ortEngine.inferText("", "", "", manualText)
                val textMs = System.currentTimeMillis() - tTxt0
                val verdict = ortEngine.fuseAndAdvise(null, null, txtRes)
                val report = FullDetectionReport(
                    id = UUID.randomUUID().toString().take(8),
                    timestampMs = System.currentTimeMillis(),
                    sourceLabel = "纯文案话术检测",
                    mediaType = "text",
                    verdict = verdict,
                    vision = null, audio = null, ocr = null, asr = null, text = txtRes,
                    telemetry = buildTelemetry(
                        totalMs = System.currentTimeMillis() - tStart,
                        decodeMs = 0L, visionMs = 0L, audioMs = 0L,
                        ocrMs = 0L, asrMs = 0L, textMs = textMs, fusionMs = 0L,
                    ),
                )
                recordHistory(report)
                report
            }
        }

    /**
     * 跨应用实时守护快照分析（v2.2 快慢双通道架构）：
     * - 快通道（主鉴伪 ~30-50ms）：Vision (XNNPACK-2T) + Audio DSP/ONNX (CPU-2T) + Text + Fusion 立即出分；
     * - 慢通道（外挂语义，零阻塞后台并发）：PP-OCRv4 与 Paraformer-ASR 异步更新缓存，绝不拖累主鉴伪延迟！
     */
    suspend fun analyzeLiveSnapshot(
        frame: Bitmap,
        pcm16k: FloatArray?,
        a11yText: String,
        sourceLabel: String,
        mediaBoundsNorm: FloatArray? = null,
        mediaElements: List<MediaElementBox> = emptyList(),
        audioCaptureRestricted: Boolean = false,
        a11yTextBoxes: List<ScreenTextBox> = emptyList(),
        pcmIsDelta: Boolean = false,
    ): FullDetectionReport = withContext(Dispatchers.Default) {
        inferMutex.withLock {
            val tStart = System.currentTimeMillis()
            val st = settingsRepo.state.value
            val tier = st.effectiveTier
            val epochAtStart = liveEpoch.get()

            val effectiveElems = if (mediaElements.isNotEmpty()) {
                mediaElements
            } else if (mediaBoundsNorm != null && mediaBoundsNorm.size == 4) {
                val ar = ((mediaBoundsNorm[2] - mediaBoundsNorm[0]) * (mediaBoundsNorm[3] - mediaBoundsNorm[1])).coerceIn(0.05f, 1f)
                listOf(MediaElementBox(mediaBoundsNorm[0], mediaBoundsNorm[1], mediaBoundsNorm[2], mediaBoundsNorm[3], ar, 1f, "ImageView"))
            } else {
                emptyList()
            }

            // ========== 云端 Modal GPU 模式：美西极速快慢解耦 + 增量音频 + 零额外 reset 往返 ==========
            if (st.computeMode == ComputeMode.CLOUD_MODAL) {
                val (pssMb, tempC) = readDevicePssAndTemp()
                cloudLiveFrameSeq++
                val needReset = pendingCloudReset.getAndSet(false)
                val cloudOutcome = runCatching {
                    withContext(Dispatchers.IO) {
                        cloudClient.analyze(
                            endpointUrl = st.cloudEndpointUrl,
                            token = st.cloudApiToken,
                            sessionId = cloudSessionId,
                            mediaType = "live_guard",
                            sourceLabel = sourceLabel,
                            frames = listOf(0f to frame),
                            mediaElements = effectiveElems,
                            pcm16k = pcm16k,
                            maxAudioSec = 3.2f,
                            pcmIsDelta = if (needReset) false else pcmIsDelta,
                            resetSession = needReset,
                            asyncAux = true,
                            audioCaptureRestricted = audioCaptureRestricted,
                            a11yText = a11yText,
                            a11yTextBoxes = a11yTextBoxes,
                            runOcr = true,
                            runAsr = st.alwaysOnSubtitles,
                            pssMb = pssMb,
                            batteryTempC = tempC,
                            readTimeoutMs = 15_000,
                        )
                    }
                }
                if (cloudOutcome.isSuccess) {
                    val out = cloudOutcome.getOrThrow()
                    val rawRep = out.report
                    rawRep.vision?.pageElements?.let { elementTracker.onInferenceCompleted(it) }
                    val smoothedVerdict = liveSmoother.smoothVerdict(
                        raw = rawRep.verdict,
                        visionQuality = rawRep.vision?.availWeight ?: 1.0f,
                        shotCutScore = out.shotCutScore,
                    )
                    val finalRep = rawRep.copy(
                        verdict = smoothedVerdict,
                        screenKeywordHighlights = if (smoothedVerdict.textRiskFlagged) rawRep.screenKeywordHighlights else emptyList(),
                    )
                    recordHistory(finalRep)
                    return@withLock finalRep
                }
                if (!st.cloudFallbackToLocal) {
                    val errRep = buildCloudErrorReport("live_guard", sourceLabel, cloudOutcome.exceptionOrNull()?.message ?: "云端超时", System.currentTimeMillis() - tStart)
                    return@withLock errRep
                }
            }

            // ========== 本地全离线模式（默认，100% 手机端侧零上传） ==========
            ensureAllLoadedLocked()

            // 0. 提前计算双域镜头硬切分（<0.25ms），仅在明确真硬切 (>=0.34) 时清空同镜头视频时序特征队列！
            val curShotSig = VisionQuality.computeShotSignature(frame)
            val shotCutScore = VisionQuality.computeShotCutScore(lastShotSig, curShotSig)
            lastShotSig = curShotSig
            if (shotCutScore >= 0.34f) {
                liveTemporalQueue.clear()
                prevTemporalPixelFrame = null
                temporalHighStreak = 0
            }

            // 1. 快通道：基于无障碍 DOM 树的多元素精细拆解 + 显著度加权视觉鉴伪（旗舰最多 4 元素，均衡 3，省电 2）
            val tVis0 = System.currentTimeMillis()
            val liveDualMode = if (tier.dualViewMode == PerformanceTier.DualViewMode.OFF) {
                PerformanceTier.DualViewMode.OFF
            } else {
                PerformanceTier.DualViewMode.ADAPTIVE
            }
            val maxElem = when (tier) {
                PerformanceTier.FLAGSHIP -> 8
                PerformanceTier.ECO -> 4
                else -> 6
            }
            val visResBase = ortEngine.inferPageElements(frame, effectiveElems, liveDualMode, maxElements = maxElem, tracker = elementTracker)
            elementTracker.onInferenceCompleted(visResBase.pageElements)

            // 1B. 同镜头视频时序运动伪影队列累积与 Motion-Decoupled Temporal-Diff v3.5 复核（满 4~8 帧即出分，<2ms）
            val visRes = if (ortEngine.isVideoTemporalV35 &&
                visResBase.available &&
                visResBase.featV.size == 256 &&
                visResBase.pageElements.size <= 1
            ) {
                val curPx = VisionQuality.extractTemporalPixelFrame(frame)
                val pxDiff = VisionQuality.computeInterframePixelStats(prevTemporalPixelFrame, curPx)
                prevTemporalPixelFrame = curPx
                val primaryPatchMap = visResBase.pageElements.firstOrNull()?.patchRiskMap
                val feat268 = SilverEyeOrtEngine.buildVideoTemporalFrameFeature(
                    featV = visResBase.featV,
                    logitSource = visResBase.logitV,
                    patchRiskMap = primaryPatchMap,
                    pixelDiffStats = pxDiff,
                )
                liveTemporalQueue.addLast(feat268)
                while (liveTemporalQueue.size > 8) liveTemporalQueue.removeFirst()

                val vtOut = if (liveTemporalQueue.size >= 4) {
                    ortEngine.inferVideoTemporal(liveTemporalQueue.toList())
                } else null

                if (vtOut != null) {
                    // v3.6.1 连续 2 窗确认防单次时序误报：单次冲高先压在观察上限以下，连续 2 窗均超红线才放行高危！
                    val thVtAlert = ortEngine.calibration.th_vt_alert
                    if (vtOut.prob >= thVtAlert) {
                        temporalHighStreak++
                    } else {
                        temporalHighStreak = 0
                    }
                    val gatedVtProb = if (vtOut.prob >= thVtAlert && temporalHighStreak < 2) {
                        minOf(vtOut.prob, thVtAlert - 0.02f)
                    } else {
                        vtOut.prob
                    }
                    visResBase.copy(
                        temporalAvailable = true,
                        temporalProb = gatedVtProb,
                        temporalLogit = vtOut.logit,
                        temporalFrameCount = vtOut.frameCount,
                        temporalFrameAnomalyMap = vtOut.frameAnomalyMap,
                    )
                } else {
                    temporalHighStreak = 0
                    visResBase.copy(temporalFrameCount = liveTemporalQueue.size)
                }
            } else {
                // 多图瀑布流页面清空视频时序队列，避免把静态多图混入时序复核
                if (visResBase.pageElements.size >= 2) {
                    liveTemporalQueue.clear()
                    prevTemporalPixelFrame = null
                    temporalHighStreak = 0
                }
                visResBase
            }
            val visionMs = System.currentTimeMillis() - tVis0

            // 2. 异步触发慢通道 PP-OCRv4（完全非阻塞；切页后首次必扫，最多 14 行覆盖完整聊天/字幕并产出原屏荧光笔坐标）
            val now = System.currentTimeMillis()
            val sig = VisionQuality.computeFrameSignature(frame)
            val diff = VisionQuality.signatureDiff(lastOcrFrameSig, sig)
            val isFirstOcrAfterSwitch = lastOcrFrameSig == null
            val effectiveOcrInterval = if (a11yText.length >= 28) tier.ocrMinIntervalMs * 2L else tier.ocrMinIntervalMs
            if ((isFirstOcrAfterSwitch || (diff >= tier.ocrFrameDiffThreshold && (now - lastOcrTimeMs.get()) >= effectiveOcrInterval)) &&
                ocrBusy.compareAndSet(false, true)
            ) {
                lastOcrFrameSig = sig
                lastOcrTimeMs.set(now)
                val frameCopy = runCatching { frame.copy(Bitmap.Config.ARGB_8888, false) }.getOrNull()
                if (frameCopy != null) {
                    auxScope.launch {
                        try {
                            val res = ocrEngine.recognizeBitmap(frameCopy, maxBoxes = 14)
                            if (liveEpoch.get() == epochAtStart) {
                                cachedOcrResult = res
                            }
                        } catch (_: Throwable) {
                        } finally {
                            frameCopy.recycle()
                            ocrBusy.set(false)
                        }
                    }
                } else {
                    ocrBusy.set(false)
                }
            }
            val ocrSnapshot = cachedOcrResult

            // 3. 快通道：声学稀疏 DSP + SilverEye Audio ONNX（~12ms）
            val tAud0 = System.currentTimeMillis()
            val prep = if (pcm16k != null && pcm16k.isNotEmpty()) {
                val dspPrep = SignalDsp.prepareAudioForSilverEye(pcm16k, maxWindows = 1, computeMelSpecs = !ortEngine.isAudioWaveformV3)
                vadEngine.filterPreparedAudio(dspPrep, maxWindows = 1, computeMelSpecs = !ortEngine.isAudioWaveformV3)
            } else {
                SignalDsp.VadPreparedAudio(
                    hasVoice = false,
                    reason = if (audioCaptureRestricted) "当前软件限制听声或设备静音" else "跨应用音轨受限或无声音",
                )
            }
            val audRes = ortEngine.inferAudioPrepared(prep, captureRestricted = audioCaptureRestricted && !prep.hasVoice)
            val audioMs = System.currentTimeMillis() - tAud0

            // 4. 异步触发慢通道 Paraformer-zh-small ASR（静鉴默认常开滚动字幕，独立协程绝不阻塞主鉴伪）
            val alwaysSub = settingsRepo.state.value.alwaysOnSubtitles
            val shouldRunAsr = prep.hasVoice && (alwaysSub || when (tier.asrStrategy) {
                PerformanceTier.AsrTriggerStrategy.ALWAYS_ON_VOICE -> true
                PerformanceTier.AsrTriggerStrategy.VOICE_SUMMARY -> prep.speechDurSec >= 1.2f
                PerformanceTier.AsrTriggerStrategy.ON_DEMAND_ONLY -> audRes.probSingle >= 0.42f
            })
            val asrCooldownMs = if (alwaysSub) 1350L else 1800L
            if (shouldRunAsr &&
                (now - lastAsrTimeMs.get()) >= asrCooldownMs &&
                asrBusy.compareAndSet(false, true)
            ) {
                lastAsrTimeMs.set(now)
                val pcmCopy = prep.trimmedPcm.copyOf()
                val maxSec = minOf(3.2f, maxOf(tier.asrMaxSeconds, 3.0f))
                auxScope.launch {
                    try {
                        val res = asrEngine.transcribe(pcmCopy, maxSeconds = maxSec)
                        if (liveEpoch.get() == epochAtStart) {
                            val rolled = if (res.transcript.isNotBlank()) appendRollingSubtitle(res.transcript) else rollingSubtitleText
                            cachedAsrResult = res.copy(transcript = rolled.ifBlank { res.transcript })
                        }
                    } catch (_: Throwable) {
                    } finally {
                        asrBusy.set(false)
                    }
                }
            }
            val asrSnapshot = cachedAsrResult

            // 5. 快通道：物理隔离文本与场景分析（复用最新异步 OCR/ASR + 实时无障碍节点，~2.5ms）
            val tTxt0 = System.currentTimeMillis()
            val txtRes = ortEngine.inferText(ocrSnapshot.mergedText, asrSnapshot.transcript, a11yText, "")
            val textMs = System.currentTimeMillis() - tTxt0

            // 6. 快通道：质量门控融合 + SASTE 镜头感知分段鉴伪状态机（复用前置双域镜头硬切分，根治混剪视频漏检与拖尾误报！）
            val tFus0 = System.currentTimeMillis()
            val rawVerdict = ortEngine.fuseAndAdvise(visRes, audRes, txtRes).copy(
                rollingSubtitle = rollingSubtitleText.ifBlank { asrSnapshot.transcript.trim() },
            )
            val verdict = liveSmoother.smoothVerdict(
                raw = rawVerdict,
                visionQuality = visRes.availWeight,
                shotCutScore = shotCutScore,
            )
            val fusionMs = System.currentTimeMillis() - tFus0

            // 严格上下文总闸门：仅当整体语义模型明确判定为高危话术（verdict.textRiskFlagged == true）时，才在原屏幕圈词！
            val screenKwHighlights = if (verdict.textRiskFlagged && txtRes != null && txtRes.matchedClueWords.isNotEmpty()) {
                locateScreenKeywordHighlights(
                    keywords = txtRes.matchedClueWords,
                    ocrBoxes = ocrSnapshot.textBoxes,
                    a11yBoxes = a11yTextBoxes,
                    isHighRisk = true,
                )
            } else {
                emptyList()
            }

            val report = FullDetectionReport(
                id = UUID.randomUUID().toString().take(8),
                timestampMs = System.currentTimeMillis(),
                sourceLabel = sourceLabel,
                mediaType = "live_guard",
                verdict = verdict,
                vision = visRes,
                audio = audRes,
                ocr = ocrSnapshot,
                asr = asrSnapshot,
                text = txtRes,
                telemetry = buildTelemetry(
                    totalMs = System.currentTimeMillis() - tStart,
                    decodeMs = 0L, visionMs = visionMs, audioMs = audioMs,
                    ocrMs = ocrSnapshot.elapsedMs, asrMs = asrSnapshot.elapsedMs,
                    textMs = textMs, fusionMs = fusionMs,
                ),
                screenKeywordHighlights = screenKwHighlights,
            )
            recordHistory(report)
            report
        }
    }

    /**
     * 无录屏帧兜底（如静止聊天页首帧尚未触发重绘）：直接基于无障碍文字与坐标输出文本风险与原屏荧光圈词。
     */
    suspend fun analyzeLiveTextFallback(
        a11yText: String,
        a11yTextBoxes: List<ScreenTextBox>,
        sourceLabel: String,
    ): FullDetectionReport? = withContext(Dispatchers.Default) {
        if (a11yText.count { it in '\u4E00'..'\u9FA5' } < 8) return@withContext null
        inferMutex.withLock {
            val tStart = System.currentTimeMillis()
            val st = settingsRepo.state.value
            if (st.computeMode == ComputeMode.CLOUD_MODAL) {
                val (pssMb, tempC) = readDevicePssAndTemp()
                val cloudRes = runCatching {
                    withContext(Dispatchers.IO) {
                        cloudClient.analyze(
                            endpointUrl = st.cloudEndpointUrl,
                            token = st.cloudApiToken,
                            sessionId = cloudSessionId,
                            mediaType = "live_guard_text",
                            sourceLabel = sourceLabel,
                            a11yText = a11yText,
                            a11yTextBoxes = a11yTextBoxes,
                            runOcr = false,
                            runAsr = false,
                            pssMb = pssMb,
                            batteryTempC = tempC,
                            readTimeoutMs = 20_000,
                        ).report
                    }
                }
                if (cloudRes.isSuccess) return@withLock cloudRes.getOrThrow()
                if (!st.cloudFallbackToLocal) return@withLock null
            }
            ensureAllLoadedLocked()
            val tTxt0 = System.currentTimeMillis()
            val txtRes = ortEngine.inferText("", "", a11yText, "") ?: return@withLock null
            val textMs = System.currentTimeMillis() - tTxt0
            val verdict = ortEngine.fuseAndAdvise(null, null, txtRes)
            val kws = if (verdict.textRiskFlagged && txtRes.matchedClueWords.isNotEmpty()) {
                locateScreenKeywordHighlights(txtRes.matchedClueWords, emptyList(), a11yTextBoxes, true)
            } else {
                emptyList()
            }
            FullDetectionReport(
                id = UUID.randomUUID().toString().take(8),
                timestampMs = System.currentTimeMillis(),
                sourceLabel = sourceLabel,
                mediaType = "live_guard_text",
                verdict = verdict,
                vision = null,
                audio = null,
                ocr = null,
                asr = null,
                text = txtRes,
                telemetry = buildTelemetry(
                    totalMs = System.currentTimeMillis() - tStart,
                    decodeMs = 0L, visionMs = 0L, audioMs = 0L,
                    ocrMs = 0L, asrMs = 0L, textMs = textMs, fusionMs = 0L,
                ),
                screenKeywordHighlights = kws,
            )
        }
    }

    /**
     * 基于上下文语义复核，将真正处于高风险段落中的关键词精准映射回屏幕坐标：
     * - 绝不“见词就划”！先按段落/气泡逐块用 v3.5 文本模型复核该块自身上下文是否高危（~3.5ms/块）；
     * - 仅在上下文已确认高风险的消息段落内部，标出该段由 AI 上下文注意力指认的风险短语；
     * - 无关聊天气泡、标题、正常文章、反诈科普或按钮绝不误划。
     */
    private fun locateScreenKeywordHighlights(
        keywords: List<String>,
        ocrBoxes: List<ScreenTextBox>,
        a11yBoxes: List<ScreenTextBox>,
        isHighRisk: Boolean,
    ): List<ScreenKeywordHighlight> {
        val cleanKeywords = keywords.map { it.trim() }.filter { it.length >= 2 }.distinct().take(6)
        if (cleanKeywords.isEmpty() || !isHighRisk) return emptyList()
        val out = mutableListOf<ScreenKeywordHighlight>()

        fun addIfNotDuplicate(cand: ScreenKeywordHighlight) {
            val dup = out.any { old ->
                val ix = (minOf(old.normRight, cand.normRight) - maxOf(old.normLeft, cand.normLeft)).coerceAtLeast(0f)
                val iy = (minOf(old.normBottom, cand.normBottom) - maxOf(old.normTop, cand.normTop)).coerceAtLeast(0f)
                val inter = ix * iy
                val a1 = ((old.normRight - old.normLeft) * (old.normBottom - old.normTop)).coerceAtLeast(1e-6f)
                val a2 = ((cand.normRight - cand.normLeft) * (cand.normBottom - cand.normTop)).coerceAtLeast(1e-6f)
                inter / minOf(a1, a2) > 0.55f
            }
            if (!dup) out.add(cand)
        }

        // 1. 先按垂直空间邻近度把单行 OCR 框聚合成段落（确保 OCR 也能以完整段落上下文接受语义审查，不靠单行瞎猜）
        val sortedOcr = ocrBoxes.sortedBy { it.normTop }
        val ocrClusters = mutableListOf<MutableList<ScreenTextBox>>()
        for (b in sortedOcr) {
            val last = ocrClusters.lastOrNull()
            if (last != null) {
                val prev = last.last()
                val gapY = b.normTop - prev.normBottom
                val overlapX = minOf(b.normRight, prev.normRight) - maxOf(b.normLeft, prev.normLeft)
                if (gapY in -0.02f..0.045f && overlapX > -0.10f) {
                    last.add(b)
                    continue
                }
            }
            ocrClusters.add(mutableListOf(b))
        }

        // 记录通过上下文复核的高风险区域纵坐标区间（用于允许紧邻钓鱼正文下方的危险引导按钮如“验证帐号”也接受精准复核）
        val verifiedRiskBands = mutableListOf<Pair<Float, Float>>()

        // 1A. 逐个 OCR 段落做上下文语义复核
        for (cluster in ocrClusters) {
            if (out.size >= 6) break
            val clusterText = cluster.joinToString("") { it.text }.trim()
            if (clusterText.count { it in '\u4E00'..'\u9FA5' } < 10) continue
            val blockRes = ortEngine.inferText("", "", "", clusterText) ?: continue
            if (!blockRes.riskFlagged && blockRes.riskProb < 0.72f) continue
            val blockKws = blockRes.matchedClueWords.ifEmpty { cleanKeywords }.take(5)
            verifiedRiskBands.add(cluster.first().normTop to cluster.last().normBottom)

            for (box in cluster) {
                val txt = box.text
                val bw = (box.normRight - box.normLeft).coerceAtLeast(0.02f)
                for (kw in blockKws) {
                    val idx = txt.indexOf(kw, ignoreCase = true)
                    if (idx < 0) continue
                    val len = txt.length.coerceAtLeast(1).toFloat()
                    val fStart = (idx / len).coerceIn(0f, 0.94f)
                    val fEnd = ((idx + kw.length) / len).coerceIn(fStart + 0.06f, 1f)
                    val l = (box.normLeft + bw * fStart).coerceIn(0.01f, 0.95f)
                    val r = (box.normLeft + bw * fEnd).coerceIn(l + 0.04f, 0.99f)
                    addIfNotDuplicate(ScreenKeywordHighlight(kw, l, box.normTop, r, box.normBottom, true))
                }
            }
        }

        // 1B. 若 OCR 尚未覆盖（如刚进静止页面首帧），对无障碍长文本气泡逐个做上下文语义复核
        for (box in a11yBoxes) {
            if (out.size >= 6) break
            val txt = box.text.trim()
            if (txt.count { it in '\u4E00'..'\u9FA5' } < 12) continue
            val blockRes = ortEngine.inferText("", "", "", txt) ?: continue
            if (!blockRes.riskFlagged && blockRes.riskProb < 0.72f) continue
            val blockKws = blockRes.matchedClueWords.ifEmpty { cleanKeywords }.take(5)
            verifiedRiskBands.add(box.normTop to box.normBottom)

            val bw = (box.normRight - box.normLeft).coerceAtLeast(0.02f)
            val bh = (box.normBottom - box.normTop).coerceAtLeast(0.012f)
            val isMultiLine = bh > 0.055f && txt.length >= 18
            val estLines = if (isMultiLine) {
                val explicitLines = txt.count { it == '\n' } + 1
                val byHeight = (bh / 0.028f).toInt().coerceIn(2, 16)
                maxOf(explicitLines, byHeight)
            } else {
                1
            }

            for (kw in blockKws) {
                val idx = txt.indexOf(kw, ignoreCase = true)
                if (idx < 0) continue
                if (estLines == 1) {
                    val len = txt.length.coerceAtLeast(1).toFloat()
                    val fStart = (idx / len).coerceIn(0f, 0.94f)
                    val fEnd = ((idx + kw.length) / len).coerceIn(fStart + 0.06f, 1f)
                    val l = (box.normLeft + bw * fStart).coerceIn(0.01f, 0.95f)
                    val r = (box.normLeft + bw * fEnd).coerceIn(l + 0.04f, 0.99f)
                    addIfNotDuplicate(ScreenKeywordHighlight(kw, l, box.normTop, r, box.normBottom, true))
                } else {
                    val charsPerLine = (txt.length.toFloat() / estLines.toFloat()).coerceAtLeast(6f)
                    val lineIdx = (idx / charsPerLine).toInt().coerceIn(0, estLines - 1)
                    val colStart = ((idx - lineIdx * charsPerLine) / charsPerLine).coerceIn(0f, 0.85f)
                    val colSpan = (kw.length / charsPerLine).coerceIn(0.14f, 1f - colStart)
                    val lineH = bh / estLines.toFloat()
                    val t = (box.normTop + lineIdx * lineH).coerceIn(0.02f, 0.96f)
                    val b = (t + lineH).coerceIn(t + 0.018f, 0.99f)
                    val l = (box.normLeft + bw * colStart).coerceIn(0.01f, 0.94f)
                    val r = (l + bw * colSpan).coerceIn(l + 0.06f, 0.99f)
                    addIfNotDuplicate(ScreenKeywordHighlight(kw, l, t, r, b, true))
                }
            }
        }
        return out.take(6)
    }

    private fun buildTelemetry(
        totalMs: Long,
        decodeMs: Long,
        visionMs: Long,
        audioMs: Long,
        ocrMs: Long,
        asrMs: Long,
        textMs: Long,
        fusionMs: Long,
    ): PerfTelemetry {
        val memInfo = Debug.MemoryInfo()
        Debug.getMemoryInfo(memInfo)
        val pssMb = memInfo.totalPss / 1024f

        val batIntent = context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val tempC = (batIntent?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 300) ?: 300) / 10f

        val tier = settingsRepo.state.value.effectiveTier
        return PerfTelemetry(
            totalMs = totalMs,
            decodeMs = decodeMs,
            visionMs = visionMs,
            audioMs = audioMs,
            ocrMs = ocrMs,
            asrMs = asrMs,
            textMs = textMs,
            fusionMs = fusionMs,
            pssMemoryMb = pssMb,
            batteryTempC = tempC,
            activeTierName = tier.displayName,
            activeBackendLabel = ortEngine.activeBackendDesc,
            qnnDriverDetected = ortEngine.qnnDriverDetected,
            modelVersion = ortEngine.calibration.modelVersion,
        )
    }

    private fun recordHistory(report: FullDetectionReport) {
        val cur = _history.value.toMutableList()
        cur.add(0, report)
        if (cur.size > 30) cur.removeAt(cur.lastIndex)
        _history.value = cur
    }

    /** 导出全部检测与性能基准记录为标准 JSON 文件（供科研实验日志留存）。 */
    fun exportBenchmarkJson(): File {
        val dir = File(context.filesDir, "reports").apply { mkdirs() }
        val file = File(dir, "silvereye_android_benchmark_${System.currentTimeMillis()}.json")
        val gson = GsonBuilder().setPrettyPrinting().create()
        file.writeText(gson.toJson(_history.value), Charsets.UTF_8)
        return file
    }
}
