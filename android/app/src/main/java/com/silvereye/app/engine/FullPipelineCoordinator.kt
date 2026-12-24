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
import com.silvereye.app.config.PerformanceTier
import com.silvereye.app.model.AsrResult
import com.silvereye.app.model.FullDetectionReport
import com.silvereye.app.model.MediaElementBox
import com.silvereye.app.model.OcrResult
import com.silvereye.app.model.PerfTelemetry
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
    @Volatile private var cachedOcrResult: OcrResult = OcrResult(false, emptyList(), "", 0, 0L, "后台异步 OCR 就绪")
    @Volatile private var cachedAsrResult: AsrResult = AsrResult(false, "", 0f, 0L, "后台异步 ASR 就绪")
    private val rollingSubtitleLock = Any()
    private val rollingSubtitleSegments = ArrayDeque<String>()
    @Volatile private var rollingSubtitleText: String = ""

    private val liveSmoother = LiveTemporalSmoother()
    val elementTracker = RealTimeElementTracker(alertMinProb = 0.50f)

    /** 切换页面或切全屏视频时清空慢通道缓存、滚动字幕、时序防抖与实时追踪框，防止旧内容残留串台。 */
    fun resetLiveContext() {
        liveEpoch.incrementAndGet()
        liveSmoother.reset()
        elementTracker.resetAll()
        lastOcrFrameSig = null
        lastOcrTimeMs.set(0L)
        lastAsrTimeMs.set(0L)
        cachedOcrResult = OcrResult(false, emptyList(), "", 0, 0L, "切视频已重置 OCR")
        cachedAsrResult = AsrResult(false, "", 0f, 0L, "切视频已重置 ASR")
        synchronized(rollingSubtitleLock) {
            rollingSubtitleSegments.clear()
            rollingSubtitleText = ""
        }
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
        inferMutex.withLock {
            val st = settingsRepo.state.value
            val t = st.effectiveTier.ortThreads
            ortEngine.ensureLoaded(t, st.backend)
            vadEngine.ensureLoaded(t, st.backend)
            ocrEngine.ensureLoaded(t, st.backend)
            asrEngine.ensureLoaded(t, st.backend)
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

    /** 本地 MP4/MOV/MKV 视频全链路离线检测。 */
    suspend fun analyzeVideoUri(uri: Uri, manualText: String = "", sourceLabel: String = "本地短视频"): FullDetectionReport =
        withContext(Dispatchers.Default) {
            inferMutex.withLock {
                val tStart = System.currentTimeMillis()
                ensureAllLoadedLocked()
                val tier = settingsRepo.state.value.effectiveTier

                val tDec0 = System.currentTimeMillis()
                val (extractedFrames, _) = MediaDecoder.extractVideoFrames(context, uri, maxFrames = tier.maxVideoFrames)
                val decodedAudio = MediaDecoder.decodeAudioTo16kPcm(context, uri, maxSec = 22f)
                val decodeMs = System.currentTimeMillis() - tDec0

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

    /** 本地图片全链路检测（Vision 双视角 + PP-OCRv4 + Text + Fusion，Audio 零计算真跳过）。 */
    suspend fun analyzeImageUri(uri: Uri, manualText: String = "", sourceLabel: String = "本地图片"): FullDetectionReport =
        withContext(Dispatchers.Default) {
            inferMutex.withLock {
                val tStart = System.currentTimeMillis()
                ensureAllLoadedLocked()
                val tier = settingsRepo.state.value.effectiveTier

                val tDec0 = System.currentTimeMillis()
                val bmp = context.contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it) }
                    ?: error("无法解码图片")
                val decodeMs = System.currentTimeMillis() - tDec0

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

    /** 本地音频全链路检测（VAD + Audio ONNX + Paraformer ASR + Text + Fusion，Vision 零计算真跳过）。 */
    suspend fun analyzeAudioUri(uri: Uri, manualText: String = "", sourceLabel: String = "本地音频"): FullDetectionReport =
        withContext(Dispatchers.Default) {
            inferMutex.withLock {
                val tStart = System.currentTimeMillis()
                ensureAllLoadedLocked()
                val tier = settingsRepo.state.value.effectiveTier

                val tDec0 = System.currentTimeMillis()
                val decoded = MediaDecoder.decodeAudioTo16kPcm(context, uri, maxSec = 25f)
                val decodeMs = System.currentTimeMillis() - tDec0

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

    /** 纯文案/字幕/话术物理隔离检测。 */
    suspend fun analyzeTextOnly(manualText: String): FullDetectionReport =
        withContext(Dispatchers.Default) {
            inferMutex.withLock {
                val tStart = System.currentTimeMillis()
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
    ): FullDetectionReport = withContext(Dispatchers.Default) {
        inferMutex.withLock {
            val tStart = System.currentTimeMillis()
            ensureAllLoadedLocked()
            val tier = settingsRepo.state.value.effectiveTier
            val epochAtStart = liveEpoch.get()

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
            val effectiveElems = if (mediaElements.isNotEmpty()) {
                mediaElements
            } else if (mediaBoundsNorm != null && mediaBoundsNorm.size == 4) {
                val ar = ((mediaBoundsNorm[2] - mediaBoundsNorm[0]) * (mediaBoundsNorm[3] - mediaBoundsNorm[1])).coerceIn(0.05f, 1f)
                listOf(MediaElementBox(mediaBoundsNorm[0], mediaBoundsNorm[1], mediaBoundsNorm[2], mediaBoundsNorm[3], ar, 1f, "ImageView"))
            } else {
                emptyList()
            }
            val visRes = ortEngine.inferPageElements(frame, effectiveElems, liveDualMode, maxElements = maxElem, tracker = elementTracker)
            elementTracker.onInferenceCompleted(visRes.pageElements)
            val visionMs = System.currentTimeMillis() - tVis0

            // 2. 异步触发慢通道 PP-OCRv4（完全非阻塞：不卡主鉴伪延迟；若无障碍已抓到长文案则适当拉长冷却）
            val now = System.currentTimeMillis()
            val sig = VisionQuality.computeFrameSignature(frame)
            val diff = VisionQuality.signatureDiff(lastOcrFrameSig, sig)
            val effectiveOcrInterval = if (a11yText.length >= 28) tier.ocrMinIntervalMs * 2L else tier.ocrMinIntervalMs
            if (diff >= tier.ocrFrameDiffThreshold &&
                (now - lastOcrTimeMs.get()) >= effectiveOcrInterval &&
                ocrBusy.compareAndSet(false, true)
            ) {
                lastOcrFrameSig = sig
                lastOcrTimeMs.set(now)
                val frameCopy = runCatching { frame.copy(Bitmap.Config.ARGB_8888, false) }.getOrNull()
                if (frameCopy != null) {
                    auxScope.launch {
                        try {
                            val res = ocrEngine.recognizeBitmap(frameCopy, maxBoxes = 4)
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

            // 6. 快通道：质量门控融合 + 视频级时序平滑与双阈值迟滞状态机（传入视觉清晰度权重，根治开头脏帧拉偏！）
            val tFus0 = System.currentTimeMillis()
            val rawVerdict = ortEngine.fuseAndAdvise(visRes, audRes, txtRes).copy(
                rollingSubtitle = rollingSubtitleText.ifBlank { asrSnapshot.transcript.trim() },
            )
            val verdict = liveSmoother.smoothVerdict(rawVerdict, visionQuality = visRes.availWeight)
            val fusionMs = System.currentTimeMillis() - tFus0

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
            )
            recordHistory(report)
            report
        }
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
