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
import com.silvereye.app.model.OcrResult
import com.silvereye.app.model.PerfTelemetry
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.File
import java.util.UUID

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

    private val inferMutex = Mutex()
    private val _history = MutableStateFlow<List<FullDetectionReport>>(emptyList())
    val history: StateFlow<List<FullDetectionReport>> = _history.asStateFlow()

    private val _isWarm = MutableStateFlow(false)
    val isWarm: StateFlow<Boolean> = _isWarm.asStateFlow()

    // 跨应用实时模式下的 OCR 画面变化去重缓存
    private var lastOcrFrameSig: FloatArray? = null
    private var lastOcrTimeMs: Long = 0L
    private var lastOcrCachedText: String = ""

    suspend fun warmupModels() = withContext(Dispatchers.Default) {
        inferMutex.withLock {
            val st = settingsRepo.state.value
            val t = st.effectiveTier.ortThreads
            ortEngine.ensureLoaded(t, st.backend)
            ocrEngine.ensureLoaded(t, st.backend)
            asrEngine.ensureLoaded(t, st.backend)
            _isWarm.value = true
        }
    }

    private fun ensureAllLoadedLocked() {
        val st = settingsRepo.state.value
        val t = st.effectiveTier.ortThreads
        ortEngine.ensureLoaded(t, st.backend)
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
                    SignalDsp.prepareAudioForSilverEye(decodedAudio.pcm16k, maxWindows = tier.maxAudioWindows)
                } else {
                    SignalDsp.VadPreparedAudio(hasVoice = false, reason = "视频无音轨，声学与 ASR 真跳过")
                }
                val audRes = ortEngine.inferAudioPrepared(prepAudio)
                val audioMs = System.currentTimeMillis() - tAud0

                // 4. Paraformer-zh-small 离线中文口播转写（严格按性能档位控制策略）
                val tAsr0 = System.currentTimeMillis()
                val shouldRunAsr = prepAudio.hasVoice && when (tier.asrStrategy) {
                    PerformanceTier.AsrTriggerStrategy.ALWAYS_ON_VOICE -> true
                    PerformanceTier.AsrTriggerStrategy.VOICE_SUMMARY -> prepAudio.speechDurSec >= 1.0f
                    PerformanceTier.AsrTriggerStrategy.ON_DEMAND_ONLY ->
                        (audRes.probSingle >= 0.40f) || ocrRes.mergedText.length < 10
                }
                val asrRes = if (shouldRunAsr) {
                    asrEngine.transcribe(prepAudio.trimmedPcm, maxSeconds = tier.asrMaxSeconds)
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
                val verdict = ortEngine.fuseAndAdvise(visRes, audRes, txtRes)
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
                    SignalDsp.prepareAudioForSilverEye(decoded.pcm16k, maxWindows = tier.maxAudioWindows)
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

    /** 跨应用实时守护快照分析：按性能档位执行画面变化去重 OCR 与按需 ASR。 */
    suspend fun analyzeLiveSnapshot(
        frame: Bitmap,
        pcm16k: FloatArray?,
        a11yText: String,
        sourceLabel: String,
    ): FullDetectionReport = withContext(Dispatchers.Default) {
        inferMutex.withLock {
            val tStart = System.currentTimeMillis()
            ensureAllLoadedLocked()
            val tier = settingsRepo.state.value.effectiveTier

            val tVis0 = System.currentTimeMillis()
            val visRes = ortEngine.inferVisionFrames(listOf(Pair(0f, frame)), tier.dualViewMode, keepThumbs = false)
            val visionMs = System.currentTimeMillis() - tVis0

            // 画面变化度 + 冷却间隔双重门控 OCR（避免静止画面重复消耗电量和发热）
            val tOcr0 = System.currentTimeMillis()
            val now = System.currentTimeMillis()
            val sig = VisionQuality.computeFrameSignature(frame)
            val diff = VisionQuality.signatureDiff(lastOcrFrameSig, sig)
            val ocrRes = if (diff >= tier.ocrFrameDiffThreshold && (now - lastOcrTimeMs) >= tier.ocrMinIntervalMs) {
                lastOcrFrameSig = sig
                lastOcrTimeMs = now
                ocrEngine.recognizeBitmap(frame, maxBoxes = 6).also { lastOcrCachedText = it.mergedText }
            } else {
                OcrResult(false, emptyList(), lastOcrCachedText, 0, 0L, "画面未显著变化，复用缓存/无障碍文字")
            }
            val ocrMs = System.currentTimeMillis() - tOcr0

            val tAud0 = System.currentTimeMillis()
            val prep = if (pcm16k != null && pcm16k.isNotEmpty()) {
                SignalDsp.prepareAudioForSilverEye(pcm16k, maxWindows = 1)
            } else {
                SignalDsp.VadPreparedAudio(hasVoice = false, reason = "跨应用音轨受限或无声音")
            }
            val audRes = ortEngine.inferAudioPrepared(prep)
            val audioMs = System.currentTimeMillis() - tAud0

            val tAsr0 = System.currentTimeMillis()
            val runAsr = prep.hasVoice && when (tier.asrStrategy) {
                PerformanceTier.AsrTriggerStrategy.ALWAYS_ON_VOICE -> true
                PerformanceTier.AsrTriggerStrategy.VOICE_SUMMARY -> prep.speechDurSec >= 1.2f
                PerformanceTier.AsrTriggerStrategy.ON_DEMAND_ONLY -> audRes.probSingle >= 0.42f
            }
            val asrRes = if (runAsr) {
                asrEngine.transcribe(prep.trimmedPcm, maxSeconds = minOf(3.5f, tier.asrMaxSeconds))
            } else {
                AsrResult(false, "", prep.speechDurSec, 0L, "按性能档位跳过实时 ASR")
            }
            val asrMs = System.currentTimeMillis() - tAsr0

            val tTxt0 = System.currentTimeMillis()
            val txtRes = ortEngine.inferText(ocrRes.mergedText, asrRes.transcript, a11yText, "")
            val textMs = System.currentTimeMillis() - tTxt0

            val tFus0 = System.currentTimeMillis()
            val verdict = ortEngine.fuseAndAdvise(visRes, audRes, txtRes)
            val fusionMs = System.currentTimeMillis() - tFus0

            val report = FullDetectionReport(
                id = UUID.randomUUID().toString().take(8),
                timestampMs = System.currentTimeMillis(),
                sourceLabel = sourceLabel,
                mediaType = "live_guard",
                verdict = verdict,
                vision = visRes,
                audio = audRes,
                ocr = ocrRes,
                asr = asrRes,
                text = txtRes,
                telemetry = buildTelemetry(
                    totalMs = System.currentTimeMillis() - tStart,
                    decodeMs = 0L, visionMs = visionMs, audioMs = audioMs,
                    ocrMs = ocrMs, asrMs = asrMs, textMs = textMs, fusionMs = fusionMs,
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
