package com.silvereye.app.model

import android.graphics.Bitmap

enum class VerdictLevel { LOW, MEDIUM, HIGH, INSUFFICIENT }

data class VisionQualityMetrics(
    val sharpnessLap: Float,
    val blockiness: Float,
    val brightness: Float,
    val contrast: Float,
    val entropy: Float,
)

data class VisionFrameDetail(
    val index: Int,
    val timeSec: Float,
    val probSingle: Float,
    val probFull: Float,
    val probCrop: Float?,
    val quality: VisionQualityMetrics,
    @Transient val thumbnail: Bitmap? = null,
)

/** 无障碍 DOM 树提取出的单个屏幕视觉媒体元素（归一化全屏坐标 0..1）。 */
data class MediaElementBox(
    val normLeft: Float,
    val normTop: Float,
    val normRight: Float,
    val normBottom: Float,
    val areaRatio: Float,
    val centerWeight: Float,
    val classHint: String,
    val stableKey: String = "",
)

/** 单个页面视觉元素经 SilverEye 视觉分支精检后的独立得分与最终去白边坐标（供加权聚合与开发者红框标注）。 */
data class PageElementScore(
    val index: Int,
    val normLeft: Float,
    val normTop: Float,
    val normRight: Float,
    val normBottom: Float,
    val areaRatio: Float,
    val weight: Float,
    val prob: Float,
    val logit: Float,
    val label: String,
    val stableKey: String = "",
    val dHash: Long = 0L,
    val availWeight: Float = 1f,
    /** v3.5-mid 16×16 空间局部伪造概率热力图（256 维，0..1，行优先），供原屏手帐局部光晕与研发热力云图渲染 */
    val patchRiskMap: FloatArray? = null,
)

data class VisionResult(
    val available: Boolean,
    val featV: FloatArray,
    val logitV: Float,
    val probSingle: Float,
    val availWeight: Float,
    val usedDualView: Boolean,
    val frames: List<VisionFrameDetail>,
    val skipReason: String? = null,
    val pageElements: List<PageElementScore> = emptyList(),
    // v3 多任务加工解耦输出（10 类美颜/后期 + 轻/中/重强度 + Top-3 概率分布）
    val effectId: Int = 0,
    val effectName: String = "无明显后期",
    val effectConf: Float = 0f,
    val strengthName: String = "",
    val topEffects: List<Pair<String, Float>> = emptyList(),
    // v3.6 新增：Motion-Decoupled Temporal-Diff v3.5 跨帧运动伪影复核输出（专克 Sora / 可灵 Kling 类文生视频）
    val temporalAvailable: Boolean = false,
    val temporalProb: Float? = null,
    val temporalLogit: Float? = null,
    val temporalFrameCount: Int = 0,
    val temporalFrameAnomalyMap: FloatArray? = null,
)

data class AudioWindowDetail(
    val index: Int,
    val probSingle: Float,
    /** v3.5.1 新增：当前 3s 窗口内 24 槽（125ms/槽）局部 AI 伪造概率图 */
    val frameRiskMap: FloatArray? = null,
)

data class AudioResult(
    val available: Boolean,
    val featA: FloatArray,
    val logitA: Float,
    val probSingle: Float,
    val availWeight: Float,
    val rawDurSec: Float,
    val speechDurSec: Float,
    val speechRatio: Float,
    val snrDb: Float,
    val specBandwidthHz: Float,
    val windows: List<AudioWindowDetail>,
    val skipReason: String? = null,
    // v3 多任务声学加工解耦输出（10 类变声/降噪/BGM + 轻/重强度 + VAD/采集状态）
    val effectId: Int = 0,
    val effectName: String = "无明显后期",
    val effectConf: Float = 0f,
    val strengthName: String = "",
    val topEffects: List<Pair<String, Float>> = emptyList(),
    val vadSpeechRatio: Float = 0f,
    val vadActiveMeanProb: Float = 0f,
    val captureRestricted: Boolean = false,
    // v3.5.1 新增：24 槽 125ms 声纹局部伪造热力图与 Top-4（0.5s）局部峰值概率
    val frameRiskMap: FloatArray? = null,
    val localPeakProb: Float = 0f,
)

data class ScreenTextBox(
    val text: String,
    val normLeft: Float,
    val normTop: Float,
    val normRight: Float,
    val normBottom: Float,
    val source: String = "a11y",
)

data class ScreenKeywordHighlight(
    val keyword: String,
    val normLeft: Float,
    val normTop: Float,
    val normRight: Float,
    val normBottom: Float,
    val isHighRisk: Boolean = true,
)

data class OcrResult(
    val ran: Boolean,
    val lines: List<String>,
    val mergedText: String,
    val boxCount: Int,
    val elapsedMs: Long,
    val note: String? = null,
    val textBoxes: List<ScreenTextBox> = emptyList(),
)

data class AsrResult(
    val ran: Boolean,
    val transcript: String,
    val audioDurSec: Float,
    val elapsedMs: Long,
    val note: String? = null,
)

data class TextResult(
    val available: Boolean,
    val featT: FloatArray,
    val sourceSummary: String,
    val rawCombinedText: String,
    val ocrText: String,
    val asrText: String,
    val a11yText: String,
    val charLen: Int,
    val sceneId: Int,
    val sceneName: String,
    val sceneConf: Float,
    val sceneProbs: Map<String, Float>,
    val aiTextProb: Float?,
    val aiTextNote: String?,
    val riskProb: Float,
    val riskFlagged: Boolean,
    // v3 新增：7 类涉老高危诈骗套路精准细分 + 概率分布 + 命中高危词（供手帐荧光笔圈画）
    val fraudTypeId: Int = 0,
    val fraudTypeName: String = "正常安全",
    val fraudTypeConf: Float = 0f,
    val fraudProbs: Map<String, Float> = emptyMap(),
    val matchedClueWords: List<String> = emptyList(),
)

data class TimelineSegmentSample(
    val shotId: Int,
    val visionProb: Float?,
    val audioProb: Float?,
    val level: VerdictLevel,
    val isShotCut: Boolean = false,
)

/**
 * 镜头感知混剪片段账本（SASTE - Shot-Aware Segmental Temporal Engine）：
 * 将“当前这一秒镜头是否 AI”与“整条视频是否夹带 AI 混剪片段”彻底解耦，
 * 既保证切镜头瞬时响应不拖尾，又防止实拍片段掩盖前面出现过的 AI 伪造段。
 */
data class SpliceLedgerSummary(
    val totalShots: Int = 1,
    val currentShotId: Int = 1,
    val shotCutJustHappened: Boolean = false,
    val aiSegmentCount: Int = 0,
    val aiFrameCount: Int = 0,
    val totalFrameCount: Int = 0,
    val peakVisionProb: Float = 0f,
    val peakAudioProb: Float = 0f,
    val hasMixedSplice: Boolean = false,
    val currentShotIsSafe: Boolean = true,
    val spliceNote: String = "",
    val timeline: List<TimelineSegmentSample> = emptyList(),
)

data class FusionVerdict(
    val level: VerdictLevel,
    val headline: String,
    val elderAdvice: String,
    val verifyTips: List<String>,
    val hasVision: Boolean,
    val hasAudio: Boolean,
    val visionProbSingle: Float?,
    val audioProbSingle: Float?,
    val visionProbGated: Float?,
    val audioProbGated: Float?,
    val jointProb: Float?,
    val visionThreshold: Float,
    val audioThreshold: Float,
    val visionWatchThreshold: Float,
    val audioWatchThreshold: Float,
    val m1SimpleAvg: Float?,
    val m1Alert: Boolean,
    val m2SplitAlert: Boolean,
    val m3GatedAlert: Boolean,
    val visionAlert: Boolean,
    val audioAlert: Boolean,
    // v3 扩展：音画后期温和提示 + 独立话术风险轨 + 静鉴滚动字幕与研发全量校准遥测
    val visionEffectNote: String? = null,
    val audioEffectNote: String? = null,
    val textRiskFlagged: Boolean = false,
    val textFraudTypeName: String? = null,
    val textRiskProb: Float? = null,
    val isV3Isolated: Boolean = false,
    val rollingSubtitle: String = "",
    val visionRawLogit: Float? = null,
    val audioRawLogit: Float? = null,
    val visionTemp: Float = 1.5f,
    val audioTemp: Float = 1.4f,
    val spliceSummary: SpliceLedgerSummary? = null,
    // v3.6 新增：视频跨帧时序运动伪影复核与声学 24 槽（125ms）局部热力图透传
    val temporalProb: Float? = null,
    val temporalAlert: Boolean = false,
    val temporalWatch: Boolean = false,
    val temporalFrameCount: Int = 0,
    val audioFrameRiskMap: FloatArray? = null,
)

data class PerfTelemetry(
    val totalMs: Long,
    val decodeMs: Long,
    val visionMs: Long,
    val audioMs: Long,
    val ocrMs: Long,
    val asrMs: Long,
    val textMs: Long,
    val fusionMs: Long,
    val pssMemoryMb: Float,
    val batteryTempC: Float,
    val activeTierName: String,
    val activeBackendLabel: String,
    val qnnDriverDetected: Boolean,
    val modelVersion: String,
)

data class FullDetectionReport(
    val id: String,
    val timestampMs: Long,
    val sourceLabel: String,
    val mediaType: String,
    val verdict: FusionVerdict,
    val vision: VisionResult?,
    val audio: AudioResult?,
    val ocr: OcrResult?,
    val asr: AsrResult?,
    val text: TextResult?,
    val telemetry: PerfTelemetry,
    val screenKeywordHighlights: List<ScreenKeywordHighlight> = emptyList(),
)

data class CalibrationConfig(
    val modelVersion: String = "SilentLens v3.6.1",
    val T_vs: Float = 2.1f,
    val T_as: Float = 1.35f,
    val T_vg: Float = 2.1f,
    val T_ag: Float = 1.35f,
    val T_j: Float = 1.0f,
    val T_vt: Float = 0.75f,
    val th_m1_avg: Float = 0.7965f,
    val th_m2_v: Float = 0.913f,
    val th_m2_a: Float = 0.72f,
    val th_m3_v: Float = 0.913f,
    val th_m3_a: Float = 0.72f,
    val th_m3_v_watch: Float = 0.76f,
    val th_m3_a_watch: Float = 0.52f,
    val th_vt_watch: Float = 0.86f,
    val th_vt_alert: Float = 0.94f,
    val th_text_risk: Float = 0.72f,
)
