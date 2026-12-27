package com.silvereye.app.accessibility

import com.silvereye.app.model.FullDetectionReport
import com.silvereye.app.model.SpliceLedgerSummary
import com.silvereye.app.model.VerdictLevel
import kotlin.math.max

/**
 * 三重无障碍通道状态（图标符号 + 清晰短语 + 语义级别，绝不单靠红绿区分，兼顾色弱）。
 */
enum class ChannelTone { SAFE, EFFECT_SAFE, WARN, DANGER, RESTRICTED, SKIPPED }

data class ChannelVisualBadge(
    val channelName: String,
    val iconGlyph: String,
    val statusPhrase: String,
    val detailSubtext: String,
    val tone: ChannelTone,
)

/**
 * 静鉴（SilentLens）分模态感官代偿与两段式胶囊语义模型。
 */
data class SensoryPresentation(
    /** 胶囊阶段 1：先出 AI 真假程度判断（如「疑似 AI · 86%」「实拍可信」「采样中…」） */
    val capsuleStage1Degree: String,
    /** 胶囊阶段 2：紧接着直接亮出问题所在（如「配音疑似 AI · 86%」「正常美颜 · 放心看」「命中神药话术」） */
    val capsuleStage2Issue: String,
    /** 主程度进度值（0..1，用于胶囊微进度条与无级颜色深浅） */
    val degreeScore: Float,
    /** 状态徽标文字（如「⚠ 仅配音异常」「✓ 实拍可信」） */
    val statusBadge: String,
    /** 展开卡片大白话主标题 */
    val mainTitle: String,
    /** 消除误报 / 视觉聚焦指引（直击 29.7% 误报焦虑） */
    val calmGuidance: String,
    /** 手帐便签短标签（如「正常美颜非AI」「异常只在配音」） */
    val journalSticker: String,
    /** 画面 / 声音 / 话术三轨无障碍详情 */
    val visionBadge: ChannelVisualBadge,
    val audioBadge: ChannelVisualBadge,
    val textBadge: ChannelVisualBadge,
    /** 实时滚动离线字幕（ASR 优先，回退 OCR） */
    val liveSubtitle: String,
    /** 命中的高危诈骗词（供手帐荧光笔圈画） */
    val highlightedWords: List<String>,
    /** 供无级震动引擎使用的驱动分数（0..1）与语义节奏 */
    val hapticScore: Float,
    val hapticSemantic: HapticSemantic?,
    /** 是否属于“仅画面异常”或“双轨异常”，用于控制普通模式手帐画面高亮框 */
    val shouldHighlightVisionOnScreen: Boolean,
    /** 是否处于高危需要二次重提醒 */
    val isHighRisk: Boolean,
    /** 镜头感知混剪片段账本（SASTE，供迷你时间轴色条与混剪提醒渲染） */
    val spliceSummary: SpliceLedgerSummary? = null,
    /** v3.5.1 声学 24 槽（125ms/格）局部伪造热力图与 Top-4 峰值 */
    val audioFrameRiskMap: FloatArray? = null,
    val audioLocalPeakProb: Float = 0f,
    /** v3.6 视频跨帧时序运动伪影复核（Sora/可灵类） */
    val videoTemporalProb: Float? = null,
    val videoTemporalFrames: Int = 0,
    val videoTemporalAlert: Boolean = false,
)

/**
 * 静鉴纯函数语义格式化器：
 * 将底层多模态推理报告（FullDetectionReport）映射为面向听障、重听与静音用户的两段式胶囊与手帐细节披露视图。
 */
object SensoryCompensationFormatter {

    fun format(report: FullDetectionReport?): SensoryPresentation {
        if (report == null) {
            return SensoryPresentation(
                capsuleStage1Degree = "静鉴守护中",
                capsuleStage2Issue = "等待视频画面",
                degreeScore = 0f,
                statusBadge = "◌ 离线待命",
                mainTitle = "静鉴正在离线守护当前屏幕",
                calmGuidance = "打开任意短视频，画面真伪、配音真伪与实时离线字幕会自动呈现在眼前。",
                journalSticker = "无声之处 · 明辨真伪",
                visionBadge = ChannelVisualBadge("画面", "◌", "等待画面", "打开视频自动识别", ChannelTone.SKIPPED),
                audioBadge = ChannelVisualBadge("配音", "◌", "等待人声", "自动过滤背景音乐", ChannelTone.SKIPPED),
                textBadge = ChannelVisualBadge("话术", "◌", "等待字幕", "离线转写防骗词", ChannelTone.SKIPPED),
                liveSubtitle = "",
                highlightedWords = emptyList(),
                hapticScore = 0f,
                hapticSemantic = null,
                shouldHighlightVisionOnScreen = false,
                isHighRisk = false,
            )
        }

        val v = report.verdict
        val vis = report.vision
        val aud = report.audio
        val txt = report.text

        val pv = v.visionProbGated
        val pa = v.audioProbGated
        val pr = txt?.riskProb ?: v.textRiskProb ?: 0f

        val isWarmup = v.level == VerdictLevel.INSUFFICIENT &&
            pv == null &&
            pa == null &&
            !v.textRiskFlagged &&
            (v.headline.contains("采样稳帧") || (txt == null && report.ocr?.mergedText.isNullOrBlank()))
        if (isWarmup) {
            return SensoryPresentation(
                capsuleStage1Degree = "稳帧采样中",
                capsuleStage2Issue = "正在听声看画…",
                degreeScore = 0f,
                statusBadge = "◌ 采样稳帧",
                mainTitle = "刚切到新视频，正在稳帧采样",
                calmGuidance = "静鉴会先过滤开头模糊与转场画面，约 1 秒后给出稳定结论，不乱跳警报。",
                journalSticker = "防误判稳帧中",
                visionBadge = ChannelVisualBadge("画面", "◌", "采样中", "过滤转场糊帧", ChannelTone.SKIPPED),
                audioBadge = ChannelVisualBadge("配音", "◌", "采音中", "Silero VAD 提纯人声", ChannelTone.SKIPPED),
                textBadge = ChannelVisualBadge("话术", "◌", "等待字幕", "后台异步转写中", ChannelTone.SKIPPED),
                liveSubtitle = v.rollingSubtitle.ifBlank { report.asr?.transcript.orEmpty() },
                highlightedWords = txt?.matchedClueWords.orEmpty(),
                hapticScore = 0f,
                hapticSemantic = null,
                shouldHighlightVisionOnScreen = false,
                isHighRisk = false,
            )
        }

        val vPct = pv?.let { (it * 100f).toInt().coerceIn(0, 99) }
        val aPct = pa?.let { (it * 100f).toInt().coerceIn(0, 99) }
        val maxAv = max(pv ?: 0f, pa ?: 0f)
        val maxPct = (maxAv * 100f).toInt().coerceIn(0, 99)

        val vWatch = pv != null && pv >= v.visionWatchThreshold
        val aWatch = pa != null && pa >= v.audioWatchThreshold

        // 正常后期定心丸判定（双保险：低风险 + 明确后期 + 未超安全门槛）
        val hasSafeVisionEffect = v.level == VerdictLevel.LOW && !v.visionAlert && !vWatch &&
            !v.visionEffectNote.isNullOrBlank()
        val hasSafeAudioEffect = v.level == VerdictLevel.LOW && !v.audioAlert && !aWatch &&
            !v.audioEffectNote.isNullOrBlank()
        val visionEffectShort = vis?.takeIf { it.available && it.effectId > 0 && it.effectConf >= 0.65f }
            ?.let { "${it.strengthName}${it.effectName}" } ?: ""
        val audioEffectShort = aud?.takeIf { it.available && it.effectId > 0 && it.effectConf >= 0.65f }
            ?.let { "${it.strengthName}${it.effectName}" } ?: ""

        // 1. 构造三轨无障碍详情徽章
        val vtProb = v.temporalProb ?: vis?.temporalProb
        val vtFrames = if (v.temporalFrameCount > 0) v.temporalFrameCount else (vis?.temporalFrameCount ?: 0)
        val vtPct = vtProb?.let { (it * 100f).toInt().coerceIn(0, 99) }
        val onlyTemporalVisionAlert = v.temporalAlert && (v.visionProbSingle == null || v.visionProbSingle < v.visionThreshold)

        val visionBadge = when {
            !v.hasVision -> ChannelVisualBadge(
                "画面", "◌", "已跳过", vis?.skipReason?.take(14) ?: "非实拍或纯文字页", ChannelTone.SKIPPED,
            )
            onlyTemporalVisionAlert -> ChannelVisualBadge(
                "画面", "✕", "时序 AI ${vtPct ?: vPct ?: 0}%",
                "跨 ${vtFrames} 帧运动伪影（Sora/可灵类）",
                ChannelTone.DANGER,
            )
            v.visionAlert -> ChannelVisualBadge(
                "画面", "✕", "疑似 AI ${vPct ?: 0}%",
                if (v.temporalAlert && vtPct != null) "单帧+时序(${vtPct}%)双确认" else if (visionEffectShort.isNotBlank()) "伴随 $visionEffectShort" else "检出生成/换脸特征",
                ChannelTone.DANGER,
            )
            v.temporalWatch && !vWatch -> ChannelVisualBadge(
                "画面", "!", "运动存疑 ${vtPct ?: 0}%",
                "跨 ${vtFrames} 帧纹理闪烁，建议核查",
                ChannelTone.WARN,
            )
            vWatch -> ChannelVisualBadge(
                "画面", "!", "轻度可疑 ${vPct ?: 0}%",
                if (visionEffectShort.isNotBlank()) "含 $visionEffectShort，建议核查" else "未达红线，可观察面部边缘",
                ChannelTone.WARN,
            )
            hasSafeVisionEffect -> ChannelVisualBadge(
                "画面", "✓", "实拍·正常后期",
                "${visionEffectShort.ifBlank { "常规美颜/调色" }}，非 AI",
                ChannelTone.EFFECT_SAFE,
            )
            else -> ChannelVisualBadge(
                "画面", "✓", "实拍可信",
                if (vtFrames >= 4 && vtPct != null) "单帧+跨${vtFrames}帧时序均正常" else "未见换脸或生成痕迹",
                ChannelTone.SAFE,
            )
        }

        val audioFrameMap = aud?.frameRiskMap ?: v.audioFrameRiskMap
        val audioLocalPeak = aud?.localPeakProb ?: 0f
        val hasAudioSplicePeak = audioFrameMap != null && audioLocalPeak >= v.audioThreshold

        val audioBadge = when {
            aud?.captureRestricted == true -> ChannelVisualBadge(
                "配音", "⊘", "限制听声", "当前软件或静音限制采音", ChannelTone.RESTRICTED,
            )
            !v.hasAudio -> ChannelVisualBadge(
                "配音", "◌", "无明显人声", "纯音乐/背景声已自动过滤", ChannelTone.SKIPPED,
            )
            v.audioAlert -> ChannelVisualBadge(
                "配音", "✕", "配音假 ${aPct ?: 0}%",
                if (hasAudioSplicePeak) "24槽声纹已定位局部 AI 拼接段" else "高度疑似 AI 克隆配音",
                ChannelTone.DANGER,
            )
            aWatch -> ChannelVisualBadge(
                "配音", "!", "配音存疑 ${aPct ?: 0}%",
                if (audioEffectShort.isNotBlank()) "含 $audioEffectShort" else "声学特征偏异常",
                ChannelTone.WARN,
            )
            hasSafeAudioEffect -> ChannelVisualBadge(
                "配音", "✓", "人声·正常后期",
                "${audioEffectShort.ifBlank { "常规混音/降噪" }}，非 AI",
                ChannelTone.EFFECT_SAFE,
            )
            else -> ChannelVisualBadge(
                "配音", "✓", "正常人声",
                "声纹自然，未见克隆痕迹",
                ChannelTone.SAFE,
            )
        }

        val clueWords = txt?.matchedClueWords.orEmpty()
        val fraudShort = v.textFraudTypeName?.substringBefore("/")?.take(6)
            ?: txt?.fraudTypeName?.substringBefore("/")?.take(6)
            ?: "高危话术"
        val textBadge = when {
            v.textRiskFlagged -> ChannelVisualBadge(
                "话术", "⚠", fraudShort,
                if (clueWords.isNotEmpty()) "命中「${clueWords.take(2).joinToString("、")}」" else "风险分 ${(pr * 100).toInt()}%",
                ChannelTone.DANGER,
            )
            clueWords.isNotEmpty() -> ChannelVisualBadge(
                "话术", "!", "含提醒词",
                "出现「${clueWords.take(2).joinToString("、")}」",
                ChannelTone.WARN,
            )
            txt != null -> ChannelVisualBadge(
                "话术", "✓", txt.sceneName.substringBefore("/"),
                "未命中高危诈骗话术",
                ChannelTone.SAFE,
            )
            else -> ChannelVisualBadge(
                "话术", "◌", "暂无文字", "识别到口播/字幕后自动核验", ChannelTone.SKIPPED,
            )
        }

        // 2. 计算实时滚动字幕（优先滚动 ASR，其次单次 ASR，再其次 OCR）
        val liveSubtitle = v.rollingSubtitle.ifBlank {
            report.asr?.transcript?.trim().orEmpty()
        }.ifBlank {
            report.ocr?.mergedText?.trim().orEmpty()
        }

        val splice = v.spliceSummary
        val hasMixedSplice = splice?.hasMixedSplice == true
        val spliceCount = splice?.aiSegmentCount ?: 0

        // 3. 按 6 大感官代偿场景生成两段式胶囊文案 + 展开卡大白话细节 + 无级震动语义
        val base = when {
            // 场景 3：音画双高危
            v.visionAlert && v.audioAlert -> SensoryPresentation(
                capsuleStage1Degree = "高危 AI · $maxPct%",
                capsuleStage2Issue = if (hasMixedSplice) "AI混剪·音画异常" else "音画均疑似 AI",
                degreeScore = maxAv,
                statusBadge = if (hasMixedSplice) "✕ AI 混剪双异常" else "✕ 音画双异常",
                mainTitle = if (hasMixedSplice) "当前片段高危：音画均疑似 AI 混剪" else "高危：画面与配音均疑似 AI 合成",
                calmGuidance = "视觉（${vPct ?: 0}%）与听觉（${aPct ?: 0}%）同时检出合成证据。请直接远离其中转账、保健品或领福利引导。",
                journalSticker = if (hasMixedSplice) "混剪片段高危 · 第 ${spliceCount} 段" else "双轨高危 · 切勿轻信",
                visionBadge = visionBadge,
                audioBadge = audioBadge,
                textBadge = textBadge,
                liveSubtitle = liveSubtitle,
                highlightedWords = clueWords,
                hapticScore = maxAv,
                hapticSemantic = HapticSemantic.BOTH_AV_AI,
                shouldHighlightVisionOnScreen = true,
                isHighRisk = true,
                spliceSummary = splice,
            )

            // 场景 1：仅声音高危（听障最容易漏检的假配音！）
            v.audioAlert && !v.visionAlert -> SensoryPresentation(
                capsuleStage1Degree = "疑似 AI · ${aPct ?: maxPct}%",
                capsuleStage2Issue = "配音疑似 AI · ${aPct ?: maxPct}%",
                degreeScore = pa ?: maxAv,
                statusBadge = "⚠ 仅配音异常",
                mainTitle = "画面可信 · 异常仅在配音",
                calmGuidance = "人物画面符合真实拍摄，无需反复怀疑人物长相；真正风险藏在听不见的 AI 合成配音里（常见于盗用真专家画面配假声音）。",
                journalSticker = "画面是真的 · 问题在配音",
                visionBadge = visionBadge,
                audioBadge = audioBadge,
                textBadge = textBadge,
                liveSubtitle = liveSubtitle,
                highlightedWords = clueWords,
                hapticScore = pa ?: maxAv,
                hapticSemantic = HapticSemantic.AUDIO_ONLY_AI,
                shouldHighlightVisionOnScreen = false,
                isHighRisk = true,
                spliceSummary = splice,
            )

            // 场景 2：仅画面高危
            v.visionAlert && !v.audioAlert -> SensoryPresentation(
                capsuleStage1Degree = "疑似 AI · ${vPct ?: maxPct}%",
                capsuleStage2Issue = when {
                    hasMixedSplice -> "AI混剪片段 · ${vPct ?: maxPct}%"
                    onlyTemporalVisionAlert -> "运动时序 AI · ${vtPct ?: vPct ?: maxPct}%"
                    else -> "画面疑似换脸 · ${vPct ?: maxPct}%"
                },
                degreeScore = pv ?: maxAv,
                statusBadge = when {
                    hasMixedSplice -> "⚠ 当前为 AI 混剪段"
                    onlyTemporalVisionAlert -> "⚠ 跨帧时序异常"
                    else -> "⚠ 仅画面异常"
                },
                mainTitle = when {
                    hasMixedSplice -> "当前切入 AI 混剪片段 · 请核查画面"
                    onlyTemporalVisionAlert -> "跨帧运动异常 · 疑似 AI 文生视频"
                    else -> "声音正常 · 请重点核查画面"
                },
                calmGuidance = when {
                    hasMixedSplice -> "${splice?.spliceNote.orEmpty()}。眼前正在播放的片段检出明显 AI 生成/换脸特征（${vPct ?: 0}%），切勿将拼接片段当成实拍证据。"
                    onlyTemporalVisionAlert -> "单帧画质虽逼真，但跨 $vtFrames 帧运动差分复核检出显著 AI 生成视频伪影（${vtPct ?: vPct ?: 0}%，常见于 Sora/可灵类文生视频），请核实来源。"
                    v.hasAudio -> "配音通道未见克隆痕迹，但画面检出明显 AI 生成/换脸特征（${vPct ?: 0}%），请重点观察面部边缘与口型。"
                    else -> "当前无明显人声，画面检出明显 AI 生成/换脸特征（${vPct ?: 0}%），请勿轻信出镜身份。"
                },
                journalSticker = when {
                    hasMixedSplice -> "AI 混剪片段 · 切勿轻信"
                    onlyTemporalVisionAlert -> "时序运动异常 · 疑似文生视频"
                    else -> "重点核查画面 · 疑似换脸"
                },
                visionBadge = visionBadge,
                audioBadge = audioBadge,
                textBadge = textBadge,
                liveSubtitle = liveSubtitle,
                highlightedWords = clueWords,
                hapticScore = pv ?: maxAv,
                hapticSemantic = HapticSemantic.VISION_ONLY_AI,
                shouldHighlightVisionOnScreen = true,
                isHighRisk = true,
                spliceSummary = splice,
            )

            // 场景 6A：独立涉诈话术预警（音画正常但话术高危）
            v.textRiskFlagged -> {
                val riskPct = (pr * 100f).toInt().coerceIn(50, 99)
                SensoryPresentation(
                    capsuleStage1Degree = "话术高危 · $riskPct%",
                    capsuleStage2Issue = "命中 · $fraudShort",
                    degreeScore = max(maxAv, pr),
                    statusBadge = "⚠ 涉诈话术预警",
                    mainTitle = "音画未见造假 · 但命中【$fraudShort】",
                    calmGuidance = "即使真人出镜也可能存在诱导推销！下方字幕已用荧光笔圈出关键风险词，切勿私加微信、停药或转账。",
                    journalSticker = "真人也防骗 · 圈出高危话术",
                    visionBadge = visionBadge,
                    audioBadge = audioBadge,
                    textBadge = textBadge,
                    liveSubtitle = liveSubtitle,
                    highlightedWords = clueWords,
                    hapticScore = pr.coerceIn(0.55f, 1.0f),
                    hapticSemantic = HapticSemantic.TEXT_RISK,
                    shouldHighlightVisionOnScreen = false,
                    isHighRisk = pr >= 0.85f,
                    spliceSummary = splice,
                )
            }

            // 场景 6B：中度警示（50%..红线之间，触发轻柔无级震动提示）
            v.level == VerdictLevel.MEDIUM -> {
                val audioMoreSuspicious = (pa ?: 0f) > (pv ?: 0f)
                val issueLabel = when {
                    aWatch && vWatch -> "音画略异常 · $maxPct%"
                    audioMoreSuspicious && aWatch -> "配音略存疑 · ${aPct ?: maxPct}%"
                    vWatch -> "画面略存疑 · ${vPct ?: maxPct}%"
                    else -> "建议核实 · $maxPct%"
                }
                val effNote = listOfNotNull(v.visionEffectNote, v.audioEffectNote).joinToString(" · ")
                SensoryPresentation(
                    capsuleStage1Degree = "轻度存疑 · $maxPct%",
                    capsuleStage2Issue = issueLabel,
                    degreeScore = maxAv,
                    statusBadge = "! 建议谨慎核实",
                    mainTitle = if (audioMoreSuspicious && aWatch) "配音发现轻度异常特征" else "画面发现轻度异常特征",
                    calmGuidance = if (effNote.isNotBlank()) {
                        "检测到 $effNote 及轻度异常特征，尚未达到 AI 造假红线；如涉及花钱或健康建议，请多方核实。"
                    } else {
                        "未达到 AI 造假高危红线，可能是重度压缩、特殊滤镜或局部合成；请结合下方字幕谨慎判断。"
                    },
                    journalSticker = "边界观察 · 结合字幕核实",
                    visionBadge = visionBadge,
                    audioBadge = audioBadge,
                    textBadge = textBadge,
                    liveSubtitle = liveSubtitle,
                    highlightedWords = clueWords,
                    hapticScore = maxAv,
                    hapticSemantic = when {
                        aWatch && vWatch -> HapticSemantic.BOTH_AV_AI
                        audioMoreSuspicious && aWatch -> HapticSemantic.AUDIO_ONLY_AI
                        vWatch -> HapticSemantic.VISION_ONLY_AI
                        else -> null
                    },
                    shouldHighlightVisionOnScreen = vWatch,
                    isHighRisk = false,
                    spliceSummary = splice,
                )
            }

            // 场景 4B：当前镜头已切回实拍，但本视频含已确认的 AI 混剪片段（不误震、不乱划真人，但诚实保留混剪提醒！）
            hasMixedSplice -> {
                val peakPct = (max(splice?.peakVisionProb ?: 0f, splice?.peakAudioProb ?: 0f) * 100f).toInt().coerceIn(0, 99)
                SensoryPresentation(
                    capsuleStage1Degree = "当前实拍",
                    capsuleStage2Issue = "含${spliceCount}段AI混剪 · 峰${peakPct}%",
                    degreeScore = maxAv,
                    statusBadge = "⚠ 含 AI 混剪片段",
                    mainTitle = "当前镜头实拍 · 但本视频含 AI 混剪",
                    calmGuidance = "${splice?.spliceNote.orEmpty()}。眼前这一段符合常规实拍（已停止震动），但整条视频夹带了拼接 AI 片段，请查看下方分段色条。",
                    journalSticker = "当前实拍 · 前段含 AI 混剪",
                    visionBadge = visionBadge,
                    audioBadge = audioBadge,
                    textBadge = textBadge,
                    liveSubtitle = liveSubtitle,
                    highlightedWords = clueWords,
                    hapticScore = 0f,
                    hapticSemantic = null,
                    shouldHighlightVisionOnScreen = false,
                    isHighRisk = false,
                    spliceSummary = splice,
                )
            }

            // 场景 4：双轨安全 + 识别出正常美颜/声音后期（专门破除 29.7% 误报焦虑的定心丸！）
            hasSafeVisionEffect || hasSafeAudioEffect -> {
                val effDesc = listOfNotNull(
                    visionEffectShort.takeIf { it.isNotBlank() },
                    audioEffectShort.takeIf { it.isNotBlank() },
                ).joinToString(" / ").ifBlank { "常规美颜后期" }
                SensoryPresentation(
                    capsuleStage1Degree = "实拍可信 · 低风险",
                    capsuleStage2Issue = "$effDesc · 非AI",
                    degreeScore = maxAv,
                    statusBadge = "✓ 实拍可信",
                    mainTitle = "实拍可信（含正常后期，非 AI 伪造）",
                    calmGuidance = "已识别出常规拍摄后期（$effDesc），未见 AI 换脸或克隆证据，不必因为磨皮或滤镜而怀疑真实性。",
                    journalSticker = "定心丸 · 正常后期非 AI",
                    visionBadge = visionBadge,
                    audioBadge = audioBadge,
                    textBadge = textBadge,
                    liveSubtitle = liveSubtitle,
                    highlightedWords = clueWords,
                    hapticScore = 0f,
                    hapticSemantic = null,
                    shouldHighlightVisionOnScreen = false,
                    isHighRisk = false,
                    spliceSummary = splice,
                )
            }

            // 场景 5：纯实拍双轨安全（或音频受限时诚实提示）
            else -> {
                val restricted = aud?.captureRestricted == true
                SensoryPresentation(
                    capsuleStage1Degree = if (restricted) "画面可信" else "音画可信",
                    capsuleStage2Issue = if (restricted) "限制听声·仅验画" else "未见 AI 合成",
                    degreeScore = maxAv,
                    statusBadge = if (restricted) "✓ 画面可信" else "✓ 音画可信",
                    mainTitle = if (restricted) "画面符合实拍 · 配音暂受限" else "音画均未见 AI 合成痕迹",
                    calmGuidance = if (restricted) {
                        "当前画面符合常规实拍；但系统静音或当前软件限制采音，暂无法代偿检测配音，请结合画面字幕判断。"
                    } else {
                        "画面与声音特征均符合常规实拍，无需额外怀疑画面真实性。"
                    },
                    journalSticker = if (restricted) "当前软件限制听声" else "常规实拍 · 安心观看",
                    visionBadge = visionBadge,
                    audioBadge = audioBadge,
                    textBadge = textBadge,
                    liveSubtitle = liveSubtitle,
                    highlightedWords = clueWords,
                    hapticScore = 0f,
                    hapticSemantic = null,
                    shouldHighlightVisionOnScreen = false,
                    isHighRisk = false,
                    spliceSummary = splice,
                )
            }
        }
        return base.copy(
            audioFrameRiskMap = audioFrameMap,
            audioLocalPeakProb = audioLocalPeak,
            videoTemporalProb = vtProb,
            videoTemporalFrames = vtFrames,
            videoTemporalAlert = v.temporalAlert,
        )
    }
}
