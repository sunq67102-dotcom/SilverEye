package com.silvereye.app.engine

import com.silvereye.app.model.FusionVerdict
import com.silvereye.app.model.SpliceLedgerSummary
import com.silvereye.app.model.TimelineSegmentSample
import com.silvereye.app.model.VerdictLevel
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * 镜头感知稳健确认状态机（SASTE v2 - Shot-Aware Sequential Confirmation Engine, v3.6.1）：
 * 在“稳如老版本（极低误报）”与“不漏短混剪（不被长实拍平均稀释）”之间达成最优平衡：
 * 1. 真硬切清窗但绝不 0 帧直爆（Shot-Cut Reset + Confirm Gate）：
 *    仅在明确镜头硬切（shotCutScore >= 0.34）时清空旧镜头视觉滑窗（防混剪被实拍平均稀释），
 *    但新镜头第 1 帧严禁直接拉红灯！切回实拍 0 帧快速回落止震，切入可疑画面先温和试探并经连续多帧确认后才亮红灯；
 * 2. 滑窗中位数 + 缓速 EMA 双重抗毛刺（Median-Anchored Robust Tracking）：
 *    视觉与声学均采用 4 帧滑窗中位数锚定 EMA，1 帧/1 窗极端误判毛刺（哪怕飙至 0.99）均被中位数直接压平；
 * 3. 序贯连续确认门禁（Zero Single-Frame/Single-Window Red Flash）：
 *    升级进入 HIGH 红灯常规需连续 3 周期稳健达标，极强清晰信号也至少需连续 2 周期确认，彻底杜绝单点乱爆红；
 * 4. 纯净混剪账本：仅统计通过多帧确认进入 HIGH 的片段，单帧偶发抖动绝不污染“含 AI 混剪”标签。
 */
class LiveTemporalSmoother(
    private val intraShotAlpha: Float = 0.45f,
    private val burstConvergeAlpha: Float = 0.68f,
    private val glitchProbeAlpha: Float = 0.22f,
    private val audioAlpha: Float = 0.36f,
    private val windowSize: Int = 4,
    private val hysteresisMargin: Float = 0.05f,
    private val shotCutThreshold: Float = 0.34f,
    private val upgradeConfirmFrames: Int = 3,
    private val downgradeConfirmFrames: Int = 2,
    private val warmupMinFrames: Int = 2,
    private val warmupMaxMs: Long = 1100L,
    private val maxTimelineSamples: Int = 28,
) {
    private val vHist = ArrayDeque<Float>()
    private val aHist = ArrayDeque<Float>()
    private var emaV: Float? = null
    private var emaA: Float? = null

    private var frameCount = 0
    private var shotFrameCount = 0
    private var currentShotId = 1
    private var firstSampleAtMs = 0L
    private var stableLevel: VerdictLevel = VerdictLevel.LOW
    private var upgradeStreak = 0
    private var downgradeStreak = 0
    private var pendingTarget: VerdictLevel? = null
    private var textRiskStreak = 0
    private var noAudioStreak = 0

    // 视频级混剪片段账本（跨镜头累计，切视频时随 reset() 清零）
    private val timeline = ArrayDeque<TimelineSegmentSample>()
    private var totalValidFrames = 0
    private var safeFrameCount = 0
    private var aiFrameCount = 0
    private var aiSegmentCount = 0
    private var inAiSegment = false
    private var peakVisionProb = 0f
    private var peakAudioProb = 0f

    @Synchronized
    fun reset() {
        vHist.clear()
        aHist.clear()
        emaV = null
        emaA = null
        frameCount = 0
        shotFrameCount = 0
        currentShotId = 1
        firstSampleAtMs = 0L
        stableLevel = VerdictLevel.LOW
        upgradeStreak = 0
        downgradeStreak = 0
        pendingTarget = null
        textRiskStreak = 0
        noAudioStreak = 0
        timeline.clear()
        totalValidFrames = 0
        safeFrameCount = 0
        aiFrameCount = 0
        aiSegmentCount = 0
        inAiSegment = false
        peakVisionProb = 0f
        peakAudioProb = 0f
    }

    @Synchronized
    fun smoothVerdict(
        raw: FusionVerdict,
        visionQuality: Float = 1.0f,
        shotCutScore: Float = 0f,
    ): FusionVerdict {
        if (!raw.hasVision && !raw.hasAudio) {
            return raw
        }
        val nowMs = System.currentTimeMillis()
        if (frameCount == 0) {
            firstSampleAtMs = nowMs
        }
        frameCount++

        val vRaw = raw.visionProbGated
        val aRaw = raw.audioProbGated
        val thV = raw.visionThreshold
        val thA = raw.audioThreshold
        val thVW = raw.visionWatchThreshold
        val thAW = raw.audioWatchThreshold

        // 1. 镜头硬切感知：只在有有效视觉通道且非首帧时触发，瞬间清空旧镜头视觉缓存，绝不把真假镜头混在一起平均！
        val isShotCut = frameCount > 1 && vRaw != null && shotCutScore >= shotCutThreshold
        if (isShotCut) {
            currentShotId++
            vHist.clear()
            emaV = null
            shotFrameCount = 0
            upgradeStreak = 0
            downgradeStreak = 0
            pendingTarget = null
        }

        if (vRaw != null) {
            shotFrameCount++
            pushWindow(vHist, vRaw)
        }
        if (aRaw != null) {
            noAudioStreak = 0
            pushWindow(aHist, aRaw)
        } else {
            // 连续 2 帧无有效人声（如切入纯 BGM/静音段）立即清空旧音频缓存，防止旧高分残留锁死显示
            noAudioStreak++
            if (noAudioStreak >= 2) {
                aHist.clear()
                emaA = null
            }
        }

        // 2. 稳帧预热期：动态视频至少看 2 帧稳住开场防片头/转场误判（绝不因首帧单点高分提前破门爆红！）
        val elapsedSinceFirst = if (firstSampleAtMs > 0L) (nowMs - firstSampleAtMs) else 0L
        val vStrongTh = thV + (1f - thV) * 0.52f
        val aStrongTh = thA + (1f - thA) * 0.58f
        val warmupReady = frameCount >= warmupMinFrames ||
            raw.textRiskFlagged ||
            (frameCount >= 1 && elapsedSinceFirst >= warmupMaxMs)
        if (!warmupReady) {
            return raw.copy(
                level = VerdictLevel.INSUFFICIENT,
                headline = "正在采样稳帧分析…",
                elderAdvice = "刚切换到新画面，正在采集清晰画面与有效人声以防开头片头/转场误判（约 1 秒后出结果）。",
                visionProbGated = null,
                audioProbGated = null,
                m3GatedAlert = false,
                visionAlert = false,
                audioAlert = false,
            )
        }

        // 3. 同镜头视觉中位数锚定 + 自适应跟踪（硬切清旧窗，绝不混平均；同镜头抗单帧极端误判！）
        var softCutUp = false
        var softCutDown = false
        val smoothV = if (vRaw != null) {
            val prev = emaV
            val nextEma = if (prev == null) {
                vRaw
            } else {
                val delta = abs(vRaw - prev)
                val prevFrame = if (vHist.size >= 2) vHist[vHist.size - 2] else prev
                val consecutiveSameDirection = vHist.size >= 2 &&
                    ((vRaw - prev) * (prevFrame - prev) > 0f) &&
                    abs(prevFrame - prev) >= 0.14f
                if (vHist.size >= 2 && vRaw >= thV && prevFrame >= thV && prev < thV && visionQuality >= 0.65f) {
                    softCutUp = true
                    0.5f * (vRaw + prevFrame)
                } else if (vHist.size >= 2 && vRaw < thVW && prevFrame < thVW && prev >= thVW) {
                    softCutDown = true
                    0.5f * (vRaw + prevFrame)
                } else {
                    val effAlpha = when {
                        visionQuality < 0.60f -> min(glitchProbeAlpha, intraShotAlpha * 0.45f)
                        consecutiveSameDirection && delta >= 0.18f -> burstConvergeAlpha
                        shotFrameCount >= 3 && delta >= 0.28f && !consecutiveSameDirection -> glitchProbeAlpha
                        else -> intraShotAlpha
                    }
                    effAlpha * vRaw + (1f - effAlpha) * prev
                }
            }
            emaV = nextEma
            if (vHist.size >= 3 && !softCutUp && !softCutDown) {
                0.55f * nextEma + 0.45f * windowMedian(vHist)
            } else {
                nextEma
            }
        } else {
            emaV
        }

        // 4. 声学稳健多窗跟踪（中位数锚定 + 缓速 EMA，彻底过滤抖音突发鼓点/电音/笑声单窗误报！）
        val smoothA = if (aRaw != null) {
            val prev = emaA
            val nextEma = if (prev == null) {
                aRaw
            } else {
                val delta = abs(aRaw - prev)
                val prevFrame = if (aHist.size >= 2) aHist[aHist.size - 2] else prev
                val consecutiveSame = aHist.size >= 2 && ((aRaw - prev) * (prevFrame - prev) > 0f) && abs(prevFrame - prev) >= 0.12f
                val effAlpha = when {
                    consecutiveSame && delta >= 0.18f -> 0.56f
                    aRaw > prev && delta >= 0.25f && !consecutiveSame -> 0.22f
                    else -> audioAlpha
                }
                effAlpha * aRaw + (1f - effAlpha) * prev
            }
            emaA = nextEma
            if (aHist.size >= 3) {
                0.50f * nextEma + 0.50f * windowMedian(aHist)
            } else {
                nextEma
            }
        } else {
            emaA
        }

        // 5. 序贯连续确认状态跃迁（SASTE v2 核心防爆红机制）：
        //    - 切回实拍允许快速回落（零拖尾、立刻止震）；
        //    - 升级进 HIGH 红灯绝不允许任何单帧/单窗直报！至少连续 2 帧（极强清晰证据）或 3 帧（常规超红线）确认！
        val highEnter = (smoothV != null && smoothV >= thV) || (smoothA != null && smoothA >= thA)
        val highStay = (smoothV != null && smoothV >= (thV - hysteresisMargin)) ||
            (smoothA != null && smoothA >= (thA - hysteresisMargin))
        val medEnter = (smoothV != null && smoothV >= thVW) || (smoothA != null && smoothA >= thAW)
        val medStay = (smoothV != null && smoothV >= (thVW - hysteresisMargin)) ||
            (smoothA != null && smoothA >= (thAW - hysteresisMargin))

        if (isShotCut || softCutDown) {
            val aHighSustained = smoothA != null && smoothA >= thA && aHist.size >= 2 && aHist.takeLast(2).all { it >= thA }
            val aMed = smoothA != null && smoothA >= thAW
            val vSuspicious = smoothV != null && smoothV >= thVW
            stableLevel = when {
                aHighSustained -> VerdictLevel.HIGH
                aMed || vSuspicious -> VerdictLevel.MEDIUM
                else -> VerdictLevel.LOW
            }
            downgradeStreak = 0
            if (smoothV != null && smoothV >= thV && visionQuality >= 0.65f && stableLevel != VerdictLevel.HIGH) {
                // 新镜头首帧冲高：先停在 MEDIUM 温和观察并记第 1 票，等后续连续帧确认后才爆红！
                pendingTarget = VerdictLevel.HIGH
                upgradeStreak = 1
            } else {
                upgradeStreak = 0
                pendingTarget = null
            }
        } else {
            val desired = when (stableLevel) {
                VerdictLevel.INSUFFICIENT, VerdictLevel.LOW -> when {
                    highEnter -> VerdictLevel.HIGH
                    medEnter -> VerdictLevel.MEDIUM
                    else -> VerdictLevel.LOW
                }
                VerdictLevel.MEDIUM -> when {
                    highEnter -> VerdictLevel.HIGH
                    medStay -> VerdictLevel.MEDIUM
                    else -> VerdictLevel.LOW
                }
                VerdictLevel.HIGH -> when {
                    highStay -> VerdictLevel.HIGH
                    medStay -> VerdictLevel.MEDIUM
                    else -> VerdictLevel.LOW
                }
            }

            val curRank = rank(stableLevel)
            val desRank = rank(desired)
            if (desRank > curRank) {
                downgradeStreak = 0
                if (pendingTarget == desired) {
                    upgradeStreak++
                } else {
                    pendingTarget = desired
                    upgradeStreak = 1
                }
                val strongClearSignal = (smoothV != null && smoothV >= vStrongTh && visionQuality >= 0.65f) ||
                    (smoothA != null && smoothA >= aStrongTh)
                // 关键防误报铁律：升级进 HIGH 绝不 1 帧直爆（极强清晰信号需连续 >=2 帧，常规需连续 >=3 帧）；
                // 升级进温和观察态 MEDIUM 保持 2 帧确认（不震动/不划红框）。
                val need = when {
                    desired == VerdictLevel.HIGH && (strongClearSignal || softCutUp) -> 2
                    desired == VerdictLevel.HIGH -> upgradeConfirmFrames
                    else -> 2
                }
                if (upgradeStreak >= need) {
                    stableLevel = desired
                    upgradeStreak = 0
                    pendingTarget = null
                } else if (desired == VerdictLevel.HIGH && stableLevel == VerdictLevel.LOW && upgradeStreak >= 1 && (strongClearSignal || softCutUp)) {
                    // 高危确认倒计时期间先柔和切入 MEDIUM 提醒“正在复核”，不爆红不误震
                    stableLevel = VerdictLevel.MEDIUM
                }
            } else if (desRank < curRank) {
                upgradeStreak = 0
                if (pendingTarget == desired) {
                    downgradeStreak++
                } else {
                    pendingTarget = desired
                    downgradeStreak = 1
                }
                val clearDropToSafe = desired == VerdictLevel.LOW &&
                    (smoothV == null || smoothV < thVW - 0.12f) &&
                    (smoothA == null || smoothA < thAW - 0.12f)
                val need = if (clearDropToSafe) 1 else downgradeConfirmFrames
                if (downgradeStreak >= need) {
                    stableLevel = desired
                    downgradeStreak = 0
                    pendingTarget = null
                }
            } else {
                upgradeStreak = 0
                downgradeStreak = 0
                pendingTarget = null
            }
        }

        val vAlert = smoothV != null && smoothV >= thV && stableLevel == VerdictLevel.HIGH
        val aAlert = smoothA != null && smoothA >= thA && stableLevel == VerdictLevel.HIGH

        // 6. 独立话术预警连续 2 帧防抖（保持严格物理隔离）
        if (raw.textRiskFlagged) {
            textRiskStreak = min(10, textRiskStreak + 1)
        } else {
            textRiskStreak = max(0, textRiskStreak - 1)
        }
        val confirmedTextRisk = textRiskStreak >= 2

        // 7. 更新视频级混剪片段账本（不因切回实拍而遗忘前面夹带的 AI 混剪片段！）
        val spliceSummary = updateSpliceLedger(
            smoothV = smoothV,
            smoothA = smoothA,
            level = stableLevel,
            isShotCut = isShotCut,
        )

        val (headline, baseAdvice) = buildStableTexts(
            level = stableLevel,
            vAlert = vAlert,
            aAlert = aAlert,
            visionEffectNote = raw.visionEffectNote,
            audioEffectNote = raw.audioEffectNote,
            spliceSummary = spliceSummary,
        )
        val fullAdvice = if (confirmedTextRisk) {
            val fTag = raw.textFraudTypeName?.takeIf { it.isNotBlank() && it != "正常安全" } ?: "疑似涉诈话术"
            val rPct = raw.textRiskProb?.let { "${(it * 100).toInt()}%" } ?: ""
            "$baseAdvice\n【独立话术预警】命中「$fTag」($rPct)：切勿私加微信、转账或透露验证码，请先核实官方信息！"
        } else {
            baseAdvice
        }
        return raw.copy(
            level = stableLevel,
            headline = headline,
            elderAdvice = fullAdvice,
            visionProbGated = smoothV,
            audioProbGated = smoothA,
            m3GatedAlert = stableLevel == VerdictLevel.HIGH,
            visionAlert = vAlert,
            audioAlert = aAlert,
            textRiskFlagged = confirmedTextRisk,
            textFraudTypeName = if (confirmedTextRisk) raw.textFraudTypeName else null,
            spliceSummary = spliceSummary,
        )
    }

    private fun updateSpliceLedger(
        smoothV: Float?,
        smoothA: Float?,
        level: VerdictLevel,
        isShotCut: Boolean,
    ): SpliceLedgerSummary {
        totalValidFrames++
        if (smoothV != null && smoothV > peakVisionProb) peakVisionProb = smoothV
        if (smoothA != null && smoothA > peakAudioProb) peakAudioProb = smoothA

        val isAiFrame = level == VerdictLevel.HIGH
        if (isAiFrame) {
            aiFrameCount++
            if (!inAiSegment) {
                inAiSegment = true
                aiSegmentCount++
            }
        } else {
            if (level == VerdictLevel.LOW) {
                safeFrameCount++
                inAiSegment = false
            }
        }

        timeline.addLast(
            TimelineSegmentSample(
                shotId = currentShotId,
                visionProb = smoothV,
                audioProb = smoothA,
                level = level,
                isShotCut = isShotCut,
            ),
        )
        while (timeline.size > maxTimelineSamples) {
            timeline.removeFirst()
        }

        val hasMixedSplice = aiSegmentCount >= 1 && safeFrameCount >= 1
        val currentShotIsSafe = level == VerdictLevel.LOW
        val aiRatioPct = if (totalValidFrames > 0) ((aiFrameCount * 100f) / totalValidFrames).toInt().coerceIn(1, 100) else 0
        val peakPct = (max(peakVisionProb, peakAudioProb) * 100f).toInt().coerceIn(0, 99)

        val note = when {
            hasMixedSplice && currentShotIsSafe ->
                "当前镜头实拍 · 但本视频含 ${aiSegmentCount} 段 AI 混剪（占比 ${aiRatioPct}% · 峰值 ${peakPct}%）"
            hasMixedSplice && !currentShotIsSafe ->
                "当前处于 AI 混剪片段（累计 ${aiSegmentCount} 段 · 峰值 ${peakPct}%）"
            aiSegmentCount >= 1 ->
                "持续检出 AI 合成片段（峰值 ${peakPct}%）"
            else -> ""
        }

        return SpliceLedgerSummary(
            totalShots = currentShotId,
            currentShotId = currentShotId,
            shotCutJustHappened = isShotCut,
            aiSegmentCount = aiSegmentCount,
            aiFrameCount = aiFrameCount,
            totalFrameCount = totalValidFrames,
            peakVisionProb = peakVisionProb,
            peakAudioProb = peakAudioProb,
            hasMixedSplice = hasMixedSplice,
            currentShotIsSafe = currentShotIsSafe,
            spliceNote = note,
            timeline = timeline.toList(),
        )
    }

    private fun buildStableTexts(
        level: VerdictLevel,
        vAlert: Boolean,
        aAlert: Boolean,
        visionEffectNote: String?,
        audioEffectNote: String?,
        spliceSummary: SpliceLedgerSummary,
    ): Pair<String, String> {
        val effNote = listOfNotNull(visionEffectNote, audioEffectNote).joinToString(" · ")
        return when (level) {
            VerdictLevel.HIGH -> when {
                vAlert && aAlert -> Pair(
                    if (spliceSummary.hasMixedSplice) "当前片段高危：音画均疑似 AI 混剪" else "高度疑似 AI 全合成视频（画面与配音均异常）",
                    "当前镜头检测到画面与配音均存在明显 AI 合成特征，切勿轻信其中的承诺或导流信息！",
                )
                aAlert && !vAlert -> Pair(
                    "警惕：当前画面似实拍，但配音高度疑似 AI 合成！",
                    "当前声音高度疑似 AI 配音（常见于盗用实拍画面配假解说），涉及转账或消费前请务必核实官方来源！",
                )
                else -> Pair(
                    if (spliceSummary.hasMixedSplice) "警惕：当前切入 AI 生成/换脸混剪片段！" else "警惕：画面高度疑似 AI 生成或换脸！",
                    if (spliceSummary.hasMixedSplice) {
                        "本视频为实拍与 AI 混剪内容，当前正在播放的片段检出明显 AI 生成或换脸痕迹，请勿将拼接画面当作实拍证据。"
                    } else {
                        "当前镜头存在明显 AI 生成或换脸痕迹，即使声音像真人，也请核实发布者官方身份。"
                    },
                )
            }
            VerdictLevel.MEDIUM -> Pair(
                "当前片段发现轻度 AI 特征，建议谨慎核实",
                if (effNote.isNotBlank()) {
                    "当前片段检出轻度异常与后期修饰（$effNote），尚未达高危红线；涉及消费、医疗或投资决策请多方核实。"
                } else {
                    "当前片段检出一定程度的合成、重度美颜或变声痕迹（未达高危红线），请结合上下文与来源核实。"
                },
            )
            VerdictLevel.LOW -> when {
                spliceSummary.hasMixedSplice -> Pair(
                    "当前镜头实拍 · 但本视频夹带 AI 混剪片段",
                    "${spliceSummary.spliceNote}。眼前这段画面符合常规实拍，但整条视频包含拼接的 AI 片段，请结合时间轴谨慎甄别。",
                )
                effNote.isNotBlank() -> Pair(
                    "未见 AI 伪造（检测到正常后期）",
                    "当前镜头为正常真人后期（$effNote），未见 AI 换脸/克隆痕迹。涉及转账与消费仍请谨慎。",
                )
                else -> Pair(
                    "未见明显 AI 合成痕迹",
                    "当前镜头音画特征符合常规实拍。涉及转账、医疗或高收益承诺仍请保持谨慎。",
                )
            }
            VerdictLevel.INSUFFICIENT -> Pair(
                "音画证据不足，正在持续采样",
                "当前画面或有效人声样本不足，请继续播放片刻。",
            )
        }
    }

    private fun pushWindow(q: ArrayDeque<Float>, v: Float) {
        q.addLast(v)
        while (q.size > windowSize) q.removeFirst()
    }

    private fun windowMedian(q: ArrayDeque<Float>): Float {
        if (q.isEmpty()) return 0f
        val s = q.sorted()
        val m = s.size / 2
        return if (s.size % 2 == 1) s[m] else 0.5f * (s[m - 1] + s[m])
    }

    private fun rank(lv: VerdictLevel): Int = when (lv) {
        VerdictLevel.INSUFFICIENT -> 0
        VerdictLevel.LOW -> 1
        VerdictLevel.MEDIUM -> 2
        VerdictLevel.HIGH -> 3
    }
}
