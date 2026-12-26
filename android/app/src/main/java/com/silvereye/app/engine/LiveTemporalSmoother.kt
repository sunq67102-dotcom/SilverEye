package com.silvereye.app.engine

import com.silvereye.app.model.FusionVerdict
import com.silvereye.app.model.SpliceLedgerSummary
import com.silvereye.app.model.TimelineSegmentSample
import com.silvereye.app.model.VerdictLevel
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * 镜头感知分段鉴伪状态机（SASTE - Shot-Aware Segmental Temporal Engine）：
 * 专门攻克“混剪视频（实拍与 AI 片段交替穿插）”在传统滑窗平均/中位数平滑下的三大失效问题：
 *   1. 短 AI 片段被 5 帧中位数直接抹平漏检；
 *   2. 切入 AI 镜头响应滞后、切回真人实拍后因 EMA 拖尾反而在真人画面误报；
 *   3. “当前镜头状态”与“整条视频是否夹带 AI 混剪”耦合不清。
 *
 * 核心算法设计（四机制协同）：
 * 1. 双域镜头硬切瞬时分段复位（Shot-Cut Instant Reset）：
 *    当双域视觉硬切分 `shotCutScore >= shotCutThreshold` 时，立即递增 `currentShotId` 并清空旧镜头的视觉滑窗与 EMA，
 *    同时保留声学连贯性与视频级混剪账本，实现实拍↔AI 切换 0~1 帧级瞬时跟进与零拖尾回落；
 * 2. 同镜头抗单帧毛刺短窗（Intra-Shot Glitch-Resistant Short Window）：
 *    镜头内部将窗口收缩为 3 帧，采用非对称质量自适应 EMA：对孤立单帧异常先以低增益（0.28）温和试探防毛刺误报，
 *    一旦连续 2 帧同向移动（如渐变溶解/淡入切换）立刻跃升至高增益（0.82）快速锁定；
 * 3. 分通道防拖尾迟滞：
 *    镜头硬切瞬间 0 帧回落，同镜头内部仅保留轻度 2 帧防抖，彻底消除切回真人后的拖尾红灯与误震；
 * 4. 视频级混剪片段账本（Video-Level Splice Ledger）：
 *    持续记录时间轴切片（最近 28 帧）、独立 AI 片段数、AI 帧占比与峰值概率；
 *    当视频同时包含实拍与 AI 片段时，将“当前镜头安心/不震”与“整片夹带 AI 混剪提示”解耦呈现。
 */
class LiveTemporalSmoother(
    private val intraShotAlpha: Float = 0.65f,
    private val burstConvergeAlpha: Float = 0.82f,
    private val glitchProbeAlpha: Float = 0.28f,
    private val audioAlpha: Float = 0.58f,
    private val windowSize: Int = 3,
    private val hysteresisMargin: Float = 0.05f,
    private val shotCutThreshold: Float = 0.22f,
    private val upgradeConfirmFrames: Int = 2,
    private val downgradeConfirmFrames: Int = 2,
    private val warmupMinFrames: Int = 2,
    private val warmupMaxMs: Long = 950L,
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

        // 2. 稳帧预热期：动态视频取 2 帧防转场脏帧；若超时（静止页）、已出人声、命中高危话术或首帧极高清高危则直接放行
        val elapsedSinceFirst = if (firstSampleAtMs > 0L) (nowMs - firstSampleAtMs) else 0L
        val vStrongTh = thV + (1f - thV) * 0.42f
        val aStrongTh = thA + (1f - thA) * 0.42f
        val highConfidenceFirstFrame = vRaw != null && vRaw >= vStrongTh && visionQuality >= 0.65f
        val warmupReady = frameCount >= warmupMinFrames ||
            raw.textRiskFlagged ||
            highConfidenceFirstFrame ||
            (frameCount >= 1 && elapsedSinceFirst >= warmupMaxMs) ||
            (frameCount >= 1 && aRaw != null)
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

        // 3. 同镜头视觉自适应跟踪（双模分段复位：硬切 0 帧指纹复位 + 软切 2 帧连续复位 + 抗单帧毛刺短窗）
        var softCutUp = false
        var softCutDown = false
        val smoothV = if (vRaw != null) {
            val prev = emaV
            val next = if (prev == null) {
                // 新镜头首帧：直接采用当前帧值，不掺入旧镜头历史！
                vRaw
            } else {
                val delta = abs(vRaw - prev)
                val prevFrame = if (vHist.size >= 2) vHist[vHist.size - 2] else prev
                val consecutiveSameDirection = vHist.size >= 2 &&
                    ((vRaw - prev) * (prevFrame - prev) > 0f) &&
                    abs(prevFrame - prev) >= 0.14f
                // 软切复位（Soft-Cut Reset）：无硬切渐变溶解/叠化转场时，连续 2 帧明确越过红线或回落安全线，
                // 立即抛弃旧段残余 EMA，直接以近 2 帧均值锚定新段，根治叠化/淡入淡出漏检与拖尾！
                if (vHist.size >= 2 && vRaw >= thV && prevFrame >= thV && prev < thV && visionQuality >= 0.60f) {
                    softCutUp = true
                    0.5f * (vRaw + prevFrame)
                } else if (vHist.size >= 2 && vRaw < thVW && prevFrame < thVW && prev >= thVW) {
                    softCutDown = true
                    0.5f * (vRaw + prevFrame)
                } else {
                    val effAlpha = when {
                        visionQuality < 0.55f -> min(glitchProbeAlpha, intraShotAlpha * 0.45f)
                        // 连续 2 帧同向大幅变化：高增益极速收敛
                        consecutiveSameDirection && delta >= 0.18f -> burstConvergeAlpha
                        // 镜头已有稳定历史且突然单帧孤立巨幅跳变：先温和试探，防单帧转场花屏毛刺冲破红线
                        shotFrameCount >= 3 && delta >= 0.32f && !consecutiveSameDirection -> glitchProbeAlpha
                        else -> intraShotAlpha
                    }
                    effAlpha * vRaw + (1f - effAlpha) * prev
                }
            }
            emaV = next
            next
        } else {
            emaV
        }

        // 4. 声学短窗自适应跟踪（保留连贯性，兼顾快响应）
        val smoothA = if (aRaw != null) {
            val prev = emaA
            val next = if (prev == null) {
                aRaw
            } else {
                val delta = abs(aRaw - prev)
                val prevFrame = if (aHist.size >= 2) aHist[aHist.size - 2] else prev
                val consecutiveSame = aHist.size >= 2 && ((aRaw - prev) * (prevFrame - prev) > 0f)
                val effAlpha = when {
                    consecutiveSame && delta >= 0.20f -> 0.78f
                    aHist.size >= 3 && delta >= 0.35f && !consecutiveSame -> 0.32f
                    else -> audioAlpha
                }
                effAlpha * aRaw + (1f - effAlpha) * prev
            }
            emaA = next
            next
        } else {
            emaA
        }

        // 5. 分段感知状态跃迁：镜头硬切时 0 延迟跟随新镜头状态；同镜头内走轻度防抖
        val highEnter = (smoothV != null && smoothV >= thV) || (smoothA != null && smoothA >= thA)
        val highStay = (smoothV != null && smoothV >= (thV - hysteresisMargin)) ||
            (smoothA != null && smoothA >= (thA - hysteresisMargin))
        val medEnter = (smoothV != null && smoothV >= thVW) || (smoothA != null && smoothA >= thAW)
        val medStay = (smoothV != null && smoothV >= (thVW - hysteresisMargin)) ||
            (smoothA != null && smoothA >= (thAW - hysteresisMargin))

        if (isShotCut || softCutUp || softCutDown) {
            // 双模分段复位（硬切 0 帧 / 软切 2 帧连续确认）直切新状态，彻底消除叠化漏检与拖尾误报！
            val aHigh = smoothA != null && smoothA >= thA
            val aMed = smoothA != null && smoothA >= thAW
            val vHighClean = smoothV != null && smoothV >= thV && visionQuality >= 0.60f
            val vMedOrBlurryHigh = smoothV != null && (smoothV >= thVW || (smoothV >= thV && visionQuality < 0.60f))
            stableLevel = when {
                aHigh || vHighClean -> VerdictLevel.HIGH
                aMed || vMedOrBlurryHigh -> VerdictLevel.MEDIUM
                else -> VerdictLevel.LOW
            }
            upgradeStreak = 0
            downgradeStreak = 0
            pendingTarget = null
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
                val strongClearSignal = (smoothV != null && smoothV >= vStrongTh && visionQuality >= 0.60f) ||
                    (smoothA != null && smoothA >= aStrongTh)
                val need = if (strongClearSignal) 1 else upgradeConfirmFrames
                if (upgradeStreak >= need) {
                    stableLevel = desired
                    upgradeStreak = 0
                    pendingTarget = null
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

    private fun rank(lv: VerdictLevel): Int = when (lv) {
        VerdictLevel.INSUFFICIENT -> 0
        VerdictLevel.LOW -> 1
        VerdictLevel.MEDIUM -> 2
        VerdictLevel.HIGH -> 3
    }
}
