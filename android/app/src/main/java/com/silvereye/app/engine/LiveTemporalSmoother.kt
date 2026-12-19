package com.silvereye.app.engine

import com.silvereye.app.model.FusionVerdict
import com.silvereye.app.model.VerdictLevel
import kotlin.math.max
import kotlin.math.min

/**
 * 实时视频流时序平滑与施密特双阈值迟滞状态机（Temporal EMA + Median + Hysteresis）：
 * 专门根治逐帧实时监测中“一会儿建议核实、一会儿疑似 AI、一会儿正常”的反复横跳问题！
 *
 * 核心数学机制：
 * 1. 多帧稳健平滑：对同一条视频的视觉/声学概率分别维护近期滑窗中位数（抗转场/特效单帧毛刺）与一阶指数平滑 EMA；
 * 2. 双阈值迟滞（Schmitt Trigger Hysteresis）：
 *    - 升档门槛 = 标准红线 / 观察线，且必须连续 >= 2 帧确认才升级；
 *    - 降档门槛 = 红线 - 0.08 / 观察线 - 0.08，且必须连续 >= 4 帧低于下限才降级；
 *    - 在保护带内状态完全锁定，彻底消除阈值边界反复横跳；
 * 3. 切视频瞬间调用 reset()，零残留立刻重新开始采样。
 */
class LiveTemporalSmoother(
    private val emaAlpha: Float = 0.40f,
    private val windowSize: Int = 5,
    private val hysteresisMargin: Float = 0.08f,
    private val upgradeConfirmFrames: Int = 2,
    private val downgradeConfirmFrames: Int = 3,
    private val warmupMinFrames: Int = 3,
) {
    private val vHist = ArrayDeque<Float>()
    private val aHist = ArrayDeque<Float>()
    private var emaV: Float? = null
    private var emaA: Float? = null

    private var frameCount = 0
    private var stableLevel: VerdictLevel = VerdictLevel.LOW
    private var upgradeStreak = 0
    private var downgradeStreak = 0
    private var pendingTarget: VerdictLevel? = null
    private var textRiskStreak = 0
    private var noAudioStreak = 0

    @Synchronized
    fun reset() {
        vHist.clear()
        aHist.clear()
        emaV = null
        emaA = null
        frameCount = 0
        stableLevel = VerdictLevel.LOW
        upgradeStreak = 0
        downgradeStreak = 0
        pendingTarget = null
        textRiskStreak = 0
        noAudioStreak = 0
    }

    @Synchronized
    fun smoothVerdict(raw: FusionVerdict, visionQuality: Float = 1.0f): FusionVerdict {
        if (!raw.hasVision && !raw.hasAudio) {
            return raw
        }
        frameCount++

        val vRaw = raw.visionProbGated
        val aRaw = raw.audioProbGated
        if (vRaw != null) pushWindow(vHist, vRaw)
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

        // 稳帧预热期：前 2~3 帧仅收集样本不急着给出结论，彻底杜绝滑屏残影、片头黑场与低码率首帧锁死后续数秒评分！
        val warmupReady = frameCount >= warmupMinFrames || (frameCount >= 2 && aRaw != null)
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
                textRiskFlagged = false,
                textFraudTypeName = null,
            )
        }

        // 用窗口中位数初始化 EMA（天然踢出第 1 帧离群脏值），并对低清晰度糊帧降权 + 对镜头切入清晰主体时加速收敛
        val smoothV = if (vHist.isNotEmpty()) {
            val med = median(vHist)
            val prev = emaV
            val next = if (prev == null) {
                med
            } else {
                val baseAlpha = if (visionQuality < 0.65f) emaAlpha * 0.5f else emaAlpha
                val delta = kotlin.math.abs(med - prev)
                val lastTwoConsistent = vHist.size >= 2 &&
                    ((vHist.last() - prev) * (vHist[vHist.size - 2] - prev) > 0f)
                val effAlpha = if (delta >= 0.22f && lastTwoConsistent && visionQuality >= 0.65f) {
                    max(baseAlpha, 0.65f)
                } else {
                    baseAlpha
                }
                effAlpha * med + (1f - effAlpha) * prev
            }
            emaV = next
            next
        } else {
            emaV
        }

        val smoothA = if (aHist.isNotEmpty()) {
            val med = median(aHist)
            val prev = emaA
            val next = if (prev == null) {
                med
            } else {
                val delta = kotlin.math.abs(med - prev)
                val effAlpha = if (delta >= 0.25f) 0.62f else emaAlpha
                effAlpha * med + (1f - effAlpha) * prev
            }
            emaA = next
            next
        } else {
            emaA
        }

        val thV = raw.visionThreshold
        val thA = raw.audioThreshold
        val thVW = raw.visionWatchThreshold
        val thAW = raw.audioWatchThreshold

        // 计算当前平滑概率对应的瞬时升/降档判定
        val highEnter = (smoothV != null && smoothV >= thV) || (smoothA != null && smoothA >= thA)
        val highStay = (smoothV != null && smoothV >= (thV - hysteresisMargin)) ||
            (smoothA != null && smoothA >= (thA - hysteresisMargin))

        val medEnter = (smoothV != null && smoothV >= thVW) || (smoothA != null && smoothA >= thAW)
        val medStay = (smoothV != null && smoothV >= (thVW - hysteresisMargin)) ||
            (smoothA != null && smoothA >= (thAW - hysteresisMargin))

        // 首帧直接锚定在 LOW（避免第 1 帧刚切入转场画面就误闪红），从第 2 帧起允许进入稳定升级状态机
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
            // 极强单帧异常（超过红线 +0.16）只需 2 帧即升，普通边界严格要求连续 confirmFrames 帧
            val extremeHigh = (smoothV != null && smoothV >= thV + 0.16f) || (smoothA != null && smoothA >= thA + 0.16f)
            val need = if (extremeHigh && frameCount >= 2) 1 else upgradeConfirmFrames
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
            if (downgradeStreak >= downgradeConfirmFrames) {
                stableLevel = desired
                downgradeStreak = 0
                pendingTarget = null
            }
        } else {
            upgradeStreak = 0
            downgradeStreak = 0
            pendingTarget = null
        }

        val vAlert = smoothV != null && smoothV >= thV
        val aAlert = smoothA != null && smoothA >= thA

        // 独立话术预警连续 2 帧确认防抖，彻底杜绝 OCR 单帧错字/碎片抖动误报
        if (raw.textRiskFlagged) {
            textRiskStreak = min(10, textRiskStreak + 1)
        } else {
            textRiskStreak = max(0, textRiskStreak - 1)
        }
        val confirmedTextRisk = textRiskStreak >= 2

        val (headline, baseAdvice) = buildStableTexts(stableLevel, vAlert, aAlert, raw.visionEffectNote, raw.audioEffectNote)
        val fullAdvice = if (confirmedTextRisk) {
            val fTag = raw.textFraudTypeName?.takeIf { it.isNotBlank() && it != "正常安全" } ?: "疑似涉诈话术"
            val rPct = raw.textRiskProb?.let { "${(it * 100).toInt()}%" } ?: ""
            "$baseAdvice\n【独立话术预警】命中「$fTag」($rPct)：切勿私加微信、转账或透露验证码，请先找家人核实！"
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
            visionAlert = vAlert && stableLevel == VerdictLevel.HIGH,
            audioAlert = aAlert && stableLevel == VerdictLevel.HIGH,
            textRiskFlagged = confirmedTextRisk,
            textFraudTypeName = if (confirmedTextRisk) raw.textFraudTypeName else null,
        )
    }

    private fun buildStableTexts(
        level: VerdictLevel,
        vAlert: Boolean,
        aAlert: Boolean,
        visionEffectNote: String?,
        audioEffectNote: String?,
    ): Pair<String, String> {
        val effNote = listOfNotNull(visionEffectNote, audioEffectNote).joinToString(" · ")
        return when (level) {
            VerdictLevel.HIGH -> when {
                vAlert && aAlert -> Pair(
                    "高度疑似 AI 全合成视频（画面与配音均异常）",
                    "多帧连续监测到画面与配音均存在明显 AI 合成特征，切勿轻信其中推荐的保健品、高收益理财或中奖领钱信息！",
                )
                aAlert && !vAlert -> Pair(
                    "警惕：画面似实拍，但配音高度疑似 AI 合成！",
                    "多帧连续监测到声音高度疑似 AI 配音（常见于冒充专家、医生或亲友推销），转账下单前务必电话核实！",
                )
                else -> Pair(
                    "警惕：画面高度疑似 AI 生成或换脸！",
                    "多帧连续监测到画面存在明显 AI 生成或换脸痕迹，即使声音像真人，也请核实发布者官方身份。",
                )
            }
            VerdictLevel.MEDIUM -> Pair(
                "发现轻度 AI 合成特征，建议谨慎核实",
                if (effNote.isNotBlank()) {
                    "连续多帧检出轻度异常与后期修饰（$effNote），尚未达高危红线；如涉及花钱或用药建议，请先和家人商量。"
                } else {
                    "连续多帧检出一定程度的合成、重度美颜或变声痕迹（未达高危红线），如涉及花钱、领福利或用药建议，请先和家人商量。"
                },
            )
            VerdictLevel.LOW -> Pair(
                if (effNote.isNotBlank()) "未见 AI 伪造（检测到正常后期）" else "未见明显 AI 合成痕迹",
                if (effNote.isNotBlank()) {
                    "多帧监测为正常真人后期（$effNote），未见 AI 换脸/克隆痕迹。涉及转账与保健品仍请谨慎。"
                } else {
                    "多帧连续监测音画特征整体符合常规实拍。涉及转账与保健品仍请保持谨慎。"
                },
            )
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

    private fun median(q: ArrayDeque<Float>): Float {
        if (q.isEmpty()) return 0f
        val arr = q.toFloatArray()
        arr.sort()
        val m = arr.size / 2
        return if (arr.size % 2 == 1) arr[m] else 0.5f * (arr[m - 1] + arr[m])
    }

    private fun rank(lv: VerdictLevel): Int = when (lv) {
        VerdictLevel.INSUFFICIENT -> 0
        VerdictLevel.LOW -> 1
        VerdictLevel.MEDIUM -> 2
        VerdictLevel.HIGH -> 3
    }
}
