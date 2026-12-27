package com.silvereye.app

import com.silvereye.app.accessibility.ChannelTone
import com.silvereye.app.accessibility.HapticAlertManager
import com.silvereye.app.accessibility.HapticSemantic
import com.silvereye.app.accessibility.SensoryCompensationFormatter
import com.silvereye.app.engine.LiveTemporalSmoother
import com.silvereye.app.engine.SilverEyeOrtEngine
import com.silvereye.app.engine.VisionQuality
import com.silvereye.app.model.AsrResult
import com.silvereye.app.model.AudioResult
import com.silvereye.app.model.FullDetectionReport
import com.silvereye.app.model.FusionVerdict
import com.silvereye.app.model.PerfTelemetry
import com.silvereye.app.model.TextResult
import com.silvereye.app.model.VerdictLevel
import com.silvereye.app.model.VisionResult
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * 静鉴（SilentLens v3.4）离线核心逻辑单元测试：
 * 无需连接真机，自动验证两段式胶囊、6 类感官代偿防误报映射、手帐高亮门禁、高危词圈画与 50%~100% 无级语义震动波形。
 */
class SilentLensUnitTest {

    private fun baseTelemetry() = PerfTelemetry(
        totalMs = 58L, decodeMs = 0L, visionMs = 34L, audioMs = 19L,
        ocrMs = 0L, asrMs = 0L, textMs = 3L, fusionMs = 1L,
        pssMemoryMb = 420f, batteryTempC = 32.5f,
        activeTierName = "旗舰档", activeBackendLabel = "CPU-2T",
        qnnDriverDetected = false, modelVersion = "v3.2-mid",
    )

    private fun makeReport(
        level: VerdictLevel,
        vProb: Float?,
        aProb: Float?,
        vAlert: Boolean = false,
        aAlert: Boolean = false,
        vEffName: String = "无明显后期",
        vEffId: Int = 0,
        vEffConf: Float = 0f,
        vEffNote: String? = null,
        audioRestricted: Boolean = false,
        textRiskFlagged: Boolean = false,
        fraudType: String = "正常安全",
        textRiskProb: Float = 0.05f,
        subtitle: String = "",
        clues: List<String> = emptyList(),
    ): FullDetectionReport {
        val vision = VisionResult(
            available = vProb != null,
            featV = FloatArray(4),
            logitV = 0f,
            probSingle = vProb ?: 0f,
            availWeight = 0.9f,
            usedDualView = false,
            frames = emptyList(),
            effectId = vEffId,
            effectName = vEffName,
            effectConf = vEffConf,
            strengthName = if (vEffId > 0) "中度" else "",
        )
        val audio = AudioResult(
            available = aProb != null && !audioRestricted,
            featA = FloatArray(4),
            logitA = 0f,
            probSingle = aProb ?: 0f,
            availWeight = 0.9f,
            rawDurSec = 3f,
            speechDurSec = 2.4f,
            speechRatio = 0.8f,
            snrDb = 18f,
            specBandwidthHz = 2200f,
            windows = emptyList(),
            captureRestricted = audioRestricted,
        )
        val text = if (subtitle.isNotBlank() || textRiskFlagged) {
            TextResult(
                available = true,
                featT = FloatArray(4),
                sourceSummary = "Paraformer-ASR",
                rawCombinedText = subtitle,
                ocrText = "",
                asrText = subtitle,
                a11yText = "",
                charLen = subtitle.length,
                sceneId = 2,
                sceneName = "医疗/养生",
                sceneConf = 0.9f,
                sceneProbs = emptyMap(),
                aiTextProb = 0.1f,
                aiTextNote = null,
                riskProb = textRiskProb,
                riskFlagged = textRiskFlagged,
                fraudTypeId = if (textRiskFlagged) 5 else 0,
                fraudTypeName = fraudType,
                fraudTypeConf = 0.92f,
                matchedClueWords = clues,
            )
        } else null

        val verdict = FusionVerdict(
            level = level,
            headline = "",
            elderAdvice = "",
            verifyTips = listOf("请核实官方来源"),
            hasVision = vProb != null,
            hasAudio = aProb != null && !audioRestricted,
            visionProbSingle = vProb,
            audioProbSingle = aProb,
            visionProbGated = vProb,
            audioProbGated = aProb,
            jointProb = null,
            visionThreshold = 0.7746f,
            audioThreshold = 0.68f,
            visionWatchThreshold = 0.48f,
            audioWatchThreshold = 0.45f,
            m1SimpleAvg = null,
            m1Alert = false,
            m2SplitAlert = vAlert || aAlert,
            m3GatedAlert = vAlert || aAlert,
            visionAlert = vAlert,
            audioAlert = aAlert,
            visionEffectNote = vEffNote,
            audioEffectNote = null,
            textRiskFlagged = textRiskFlagged,
            textFraudTypeName = if (textRiskFlagged) fraudType else null,
            textRiskProb = textRiskProb,
            isV3Isolated = true,
            rollingSubtitle = subtitle,
        )
        return FullDetectionReport(
            id = "test01",
            timestampMs = 1L,
            sourceLabel = "测试视频",
            mediaType = "live_guard",
            verdict = verdict,
            vision = vision,
            audio = audio,
            ocr = null,
            asr = if (subtitle.isNotBlank()) AsrResult(true, subtitle, 3f, 20L) else null,
            text = text,
            telemetry = baseTelemetry(),
        )
    }

    @Test
    fun testAudioOnlyAi_KeepsScreenCleanAndTriggersAudioWaveHaptic() {
        val rep = makeReport(
            level = VerdictLevel.HIGH,
            vProb = 0.12f,
            aProb = 0.89f,
            vAlert = false,
            aAlert = true,
            subtitle = "老中医祖传秘方七天停掉降压药",
            clues = listOf("祖传秘方", "降压药"),
        )
        val p = SensoryCompensationFormatter.format(rep)
        assertTrue(p.capsuleStage1Degree.contains("89%"))
        assertTrue(p.capsuleStage2Issue.contains("配音"))
        assertTrue(p.mainTitle.contains("画面可信"))
        assertEquals(HapticSemantic.AUDIO_ONLY_AI, p.hapticSemantic)
        assertTrue(p.hapticScore >= 0.88f)
        // 关键铁律：仅配音异常时绝不在屏幕上画画面框！
        assertFalse(p.shouldHighlightVisionOnScreen)
        assertTrue(p.isHighRisk)
        assertEquals(2, p.highlightedWords.size)
    }

    @Test
    fun testVisionOnlyAi_EnablesJournalHighlightOnScreen() {
        val rep = makeReport(
            level = VerdictLevel.HIGH,
            vProb = 0.85f,
            aProb = 0.10f,
            vAlert = true,
            aAlert = false,
        )
        val p = SensoryCompensationFormatter.format(rep)
        assertTrue(p.capsuleStage2Issue.contains("画面"))
        assertEquals(HapticSemantic.VISION_ONLY_AI, p.hapticSemantic)
        assertTrue(p.shouldHighlightVisionOnScreen)
        assertTrue(p.isHighRisk)
    }

    @Test
    fun testSafeBeautyReassurance_ZeroHapticAndClearReassurance() {
        val rep = makeReport(
            level = VerdictLevel.LOW,
            vProb = 0.18f,
            aProb = 0.08f,
            vEffId = 2,
            vEffName = "中度磨皮美颜",
            vEffConf = 0.82f,
            vEffNote = "画面后期：中度中度磨皮美颜",
        )
        val p = SensoryCompensationFormatter.format(rep)
        assertTrue(p.mainTitle.contains("正常后期"))
        assertTrue(p.capsuleStage2Issue.contains("非AI"))
        assertEquals(ChannelTone.EFFECT_SAFE, p.visionBadge.tone)
        assertNull(p.hapticSemantic)
        assertEquals(0f, p.hapticScore, 1e-4f)
        assertFalse(p.shouldHighlightVisionOnScreen)
    }

    @Test
    fun testAudioCaptureRestricted_ReportsHonestly() {
        val rep = makeReport(
            level = VerdictLevel.LOW,
            vProb = 0.14f,
            aProb = null,
            audioRestricted = true,
        )
        val p = SensoryCompensationFormatter.format(rep)
        assertEquals(ChannelTone.RESTRICTED, p.audioBadge.tone)
        assertTrue(p.capsuleStage2Issue.contains("限制听声"))
        assertFalse(p.mainTitle.contains("音画均"))
    }

    @Test
    fun testIndependentTextFraud_TriggersKnockHapticWithoutVisionBox() {
        val rep = makeReport(
            level = VerdictLevel.LOW,
            vProb = 0.11f,
            aProb = 0.09f,
            textRiskFlagged = true,
            fraudType = "神医神药/夸大养生/违禁药",
            textRiskProb = 0.91f,
            subtitle = "祖传秘方包治百病七天停药",
            clues = listOf("祖传秘方", "包治百病", "停药"),
        )
        val p = SensoryCompensationFormatter.format(rep)
        assertEquals(HapticSemantic.TEXT_RISK, p.hapticSemantic)
        assertTrue(p.capsuleStage2Issue.contains("神医神药"))
        assertFalse(p.shouldHighlightVisionOnScreen)
        assertTrue(p.isHighRisk)
    }

    @Test
    fun testClueWordsMatcher() {
        val hits = SilverEyeOrtEngine.findMatchedClueWords("请将存款转入警方指定安全账户并告知验证码，切勿加微信")
        assertTrue(hits.contains("安全账户"))
        assertTrue(hits.contains("验证码"))
        assertTrue(hits.contains("加微信"))
    }

    @Test
    fun testContinuousHapticAmplitudeMonotonicAndDistinctPatterns() {
        // 使用 Unsafe 构造纯计算实例以脱离 Android Context，直接测试 50%~100% 振幅曲线与 4 种固定语义波形
        val unsafeCls = Class.forName("sun.misc.Unsafe")
        val f = unsafeCls.getDeclaredField("theUnsafe").apply { isAccessible = true }
        val unsafe = f.get(null)
        val alloc = unsafeCls.getMethod("allocateInstance", Class::class.java)
        val mgr = alloc.invoke(unsafe, HapticAlertManager::class.java) as HapticAlertManager

        val (_, ampsLow) = mgr.buildSemanticWaveform(HapticSemantic.AUDIO_ONLY_AI, intensity = 0.10f, extendedHighBurst = false)
        val (_, ampsMid) = mgr.buildSemanticWaveform(HapticSemantic.AUDIO_ONLY_AI, intensity = 0.50f, extendedHighBurst = false)
        val (timesHigh, ampsHigh) = mgr.buildSemanticWaveform(HapticSemantic.BOTH_AV_AI, intensity = 0.96f, extendedHighBurst = true)

        val peakLow = ampsLow.maxOrNull() ?: 0
        val peakMid = ampsMid.maxOrNull() ?: 0
        val peakHigh = ampsHigh.maxOrNull() ?: 0
        assertTrue("55% 振幅应明显柔和: $peakLow", peakLow in 30..90)
        assertTrue("75% 振幅应大于 55%: $peakMid > $peakLow", peakMid > peakLow + 40)
        assertTrue("98% 振幅应逼近满格 255: $peakHigh", peakHigh >= 240)

        // 高危双轨主波形总时长应在 ~1.4s ~ 2.4s 之间（贴合“强震约 2 秒”）
        val totalMs = timesHigh.sum()
        assertTrue("高危强震主波形时长应约 1.4~2.4s，实际 ${totalMs}ms", totalMs in 1350L..2500L)

        // 4 种语义节奏型必须互不相同
        val tAudio = mgr.buildSemanticWaveform(HapticSemantic.AUDIO_ONLY_AI, 0.7f, false).first.toList()
        val tVision = mgr.buildSemanticWaveform(HapticSemantic.VISION_ONLY_AI, 0.7f, false).first.toList()
        val tBoth = mgr.buildSemanticWaveform(HapticSemantic.BOTH_AV_AI, 0.7f, false).first.toList()
        val tText = mgr.buildSemanticWaveform(HapticSemantic.TEXT_RISK, 0.7f, false).first.toList()
        assertNotEquals(tAudio, tVision)
        assertNotEquals(tVision, tBoth)
        assertNotEquals(tAudio, tText)
        assertNotEquals(tBoth, tText)
    }

    private fun makeRawVerdict(vProb: Float, aProb: Float? = null): FusionVerdict {
        val thV = 0.7746f
        val thA = 0.68f
        val vAlert = vProb >= thV
        val aAlert = aProb != null && aProb >= thA
        val lv = when {
            vAlert || aAlert -> VerdictLevel.HIGH
            vProb >= 0.48f || (aProb != null && aProb >= 0.45f) -> VerdictLevel.MEDIUM
            else -> VerdictLevel.LOW
        }
        return FusionVerdict(
            level = lv,
            headline = "",
            elderAdvice = "",
            verifyTips = listOf("核实来源"),
            hasVision = true,
            hasAudio = aProb != null,
            visionProbSingle = vProb,
            audioProbSingle = aProb,
            visionProbGated = vProb,
            audioProbGated = aProb,
            jointProb = null,
            visionThreshold = thV,
            audioThreshold = thA,
            visionWatchThreshold = 0.48f,
            audioWatchThreshold = 0.45f,
            m1SimpleAvg = null,
            m1Alert = false,
            m2SplitAlert = vAlert || aAlert,
            m3GatedAlert = vAlert || aAlert,
            visionAlert = vAlert,
            audioAlert = aAlert,
            isV3Isolated = true,
        )
    }

    @Test
    fun testSasteShotCutInstantDetectionAndZeroTrailingFalseAlarm() {
        val smoother = LiveTemporalSmoother()
        // 镜头 1：3 帧实拍
        smoother.smoothVerdict(makeRawVerdict(0.08f), visionQuality = 0.90f, shotCutScore = 0.0f)
        val r2 = smoother.smoothVerdict(makeRawVerdict(0.10f), visionQuality = 0.90f, shotCutScore = 0.05f)
        assertEquals(VerdictLevel.LOW, r2.level)
        smoother.smoothVerdict(makeRawVerdict(0.09f), visionQuality = 0.90f, shotCutScore = 0.04f)

        // 镜头 2：硬切入 AI 混剪片段（SASTE v2：第 1 帧先停 MEDIUM 试探防硬切糊帧误报，第 2 帧连续强确认立即锁定 HIGH！）
        val ai1 = smoother.smoothVerdict(makeRawVerdict(0.91f), visionQuality = 0.92f, shotCutScore = 0.42f)
        assertNotEquals("硬切第 1 帧不得 0 帧直爆 HIGH，防止转场糊帧误报", VerdictLevel.HIGH, ai1.level)
        assertEquals(2, ai1.spliceSummary?.currentShotId)

        val ai2 = smoother.smoothVerdict(makeRawVerdict(0.92f), visionQuality = 0.90f, shotCutScore = 0.05f)
        assertEquals("硬切后连续第 2 帧极强高危应锁定 HIGH", VerdictLevel.HIGH, ai2.level)
        assertTrue(ai2.visionAlert)
        assertEquals(1, ai2.spliceSummary?.aiSegmentCount)
        assertTrue(ai2.spliceSummary?.hasMixedSplice == true)

        // 镜头 3：硬切回实拍 —— 第 1 帧必须 0 拖尾立刻回落 LOW，同时保留混剪账本提示！
        val backReal = smoother.smoothVerdict(makeRawVerdict(0.07f), visionQuality = 0.91f, shotCutScore = 0.45f)
        assertEquals("硬切回实拍应 0 拖尾立刻回落安全", VerdictLevel.LOW, backReal.level)
        assertFalse(backReal.visionAlert)
        val ledger = backReal.spliceSummary!!
        assertEquals(3, ledger.currentShotId)
        assertTrue(ledger.hasMixedSplice)
        assertTrue(ledger.currentShotIsSafe)
        assertEquals(1, ledger.aiSegmentCount)
        assertTrue(ledger.peakVisionProb >= 0.89f)

        // 验证无障碍展示层：切回实拍时不误震、不划框，但明确提醒含 AI 混剪
        val report = FullDetectionReport(
            id = "splice01",
            timestampMs = 1L,
            sourceLabel = "混剪测试",
            mediaType = "live_guard",
            verdict = backReal,
            vision = VisionResult(true, FloatArray(4), 0f, 0.07f, 0.91f, false, emptyList()),
            audio = null, ocr = null, asr = null, text = null,
            telemetry = baseTelemetry(),
        )
        val pres = SensoryCompensationFormatter.format(report)
        assertEquals(0f, pres.hapticScore, 1e-4f)
        assertNull(pres.hapticSemantic)
        assertFalse(pres.shouldHighlightVisionOnScreen)
        assertTrue(pres.capsuleStage2Issue.contains("AI混剪"))
        assertTrue(pres.mainTitle.contains("AI 混剪"))
    }

    @Test
    fun testSasteSingleFrameGlitchRejection() {
        val smoother = LiveTemporalSmoother()
        // 同镜头持续实拍 4 帧后，出现 1 帧孤立花屏毛刺（0.93，无硬切），随后恢复实拍
        smoother.smoothVerdict(makeRawVerdict(0.08f), 0.9f, 0.0f)
        smoother.smoothVerdict(makeRawVerdict(0.09f), 0.9f, 0.03f)
        smoother.smoothVerdict(makeRawVerdict(0.10f), 0.9f, 0.04f)
        val glitch = smoother.smoothVerdict(makeRawVerdict(0.93f), 0.85f, 0.06f)
        assertNotEquals("同镜头单帧孤立毛刺不应误报高危", VerdictLevel.HIGH, glitch.level)
        val recover = smoother.smoothVerdict(makeRawVerdict(0.09f), 0.9f, 0.04f)
        assertEquals(VerdictLevel.LOW, recover.level)
        assertEquals(0, recover.spliceSummary?.aiSegmentCount)
    }

    @Test
    fun testSasteAudioSingleSpikeRejectedAndSustainedConfirmed() {
        val smoother = LiveTemporalSmoother()
        // 连续 3 帧真人安全配音，第 4 帧突发一声电子音效飙到 0.88，第 5 帧回落真人 0.12 -> 绝不误报 HIGH！
        smoother.smoothVerdict(makeRawVerdict(0.10f, 0.12f), 0.9f, 0.0f)
        smoother.smoothVerdict(makeRawVerdict(0.10f, 0.14f), 0.9f, 0.02f)
        smoother.smoothVerdict(makeRawVerdict(0.10f, 0.11f), 0.9f, 0.02f)
        val spike = smoother.smoothVerdict(makeRawVerdict(0.10f, 0.88f), 0.9f, 0.02f)
        assertNotEquals("单窗突发声学毛刺绝不能直接爆红", VerdictLevel.HIGH, spike.level)
        val back = smoother.smoothVerdict(makeRawVerdict(0.10f, 0.12f), 0.9f, 0.02f)
        assertEquals(VerdictLevel.LOW, back.level)

        // 若持续 4 个窗口均为高危 AI 配音（0.94），则稳稳锁定 HIGH 报警！
        var last = back
        repeat(4) {
            last = smoother.smoothVerdict(makeRawVerdict(0.10f, 0.94f), 0.9f, 0.02f)
        }
        assertEquals("持续多窗 AI 配音必须稳稳锁定 HIGH", VerdictLevel.HIGH, last.level)
        assertTrue(last.audioAlert)
    }

    @Test
    fun testSasteDissolveTransitionConvergesWithinThreeFrames() {
        val smoother = LiveTemporalSmoother()
        smoother.smoothVerdict(makeRawVerdict(0.08f), 0.9f, 0.0f)
        smoother.smoothVerdict(makeRawVerdict(0.09f), 0.9f, 0.04f)
        smoother.smoothVerdict(makeRawVerdict(0.10f), 0.9f, 0.05f)
        // 无硬切的渐变溶解切入 AI 片段：第 1 帧先试探防毛刺，连续第 2~3 帧稳健确认锁定 HIGH！
        val d1 = smoother.smoothVerdict(makeRawVerdict(0.90f), 0.9f, 0.08f)
        assertNotEquals("渐变首帧先防毛刺不误报", VerdictLevel.HIGH, d1.level)
        smoother.smoothVerdict(makeRawVerdict(0.92f), 0.9f, 0.07f)
        val d3 = smoother.smoothVerdict(makeRawVerdict(0.93f), 0.9f, 0.06f)
        assertEquals("渐变连续 3 帧稳定高危应锁定 HIGH", VerdictLevel.HIGH, d3.level)
        assertTrue("渐变确认后分数应锚定到新段高分", (d3.visionProbGated ?: 0f) >= 0.85f)
    }

    @Test
    fun testOfflineBurstAggregationCatchesShortSpliceAndRejectsGlitch() {
        // 场景 A：12 帧离线视频仅含 2 帧连续 AI 混剪（16.7% 占比）：旧 P75 落于实拍帧(-2.1)，Burst-Aware 必须精准捞出！
        val shortSplice = listOf(-2.2f, -2.0f, -2.1f, -2.3f, 2.8f, 3.0f, -2.1f, -2.0f, -1.9f, -2.2f, -2.1f, -2.0f)
        val resSplice = SilverEyeOrtEngine.aggregateSegmentLogits(shortSplice)
        assertTrue("旧 P75 应明显低于 0（漏检短混剪）", resSplice.p75Logit < 0f)
        assertTrue("Burst-Aware 应精准检出局部 AI 片段", resSplice.aggLogit >= 2.5f)
        assertTrue("应标记为局部混剪", resSplice.isLocalizedSplice)
        assertEquals(4, resSplice.burstStartIdx)

        // 场景 B：12 帧纯实拍视频中仅 1 帧孤立花屏冲高（2.8），相邻帧均为实拍(-2.2)：Burst-Aware 2 帧均值仅 0.3，远低于高危红线！
        val singleGlitch = listOf(-2.2f, -2.0f, -2.1f, -2.2f, 2.8f, -2.2f, -2.1f, -2.0f, -1.9f, -2.2f, -2.1f, -2.0f)
        val resGlitch = SilverEyeOrtEngine.aggregateSegmentLogits(singleGlitch)
        assertTrue("孤立单帧毛刺不应被误判为高危（aggLogit < 0.6）", resGlitch.aggLogit < 0.6f)
    }

    @Test
    fun testPatchHeatmapExtractionAndPeakLocalization() {
        // 构造模拟 [1][16][16] 原始 logits：背景为 -4.0（实拍），中心 (6..9, 6..9) 换脸区域为 +3.5（高危）
        val grid = Array(16) { r ->
            FloatArray(16) { c ->
                if (r in 6..9 && c in 6..9) 3.5f else -4.0f
            }
        }
        val batch = arrayOf(grid)
        val map = SilverEyeOrtEngine.parsePatchRiskMap16x16(batch)
        assertTrue("应正确解析 256 维 16x16 热力图", map != null && map.size == 256)
        val m = map!!
        assertTrue("中心伪造热点概率应 > 0.95", m[7 * 16 + 7] > 0.95f)
        assertTrue("背景实拍区域概率应 < 0.05", m[0] < 0.05f)
        val highCount = m.count { it >= 0.80f }
        assertEquals("应精确锁定 4x4=16 个热点网格", 16, highCount)
    }

    @Test
    fun testAudioV351GlobalAndTop4LocalSpliceCombination() {
        // 1. 纯真人 24 槽均低风险：联合分保持低位，零误杀
        val realSlots = FloatArray(24) { 0.04f }
        val (pReal, peakReal) = SilverEyeOrtEngine.combineAudioGlobalAndLocalProb(0.05f, realSlots)
        assertTrue("纯真人联合分应 < 0.10，实际 $pReal", pReal < 0.10f)
        assertEquals(0.04f, peakReal, 1e-4f)

        // 2. 孤立零散 4 槽鼓点/电音毛刺（非连续，全局真人 0.10）：门控必须拦截，绝不顶破 0.72 红线！
        val scatteredGlitch = FloatArray(24) { idx -> if (idx in setOf(2, 9, 15, 21)) 0.92f else 0.05f }
        val (pGlitch, _) = SilverEyeOrtEngine.combineAudioGlobalAndLocalProb(0.10f, scatteredGlitch)
        assertTrue("零散电音毛刺不得顶破红线（应 < 0.35），实际 $pGlitch", pGlitch < 0.35f)

        // 3. 真实 3s 局部连续拼接 AI（连续 6 槽 = 0.75s 均为 AI 0.94，全局被稀释为 0.25）：必须稳定越过 0.72 红线！
        val spliceSlots = FloatArray(24) { idx -> if (idx in 9..14) 0.94f else 0.05f }
        val (pSplice, peakSplice) = SilverEyeOrtEngine.combineAudioGlobalAndLocalProb(0.25f, spliceSlots)
        assertEquals(0.94f, peakSplice, 1e-4f)
        assertEquals(0.86f * 0.94f, pSplice, 1e-4f)
        assertTrue("真实 0.75s 连续局部拼接联合分必须越过 0.72 红线", pSplice >= 0.78f)
    }

    @Test
    fun testVideoTemporalInterframePixelStatsAnd268FeatureBuilder() {
        val n = 64 * 64
        val g1 = FloatArray(n) { 0.30f }
        val lap1 = FloatArray(n) { 0.01f }
        val h1 = FloatArray(48).apply { this[4] = 1f; this[20] = 1f; this[36] = 1f }
        val f1 = VisionQuality.TemporalPixelFrame(g1, lap1, h1)

        // 首帧统计：差分前 3 维与色度漂移为 0，分块比默认为 1.0
        val sFirst = VisionQuality.computeInterframePixelStats(null, f1)
        assertEquals(7, sFirst.size)
        assertEquals(0f, sFirst[0], 1e-5f)
        assertEquals(0f, sFirst[5], 1e-5f)
        assertEquals(1f, sFirst[6], 1e-5f)

        // 静止同帧：全差分应为 0
        val sStill = VisionQuality.computeInterframePixelStats(f1, f1)
        assertEquals(0f, sStill[0], 1e-5f)
        assertEquals(0f, sStill[2], 1e-5f)
        assertEquals(0f, sStill[5], 1e-5f)

        // 局部高频闪烁突变帧（左上角 16x16 块大幅抖动 + 色度漂移）
        val g2 = g1.copyOf()
        val lap2 = lap1.copyOf()
        for (y in 0 until 16) {
            for (x in 0 until 16) {
                g2[y * 64 + x] = 0.80f
                lap2[y * 64 + x] = 0.25f
            }
        }
        val h2 = FloatArray(48).apply { this[10] = 1f; this[26] = 1f; this[42] = 1f }
        val f2 = VisionQuality.TemporalPixelFrame(g2, lap2, h2)
        val sFlicker = VisionQuality.computeInterframePixelStats(f1, f2)
        assertTrue("突变帧 P95 应显著大于 0.4", sFlicker[2] >= 0.45f)
        assertTrue("突变帧高频拉普拉斯残差应 > 0", sFlicker[3] > 0.01f)
        assertTrue("突变帧色度直方图漂移应接近 1.0", sFlicker[5] > 0.90f)
        assertTrue("孤立块突变空间比应明显抬升", sFlicker[6] > 0.50f)

        // 校验 268 维拼接布局（256 featV + 1 logit + 4 patchStats + 7 pixelDiff）
        val featV = FloatArray(256) { it * 0.01f }
        val patchMap = FloatArray(256) { if (it < 40) 0.90f else 0.10f }
        val f268 = SilverEyeOrtEngine.buildVideoTemporalFrameFeature(featV, 1.75f, patchMap, sFlicker)
        assertEquals(268, f268.size)
        assertEquals(0.42f, f268[42], 1e-5f)
        assertEquals(1.75f, f268[256], 1e-5f)
        assertEquals(0.90f, f268[258], 1e-4f) // max
        assertEquals(0.90f, f268[259], 1e-4f) // top40 mean
        assertEquals(sFlicker[2], f268[263], 1e-5f) // pixel P95
    }

    @Test
    fun testVideoTemporalAlertAndAudioFrameMapPresentation() {
        // 单帧视觉低分 (0.18)，但 Motion-Decoupled Temporal-Diff v3.5 跨 6 帧检出 0.94 高危（Sora/可灵类）
        val baseRep = makeReport(
            level = VerdictLevel.HIGH,
            vProb = 0.94f,
            aProb = 0.12f,
            vAlert = true,
            aAlert = false,
        )
        val audioMap = FloatArray(24) { if (it in 8..11) 0.15f else 0.05f }
        val rep = baseRep.copy(
            vision = baseRep.vision?.copy(
                probSingle = 0.18f,
                temporalAvailable = true,
                temporalProb = 0.94f,
                temporalFrameCount = 6,
            ),
            audio = baseRep.audio?.copy(frameRiskMap = audioMap, localPeakProb = 0.15f),
            verdict = baseRep.verdict.copy(
                visionProbSingle = 0.18f,
                visionProbGated = 0.94f,
                temporalProb = 0.94f,
                temporalAlert = true,
                temporalFrameCount = 6,
                audioFrameRiskMap = audioMap,
            ),
        )
        val p = SensoryCompensationFormatter.format(rep)
        assertTrue("胶囊阶段2应点明运动时序AI: ${p.capsuleStage2Issue}", p.capsuleStage2Issue.contains("时序"))
        assertTrue("主标题应点明跨帧运动/文生视频: ${p.mainTitle}", p.mainTitle.contains("跨帧运动"))
        assertTrue("视觉徽章应提示 Sora/可灵类: ${p.visionBadge.detailSubtext}", p.visionBadge.detailSubtext.contains("Sora"))
        assertTrue(p.shouldHighlightVisionOnScreen)
        assertEquals(24, p.audioFrameRiskMap?.size)
        assertEquals(6, p.videoTemporalFrames)
    }
}
