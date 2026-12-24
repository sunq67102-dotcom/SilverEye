package com.silvereye.app.accessibility

import android.content.Context
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import kotlin.math.pow
import kotlin.math.roundToInt

/**
 * 静鉴（SilentLens）语义震动类型：
 * 每种异常对应一套复杂但固定可学习的节奏型，配合 50%~100% 无级振幅，让听障与静音用户靠手心触感瞬间分辨风险来源。
 */
enum class HapticSemantic(val label: String, val rhythmDesc: String) {
    /** 仅配音疑似 AI：声波起伏型（轻-中-重-长拖尾，模拟声音颤动） */
    AUDIO_ONLY_AI("仅配音疑似 AI", "声波起伏（轻-重-长波）"),

    /** 仅画面疑似 AI：快门连拍型（干脆三连短击，像相机抓拍） */
    VISION_ONLY_AI("仅画面疑似 AI", "快门连拍（三连短击）"),

    /** 音画双异常：双轨交错重锤型（快门三连 + 声波长波交织，高紧迫感） */
    BOTH_AV_AI("音画双轨异常", "交错重锤（三连+双长波）"),

    /** 独立涉诈话术预警：沉稳敲门型（咚-咚 两次稳重敲击，区分于 AI 伪造） */
    TEXT_RISK("涉诈话术预警", "沉稳敲门（双敲提醒）"),
}

/**
 * 50%–100% 无级振幅语义震动引擎：
 * 1. < 50%：静默不打扰；
 * 2. 50% ~ 100%：按线性马达 1..255 振幅无级映射强度，同时随风险升高逐步收紧脉冲间隙；
 * 3. 高危二段重提醒：强震约 2 秒 -> 停顿 1.8 秒 -> 若用户尚未划走或点掉确认，自动再提醒一次（上限 1 次，触控/划走即刻秒停）。
 */
class HapticAlertManager(context: Context) {

    private val appContext = context.applicationContext
    private val mainHandler = Handler(Looper.getMainLooper())
    private var pendingRepeatRunnable: Runnable? = null

    private val vibrator: Vibrator? by lazy {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            val mgr = appContext.getSystemService(Context.VIBRATOR_MANAGER_SERVICE) as? VibratorManager
            mgr?.defaultVibrator
        } else {
            @Suppress("DEPRECATION")
            appContext.getSystemService(Context.VIBRATOR_SERVICE) as? Vibrator
        }
    }

    /**
     * 按 AI 率或风险分（0.50..1.00）触发无级语义震动。
     * @param score 0f..1f 概率，低于 0.50f 直接静默返回
     * @param semantic 固定语义节奏类型
     * @param highRiskRepeatEnabled 是否在高危（>=0.75 或 isHigh）时启用“强震约2秒→停顿→未划走再提醒一次”
     * @param isHigh 是否已达系统红线高危
     */
    fun triggerContinuousAlert(
        score: Float,
        semantic: HapticSemantic,
        highRiskRepeatEnabled: Boolean = true,
        isHigh: Boolean = score >= 0.75f,
    ) {
        val clamped = score.coerceIn(0f, 1f)
        if (clamped < 0.50f) return
        val vib = vibrator ?: return
        if (!vib.hasVibrator()) return

        cancel()

        // 将 50%~100% 映射为 0.0~1.0 无级强度因子
        val intensity = ((clamped - 0.50f) / 0.50f).coerceIn(0f, 1f)
        val mainWave = buildSemanticWaveform(semantic, intensity, extendedHighBurst = isHigh || clamped >= 0.80f)
        playWaveform(vib, mainWave.first, mainWave.second)

        // 高危二段重提醒：主强震约 2 秒结束后停顿 1.8 秒，若期间未收到 cancel()（未划走/未点击），再提醒一次
        if (highRiskRepeatEnabled && (isHigh || clamped >= 0.78f)) {
            val mainDurMs = mainWave.first.sum()
            val pauseBeforeRepeatMs = 1800L
            val repeatTask = Runnable {
                val followWave = buildSemanticWaveform(
                    semantic = semantic,
                    intensity = (intensity * 0.92f).coerceIn(0.25f, 1f),
                    extendedHighBurst = clamped >= 0.90f,
                )
                playWaveform(vib, followWave.first, followWave.second)
            }
            pendingRepeatRunnable = repeatTask
            mainHandler.postDelayed(repeatTask, mainDurMs + pauseBeforeRepeatMs)
        }
    }

    /** 设置页试震预览（单次完整体验，不触发后台二次重提醒）。 */
    fun previewSemantic(semantic: HapticSemantic, sampleScore: Float) {
        triggerContinuousAlert(
            score = sampleScore.coerceIn(0.50f, 1.0f),
            semantic = semantic,
            highRiskRepeatEnabled = false,
            isHigh = sampleScore >= 0.78f,
        )
    }

    /** 立刻停止正在进行的震动并取消任何待执行的重提醒（点击悬浮窗、划走视频、待机时调用）。 */
    fun cancel() {
        pendingRepeatRunnable?.let { mainHandler.removeCallbacks(it) }
        pendingRepeatRunnable = null
        runCatching { vibrator?.cancel() }
    }

    private fun playWaveform(vib: Vibrator, timings: LongArray, amplitudes: IntArray) {
        runCatching {
            val effect = if (vib.hasAmplitudeControl()) {
                VibrationEffect.createWaveform(timings, amplitudes, -1)
            } else {
                VibrationEffect.createWaveform(timings, -1)
            }
            vib.vibrate(effect)
        }
    }

    /**
     * 构造复杂且固定可记忆的语义震动波形（timings 毫秒数组 + amplitudes 0..255 振幅数组）。
     * - 强度无级缩放：50% 时柔和细腻（~36..68 振幅），80% 时清晰有力（~140..195），95~100% 满振幅高频急促（225..255）；
     * - 间隙紧迫度：随 intensity 从 1.0 倍收缩至 0.72 倍；
     * - extendedHighBurst=true 时总时长控制在 ~1.85~2.15 秒，契合“强震约 2 秒”体验。
     */
    internal fun buildSemanticWaveform(
        semantic: HapticSemantic,
        intensity: Float,
        extendedHighBurst: Boolean,
    ): Pair<LongArray, IntArray> {
        val shaped = intensity.toDouble().pow(1.12).toFloat()
        val gapScale = 1.0f - 0.28f * intensity
        val durBoost = 1.0f + 0.22f * intensity

        fun amp(ratio: Float): Int {
            val base = 34f + 221f * shaped * ratio
            return base.roundToInt().coerceIn(28, 255)
        }

        fun gap(ms: Int): Long = (ms * gapScale).roundToInt().coerceAtLeast(35).toLong()
        fun on(ms: Int): Long = (ms * durBoost).roundToInt().coerceAtLeast(32).toLong()

        val times = mutableListOf<Long>()
        val amps = mutableListOf<Int>()

        fun addRest(ms: Long) {
            times.add(ms)
            amps.add(0)
        }

        fun addPulse(ms: Long, amplitude: Int) {
            times.add(ms)
            amps.add(amplitude)
        }

        // Waveform 首项为初始等待 0ms
        addRest(0L)

        val cycles = if (extendedHighBurst) 3 else if (intensity >= 0.45f) 2 else 1

        when (semantic) {
            HapticSemantic.AUDIO_ONLY_AI -> {
                // 声波起伏型：轻(45ms) - 中(65ms) - 重长波(185ms)
                repeat(cycles) { idx ->
                    if (idx > 0) addRest(gap(165))
                    addPulse(on(46), amp(0.55f))
                    addRest(gap(52))
                    addPulse(on(68), amp(0.80f))
                    addRest(gap(56))
                    addPulse(on(185), amp(1.00f))
                }
            }

            HapticSemantic.VISION_ONLY_AI -> {
                // 快门连拍型：哒-哒-哒 干脆三连击 + 小尾音
                repeat(cycles) { idx ->
                    if (idx > 0) addRest(gap(175))
                    addPulse(on(62), amp(0.88f))
                    addRest(gap(58))
                    addPulse(on(62), amp(0.94f))
                    addRest(gap(58))
                    addPulse(on(78), amp(1.00f))
                    addRest(gap(90))
                    addPulse(on(110), amp(0.75f))
                }
            }

            HapticSemantic.BOTH_AV_AI -> {
                // 双轨交错重锤型：三连快门 + 声波双长重锤（约 2 秒强迫紧迫感）
                val loops = if (extendedHighBurst) 2 else 1
                repeat(loops) { idx ->
                    if (idx > 0) addRest(gap(140))
                    // 视觉三连
                    addPulse(on(56), amp(0.90f))
                    addRest(gap(48))
                    addPulse(on(56), amp(0.96f))
                    addRest(gap(48))
                    addPulse(on(68), amp(1.00f))
                    addRest(gap(85))
                    // 声学双长重锤
                    addPulse(on(195), amp(1.00f))
                    addRest(gap(75))
                    addPulse(on(240), amp(1.00f))
                }
            }

            HapticSemantic.TEXT_RISK -> {
                // 沉稳敲门型：咚-咚 双敲（稳重、短促、不与 AI 伪造混淆）
                val loops = if (extendedHighBurst) 2 else 1
                repeat(loops) { idx ->
                    if (idx > 0) addRest(gap(220))
                    addPulse(on(92), amp(0.86f))
                    addRest(gap(95))
                    addPulse(on(118), amp(0.98f))
                }
            }
        }

        return Pair(times.toLongArray(), amps.toIntArray())
    }
}
