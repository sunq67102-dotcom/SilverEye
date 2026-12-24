package com.silvereye.app.config

import android.content.Context
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

/**
 * 界面展示模式：
 * - ELDER_USER：静鉴主模式（面向听障、重听与静音场景的视觉辅助、无级震动、手帐荧光批注与滚动离线字幕）
 * - DEVELOPER ：研发模式（原始 logit、元素融合权重、10 类后期与 7 类话术概率分布、6 阶段耗时与穿透红框）
 */
enum class AppMode(val label: String) {
    ELDER_USER("静鉴"),
    DEVELOPER("研发"),
}

/**
 * ONNX Runtime 执行后端配置。
 */
enum class ExecutionBackend(val label: String, val desc: String) {
    CPU("XNNPACK+CPU 混编（推荐）", "视觉走 XNNPACK-2T，其余走大核零自旋 2T；骁龙 8 Elite 实测快通道 35-65ms"),
    NNAPI("NNAPI 硬件加速", "尝试交由系统 NNAPI 调度，部分动态量化算子会回退 CPU"),
    QNN_PROBE("高通 QNN / XNNPACK 极速", "检测本机 Hexagon QNN 驱动并启用 XNNPACK-2T 零自旋加速"),
}

data class SettingsState(
    val appMode: AppMode = AppMode.ELDER_USER,
    val selectedTier: PerformanceTier = PerformanceTier.AUTO,
    val effectiveTier: PerformanceTier = PerformanceTier.BALANCED,
    val backend: ExecutionBackend = ExecutionBackend.CPU,
    val ttsAutoReadHighRisk: Boolean = false,
    val alertOncePerVideo: Boolean = true,
    val preferMicFallbackWhenCaptureMuted: Boolean = true,
    val hapticAlertEnabled: Boolean = true,
    val hapticHighRiskRepeat: Boolean = true,
    val journalVisualHighlight: Boolean = true,
    val alwaysOnSubtitles: Boolean = true,
)

class AppSettingsRepository(private val context: Context) {
    private val prefs = context.getSharedPreferences("silvereye_settings_v2", Context.MODE_PRIVATE)
    private val _state = MutableStateFlow(loadInitial())
    val state: StateFlow<SettingsState> = _state.asStateFlow()

    private fun loadInitial(): SettingsState {
        val mode = runCatching {
            AppMode.valueOf(prefs.getString("app_mode", AppMode.ELDER_USER.name) ?: AppMode.ELDER_USER.name)
        }.getOrDefault(AppMode.ELDER_USER)

        val tier = runCatching {
            PerformanceTier.valueOf(prefs.getString("perf_tier", PerformanceTier.AUTO.name) ?: PerformanceTier.AUTO.name)
        }.getOrDefault(PerformanceTier.AUTO)

        val backend = runCatching {
            ExecutionBackend.valueOf(prefs.getString("ort_backend", ExecutionBackend.CPU.name) ?: ExecutionBackend.CPU.name)
        }.getOrDefault(ExecutionBackend.CPU)

        return SettingsState(
            appMode = mode,
            selectedTier = tier,
            effectiveTier = PerformanceTier.resolveEffective(tier, context),
            backend = backend,
            ttsAutoReadHighRisk = prefs.getBoolean("tts_auto_v34", false),
            alertOncePerVideo = prefs.getBoolean("alert_once", true),
            preferMicFallbackWhenCaptureMuted = prefs.getBoolean("mic_fallback", true),
            hapticAlertEnabled = prefs.getBoolean("haptic_alert", true),
            hapticHighRiskRepeat = prefs.getBoolean("haptic_repeat", true),
            journalVisualHighlight = prefs.getBoolean("journal_visual_hl", true),
            alwaysOnSubtitles = prefs.getBoolean("always_on_subtitles", true),
        )
    }

    fun setAppMode(mode: AppMode) {
        prefs.edit().putString("app_mode", mode.name).apply()
        _state.value = _state.value.copy(appMode = mode)
    }

    fun toggleAppMode() {
        val next = if (_state.value.appMode == AppMode.ELDER_USER) AppMode.DEVELOPER else AppMode.ELDER_USER
        setAppMode(next)
    }

    fun setPerformanceTier(tier: PerformanceTier) {
        prefs.edit().putString("perf_tier", tier.name).apply()
        _state.value = _state.value.copy(
            selectedTier = tier,
            effectiveTier = PerformanceTier.resolveEffective(tier, context),
        )
    }

    fun setBackend(backend: ExecutionBackend) {
        prefs.edit().putString("ort_backend", backend.name).apply()
        _state.value = _state.value.copy(backend = backend)
    }

    fun setTtsAutoRead(enabled: Boolean) {
        prefs.edit().putBoolean("tts_auto_v34", enabled).apply()
        _state.value = _state.value.copy(ttsAutoReadHighRisk = enabled)
    }

    fun setAlertOncePerVideo(enabled: Boolean) {
        prefs.edit().putBoolean("alert_once", enabled).apply()
        _state.value = _state.value.copy(alertOncePerVideo = enabled)
    }

    fun setMicFallback(enabled: Boolean) {
        prefs.edit().putBoolean("mic_fallback", enabled).apply()
        _state.value = _state.value.copy(preferMicFallbackWhenCaptureMuted = enabled)
    }

    fun setHapticAlertEnabled(enabled: Boolean) {
        prefs.edit().putBoolean("haptic_alert", enabled).apply()
        _state.value = _state.value.copy(hapticAlertEnabled = enabled)
    }

    fun setHapticHighRiskRepeat(enabled: Boolean) {
        prefs.edit().putBoolean("haptic_repeat", enabled).apply()
        _state.value = _state.value.copy(hapticHighRiskRepeat = enabled)
    }

    fun setJournalVisualHighlight(enabled: Boolean) {
        prefs.edit().putBoolean("journal_visual_hl", enabled).apply()
        _state.value = _state.value.copy(journalVisualHighlight = enabled)
    }

    fun setAlwaysOnSubtitles(enabled: Boolean) {
        prefs.edit().putBoolean("always_on_subtitles", enabled).apply()
        _state.value = _state.value.copy(alwaysOnSubtitles = enabled)
    }
}
