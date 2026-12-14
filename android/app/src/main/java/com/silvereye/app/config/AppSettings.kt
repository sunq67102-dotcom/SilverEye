package com.silvereye.app.config

import android.content.Context
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

/**
 * 界面展示模式：
 * - ELDER_USER：适老极简守护模式（超大字号、大白话风险提示、零技术术语、支持一键 TTS 朗读）
 * - DEVELOPER ：开发者科研基准模式（6 阶段耗时拆解、PSS 内存/电池温度、M1/M2/M3 三线对照、OCR/ASR 原文、导出 JSON）
 */
enum class AppMode(val label: String) {
    ELDER_USER("普通用户"),
    DEVELOPER("开发者"),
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
    val ttsAutoReadHighRisk: Boolean = true,
    val alertOncePerVideo: Boolean = true,
    val preferMicFallbackWhenCaptureMuted: Boolean = true,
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
            ttsAutoReadHighRisk = prefs.getBoolean("tts_auto", true),
            alertOncePerVideo = prefs.getBoolean("alert_once", true),
            preferMicFallbackWhenCaptureMuted = prefs.getBoolean("mic_fallback", true),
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
        prefs.edit().putBoolean("tts_auto", enabled).apply()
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
}
