package com.silvereye.app.config

import android.content.Context
import com.silvereye.app.engine.CloudInferenceClient
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

/**
 * 算力运行模式（端云双模一键自由切换）：
 * - LOCAL_OFFLINE：100% 手机本地全离线推理（零隐私上传、无网可用，默认模式）
 * - CLOUD_MODAL  ：一切模型计算交由 Modal Serverless L4 GPU 云端高速完成（本机零 ONNX 推理、零发热、同步高精度 Whisper 字幕与全图 OCR）
 */
enum class ComputeMode(val label: String, val badge: String, val desc: String) {
    LOCAL_OFFLINE(
        label = "本地全离线（默认）",
        badge = "隐私零上传",
        desc = "全部模型在手机端侧离线运行，无网可用，零画面/音频离开手机",
    ),
    CLOUD_MODAL(
        label = "云端 GPU 极速（Modal）",
        badge = "L4 GPU 全托管",
        desc = "一切模型推理交由云端 Modal GPU 高速完成，本机零发热并解锁同步 Whisper 字幕与全图 OCR",
    ),
}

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
    val computeMode: ComputeMode = ComputeMode.LOCAL_OFFLINE,
    val cloudEndpointUrl: String = CloudInferenceClient.DEFAULT_ENDPOINT,
    val cloudApiToken: String = CloudInferenceClient.DEFAULT_TOKEN,
    val cloudFallbackToLocal: Boolean = true,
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

        val compute = runCatching {
            ComputeMode.valueOf(prefs.getString("compute_mode", ComputeMode.LOCAL_OFFLINE.name) ?: ComputeMode.LOCAL_OFFLINE.name)
        }.getOrDefault(ComputeMode.LOCAL_OFFLINE)

        val tier = runCatching {
            PerformanceTier.valueOf(prefs.getString("perf_tier", PerformanceTier.AUTO.name) ?: PerformanceTier.AUTO.name)
        }.getOrDefault(PerformanceTier.AUTO)

        val backend = runCatching {
            ExecutionBackend.valueOf(prefs.getString("ort_backend", ExecutionBackend.CPU.name) ?: ExecutionBackend.CPU.name)
        }.getOrDefault(ExecutionBackend.CPU)

        val savedEndpoint = prefs.getString("cloud_endpoint_url", CloudInferenceClient.DEFAULT_ENDPOINT)
            ?.takeIf { it.isNotBlank() } ?: CloudInferenceClient.DEFAULT_ENDPOINT
        // v3.7.2 自动将旧美东直连默认地址无缝升级至低延迟 VPS 极速中继（用户仍可在设置页随时切回美西直连）
        val isLegacyDirect = savedEndpoint == CloudInferenceClient.LEGACY_USEAST_ENDPOINT ||
            (savedEndpoint == CloudInferenceClient.DIRECT_MODAL_ENDPOINT && !prefs.getBoolean("cloud_endpoint_migrated_v371", false))
        val resolvedEndpoint = if (isLegacyDirect) {
            prefs.edit()
                .putString("cloud_endpoint_url", CloudInferenceClient.DEFAULT_ENDPOINT)
                .putBoolean("cloud_endpoint_migrated_v371", true)
                .apply()
            CloudInferenceClient.DEFAULT_ENDPOINT
        } else {
            savedEndpoint
        }

        return SettingsState(
            appMode = mode,
            computeMode = compute,
            cloudEndpointUrl = resolvedEndpoint,
            cloudApiToken = prefs.getString("cloud_api_token", CloudInferenceClient.DEFAULT_TOKEN)
                ?: CloudInferenceClient.DEFAULT_TOKEN,
            cloudFallbackToLocal = prefs.getBoolean("cloud_fallback_local", true),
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

    fun setComputeMode(mode: ComputeMode) {
        prefs.edit().putString("compute_mode", mode.name).apply()
        _state.value = _state.value.copy(computeMode = mode)
    }

    fun setCloudEndpointUrl(url: String) {
        val clean = url.trim()
        prefs.edit().putString("cloud_endpoint_url", clean).apply()
        _state.value = _state.value.copy(cloudEndpointUrl = clean)
    }

    fun setCloudApiToken(token: String) {
        val clean = token.trim()
        prefs.edit().putString("cloud_api_token", clean).apply()
        _state.value = _state.value.copy(cloudApiToken = clean)
    }

    fun setCloudFallbackToLocal(enabled: Boolean) {
        prefs.edit().putBoolean("cloud_fallback_local", enabled).apply()
        _state.value = _state.value.copy(cloudFallbackToLocal = enabled)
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
