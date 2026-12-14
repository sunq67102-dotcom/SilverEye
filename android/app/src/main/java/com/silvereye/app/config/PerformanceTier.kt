package com.silvereye.app.config

import android.app.ActivityManager
import android.content.Context
import android.os.Build

/**
 * 性能等级区分配置（严格对齐项目方案第 07 节：骁龙 8 系 / 骁龙 6 系 / 老年省电档 / 自动适配）。
 * 控制抽帧频率、双视角高清局部裁切、OCR/ASR 触发间隔、ONNX 线程数与后端加速策略。
 */
enum class PerformanceTier(
    val displayName: String,
    val badge: String,
    val targetDevices: String,
    val description: String,
    val sampleFps: Float,
    val maxVideoFrames: Int,
    val maxAudioWindows: Int,
    val dualViewMode: DualViewMode,
    val ocrMinIntervalMs: Long,
    val ocrFrameDiffThreshold: Float,
    val asrStrategy: AsrTriggerStrategy,
    val asrMaxSeconds: Float,
    val ortThreads: Int,
    val preferAccelerator: Boolean,
    val cooldownMs: Long,
    val targetFirstAlertSec: String,
) {
    AUTO(
        displayName = "自动适配",
        badge = "智能推荐",
        targetDevices = "按本机芯片与内存自动匹配",
        description = "首次启动自动检测本机 SoC、CPU 核心数与总内存，智能选择最佳流畅与功耗平衡点。",
        sampleFps = 2.0f,
        maxVideoFrames = 6,
        maxAudioWindows = 3,
        dualViewMode = DualViewMode.ADAPTIVE,
        ocrMinIntervalMs = 2400L,
        ocrFrameDiffThreshold = 0.08f,
        asrStrategy = AsrTriggerStrategy.VOICE_SUMMARY,
        asrMaxSeconds = 4.5f,
        ortThreads = 4,
        preferAccelerator = true,
        cooldownMs = 180L,
        targetFirstAlertSec = "≤ 3.5 秒",
    ),
    FLAGSHIP(
        displayName = "旗舰高性能",
        badge = "高帧全开",
        targetDevices = "骁龙 8 Gen 2/3/Elite · 天玑 9300+",
        description = "高密抽帧（4–6 fps）+ 全开高清局部双视角 + 画面变化即 OCR + 连续人声实时转写，首判最快。",
        sampleFps = 4.5f,
        maxVideoFrames = 8,
        maxAudioWindows = 4,
        dualViewMode = DualViewMode.ALWAYS_ON,
        ocrMinIntervalMs = 1200L,
        ocrFrameDiffThreshold = 0.05f,
        asrStrategy = AsrTriggerStrategy.ALWAYS_ON_VOICE,
        asrMaxSeconds = 6.0f,
        ortThreads = 4,
        preferAccelerator = true,
        cooldownMs = 40L,
        targetFirstAlertSec = "≤ 2.5 秒",
    ),
    BALANCED(
        displayName = "均衡流畅档",
        badge = "默认推荐",
        targetDevices = "骁龙 7 系 · 骁龙 6 Gen 1 · 主流中端机",
        description = "2 fps 稳健采样 + 高分/疑似帧按需启高清双视角 + 区域变化去重 OCR + 4 秒人声摘要转写，兼顾温控。",
        sampleFps = 2.0f,
        maxVideoFrames = 6,
        maxAudioWindows = 3,
        dualViewMode = DualViewMode.ADAPTIVE,
        ocrMinIntervalMs = 2400L,
        ocrFrameDiffThreshold = 0.08f,
        asrStrategy = AsrTriggerStrategy.VOICE_SUMMARY,
        asrMaxSeconds = 4.5f,
        ortThreads = 4,
        preferAccelerator = false,
        cooldownMs = 180L,
        targetFirstAlertSec = "≤ 4.0 秒",
    ),
    ECO(
        displayName = "省电老年档",
        badge = "低耗降温",
        targetDevices = "入门机 · 老年机 · 低电量场景",
        description = "1 fps 轻量抽帧 + 仅整图单视角 + 优先无障碍文字少跑 OCR + 异常或无字幕时按需启 ASR，长时运行不发烫。",
        sampleFps = 1.0f,
        maxVideoFrames = 4,
        maxAudioWindows = 2,
        dualViewMode = DualViewMode.OFF,
        ocrMinIntervalMs = 5000L,
        ocrFrameDiffThreshold = 0.14f,
        asrStrategy = AsrTriggerStrategy.ON_DEMAND_ONLY,
        asrMaxSeconds = 3.2f,
        ortThreads = 2,
        preferAccelerator = false,
        cooldownMs = 420L,
        targetFirstAlertSec = "≤ 5.0 秒",
    );

    enum class DualViewMode { ALWAYS_ON, ADAPTIVE, OFF }
    enum class AsrTriggerStrategy { ALWAYS_ON_VOICE, VOICE_SUMMARY, ON_DEMAND_ONLY }

    companion object {
        /**
         * 自动探测当前手机硬件能力并映射为实际生效的性能档位。
         */
        fun detectRecommendedTier(context: Context): PerformanceTier {
            val am = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
            val memInfo = ActivityManager.MemoryInfo()
            am.getMemoryInfo(memInfo)
            val totalRamGb = memInfo.totalMem.toDouble() / (1024.0 * 1024.0 * 1024.0)
            val cores = Runtime.getRuntime().availableProcessors()
            val soc = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                (Build.SOC_MODEL ?: "").uppercase()
            } else {
                Build.HARDWARE.uppercase()
            }

            val isFlagshipSoc = listOf("SM8", "SD8", "MT69", "DIMENSITY 9", "KIRIN 9", "EXYNOS 2", "TENSOR G3", "TENSOR G4")
                .any { soc.contains(it) }

            return when {
                isFlagshipSoc || (totalRamGb >= 10.5 && cores >= 8) -> FLAGSHIP
                totalRamGb >= 5.5 && cores >= 6 -> BALANCED
                else -> ECO
            }
        }

        fun resolveEffective(selected: PerformanceTier, context: Context): PerformanceTier {
            return if (selected == AUTO) detectRecommendedTier(context) else selected
        }
    }
}
