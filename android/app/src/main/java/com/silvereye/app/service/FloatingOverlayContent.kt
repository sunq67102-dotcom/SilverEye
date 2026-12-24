package com.silvereye.app.service

import android.view.View
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleOwner
import androidx.lifecycle.LifecycleRegistry
import androidx.lifecycle.ViewModelStore
import androidx.lifecycle.ViewModelStoreOwner
import androidx.lifecycle.setViewTreeLifecycleOwner
import androidx.lifecycle.setViewTreeViewModelStoreOwner
import androidx.savedstate.SavedStateRegistry
import androidx.savedstate.SavedStateRegistryController
import androidx.savedstate.SavedStateRegistryOwner
import androidx.savedstate.setViewTreeSavedStateRegistryOwner
import com.silvereye.app.model.FullDetectionReport
import com.silvereye.app.model.VerdictLevel
import com.silvereye.app.ui.components.verdictVisualOf
import com.silvereye.app.ui.motion.LiquidMotion
import com.silvereye.app.ui.motion.MistVisibility
import com.silvereye.app.ui.motion.mistLayer
import com.silvereye.app.ui.motion.springPress
import com.silvereye.app.ui.theme.SilverEyeColors
import com.silvereye.app.ui.theme.SilverEyeTheme
import io.github.neoruaa.glasmio.icons.SfIcon
import kotlin.math.max

/**
 * 为 Service 挂载的悬浮 Dialog / ComposeView 提供标准 Lifecycle / SavedState / ViewModelStore 宿主。
 */
internal class OverlayWindowLifecycleOwner : LifecycleOwner, ViewModelStoreOwner, SavedStateRegistryOwner {
    private val lifecycleRegistry = LifecycleRegistry(this)
    private val savedStateController = SavedStateRegistryController.create(this)
    private val store = ViewModelStore()

    override val lifecycle: Lifecycle get() = lifecycleRegistry
    override val viewModelStore: ViewModelStore get() = store
    override val savedStateRegistry: SavedStateRegistry get() = savedStateController.savedStateRegistry

    fun onCreate() {
        savedStateController.performAttach()
        savedStateController.performRestore(null)
        lifecycleRegistry.handleLifecycleEvent(Lifecycle.Event.ON_CREATE)
        lifecycleRegistry.handleLifecycleEvent(Lifecycle.Event.ON_START)
        lifecycleRegistry.handleLifecycleEvent(Lifecycle.Event.ON_RESUME)
    }

    fun attachToView(view: View) {
        view.setViewTreeLifecycleOwner(this)
        view.setViewTreeViewModelStoreOwner(this)
        view.setViewTreeSavedStateRegistryOwner(this)
    }

    fun onDestroy() {
        runCatching {
            lifecycleRegistry.handleLifecycleEvent(Lifecycle.Event.ON_PAUSE)
            lifecycleRegistry.handleLifecycleEvent(Lifecycle.Event.ON_STOP)
            lifecycleRegistry.handleLifecycleEvent(Lifecycle.Event.ON_DESTROY)
            store.clear()
        }
    }
}

/** 悬浮窗贴合轮廓几何常量（Window 大小严格贴合玻璃圆角，配合 SurfaceFlinger 硬件级局部实时背景模糊）。 */
internal object OverlayMetrics {
    val ElderDotSize = 40.dp
    val DevCapsuleW = 122.dp
    val DevCapsuleH = 38.dp
    val ExpandedElderW = 294.dp
    val ExpandedElderH = 314.dp
    val ExpandedDevW = 306.dp
    val ExpandedDevH = 334.dp
}

data class OverlayUiState(
    val isDev: Boolean = false,
    val isExpanded: Boolean = false,
    val dockedRight: Boolean = true,
    val isStandby: Boolean = false,
    val standbyReason: String = "",
    val report: FullDetectionReport? = null,
    val isDragging: Boolean = false,
    val isOverDismissZone: Boolean = false,
)

/**
 * 跨应用 120fps 实时硬件局部模糊液态玻璃悬浮窗内容层：
 * - 真实跨应用底层画面模糊由 Android SurfaceFlinger 硬件合成器通过 `Window.setBackgroundBlurRadius` 120fps 实时驱动
 *   （只作用于窗口圆角轮廓内部，窗外 100% 清晰锐利，拖动与底层视频播放零延迟同步流动，绝无套娃重影）；
 * - Compose 层专注绘制液态玻璃菲涅尔高光边缘、顶部镜面折射光带与雾聚/雾散丝滑交互内容，常态 0fps 零耗电！
 */
@Composable
fun FloatingOverlayContent(
    state: OverlayUiState,
    onRequestExpand: () -> Unit,
    onRequestCollapse: () -> Unit,
    onSpeak: (String) -> Unit,
    onOpenHome: () -> Unit,
    onDragStart: () -> Unit,
    onDragDelta: (dx: Float, dy: Float) -> Unit,
    onDragEnd: () -> Unit,
) {
    SilverEyeTheme(isDark = state.isDev) {
        val accentColor = resolveStatusAccent(state)
        val animatedAccent by animateColorAsState(
            targetValue = accentColor,
            animationSpec = LiquidMotion.mistSpring(),
            label = "overlay_accent",
        )

        val enterMist = remember { Animatable(1f) }
        LaunchedEffect(state.isExpanded, state.isDev) {
            enterMist.snapTo(0.28f)
            enterMist.animateTo(1f, LiquidMotion.mistSpring())
        }

        val cornerRadius = if (state.isExpanded) 26.dp else 999.dp
        val shape = RoundedCornerShape(cornerRadius)

        // 顶部镜面折射高光渐变 + 菲涅尔边缘描边（完全透出底下 SurfaceFlinger 120fps 实时模糊画面）
        val specularRimBrush = if (state.isDev) {
            Brush.linearGradient(
                listOf(
                    Color.White.copy(alpha = 0.42f),
                    SilverEyeColors.TechBlueBright.copy(alpha = 0.28f),
                    Color.White.copy(alpha = 0.14f),
                ),
            )
        } else {
            Brush.linearGradient(
                listOf(
                    Color.White.copy(alpha = 0.92f),
                    Color.White.copy(alpha = 0.45f),
                    Color(0x66CBD5E1),
                ),
            )
        }

        val topSheenBrush = if (state.isDev) {
            Brush.verticalGradient(
                listOf(
                    Color.White.copy(alpha = 0.14f),
                    Color.Transparent,
                    Color.Black.copy(alpha = 0.12f),
                ),
            )
        } else {
            Brush.verticalGradient(
                listOf(
                    Color.White.copy(alpha = 0.36f),
                    Color.White.copy(alpha = 0.08f),
                    Color.White.copy(alpha = 0.20f),
                ),
            )
        }

        val dragModifier = Modifier.pointerInput(state.isExpanded) {
            detectDragGestures(
                onDragStart = { onDragStart() },
                onDragEnd = { onDragEnd() },
                onDragCancel = { onDragEnd() },
                onDrag = { change, dragAmount ->
                    change.consume()
                    onDragDelta(dragAmount.x, dragAmount.y)
                },
            )
        }

        Box(
            modifier = Modifier
                .fillMaxSize()
                .clip(shape)
                .background(topSheenBrush)
                .border(width = 1.2.dp, brush = specularRimBrush, shape = shape)
                .then(
                    if (!state.isExpanded) {
                        dragModifier.clickable(
                            interactionSource = remember { MutableInteractionSource() },
                            indication = null,
                            onClick = onRequestExpand,
                        )
                    } else {
                        Modifier
                    },
                ),
            contentAlignment = Alignment.Center,
        ) {
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .mistLayer(
                        visibility = enterMist.value,
                        maxBlurDp = 10.dp,
                        minScale = 0.94f,
                    ),
                contentAlignment = Alignment.Center,
            ) {
                if (!state.isExpanded) {
                    if (state.isDev) {
                        DeveloperMiniCapsuleBody(state = state, accent = animatedAccent)
                    } else {
                        ElderMinimalDotBody(accent = animatedAccent)
                    }
                } else {
                    if (state.isDev) {
                        DeveloperExpandedHudBody(
                            state = state,
                            accent = animatedAccent,
                            dragModifier = dragModifier,
                            onCollapse = onRequestCollapse,
                            onOpenHome = onOpenHome,
                        )
                    } else {
                        ElderExpandedCardBody(
                            state = state,
                            accent = animatedAccent,
                            dragModifier = dragModifier,
                            onCollapse = onRequestCollapse,
                            onSpeak = onSpeak,
                            onOpenHome = onOpenHome,
                        )
                    }
                }
            }
        }
    }
}

/**
 * 普通模式收起态：0fps 静态纯净极简小圆点（完全零后台空转动画，零 GC，高留存！）。
 */
@Composable
private fun ElderMinimalDotBody(accent: Color) {
    Box(
        modifier = Modifier.fillMaxSize(),
        contentAlignment = Alignment.Center,
    ) {
        Box(
            modifier = Modifier
                .size(18.dp)
                .clip(CircleShape)
                .background(accent.copy(alpha = 0.24f)),
            contentAlignment = Alignment.Center,
        ) {
            Box(
                modifier = Modifier
                    .size(10.dp)
                    .clip(CircleShape)
                    .background(accent),
            )
        }
    }
}

/**
 * 开发者模式收起态：紧凑灵动玻璃遥测胶囊（静态 0fps，仅数据更新时刷新）。
 */
@Composable
private fun DeveloperMiniCapsuleBody(
    state: OverlayUiState,
    accent: Color,
) {
    val rep = state.report
    val pv = rep?.verdict?.visionProbGated
    val pa = rep?.verdict?.audioProbGated
    val maxAi = if (pv != null || pa != null) max(pv ?: 0f, pa ?: 0f) else null
    val mainScore = when {
        state.isStandby -> "待机"
        maxAi == null -> "--%"
        else -> "${(maxAi * 100).toInt()}%"
    }
    val msStr = if (state.isStandby || rep == null) "" else "${rep.telemetry.totalMs}ms"

    Row(
        modifier = Modifier
            .fillMaxSize()
            .padding(horizontal = 10.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.Center,
    ) {
        Box(
            modifier = Modifier
                .size(7.dp)
                .clip(CircleShape)
                .background(accent),
        )
        Spacer(Modifier.width(6.dp))
        Text(
            text = mainScore,
            color = Color.White,
            fontSize = 12.sp,
            fontWeight = FontWeight.Bold,
            fontFamily = FontFamily.Monospace,
            maxLines = 1,
        )
        if (msStr.isNotEmpty()) {
            Spacer(Modifier.width(6.dp))
            Box(
                modifier = Modifier
                    .width(1.dp)
                    .height(10.dp)
                    .background(Color.White.copy(alpha = 0.28f)),
            )
            Spacer(Modifier.width(6.dp))
            Text(
                text = msStr,
                color = Color(0xFFE2E8F0),
                fontSize = 10.5.sp,
                fontFamily = FontFamily.Monospace,
                maxLines = 1,
            )
        }
    }
}

/**
 * 普通模式展开态（实时硬件模糊液态玻璃卡片）：清爽白灰蓝高可读适老提醒卡。
 */
@Composable
private fun ElderExpandedCardBody(
    state: OverlayUiState,
    accent: Color,
    dragModifier: Modifier,
    onCollapse: () -> Unit,
    onSpeak: (String) -> Unit,
    onOpenHome: () -> Unit,
) {
    val report = state.report
    val verdict = report?.verdict
    val vis = verdict?.let { verdictVisualOf(it.level) }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .padding(16.dp),
        verticalArrangement = Arrangement.SpaceBetween,
    ) {
        Column(
            modifier = Modifier
                .weight(1f)
                .verticalScroll(rememberScrollState()),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Row(
                    modifier = Modifier
                        .weight(1f)
                        .then(dragModifier),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Row(
                        modifier = Modifier
                            .clip(CircleShape)
                            .background(accent.copy(alpha = 0.16f))
                            .padding(horizontal = 10.dp, vertical = 5.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(5.dp),
                    ) {
                        Box(Modifier.size(7.dp).clip(CircleShape).background(accent))
                        Text(
                            text = when {
                                state.isStandby -> "静默待机"
                                verdict?.level == VerdictLevel.HIGH -> "AI 合成高风险"
                                verdict?.textRiskFlagged == true -> "高危话术提醒"
                                verdict?.level == VerdictLevel.MEDIUM -> "建议谨慎核实"
                                verdict?.level == VerdictLevel.LOW -> "实时守护 · 安全"
                                else -> "银龄慧眼守护中"
                            },
                            color = accent,
                            fontSize = 12.sp,
                            fontWeight = FontWeight.Bold,
                        )
                    }
                }

                Spacer(Modifier.width(8.dp))

                Box(
                    modifier = Modifier
                        .size(32.dp)
                        .clip(CircleShape)
                        .background(SilverEyeColors.InkPrimary.copy(alpha = 0.10f))
                        .springPress(onClick = onCollapse),
                    contentAlignment = Alignment.Center,
                ) {
                    SfIcon(
                        systemName = "xmark",
                        contentDescription = "收起",
                        tint = SilverEyeColors.InkPrimary,
                        size = 12.dp,
                        weight = FontWeight.Bold,
                    )
                }
            }

            if (state.isStandby) {
                Text(
                    text = "当前处于「${state.standbyReason}」非媒体页，已自动静默待机；切回短视频后自动恢复守护。",
                    fontSize = 14.sp,
                    lineHeight = 21.sp,
                    color = SilverEyeColors.InkPrimary,
                )
            } else if (verdict == null) {
                Text(
                    text = "正在离线守护当前屏幕，打开任意短视频播放即可实时识别画面、配音与话术。",
                    fontSize = 14.sp,
                    lineHeight = 21.sp,
                    color = SilverEyeColors.InkPrimary,
                )
            } else {
                Text(
                    text = verdict.headline,
                    fontSize = 17.sp,
                    lineHeight = 23.sp,
                    fontWeight = FontWeight.Bold,
                    color = SilverEyeColors.InkPrimary,
                    maxLines = 2,
                    overflow = TextOverflow.Ellipsis,
                )
                Text(
                    text = verdict.elderAdvice,
                    fontSize = 13.5.sp,
                    lineHeight = 20.sp,
                    color = SilverEyeColors.InkPrimary.copy(alpha = 0.85f),
                    maxLines = 3,
                    overflow = TextOverflow.Ellipsis,
                )
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    OverlayMiniPart("画面", verdict.hasVision, verdict.visionAlert, Modifier.weight(1f))
                    OverlayMiniPart("声音", verdict.hasAudio, verdict.audioAlert, Modifier.weight(1f))
                    OverlayMiniPart(
                        report.text?.sceneName?.take(4) ?: "话术",
                        report.text != null,
                        verdict.textRiskFlagged,
                        Modifier.weight(1f),
                    )
                }
                if (verdict.verifyTips.isNotEmpty()) {
                    Text(
                        text = "建议：${verdict.verifyTips.first()}",
                        fontSize = 12.5.sp,
                        lineHeight = 18.sp,
                        color = SilverEyeColors.InkPrimary,
                        maxLines = 2,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
            }
        }

        Spacer(Modifier.height(10.dp))

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            if (verdict != null && !state.isStandby) {
                Box(
                    modifier = Modifier
                        .weight(1f)
                        .height(40.dp)
                        .clip(CircleShape)
                        .background(if (vis != null && verdict.level == VerdictLevel.HIGH) SilverEyeColors.AlertRed else SilverEyeColors.TechBlue)
                        .springPress(onClick = { onSpeak("${verdict.headline}。${verdict.elderAdvice}") }),
                    contentAlignment = Alignment.Center,
                ) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(6.dp),
                    ) {
                        SfIcon(
                            systemName = "speaker.wave.2.fill",
                            contentDescription = null,
                            tint = Color.White,
                            size = 14.dp,
                            weight = FontWeight.SemiBold,
                        )
                        Text("语音播报", color = Color.White, fontSize = 13.5.sp, fontWeight = FontWeight.SemiBold)
                    }
                }
            } else {
                Spacer(Modifier.weight(1f))
            }

            Box(
                modifier = Modifier
                    .height(40.dp)
                    .clip(CircleShape)
                    .background(Color.White.copy(alpha = 0.55f))
                    .border(0.8.dp, Color.White.copy(alpha = 0.75f), CircleShape)
                    .springPress(onClick = onOpenHome)
                    .padding(horizontal = 14.dp),
                contentAlignment = Alignment.Center,
            ) {
                Text("主界面", color = SilverEyeColors.InkPrimary, fontSize = 13.sp, fontWeight = FontWeight.SemiBold)
            }
        }
    }
}

@Composable
private fun OverlayMiniPart(
    label: String,
    available: Boolean,
    alert: Boolean,
    modifier: Modifier = Modifier,
) {
    val bg = when {
        !available -> Color.White.copy(alpha = 0.38f)
        alert -> SilverEyeColors.AlertRed.copy(alpha = 0.16f)
        else -> Color.White.copy(alpha = 0.48f)
    }
    val fg = when {
        !available -> SilverEyeColors.InkSecondary
        alert -> SilverEyeColors.AlertRed
        else -> SilverEyeColors.SafeGreen
    }
    Column(
        modifier = modifier
            .clip(RoundedCornerShape(10.dp))
            .background(bg)
            .border(0.6.dp, Color.White.copy(alpha = 0.55f), RoundedCornerShape(10.dp))
            .padding(vertical = 6.dp, horizontal = 6.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        Text(label, fontSize = 11.sp, color = SilverEyeColors.InkPrimary.copy(alpha = 0.78f), maxLines = 1)
        Text(
            text = when {
                !available -> "跳过"
                alert -> "异常"
                else -> "正常"
            },
            fontSize = 12.sp,
            fontWeight = FontWeight.Bold,
            color = fg,
        )
    }
}

/**
 * 开发者模式展开态（120fps 实时硬件局部模糊深蓝灰 HUD 仪表盘）。
 */
@Composable
private fun DeveloperExpandedHudBody(
    state: OverlayUiState,
    accent: Color,
    dragModifier: Modifier,
    onCollapse: () -> Unit,
    onOpenHome: () -> Unit,
) {
    var subTab by remember { mutableIntStateOf(0) }
    val rep = state.report

    Column(
        modifier = Modifier
            .fillMaxSize()
            .padding(14.dp),
        verticalArrangement = Arrangement.spacedBy(9.dp),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Row(
                modifier = Modifier
                    .weight(1f)
                    .then(dragModifier),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(7.dp),
            ) {
                Box(Modifier.size(8.dp).clip(CircleShape).background(accent))
                Text(
                    text = if (state.isStandby) "HUD · 待机" else "SilverEye HUD",
                    color = Color.White,
                    fontSize = 13.5.sp,
                    fontWeight = FontWeight.Bold,
                )
                if (rep?.verdict?.isV3Isolated == true) {
                    Text(
                        text = "v3",
                        color = SilverEyeColors.TechBlueBright,
                        fontSize = 10.sp,
                        fontFamily = FontFamily.Monospace,
                        modifier = Modifier
                            .clip(CircleShape)
                            .background(SilverEyeColors.TechBlue.copy(alpha = 0.30f))
                            .padding(horizontal = 6.dp, vertical = 2.dp),
                    )
                }
            }
            Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                Box(
                    modifier = Modifier
                        .size(30.dp)
                        .clip(CircleShape)
                        .background(Color.White.copy(alpha = 0.16f))
                        .springPress(onClick = onOpenHome),
                    contentAlignment = Alignment.Center,
                ) {
                    SfIcon(
                        systemName = "house.fill",
                        contentDescription = "回主界面",
                        tint = Color.White,
                        size = 12.dp,
                        weight = FontWeight.SemiBold,
                    )
                }
                Box(
                    modifier = Modifier
                        .size(30.dp)
                        .clip(CircleShape)
                        .background(Color.White.copy(alpha = 0.16f))
                        .springPress(onClick = onCollapse),
                    contentAlignment = Alignment.Center,
                ) {
                    SfIcon(
                        systemName = "xmark",
                        contentDescription = "收起",
                        tint = Color.White,
                        size = 11.dp,
                        weight = FontWeight.Bold,
                    )
                }
            }
        }

        if (state.isStandby || rep == null) {
            Text(
                text = if (state.isStandby) {
                    "当前处于「${state.standbyReason}」非媒体页，自动暂停采样；切回短视频后即刻恢复。"
                } else {
                    "等待首帧采样… 打开短视频播放即可实时显示音画概率与延迟。"
                },
                fontSize = 12.sp,
                lineHeight = 18.sp,
                color = Color(0xFFE2E8F0),
            )
            return
        }

        val v = rep.verdict
        val t = rep.telemetry

        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            HudMetricPill("总耗时", "${t.totalMs}ms", Modifier.weight(1f))
            HudMetricPill("PSS", "${t.pssMemoryMb.toInt()}MB", Modifier.weight(1f))
            HudMetricPill("温度", "${"%.1f".format(t.batteryTempC)}°C", Modifier.weight(1f))
        }

        Column(
            modifier = Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(14.dp))
                .background(Color.White.copy(alpha = 0.10f))
                .padding(10.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            HudThresholdBar("画面 Vision", v.visionProbGated, v.visionThreshold, v.visionWatchThreshold)
            HudThresholdBar("声音 Audio", v.audioProbGated, v.audioThreshold, v.audioWatchThreshold)
            HudThresholdBar("话术 ${rep.text?.sceneName?.take(3) ?: "Text"}", rep.text?.riskProb, 0.60f, 0.45f)
        }

        Row(
            modifier = Modifier
                .fillMaxWidth()
                .clip(CircleShape)
                .background(Color.White.copy(alpha = 0.12f))
                .padding(3.dp),
        ) {
            listOf("概览与元素", "OCR / ASR").forEachIndexed { idx, title ->
                val selected = subTab == idx
                Box(
                    modifier = Modifier
                        .weight(1f)
                        .clip(CircleShape)
                        .background(if (selected) SilverEyeColors.TechBlue.copy(alpha = 0.90f) else Color.Transparent)
                        .clickable(
                            interactionSource = remember { MutableInteractionSource() },
                            indication = null,
                        ) { subTab = idx }
                        .padding(vertical = 5.dp),
                    contentAlignment = Alignment.Center,
                ) {
                    Text(
                        text = title,
                        color = if (selected) Color.White else Color(0xFFE2E8F0),
                        fontSize = 11.sp,
                        fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Normal,
                    )
                }
            }
        }

        AnimatedContent(
            targetState = subTab,
            transitionSpec = { fadeIn(LiquidMotion.mistSpring()) togetherWith fadeOut(LiquidMotion.mistSpring()) },
            label = "hud_subtab",
        ) { tab ->
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(12.dp))
                    .background(Color.White.copy(alpha = 0.08f))
                    .padding(horizontal = 10.dp, vertical = 8.dp),
                verticalArrangement = Arrangement.spacedBy(3.dp),
            ) {
                if (tab == 0) {
                    val vEff = rep.vision?.takeIf { it.available }?.let { "${it.effectName}(${(it.effectConf * 100).toInt()}%)" } ?: "--"
                    val aEff = rep.audio?.takeIf { it.available }?.let { "${it.effectName}(${(it.effectConf * 100).toInt()}%)" } ?: "--"
                    val elems = rep.vision?.pageElements.orEmpty()
                    val alertCount = elems.count { it.prob >= v.visionWatchThreshold }
                    Text(
                        text = "快通道 V:${t.visionMs}ms  A:${t.audioMs}ms  T+F:${t.textMs + t.fusionMs}ms",
                        fontSize = 10.5.sp,
                        fontFamily = FontFamily.Monospace,
                        color = Color(0xFF93C5FD),
                    )
                    Text(
                        text = "加工 视:$vEff · 声:$aEff",
                        fontSize = 10.5.sp,
                        color = Color(0xFFF1F5F9),
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                    if (elems.isNotEmpty()) {
                        Text(
                            text = "元素命中 $alertCount/${elems.size} · ${t.activeTierName}",
                            fontSize = 10.5.sp,
                            fontFamily = FontFamily.Monospace,
                            color = Color(0xFFCBD5E1),
                        )
                    }
                } else {
                    val ocrTxt = rep.ocr?.mergedText?.ifBlank { "无" }?.take(36) ?: "跳过"
                    val asrTxt = rep.asr?.transcript?.ifBlank { "无" }?.take(36) ?: "跳过"
                    val a11yTxt = rep.text?.a11yText?.ifBlank { "无" }?.take(36) ?: "无"
                    Text("OCR: $ocrTxt", fontSize = 10.5.sp, color = Color(0xFFF1F5F9), maxLines = 1, overflow = TextOverflow.Ellipsis)
                    Text("ASR: $asrTxt", fontSize = 10.5.sp, color = Color(0xFFE2E8F0), maxLines = 1, overflow = TextOverflow.Ellipsis)
                    Text("DOM: $a11yTxt", fontSize = 10.5.sp, color = Color(0xFFCBD5E1), maxLines = 1, overflow = TextOverflow.Ellipsis)
                }
            }
        }
    }
}

@Composable
private fun HudMetricPill(label: String, value: String, modifier: Modifier = Modifier) {
    Column(
        modifier = modifier
            .clip(RoundedCornerShape(10.dp))
            .background(Color.White.copy(alpha = 0.10f))
            .padding(horizontal = 8.dp, vertical = 6.dp),
    ) {
        Text(label, fontSize = 9.5.sp, color = Color(0xFFCBD5E1))
        Text(value, fontSize = 12.sp, fontWeight = FontWeight.Bold, fontFamily = FontFamily.Monospace, color = Color.White)
    }
}

@Composable
private fun HudThresholdBar(
    label: String,
    prob: Float?,
    threshold: Float,
    watchThreshold: Float,
) {
    val barColor = when {
        prob == null -> Color(0xFF64748B)
        prob >= threshold -> SilverEyeColors.AlertRed
        prob >= watchThreshold -> SilverEyeColors.WarnAmber
        else -> SilverEyeColors.TechBlueBright
    }
    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            Text(label, fontSize = 11.sp, color = Color(0xFFF1F5F9), fontWeight = FontWeight.Medium)
            Text(
                text = prob?.let { "${(it * 100).toInt()}%" } ?: "跳过",
                fontSize = 11.sp,
                fontFamily = FontFamily.Monospace,
                fontWeight = FontWeight.Bold,
                color = if (prob == null) Color(0xFF94A3B8) else barColor,
            )
        }
        BoxWithConstraints(
            modifier = Modifier
                .fillMaxWidth()
                .height(6.dp)
                .clip(CircleShape)
                .background(Color.White.copy(alpha = 0.16f)),
        ) {
            val frac = (prob ?: 0f).coerceIn(0f, 1f)
            Box(
                modifier = Modifier
                    .fillMaxWidth(frac)
                    .fillMaxHeight()
                    .clip(CircleShape)
                    .background(barColor),
            )
            val thX = maxWidth * threshold.coerceIn(0.1f, 0.95f)
            Box(
                modifier = Modifier
                    .offset { IntOffset(thX.roundToPx(), 0) }
                    .width(1.5.dp)
                    .fillMaxHeight()
                    .background(Color.White.copy(alpha = 0.90f)),
            )
        }
    }
}

/**
 * 底部磁吸关闭区（拖动悬浮微球时雾聚浮现，拖入松手即优雅停止守护）。
 */
@Composable
fun FloatingDismissZoneOverlay(
    visible: Boolean,
    isHovering: Boolean,
) {
    val scale by animateFloatAsState(
        targetValue = if (isHovering) 1.14f else 1f,
        animationSpec = LiquidMotion.snappySpring(),
        label = "dismiss_scale",
    )
    val bgColor by animateColorAsState(
        targetValue = if (isHovering) SilverEyeColors.AlertRed else Color(0xDD0F172A),
        animationSpec = LiquidMotion.mistSpring(),
        label = "dismiss_bg",
    )

    Box(
        modifier = Modifier
            .fillMaxSize()
            .padding(bottom = 44.dp),
        contentAlignment = Alignment.BottomCenter,
    ) {
        MistVisibility(
            visible = visible,
            maxBlurDp = 14.dp,
            minScale = 0.85f,
            translationYDp = 24.dp,
        ) {
            Row(
                modifier = Modifier
                    .graphicsLayer {
                        scaleX = scale
                        scaleY = scale
                    }
                    .shadow(12.dp, CircleShape)
                    .clip(CircleShape)
                    .background(bgColor)
                    .border(1.dp, Color.White.copy(alpha = 0.28f), CircleShape)
                    .padding(horizontal = 20.dp, vertical = 12.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                SfIcon(
                    systemName = "xmark",
                    contentDescription = null,
                    tint = Color.White,
                    size = 14.dp,
                    weight = FontWeight.Bold,
                )
                Text(
                    text = if (isHovering) "松手停止守护" else "拖至此处停止守护",
                    color = Color.White,
                    fontSize = 13.sp,
                    fontWeight = FontWeight.SemiBold,
                )
            }
        }
    }
}

private fun resolveStatusAccent(state: OverlayUiState): Color {
    if (state.isStandby) return Color(0xFF94A3B8)
    val rep = state.report ?: return SilverEyeColors.TechBlue
    val v = rep.verdict
    val pv = v.visionProbGated
    val pa = v.audioProbGated
    val maxRaw = max(pv ?: 0f, pa ?: 0f)
    return when {
        v.level == VerdictLevel.HIGH || (state.isDev && maxRaw >= minOf(v.visionThreshold, v.audioThreshold)) -> SilverEyeColors.AlertRed
        v.textRiskFlagged || v.level == VerdictLevel.MEDIUM || (state.isDev && maxRaw >= minOf(v.visionWatchThreshold, v.audioWatchThreshold)) -> SilverEyeColors.WarnAmber
        v.level == VerdictLevel.LOW -> if (state.isDev) SilverEyeColors.TechBlueBright else SilverEyeColors.TechBlue
        else -> SilverEyeColors.TechBlue
    }
}
