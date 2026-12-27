package com.silvereye.app.service

import android.view.View
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.slideOutVertically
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
import com.silvereye.app.accessibility.ChannelTone
import com.silvereye.app.accessibility.ChannelVisualBadge
import com.silvereye.app.accessibility.JournalColors
import com.silvereye.app.accessibility.JournalHighlightedText
import com.silvereye.app.accessibility.JournalStickerBadge
import com.silvereye.app.accessibility.SensoryCompensationFormatter
import com.silvereye.app.accessibility.channelToneColors
import com.silvereye.app.model.FullDetectionReport
import com.silvereye.app.model.SpliceLedgerSummary
import com.silvereye.app.model.VerdictLevel
import com.silvereye.app.ui.motion.LiquidMotion
import com.silvereye.app.ui.motion.MistVisibility
import com.silvereye.app.ui.motion.mistLayer
import com.silvereye.app.ui.motion.springPress
import com.silvereye.app.ui.theme.SilverEyeColors
import com.silvereye.app.ui.theme.SilverEyeTheme
import io.github.neoruaa.glasmio.icons.SfIcon
import kotlinx.coroutines.delay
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

/** 静鉴悬浮窗几何常量（Window 大小严格贴合液态玻璃圆角轮廓，配合 SurfaceFlinger 120fps 实时局部背景模糊）。 */
internal object OverlayMetrics {
    val SilentCapsuleW = 166.dp
    val SilentCapsuleH = 42.dp
    val DevCapsuleW = 132.dp
    val DevCapsuleH = 38.dp
    val ExpandedSilentW = 308.dp
    val ExpandedSilentH = 388.dp
    val ExpandedDevW = 318.dp
    val ExpandedDevH = 404.dp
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
 * 静鉴（SilentLens）跨应用 120fps 实时硬件局部模糊液态玻璃悬浮窗内容层：
 * - 普通「静鉴」收起态：两段式灵动液态胶囊——先亮程度判断（如「疑似 AI · 86%」），紧接着直接翻牌显示具体病灶（「配音疑似 AI · 86%」/「正常美颜 · 非AI」）；
 * - 普通「静鉴」展开态：白灰蓝液态玻璃 + 轻手帐荧光笔批注卡片，详细披露音画后期证据与离线滚动字幕（高危词荧光圈画）；
 * - 研发模式展开态：三页签科研 HUD，披露原始 logit、温度 T、元素融合权重 w、Top-3 后期分布与 7 类话术概率。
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
                    Color.White.copy(alpha = 0.48f),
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
                    Color.White.copy(alpha = 0.38f),
                    Color.White.copy(alpha = 0.10f),
                    Color.White.copy(alpha = 0.22f),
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
                        SilentLensTwoStageCapsuleBody(state = state, accent = animatedAccent)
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
                        SilentLensJournalExpandedCard(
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
 * 静鉴普通模式收起态：两段式动态液态玻璃胶囊！
 * - 阶段 0（约 1.15s）：先给出 AI 真假程度判断（如「疑似 AI · 86%」「实拍可信」）；
 * - 阶段 1（紧接着自动翻牌展示）：直接亮出具体问题所在（如「配音疑似 AI · 86%」「正常美颜 · 非AI」「命中神药话术」）；
 * - 底部内置 2.5dp 无级程度微条，视觉一眼感知 50%~100% 风险拉升。
 */
@Composable
private fun SilentLensTwoStageCapsuleBody(
    state: OverlayUiState,
    accent: Color,
) {
    val presentation = remember(state.report) { SensoryCompensationFormatter.format(state.report) }
    val contentKey = "${state.isStandby}|${presentation.capsuleStage1Degree}|${presentation.capsuleStage2Issue}"
    var stage by remember(contentKey) { mutableIntStateOf(0) }

    LaunchedEffect(contentKey) {
        if (state.isStandby || state.report == null) {
            stage = 0
            return@LaunchedEffect
        }
        stage = 0
        delay(1150L)
        stage = 1
        // 风险态时每隔 4.2 秒温柔交替一次“程度 ↔ 具体病灶”，稳态可信时停留在阶段 1（直接展示“正常美颜·非AI”定心丸）
        if (presentation.degreeScore >= 0.48f || presentation.isHighRisk) {
            while (true) {
                delay(3800L)
                stage = 0
                delay(1400L)
                stage = 1
            }
        }
    }

    val displayText = when {
        state.isStandby -> "静鉴 · 待机"
        stage == 0 -> presentation.capsuleStage1Degree
        else -> presentation.capsuleStage2Issue
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .padding(horizontal = 11.dp, vertical = 5.dp),
        verticalArrangement = Arrangement.Center,
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            Box(
                modifier = Modifier
                    .size(9.dp)
                    .clip(CircleShape)
                    .background(accent),
            )
            AnimatedContent(
                targetState = displayText,
                modifier = Modifier.weight(1f),
                transitionSpec = {
                    (fadeIn(LiquidMotion.snappySpring()) + slideInVertically { it / 2 }) togetherWith
                        (fadeOut(LiquidMotion.snappySpring()) + slideOutVertically { -it / 2 })
                },
                label = "capsule_stage_flip",
            ) { txt ->
                Text(
                    text = txt,
                    color = SilverEyeColors.InkPrimary,
                    fontSize = 12.sp,
                    fontWeight = FontWeight.Bold,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }
        }
        if (!state.isStandby && state.report != null && presentation.degreeScore > 0.02f) {
            Spacer(Modifier.height(3.dp))
            val frac by animateFloatAsState(
                targetValue = presentation.degreeScore.coerceIn(0.06f, 1f),
                animationSpec = LiquidMotion.mistSpring(),
                label = "capsule_degree_bar",
            )
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(2.5.dp)
                    .clip(CircleShape)
                    .background(SilverEyeColors.InkPrimary.copy(alpha = 0.12f)),
            ) {
                Box(
                    modifier = Modifier
                        .fillMaxWidth(frac)
                        .fillMaxHeight()
                        .clip(CircleShape)
                        .background(accent),
                )
            }
        }
    }
}

/**
 * 研发模式收起态：紧凑灵动玻璃遥测胶囊（直接展示 AI 率与单帧总耗时）。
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
        else -> "AI ${(maxAi * 100).toInt()}%"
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
            fontSize = 11.5.sp,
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
                fontSize = 10.sp,
                fontFamily = FontFamily.Monospace,
                maxLines = 1,
            )
        }
    }
}

/**
 * 静鉴普通模式展开态：白灰蓝实时硬件模糊液态玻璃 + 轻手帐荧光笔批注细节披露卡。
 */
@Composable
private fun SilentLensJournalExpandedCard(
    state: OverlayUiState,
    accent: Color,
    dragModifier: Modifier,
    onCollapse: () -> Unit,
    onSpeak: (String) -> Unit,
    onOpenHome: () -> Unit,
) {
    val report = state.report
    val presentation = remember(report) { SensoryCompensationFormatter.format(report) }
    val verdict = report?.verdict

    Column(
        modifier = Modifier
            .fillMaxSize()
            .padding(14.dp),
        verticalArrangement = Arrangement.SpaceBetween,
    ) {
        Column(
            modifier = Modifier
                .weight(1f)
                .verticalScroll(rememberScrollState()),
            verticalArrangement = Arrangement.spacedBy(9.dp),
        ) {
            // 顶部拖动手柄 + 手帐便签徽章 + 关闭钮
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
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    val stickerBg = when {
                        state.isStandby -> Color.White.copy(alpha = 0.45f)
                        presentation.isHighRisk -> JournalColors.MarkerCoral.copy(alpha = 0.42f)
                        presentation.degreeScore >= 0.48f -> JournalColors.MarkerYellow.copy(alpha = 0.55f)
                        else -> JournalColors.MarkerMint.copy(alpha = 0.45f)
                    }
                    JournalStickerBadge(
                        text = if (state.isStandby) "◌ 静鉴 · 静默待机" else presentation.statusBadge,
                        accentColor = if (state.isStandby) SilverEyeColors.InkSecondary else accent,
                        markerBg = stickerBg,
                    )
                    if (!state.isStandby && presentation.degreeScore >= 0.48f) {
                        Text(
                            text = "${(presentation.degreeScore * 100).toInt()}%",
                            fontSize = 11.5.sp,
                            fontWeight = FontWeight.Bold,
                            fontFamily = FontFamily.Monospace,
                            color = accent,
                        )
                    }
                }

                Box(
                    modifier = Modifier
                        .size(30.dp)
                        .clip(CircleShape)
                        .background(SilverEyeColors.InkPrimary.copy(alpha = 0.10f))
                        .springPress(onClick = onCollapse),
                    contentAlignment = Alignment.Center,
                ) {
                    SfIcon(
                        systemName = "xmark",
                        contentDescription = "收起",
                        tint = SilverEyeColors.InkPrimary,
                        size = 11.dp,
                        weight = FontWeight.Bold,
                    )
                }
            }

            if (state.isStandby) {
                Text(
                    text = "当前处于「${state.standbyReason}」非媒体页，静鉴已自动休眠不打扰；切回短视频后即刻恢复无声守护。",
                    fontSize = 13.5.sp,
                    lineHeight = 20.sp,
                    color = SilverEyeColors.InkPrimary,
                )
            } else {
                // 1. 主结论 + 消焦虑/聚焦手帐指引卡
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(14.dp))
                        .background(JournalColors.PaperBg.copy(alpha = 0.82f))
                        .border(0.8.dp, JournalColors.PaperBorder, RoundedCornerShape(14.dp))
                        .padding(11.dp),
                    verticalArrangement = Arrangement.spacedBy(5.dp),
                ) {
                    Text(
                        text = presentation.mainTitle,
                        fontSize = 15.5.sp,
                        lineHeight = 21.sp,
                        fontWeight = FontWeight.Bold,
                        color = SilverEyeColors.InkPrimary,
                    )
                    Text(
                        text = presentation.calmGuidance,
                        fontSize = 12.5.sp,
                        lineHeight = 18.sp,
                        color = SilverEyeColors.InkSecondary,
                    )
                }

                // 2. 画面 / 配音 / 话术 三重编码细节披露卡（图标 + 短语 + 详细依据）
                Column(
                    modifier = Modifier.fillMaxWidth(),
                    verticalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    JournalChannelRow(presentation.visionBadge)
                    JournalChannelRow(presentation.audioBadge)
                    JournalChannelRow(presentation.textBadge)
                }

                // 2B. 镜头感知混剪迷你时间轴色条（一目了然分辨哪段实拍、哪段 AI 混剪，兼顾听障/静音快速定位）
                val splice = presentation.spliceSummary
                if (splice != null && splice.timeline.size >= 3 && (splice.totalShots >= 2 || splice.aiSegmentCount >= 1 || splice.timeline.any { it.level != VerdictLevel.LOW })) {
                    SpliceTimelineStrip(splice)
                }

                // 2C. v3.5.1 声学 24 槽（125ms/格）局部伪造热力条：异常配音或局部拼接波动时直接可视化标红
                val aFrmMap = presentation.audioFrameRiskMap
                val aPeak = presentation.audioLocalPeakProb
                if (aFrmMap != null && aFrmMap.size >= 8 && verdict != null &&
                    (verdict.audioAlert || aPeak >= verdict.audioWatchThreshold || (verdict.audioProbGated ?: 0f) >= verdict.audioWatchThreshold)
                ) {
                    AudioFrameRiskStrip(
                        frameRiskMap = aFrmMap,
                        alertTh = verdict.audioThreshold,
                        watchTh = verdict.audioWatchThreshold,
                        localPeak = aPeak,
                        darkTheme = false,
                    )
                }

                // 3. 手帐荧光笔实时离线字幕区（听觉代偿核心：高危词用荧光笔直接圈亮！）
                if (presentation.liveSubtitle.isNotBlank()) {
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(13.dp))
                            .background(Color.White.copy(alpha = 0.62f))
                            .border(0.8.dp, SilverEyeColors.TechBlue.copy(alpha = 0.22f), RoundedCornerShape(13.dp))
                            .padding(horizontal = 10.dp, vertical = 8.dp),
                        verticalArrangement = Arrangement.spacedBy(4.dp),
                    ) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Text(
                                text = "✦ 离线实况字幕",
                                fontSize = 10.5.sp,
                                fontWeight = FontWeight.Bold,
                                color = SilverEyeColors.TechBlueDeep,
                            )
                            if (presentation.highlightedWords.isNotEmpty()) {
                                Text(
                                    text = "已圈出 ${presentation.highlightedWords.size} 处高危词",
                                    fontSize = 10.sp,
                                    fontWeight = FontWeight.SemiBold,
                                    color = SilverEyeColors.AlertRed,
                                )
                            }
                        }
                        JournalHighlightedText(
                            text = presentation.liveSubtitle,
                            keywords = presentation.highlightedWords,
                            fontSize = 12.5.sp,
                            lineHeight = 18.sp,
                            maxLines = 3,
                        )
                    }
                }

                // 4. 场景核实建议（轻量一句）
                if (verdict != null && verdict.verifyTips.isNotEmpty()) {
                    Text(
                        text = "核实建议：${verdict.verifyTips.first()}",
                        fontSize = 11.5.sp,
                        lineHeight = 16.5.sp,
                        color = SilverEyeColors.InkPrimary.copy(alpha = 0.85f),
                        maxLines = 2,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
            }
        }

        Spacer(Modifier.height(8.dp))

        // 底部安静克制操作栏：手帐确认/止震 + 可选点击朗读小钮 + 主界面详情
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(7.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            if (!state.isStandby && verdict != null) {
                Box(
                    modifier = Modifier
                        .size(38.dp)
                        .clip(CircleShape)
                        .background(Color.White.copy(alpha = 0.60f))
                        .border(0.8.dp, Color.White.copy(alpha = 0.82f), CircleShape)
                        .springPress(onClick = { onSpeak("${presentation.mainTitle}。${presentation.calmGuidance}") }),
                    contentAlignment = Alignment.Center,
                ) {
                    SfIcon(
                        systemName = "speaker.wave.2.fill",
                        contentDescription = "按需朗读",
                        tint = SilverEyeColors.InkPrimary,
                        size = 14.dp,
                        weight = FontWeight.SemiBold,
                    )
                }
            }

            Box(
                modifier = Modifier
                    .weight(1f)
                    .height(38.dp)
                    .clip(CircleShape)
                    .background(if (presentation.isHighRisk) SilverEyeColors.AlertRed else SilverEyeColors.TechBlue)
                    .springPress(onClick = onOpenHome),
                contentAlignment = Alignment.Center,
            ) {
                Text(
                    text = if (presentation.isHighRisk) "查看完整证据详情" else "打开静鉴主界面",
                    color = Color.White,
                    fontSize = 13.sp,
                    fontWeight = FontWeight.SemiBold,
                )
            }
        }
    }
}

@Composable
internal fun AudioFrameRiskStrip(
    frameRiskMap: FloatArray,
    alertTh: Float,
    watchTh: Float,
    localPeak: Float,
    darkTheme: Boolean,
) {
    val peakPct = (maxOf(localPeak, frameRiskMap.maxOrNull() ?: 0f) * 100f).toInt().coerceIn(0, 99)
    val hotSlots = frameRiskMap.count { it >= alertTh }
    val bgColor = if (darkTheme) Color.White.copy(alpha = 0.08f) else Color.White.copy(alpha = 0.65f)
    val borderColor = when {
        hotSlots > 0 -> SilverEyeColors.AlertRed.copy(alpha = if (darkTheme) 0.48f else 0.36f)
        darkTheme -> Color.White.copy(alpha = 0.16f)
        else -> SilverEyeColors.TechBlue.copy(alpha = 0.22f)
    }
    val titleColor = if (darkTheme) Color(0xFFF1F5F9) else SilverEyeColors.InkPrimary
    val subColor = if (darkTheme) Color(0xFF94A3B8) else SilverEyeColors.InkSecondary

    Column(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(11.dp))
            .background(bgColor)
            .border(0.8.dp, borderColor, RoundedCornerShape(11.dp))
            .padding(horizontal = 9.dp, vertical = 6.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(
                text = "✦ 3s 声纹局部定位 (${frameRiskMap.size}×125ms)",
                fontSize = 10.sp,
                fontWeight = FontWeight.Bold,
                color = titleColor,
            )
            Text(
                text = if (hotSlots > 0) "定位 ${hotSlots} 槽异常 · 峰 $peakPct%" else "局部峰 $peakPct%",
                fontSize = 9.5.sp,
                fontWeight = FontWeight.SemiBold,
                fontFamily = FontFamily.Monospace,
                color = when {
                    hotSlots > 0 -> if (darkTheme) Color(0xFFFDA4AF) else SilverEyeColors.AlertRed
                    peakPct >= (watchTh * 100).toInt() -> SilverEyeColors.WarnAmber
                    else -> if (darkTheme) Color(0xFF86EFAC) else SilverEyeColors.SafeGreen
                },
            )
        }
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .height(14.dp),
            horizontalArrangement = Arrangement.spacedBy(1.5.dp),
            verticalAlignment = Alignment.Bottom,
        ) {
            for (i in frameRiskMap.indices) {
                val p = frameRiskMap[i].coerceIn(0f, 1f)
                val barColor = when {
                    p >= alertTh -> SilverEyeColors.AlertRed
                    p >= watchTh -> SilverEyeColors.WarnAmber
                    else -> if (darkTheme) Color(0xFF34D399) else SilverEyeColors.SafeGreen
                }
                val hFrac = (0.22f + 0.78f * p).coerceIn(0.22f, 1f)
                Box(
                    modifier = Modifier
                        .weight(1f)
                        .fillMaxHeight(hFrac)
                        .clip(RoundedCornerShape(2.dp))
                        .background(barColor.copy(alpha = if (p >= watchTh) 0.95f else 0.70f)),
                )
            }
        }
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Text("0.0s", fontSize = 8.5.sp, fontFamily = FontFamily.Monospace, color = subColor)
            Text("1.0s", fontSize = 8.5.sp, fontFamily = FontFamily.Monospace, color = subColor)
            Text("2.0s", fontSize = 8.5.sp, fontFamily = FontFamily.Monospace, color = subColor)
            Text("3.0s", fontSize = 8.5.sp, fontFamily = FontFamily.Monospace, color = subColor)
        }
    }
}

@Composable
private fun SpliceTimelineStrip(splice: SpliceLedgerSummary) {
    val peakPct = (maxOf(splice.peakVisionProb, splice.peakAudioProb) * 100f).toInt().coerceIn(0, 99)
    val summaryLabel = when {
        splice.hasMixedSplice -> "含 ${splice.aiSegmentCount} 段 AI 混剪 · 峰 $peakPct%"
        splice.aiSegmentCount >= 1 -> "持续 AI 片段 · 峰 $peakPct%"
        else -> "已追踪 ${splice.totalShots} 镜头"
    }
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(12.dp))
            .background(Color.White.copy(alpha = 0.62f))
            .border(
                0.8.dp,
                if (splice.hasMixedSplice) SilverEyeColors.AlertRed.copy(alpha = 0.35f) else Color.White.copy(alpha = 0.85f),
                RoundedCornerShape(12.dp),
            )
            .padding(horizontal = 10.dp, vertical = 7.dp),
        verticalArrangement = Arrangement.spacedBy(5.dp),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(
                text = "✦ 片段真伪时间轴",
                fontSize = 10.5.sp,
                fontWeight = FontWeight.Bold,
                color = SilverEyeColors.InkPrimary,
            )
            Text(
                text = summaryLabel,
                fontSize = 10.sp,
                fontWeight = FontWeight.SemiBold,
                color = if (splice.aiSegmentCount >= 1) SilverEyeColors.AlertRed else SilverEyeColors.SafeGreen,
            )
        }
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .height(10.dp)
                .clip(RoundedCornerShape(5.dp))
                .background(Color.Black.copy(alpha = 0.06f)),
            horizontalArrangement = Arrangement.spacedBy(1.5.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            val samples = splice.timeline
            samples.forEachIndexed { idx, s ->
                val segColor = when (s.level) {
                    VerdictLevel.HIGH -> SilverEyeColors.AlertRed
                    VerdictLevel.MEDIUM -> SilverEyeColors.WarnAmber
                    VerdictLevel.LOW -> SilverEyeColors.SafeGreen
                    VerdictLevel.INSUFFICIENT -> SilverEyeColors.InkSecondary.copy(alpha = 0.35f)
                }
                if (s.isShotCut && idx > 0) {
                    Box(
                        modifier = Modifier
                            .width(1.5.dp)
                            .fillMaxHeight()
                            .background(Color.White),
                    )
                }
                Box(
                    modifier = Modifier
                        .weight(1f)
                        .fillMaxHeight()
                        .clip(RoundedCornerShape(2.dp))
                        .background(segColor)
                        .then(
                            if (idx == samples.lastIndex) {
                                Modifier.border(1.2.dp, Color.White, RoundedCornerShape(2.dp))
                            } else {
                                Modifier
                            },
                        ),
                )
            }
        }
        Text(
            text = "绿=实拍 · 橙=存疑 · 红=AI片段 · 白线=镜头切换",
            fontSize = 9.5.sp,
            color = SilverEyeColors.InkSecondary,
        )
    }
}

@Composable
private fun JournalChannelRow(badge: ChannelVisualBadge) {
    val (fg, softBg) = channelToneColors(badge.tone)
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(11.dp))
            .background(Color.White.copy(alpha = 0.56f))
            .border(0.7.dp, fg.copy(alpha = 0.24f), RoundedCornerShape(11.dp))
            .padding(horizontal = 9.dp, vertical = 6.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        Box(
            modifier = Modifier
                .clip(RoundedCornerShape(7.dp))
                .background(softBg)
                .padding(horizontal = 6.dp, vertical = 2.dp),
            contentAlignment = Alignment.Center,
        ) {
            Text(
                text = "${badge.iconGlyph} ${badge.channelName}",
                fontSize = 11.sp,
                fontWeight = FontWeight.Bold,
                color = fg,
            )
        }
        Column(modifier = Modifier.weight(1f)) {
            Text(
                text = badge.statusPhrase,
                fontSize = 12.sp,
                fontWeight = FontWeight.Bold,
                color = fg,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
            Text(
                text = badge.detailSubtext,
                fontSize = 10.5.sp,
                color = SilverEyeColors.InkSecondary,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
        }
    }
}

/**
 * 研发模式展开态（120fps 实时硬件局部模糊深蓝灰 HUD 仪表盘）：
 * 完整披露各路 AI 率、原始 logit、温度 T、元素融合权重 w、Top-3 后期分布、7 类话术分布与 OCR/ASR 原文。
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
        verticalArrangement = Arrangement.spacedBy(8.dp),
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
                    text = if (state.isStandby) "静鉴研发 · 待机" else "SilentLens 研发 HUD",
                    color = Color.White,
                    fontSize = 13.sp,
                    fontWeight = FontWeight.Bold,
                )
                if (rep?.verdict?.isV3Isolated == true) {
                    val isCloudRun = rep.telemetry.activeBackendLabel.contains("Modal", ignoreCase = true)
                    Text(
                        text = if (isCloudRun) "☁ 云端" else "v3.7",
                        color = if (isCloudRun) Color(0xFF86EFAC) else SilverEyeColors.TechBlueBright,
                        fontSize = 10.sp,
                        fontFamily = FontFamily.Monospace,
                        modifier = Modifier
                            .clip(CircleShape)
                            .background(if (isCloudRun) Color(0x3310B981) else SilverEyeColors.TechBlue.copy(alpha = 0.30f))
                            .padding(horizontal = 6.dp, vertical = 2.dp),
                    )
                }
            }
            Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                Box(
                    modifier = Modifier
                        .size(28.dp)
                        .clip(CircleShape)
                        .background(Color.White.copy(alpha = 0.16f))
                        .springPress(onClick = onOpenHome),
                    contentAlignment = Alignment.Center,
                ) {
                    SfIcon(
                        systemName = "house.fill",
                        contentDescription = "回主界面",
                        tint = Color.White,
                        size = 11.dp,
                        weight = FontWeight.SemiBold,
                    )
                }
                Box(
                    modifier = Modifier
                        .size(28.dp)
                        .clip(CircleShape)
                        .background(Color.White.copy(alpha = 0.16f))
                        .springPress(onClick = onCollapse),
                    contentAlignment = Alignment.Center,
                ) {
                    SfIcon(
                        systemName = "xmark",
                        contentDescription = "收起",
                        tint = Color.White,
                        size = 10.dp,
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
                    "等待首帧采样… 打开短视频播放即可实时披露原始 logit、融合权重与 AI 率。"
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
                .padding(9.dp),
            verticalArrangement = Arrangement.spacedBy(7.dp),
        ) {
            val vLogitStr = v.visionRawLogit?.let { "L=${"%.2f".format(it)} T=${v.visionTemp}" } ?: ""
            val aLogitStr = v.audioRawLogit?.let { "L=${"%.2f".format(it)} T=${v.audioTemp}" } ?: ""
            HudThresholdBar("画面 Vision $vLogitStr", v.visionProbGated, v.visionThreshold, v.visionWatchThreshold)
            HudThresholdBar("声音 Audio $aLogitStr", v.audioProbGated, v.audioThreshold, v.audioWatchThreshold)
            HudThresholdBar("话术 ${rep.text?.sceneName?.take(4) ?: "Text"}", rep.text?.riskProb, 0.78f, 0.50f)
        }

        Row(
            modifier = Modifier
                .fillMaxWidth()
                .clip(CircleShape)
                .background(Color.White.copy(alpha = 0.12f))
                .padding(3.dp),
        ) {
            listOf("权重与AI率", "后期与话术", "OCR/ASR").forEachIndexed { idx, title ->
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
                        .padding(vertical = 4.5.dp),
                    contentAlignment = Alignment.Center,
                ) {
                    Text(
                        text = title,
                        color = if (selected) Color.White else Color(0xFFE2E8F0),
                        fontSize = 10.5.sp,
                        fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Normal,
                    )
                }
            }
        }

        AnimatedContent(
            targetState = subTab,
            modifier = Modifier.weight(1f),
            transitionSpec = { fadeIn(LiquidMotion.mistSpring()) togetherWith fadeOut(LiquidMotion.mistSpring()) },
            label = "hud_subtab",
        ) { tab ->
            Column(
                modifier = Modifier
                    .fillMaxSize()
                    .clip(RoundedCornerShape(12.dp))
                    .background(Color.White.copy(alpha = 0.08f))
                    .verticalScroll(rememberScrollState())
                    .padding(horizontal = 10.dp, vertical = 8.dp),
                verticalArrangement = Arrangement.spacedBy(4.dp),
            ) {
                when (tab) {
                    0 -> {
                        val elems = rep.vision?.pageElements.orEmpty()
                        Text(
                            text = "快通道 V:${t.visionMs}ms A:${t.audioMs}ms T+F:${t.textMs + t.fusionMs}ms | M1:${v.m1SimpleAvg?.let { "${(it * 100).toInt()}%" } ?: "--"}",
                            fontSize = 10.sp,
                            fontFamily = FontFamily.Monospace,
                            color = Color(0xFF93C5FD),
                        )
                        val vadInfo = rep.audio?.let {
                            if (it.available) {
                                val pkStr = if (it.frameRiskMap != null) " Top4=${(it.localPeakProb * 100).toInt()}%" else ""
                                "VAD占比:${(it.vadSpeechRatio * 100).toInt()}% SNR:${"%.1f".format(it.snrDb)}dB$pkStr"
                            } else {
                                "声学状态: ${it.skipReason ?: "跳过"}"
                            }
                        } ?: "声学: 未采样"
                        Text(vadInfo, fontSize = 10.sp, fontFamily = FontFamily.Monospace, color = Color(0xFFE2E8F0))

                        // v3.6 视频跨帧时序头 Motion-Decoupled Temporal-Diff v3.5 实时状态
                        val visR = rep.vision
                        val vtStr = when {
                            visR == null || !visR.available -> "时序头: 未激活"
                            visR.temporalAvailable && visR.temporalProb != null ->
                                "时序头(Temporal-Diff): ${"%.1f".format(visR.temporalProb * 100f)}% (${visR.temporalFrameCount}/8帧 L=${"%.2f".format(visR.temporalLogit ?: 0f)})"
                            else -> "时序头队列缓存: ${visR.temporalFrameCount}/4帧（满4帧自动复核）"
                        }
                        Text(
                            text = vtStr,
                            fontSize = 10.sp,
                            fontFamily = FontFamily.Monospace,
                            color = if (v.temporalAlert) Color(0xFFFDA4AF) else if (v.temporalWatch) Color(0xFFFDE68A) else Color(0xFF93C5FD),
                        )

                        // v3.5.1 声学 24 槽（125ms）实时热力条（研发 HUD 常显）
                        val hudAudioMap = rep.audio?.frameRiskMap
                        if (hudAudioMap != null && hudAudioMap.size >= 8) {
                            Spacer(Modifier.height(2.dp))
                            AudioFrameRiskStrip(
                                frameRiskMap = hudAudioMap,
                                alertTh = v.audioThreshold,
                                watchTh = v.audioWatchThreshold,
                                localPeak = rep.audio.localPeakProb,
                                darkTheme = true,
                            )
                        }
                        if (elems.isNotEmpty()) {
                            Text(
                                text = "元素权重明细 (${elems.size} 框):",
                                fontSize = 10.sp,
                                fontWeight = FontWeight.SemiBold,
                                color = Color(0xFFCBD5E1),
                            )
                            elems.take(4).forEach { el ->
                                Text(
                                    text = "#${el.index} AI=${"%.1f".format(el.prob * 100f)}% L=${"%.2f".format(el.logit)} w=${"%.2f".format(el.weight)} 面积=${(el.areaRatio * 100).toInt()}% 质=${"%.2f".format(el.availWeight)}",
                                    fontSize = 9.5.sp,
                                    fontFamily = FontFamily.Monospace,
                                    color = if (el.prob >= v.visionThreshold) Color(0xFFFDA4AF) else Color(0xFFF1F5F9),
                                )
                            }
                        }
                    }

                    1 -> {
                        val vTop = rep.vision?.topEffects.orEmpty().take(3)
                            .joinToString(" / ") { "${it.first}:${(it.second * 100).toInt()}%" }
                            .ifBlank { rep.vision?.effectName ?: "--" }
                        val aTop = rep.audio?.topEffects.orEmpty().take(3)
                            .joinToString(" / ") { "${it.first}:${(it.second * 100).toInt()}%" }
                            .ifBlank { rep.audio?.effectName ?: "--" }
                        val fTop = rep.text?.fraudProbs.orEmpty().entries
                            .sortedByDescending { it.value }
                            .take(3)
                            .joinToString(" / ") { "${it.key.substringBefore("/")}:${(it.value * 100).toInt()}%" }
                            .ifBlank { rep.text?.fraudTypeName ?: "--" }
                        Text("视后期 Top3: $vTop", fontSize = 10.sp, color = Color(0xFFF1F5F9))
                        Text("声后期 Top3: $aTop", fontSize = 10.sp, color = Color(0xFFE2E8F0))
                        Text("话术 Top3: $fTop", fontSize = 10.sp, color = Color(0xFF93C5FD))
                        val clues = rep.text?.matchedClueWords.orEmpty()
                        if (clues.isNotEmpty()) {
                            Text(
                                text = "命中高危词: ${clues.joinToString("、")}",
                                fontSize = 10.sp,
                                color = Color(0xFFFDA4AF),
                            )
                        }
                    }

                    else -> {
                        val ocrTxt = rep.ocr?.mergedText?.ifBlank { "无" }?.take(60) ?: "跳过"
                        val asrTxt = v.rollingSubtitle.ifBlank { rep.asr?.transcript?.ifBlank { "无" } ?: "跳过" }.take(72)
                        val a11yTxt = rep.text?.a11yText?.ifBlank { "无" }?.take(50) ?: "无"
                        Text("ASR滚动: $asrTxt", fontSize = 10.sp, color = Color(0xFFF1F5F9))
                        Text("OCR字幕: $ocrTxt", fontSize = 10.sp, color = Color(0xFFE2E8F0))
                        Text("DOM节点: $a11yTxt", fontSize = 10.sp, color = Color(0xFFCBD5E1))
                    }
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
            .padding(horizontal = 8.dp, vertical = 5.dp),
    ) {
        Text(label, fontSize = 9.5.sp, color = Color(0xFFCBD5E1))
        Text(value, fontSize = 11.5.sp, fontWeight = FontWeight.Bold, fontFamily = FontFamily.Monospace, color = Color.White)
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
    Column(verticalArrangement = Arrangement.spacedBy(3.dp)) {
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            Text(label, fontSize = 10.5.sp, color = Color(0xFFF1F5F9), fontWeight = FontWeight.Medium, maxLines = 1, overflow = TextOverflow.Ellipsis, modifier = Modifier.weight(1f))
            Text(
                text = prob?.let { "${"%.1f".format(it * 100f)}%" } ?: "跳过",
                fontSize = 10.5.sp,
                fontFamily = FontFamily.Monospace,
                fontWeight = FontWeight.Bold,
                color = if (prob == null) Color(0xFF94A3B8) else barColor,
            )
        }
        BoxWithConstraints(
            modifier = Modifier
                .fillMaxWidth()
                .height(5.5.dp)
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
 * 底部磁吸关闭区（拖动悬浮胶囊时雾聚浮现，拖入松手即优雅停止守护）。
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
                    text = if (isHovering) "松手停止静鉴" else "拖至此处停止静鉴",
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
        v.level == VerdictLevel.LOW -> if (state.isDev) SilverEyeColors.TechBlueBright else SilverEyeColors.SafeGreen
        else -> SilverEyeColors.TechBlue
    }
}
