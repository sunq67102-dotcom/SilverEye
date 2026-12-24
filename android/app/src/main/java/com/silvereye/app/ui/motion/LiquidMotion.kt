package com.silvereye.app.ui.motion

import android.graphics.Shader
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.BoundsTransform
import androidx.compose.animation.ExperimentalSharedTransitionApi
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.animateDpAsState
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.spring
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.scaleOut
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.interaction.collectIsPressedAsState
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxScope
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.composed
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Shape
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.silvereye.app.config.AppMode
import com.silvereye.app.ui.theme.SilverEyeColors
import io.github.neoruaa.glasmio.glass.GlassEmphasis
import io.github.neoruaa.glasmio.glass.GlassSurface
import io.github.neoruaa.glasmio.glass.GlassSurfaceStyle
import io.github.neoruaa.glasmio.glass.LocalGlassBackdrop
import io.github.neoruaa.glasmio.glass.NavigationGlassMaterial
import io.github.neoruaa.glasmio.glass.createAnimatedBlurComposeRenderEffect
import io.github.neoruaa.glasmio.icons.SfIcon
import io.github.neoruaa.glasmio.icons.SfSymbol
import io.github.neoruaa.glasmio.ui.GlasmioIconButton
import io.github.neoruaa.glasmio.ui.GlasmioNavigationBar
import io.github.neoruaa.glasmio.ui.GlasmioSegmentedControl
import io.github.neoruaa.glasmio.ui.GlasmioTabItem
import androidx.compose.runtime.mutableFloatStateOf
import kotlin.math.roundToInt

/**
 * 动效为先（Motion-First）物理弹簧与光学雾散/雾聚原语：
 * - 所有页面转场、共享元素与交互反馈均由物理弹簧驱动；
 * - 雾散（Mist Dissolve）/ 雾聚（Mist Coalesce）基于 Glasmio 内置的 AGSL 平滑高斯模糊 Shader，
 *   支持连续无闪烁模糊过渡以及可预测性返回（Predictive Back）手势跟手进度驱动。
 */
object LiquidMotion {
    fun <T> spatialSpring() = spring<T>(
        dampingRatio = 0.84f,
        stiffness = 380f,
    )

    fun <T> snappySpring() = spring<T>(
        dampingRatio = 0.78f,
        stiffness = 540f,
    )

    fun <T> mistSpring() = spring<T>(
        dampingRatio = 0.90f,
        stiffness = 340f,
    )

    @OptIn(ExperimentalSharedTransitionApi::class)
    val SharedBoundsTransform = BoundsTransform { _: Rect, _: Rect ->
        spring(
            dampingRatio = 0.85f,
            stiffness = 380f,
        )
    }
}

/**
 * 雾散 / 雾聚光学渲染修饰符：
 * [visibility] = 1f 表示清晰聚拢，0f 表示模糊雾散消隐。
 * 可由状态动画驱动，也可直接由 Predictive Back 侧滑手势进度实时驱动。
 */
fun Modifier.mistLayer(
    visibility: Float,
    maxBlurDp: Dp = 14.dp,
    minScale: Float = 0.94f,
    translationYDp: Dp = 0.dp,
): Modifier = composed {
    val clamped = visibility.coerceIn(0f, 1f)
    val density = LocalDensity.current
    val blurPx = with(density) { (maxBlurDp * (1f - clamped)).toPx() }
    val translateYPx = with(density) { (translationYDp * (1f - clamped)).toPx() }
    val scale = minScale + (1f - minScale) * clamped
    this.graphicsLayer {
        alpha = clamped
        scaleX = scale
        scaleY = scale
        translationY = translateYPx
        renderEffect = if (blurPx > 0.45f) {
            createAnimatedBlurComposeRenderEffect(
                radiusPx = blurPx,
                tileMode = Shader.TileMode.DECAL,
            )
        } else {
            null
        }
    }
}

/**
 * 雾散 / 雾聚显隐容器：
 * 交互元素入场时从模糊轻缩状态雾聚清晰，退场时向模糊轻缩状态雾散消隐。
 */
@Composable
fun MistVisibility(
    visible: Boolean,
    modifier: Modifier = Modifier,
    maxBlurDp: Dp = 14.dp,
    minScale: Float = 0.92f,
    translationYDp: Dp = 8.dp,
    content: @Composable BoxScope.() -> Unit,
) {
    val progress by animateFloatAsState(
        targetValue = if (visible) 1f else 0f,
        animationSpec = LiquidMotion.mistSpring(),
        label = "mist_visibility",
    )
    if (progress > 0.015f || visible) {
        Box(
            modifier = modifier.mistLayer(
                visibility = progress,
                maxBlurDp = maxBlurDp,
                minScale = minScale,
                translationYDp = translationYDp,
            ),
            content = content,
        )
    }
}

/**
 * 交互元素切换时的雾散→雾聚替换容器。
 */
@Composable
fun <S> MistContent(
    targetState: S,
    modifier: Modifier = Modifier,
    maxBlurDp: Dp = 12.dp,
    contentAlignment: Alignment = Alignment.Center,
    label: String = "mist_content",
    content: @Composable (S) -> Unit,
) {
    AnimatedContent(
        targetState = targetState,
        modifier = modifier,
        contentAlignment = contentAlignment,
        transitionSpec = {
            (fadeIn(LiquidMotion.mistSpring()) + scaleIn(LiquidMotion.mistSpring(), initialScale = 0.94f)) togetherWith
                (fadeOut(LiquidMotion.mistSpring()) + scaleOut(LiquidMotion.mistSpring(), targetScale = 0.94f))
        },
        label = label,
    ) { state ->
        val enterBlur = remember { Animatable(0f) }
        LaunchedEffect(state) {
            enterBlur.snapTo(0.25f)
            enterBlur.animateTo(1f, LiquidMotion.mistSpring())
        }
        Box(
            modifier = Modifier.mistLayer(
                visibility = enterBlur.value,
                maxBlurDp = maxBlurDp,
                minScale = 0.96f,
            ),
            contentAlignment = contentAlignment,
        ) {
            content(state)
        }
    }
}

/**
 * 物理弹簧按压微缩修饰符 + 轻触觉反馈：
 * 使用 Compose 官方 `MutableInteractionSource.collectIsPressedAsState()`，
 * 绝不自建 `pointerInput` 拦截或吞掉 `ACTION_UP`，确保在列表、弹窗及跨应用悬浮窗中 100% 灵敏响应点击！
 */
fun Modifier.springPress(
    enabled: Boolean = true,
    pressedScale: Float = 0.965f,
    withHaptic: Boolean = true,
    onClick: () -> Unit,
): Modifier = composed {
    val interactionSource = remember { MutableInteractionSource() }
    val pressed by interactionSource.collectIsPressedAsState()
    val scale by animateFloatAsState(
        targetValue = if (pressed && enabled) pressedScale else 1f,
        animationSpec = LiquidMotion.snappySpring(),
        label = "spring_press_scale",
    )
    val haptic = LocalHapticFeedback.current

    this
        .graphicsLayer {
            scaleX = scale
            scaleY = scale
        }
        .clickable(
            enabled = enabled,
            interactionSource = interactionSource,
            indication = null,
            onClick = {
                if (withHaptic) {
                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                }
                onClick()
            },
        )
}

/**
 * 悬浮液态玻璃胶囊（强制使用 Glasmio 原生 AGSL 折射管线：navigationSurfaceColor = null）。
 */
@Composable
fun FloatingGlassCapsule(
    modifier: Modifier = Modifier,
    shape: Shape = CircleShape,
    emphasis: GlassEmphasis = GlassEmphasis.Regular,
    material: NavigationGlassMaterial = NavigationGlassMaterial.RegularMedium,
    surfaceTint: Color? = null,
    onClick: (() -> Unit)? = null,
    contentAlignment: Alignment = Alignment.Center,
    content: @Composable BoxScope.() -> Unit,
) {
    val haptic = LocalHapticFeedback.current
    GlassSurface(
        modifier = modifier,
        backdrop = LocalGlassBackdrop.current,
        shape = shape,
        style = GlassSurfaceStyle.Navigation,
        navigationSurfaceColor = surfaceTint,
        material = material,
        emphasis = emphasis,
        opticalHighlightBoost = 0.22f,
        nativeNavigationFlex = onClick != null,
        onClick = onClick?.let { cb ->
            {
                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                cb()
            }
        },
        contentAlignment = contentAlignment,
        content = content,
    )
}

/**
 * 悬浮圆形液态玻璃图标按钮（如返回钮、语音播报钮、添加按钮）。
 */
@Composable
fun FloatingGlassIconButton(
    systemIcon: String,
    contentDescription: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    tint: Color = SilverEyeColors.InkPrimary,
    size: Dp = 44.dp,
    iconSize: Dp = 19.dp,
    emphasis: GlassEmphasis = GlassEmphasis.Regular,
    surfaceTint: Color? = null,
) {
    val haptic = LocalHapticFeedback.current
    GlasmioIconButton(
        onClick = {
            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
            onClick()
        },
        modifier = modifier,
        backdrop = LocalGlassBackdrop.current,
        style = GlassSurfaceStyle.Navigation,
        navigationSurfaceColor = surfaceTint,
        emphasis = emphasis,
        nativeNavigationFlex = true,
        size = size,
    ) {
        SfIcon(
            systemName = systemIcon,
            contentDescription = contentDescription,
            tint = tint,
            size = iconSize,
            weight = FontWeight.SemiBold,
        )
    }
}

/**
 * 悬浮液态玻璃主交互按钮（带清透科技蓝或警示红强调态，专用于主悬浮动作）。
 */
@Composable
fun FloatingGlassActionPill(
    label: String,
    systemIcon: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    accentColor: Color = SilverEyeColors.TechBlue,
    enabled: Boolean = true,
    height: Dp = 54.dp,
) {
    val haptic = LocalHapticFeedback.current
    GlassSurface(
        modifier = modifier.height(height),
        backdrop = LocalGlassBackdrop.current,
        shape = CircleShape,
        style = GlassSurfaceStyle.Navigation,
        navigationSurfaceColor = accentColor.copy(alpha = if (enabled) 0.88f else 0.42f),
        emphasis = GlassEmphasis.Prominent,
        enabled = enabled,
        nativeNavigationFlex = true,
        onClick = {
            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
            onClick()
        },
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 22.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            SfIcon(
                systemName = systemIcon,
                contentDescription = null,
                tint = Color.White,
                size = 18.dp,
                weight = FontWeight.SemiBold,
            )
            Text(
                text = label,
                color = Color.White,
                fontSize = 16.sp,
                fontWeight = FontWeight.SemiBold,
                maxLines = 1,
            )
        }
    }
}

/**
 * 顶栏悬浮液态玻璃「静鉴 | 研发」两段式模式切换：
 * 直接使用 Glasmio 原生 `GlasmioSegmentedControl`（自带 ControlLens 液态折射透镜滑块，支持拖动折射放大）。
 */
@Composable
fun ModeSwitchGlassPill(
    mode: AppMode,
    onSelect: (AppMode) -> Unit,
    darkSurface: Boolean = false,
    modifier: Modifier = Modifier,
) {
    val items = remember {
        listOf(
            AppMode.ELDER_USER to "静鉴",
            AppMode.DEVELOPER to "研发",
        )
    }
    GlasmioSegmentedControl(
        items = items,
        selected = mode,
        onSelected = onSelect,
        modifier = modifier.width(136.dp),
        backdrop = LocalGlassBackdrop.current,
        height = 38.dp,
    )
}

data class DockTabSpec(
    val index: Int,
    val label: String,
    val iconName: String,
)

/**
 * 底部悬浮液态玻璃导航栏：
 * 直接调用 Glasmio 官方原生 `GlasmioNavigationBar`（iOS 26 级真实液态折射透镜滑块，支持按压膨胀与跟手滑动折射）。
 */
@Composable
fun FloatingGlassDock(
    tabs: List<DockTabSpec>,
    selectedIndex: Int,
    onSelect: (Int) -> Unit,
    darkBackdrop: Boolean = false,
    modifier: Modifier = Modifier,
) {
    val navItems = remember(tabs) {
        tabs.map { tab ->
            val sym = when (tab.index) {
                0 -> SfSymbol.HouseFilled
                1 -> SfSymbol.PlayFilled
                2 -> SfSymbol.Search
                else -> SfSymbol.Gearshape
            }
            GlasmioTabItem(
                key = tab.index,
                label = tab.label,
                symbol = sym,
                contentDescription = tab.label,
            )
        }
    }
    val compactProgress = remember { mutableFloatStateOf(0f) }

    Box(
        modifier = modifier.fillMaxWidth(),
        contentAlignment = Alignment.Center,
    ) {
        GlasmioNavigationBar(
            items = navItems,
            selectedKey = selectedIndex,
            onSelected = onSelect,
            onExpand = {},
            compactProgress = compactProgress,
            compactSize = 54.dp,
            backdrop = LocalGlassBackdrop.current,
        )
    }
}
