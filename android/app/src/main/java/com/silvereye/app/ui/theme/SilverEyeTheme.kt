package com.silvereye.app.ui.theme

import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp
import io.github.neoruaa.glasmio.core.GlasmioTheme

/**
 * 静鉴（SilentLens）「白 · 灰 · 清透科技蓝」现代平铺内容设计系统：
 * - 内容层保持极简、纯平、高可读性的白灰蓝排版，绝不滥用花哨底纹与背景模糊；
 * - 液态玻璃严格限定于悬浮交互层（顶栏操作胶囊、底栏 Dock、悬浮主按钮、视频浮层），
 *   在凸显光学折射交互层次的同时，保障各年龄层与无障碍场景下的高对比度清晰阅读。
 */
object SilverEyeColors {
    // 平铺内容画布与纯平面层
    val Canvas = Color(0xFFF3F5F9)
    val SurfacePure = Color(0xFFFFFFFF)
    val SurfaceSubtle = Color(0xFFEDF1F7)
    val SurfaceMuted = Color(0xFFE6ECF4)
    val Hairline = Color(0xFFE3E8F1)
    val Outline = Color(0xFFCFD8E6)

    // 高对比度中性灰阶文字
    val InkPrimary = Color(0xFF0F172A)
    val InkSecondary = Color(0xFF475569)
    val InkMuted = Color(0xFF8391A6)

    // 清透科技蓝主色调（爽朗通透、现代可信）
    val TechBlue = Color(0xFF007AFF)
    val TechBlueDeep = Color(0xFF005ED6)
    val TechBlueBright = Color(0xFF369BFF)
    val TechBlueSoft = Color(0xFFEBF4FF)
    val TechBlueTint = Color(0x1F007AFF)

    // 克制的语义状态色（仅用于风险等级胶囊与安全指示点）
    val SafeGreen = Color(0xFF16A34A)
    val SafeGreenSoft = Color(0xFFECFDF3)

    val WarnAmber = Color(0xFFD97706)
    val WarnAmberSoft = Color(0xFFFFF7EB)

    val AlertRed = Color(0xFFE11D48)
    val AlertRedSoft = Color(0xFFFFF1F4)

    // 沉浸深色视频页覆层色阶
    val VideoBackdrop = Color(0xFF070A10)
    val VideoSurface = Color(0xFF121824)
}

private val SilverEyeLightColorScheme = lightColorScheme(
    primary = SilverEyeColors.TechBlue,
    onPrimary = Color.White,
    primaryContainer = SilverEyeColors.TechBlueSoft,
    onPrimaryContainer = SilverEyeColors.TechBlueDeep,
    secondary = SilverEyeColors.InkSecondary,
    onSecondary = Color.White,
    secondaryContainer = SilverEyeColors.SurfaceSubtle,
    onSecondaryContainer = SilverEyeColors.InkPrimary,
    error = SilverEyeColors.AlertRed,
    onError = Color.White,
    errorContainer = SilverEyeColors.AlertRedSoft,
    onErrorContainer = SilverEyeColors.AlertRed,
    background = SilverEyeColors.Canvas,
    onBackground = SilverEyeColors.InkPrimary,
    surface = SilverEyeColors.SurfacePure,
    onSurface = SilverEyeColors.InkPrimary,
    surfaceVariant = SilverEyeColors.SurfaceSubtle,
    onSurfaceVariant = SilverEyeColors.InkSecondary,
    outline = SilverEyeColors.Outline,
    outlineVariant = SilverEyeColors.Hairline,
)

private val SilverEyeDarkColorScheme = darkColorScheme(
    primary = SilverEyeColors.TechBlueBright,
    onPrimary = Color.White,
    primaryContainer = Color(0xFF0E2A4A),
    onPrimaryContainer = Color(0xFFCAE3FF),
    secondary = Color(0xFF94A3B8),
    onSecondary = Color(0xFF0F172A),
    error = Color(0xFFFF5C7C),
    onError = Color.White,
    background = SilverEyeColors.VideoBackdrop,
    onBackground = Color(0xFFF8FAFC),
    surface = SilverEyeColors.VideoSurface,
    onSurface = Color(0xFFF8FAFC),
    surfaceVariant = Color(0xFF1B2434),
    onSurfaceVariant = Color(0xFFCBD5E1),
    outline = Color(0xFF334155),
    outlineVariant = Color(0xFF1E293B),
)

private val SilverEyeTypography = Typography(
    headlineMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Bold,
        fontSize = 26.sp,
        lineHeight = 33.sp,
        letterSpacing = (-0.4).sp,
    ),
    titleLarge = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Bold,
        fontSize = 21.sp,
        lineHeight = 28.sp,
        letterSpacing = (-0.25).sp,
    ),
    titleMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 16.sp,
        lineHeight = 22.sp,
        letterSpacing = (-0.1).sp,
    ),
    bodyLarge = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Normal,
        fontSize = 15.sp,
        lineHeight = 23.sp,
    ),
    bodyMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Normal,
        fontSize = 14.sp,
        lineHeight = 20.sp,
    ),
    labelLarge = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 14.sp,
        lineHeight = 18.sp,
    ),
    labelMedium = TextStyle(
        fontFamily = FontFamily.Monospace,
        fontWeight = FontWeight.Medium,
        fontSize = 12.sp,
        lineHeight = 16.sp,
    ),
)

@Composable
fun SilverEyeTheme(
    isDark: Boolean = false,
    content: @Composable () -> Unit,
) {
    GlasmioTheme(
        isDark = isDark,
        colorScheme = if (isDark) SilverEyeDarkColorScheme else SilverEyeLightColorScheme,
        typography = SilverEyeTypography,
        content = content,
    )
}
