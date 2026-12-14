package com.silvereye.app.ui.theme

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp

/**
 * Anthropic Editorial 暖纸适老设计系统：
 * 温润暖宣纸底色降低长辈长时间阅读眩光，高对比度墨黑文字与陶土橙/鼠尾草绿/绛红语义色一目了然。
 */
object SilverEyeColors {
    val CanvasWarm = Color(0xFFF4F1EA)
    val SurfaceIvory = Color(0xFFFCFBF8)
    val SubtleSand = Color(0xFFEDE8DC)
    val BorderHairline = Color(0xFFE2DDD0)
    val BorderStrong = Color(0xFFCFC8B8)

    val InkPrimary = Color(0xFF141413)
    val InkSecondary = Color(0xFF534F47)
    val InkMuted = Color(0xFF847E73)

    val Terracotta = Color(0xFFD97757)
    val TerracottaDeep = Color(0xFFB8593B)
    val TerracottaSoft = Color(0xFFFDF3EE)

    val Sage = Color(0xFF4C7A61)
    val SageSoft = Color(0xFFF1F7F4)

    val Crimson = Color(0xFFB84A39)
    val CrimsonSoft = Color(0xFFFDF2F0)

    val Slate = Color(0xFF44627B)
    val SlateSoft = Color(0xFFEEF3F7)
}

private val SilverEyeColorScheme = lightColorScheme(
    primary = SilverEyeColors.Terracotta,
    onPrimary = Color.White,
    primaryContainer = SilverEyeColors.TerracottaSoft,
    onPrimaryContainer = SilverEyeColors.TerracottaDeep,
    secondary = SilverEyeColors.Sage,
    onSecondary = Color.White,
    secondaryContainer = SilverEyeColors.SageSoft,
    onSecondaryContainer = SilverEyeColors.Sage,
    error = SilverEyeColors.Crimson,
    onError = Color.White,
    errorContainer = SilverEyeColors.CrimsonSoft,
    onErrorContainer = SilverEyeColors.Crimson,
    background = SilverEyeColors.CanvasWarm,
    onBackground = SilverEyeColors.InkPrimary,
    surface = SilverEyeColors.SurfaceIvory,
    onSurface = SilverEyeColors.InkPrimary,
    surfaceVariant = SilverEyeColors.SubtleSand,
    onSurfaceVariant = SilverEyeColors.InkSecondary,
    outline = SilverEyeColors.BorderStrong,
    outlineVariant = SilverEyeColors.BorderHairline,
)

private val SilverEyeTypography = Typography(
    // 绝不在此写死 color，交由 MaterialTheme LocalContentColor 与 Button contentColor 自动控制，彻底杜绝黑底黑字！
    headlineMedium = TextStyle(
        fontFamily = FontFamily.Serif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 24.sp,
        lineHeight = 32.sp,
    ),
    titleLarge = TextStyle(
        fontFamily = FontFamily.Serif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 20.sp,
        lineHeight = 27.sp,
    ),
    titleMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 16.sp,
        lineHeight = 22.sp,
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
fun SilverEyeTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = SilverEyeColorScheme,
        typography = SilverEyeTypography,
        content = content,
    )
}
