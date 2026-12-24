package com.silvereye.app.accessibility

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.TextLayoutResult
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.TextUnit
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import com.silvereye.app.ui.theme.SilverEyeColors

/**
 * 静鉴普通模式「轻手帐荧光笔」配色板：
 * 在白灰蓝液态玻璃底上叠加克制、治愈的鹅黄/珊瑚粉/薄荷绿荧光笔触，既醒目又不刺眼。
 */
object JournalColors {
    val MarkerYellow = Color(0x99FDE047)      // 荧光鹅黄（普通重点 / 提示词）
    val MarkerCoral = Color(0x88FDA4AF)       // 荧光珊瑚粉（高危诈骗词涂抹）
    val MarkerCoralStroke = Color(0xFFE11D48) // 手绘红笔下划线/圈画
    val MarkerMint = Color(0x8086EFAC)        // 荧光薄荷绿（实拍可信 / 正常后期定心丸）
    val MarkerBlue = Color(0x557DD3FC)        // 清透冰蓝荧光（字幕批注）
    val PaperBg = Color(0xFFFDFBF7)           // 极轻手帐纸感便签底
    val PaperBorder = Color(0xFFE6DFD3)       // 手帐暖灰细边
}

/**
 * 手帐荧光笔批注文本组件：
 * - 自动定位文本中命中的高危词 / 重点短语，用真实半透明斜角荧光笔底色涂抹 + 底部轻微手绘波浪线强调；
 * - 即使在多行换行场景下，也通过 TextLayoutResult 精确绘制每个词的实际边界框。
 */
@Composable
fun JournalHighlightedText(
    text: String,
    keywords: List<String>,
    modifier: Modifier = Modifier,
    fontSize: TextUnit = 13.5.sp,
    lineHeight: TextUnit = 20.sp,
    baseColor: Color = SilverEyeColors.InkPrimary,
    markerColor: Color = JournalColors.MarkerCoral,
    underlineColor: Color = JournalColors.MarkerCoralStroke,
    maxLines: Int = Int.MAX_VALUE,
) {
    val ranges = remember(text, keywords) {
        if (text.isBlank() || keywords.isEmpty()) {
            emptyList()
        } else {
            val found = mutableListOf<IntRange>()
            for (kw in keywords) {
                if (kw.isBlank()) continue
                var startIdx = 0
                while (startIdx < text.length) {
                    val idx = text.indexOf(kw, startIndex = startIdx, ignoreCase = true)
                    if (idx < 0) break
                    found.add(idx until (idx + kw.length))
                    startIdx = idx + kw.length
                }
            }
            found.sortedBy { it.first }
        }
    }

    val annotated = remember(text, ranges, underlineColor) {
        buildAnnotatedString {
            append(text)
            for (r in ranges) {
                addStyle(
                    style = SpanStyle(
                        color = underlineColor,
                        fontWeight = FontWeight.Bold,
                    ),
                    start = r.first.coerceIn(0, text.length),
                    end = (r.last + 1).coerceIn(0, text.length),
                )
            }
        }
    }

    var layoutResult by remember { mutableStateOf<TextLayoutResult?>(null) }

    Text(
        text = annotated,
        fontSize = fontSize,
        lineHeight = lineHeight,
        color = baseColor,
        maxLines = maxLines,
        overflow = TextOverflow.Ellipsis,
        onTextLayout = { layoutResult = it },
        modifier = modifier.drawBehind {
            val layout = layoutResult ?: return@drawBehind
            if (ranges.isEmpty()) return@drawBehind
            val padX = 2.5.dp.toPx()
            val padY = 1.dp.toPx()
            val strokeW = 1.6.dp.toPx()

            for (r in ranges) {
                val startOffset = r.first.coerceIn(0, text.length - 1)
                val endOffset = r.last.coerceIn(startOffset, text.length - 1)
                val startLine = layout.getLineForOffset(startOffset)
                val endLine = layout.getLineForOffset(endOffset)
                if (startLine >= layout.lineCount) continue

                for (line in startLine..endLine.coerceAtMost(layout.lineCount - 1)) {
                    val lineStart = if (line == startLine) startOffset else layout.getLineStart(line)
                    val lineEnd = if (line == endLine) endOffset else (layout.getLineEnd(line, visibleEnd = true) - 1).coerceAtLeast(lineStart)
                    if (lineEnd < lineStart) continue
                    val boxStart = layout.getBoundingBox(lineStart)
                    val boxEnd = layout.getBoundingBox(lineEnd)
                    val left = (boxStart.left - padX).coerceAtLeast(0f)
                    val right = (boxEnd.right + padX).coerceAtMost(size.width)
                    val top = boxStart.top + (boxStart.height * 0.22f)
                    val bottom = boxStart.bottom + padY
                    if (right <= left) continue

                    // 1. 半透明荧光笔斜涂笔触底色（比文字略矮、偏下半部，还原真实荧光笔涂抹感）
                    drawRoundRect(
                        color = markerColor,
                        topLeft = Offset(left, top),
                        size = Size(right - left, (bottom - top).coerceAtLeast(4f)),
                        cornerRadius = CornerRadius(5.dp.toPx(), 5.dp.toPx()),
                    )

                    // 2. 手绘感微弧下划线
                    val path = Path().apply {
                        val yBase = bottom - 0.5f
                        val midX = (left + right) * 0.5f
                        moveTo(left + 1f, yBase)
                        quadraticTo(midX, yBase + 1.8.dp.toPx(), right - 1f, yBase - 0.5.dp.toPx())
                    }
                    drawPath(
                        path = path,
                        color = underlineColor.copy(alpha = 0.82f),
                        style = Stroke(width = strokeW, cap = StrokeCap.Round),
                    )
                }
            }
        },
    )
}

/**
 * 轻手帐风小便签贴纸（带荧光色条与轻微暖白纸质边框）。
 */
@Composable
fun JournalStickerBadge(
    text: String,
    accentColor: Color,
    markerBg: Color,
    modifier: Modifier = Modifier,
) {
    Row(
        modifier = modifier
            .clip(RoundedCornerShape(10.dp))
            .background(markerBg)
            .border(0.8.dp, accentColor.copy(alpha = 0.30f), RoundedCornerShape(10.dp))
            .padding(horizontal = 9.dp, vertical = 4.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(5.dp),
    ) {
        Canvas(modifier = Modifier.padding(top = 1.dp)) {
            drawCircle(color = accentColor, radius = 3.dp.toPx())
        }
        Text(
            text = text,
            color = accentColor,
            fontSize = 11.5.sp,
            fontWeight = FontWeight.Bold,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
        )
    }
}

/**
 * 将 ChannelTone 映射为三重无障碍配色（图标色 / 背景色）。
 */
fun channelToneColors(tone: ChannelTone): Pair<Color, Color> = when (tone) {
    ChannelTone.SAFE -> SilverEyeColors.SafeGreen to SilverEyeColors.SafeGreenSoft
    ChannelTone.EFFECT_SAFE -> Color(0xFF0D9488) to Color(0xFFCCFBF1)
    ChannelTone.WARN -> SilverEyeColors.WarnAmber to SilverEyeColors.WarnAmberSoft
    ChannelTone.DANGER -> SilverEyeColors.AlertRed to SilverEyeColors.AlertRedSoft
    ChannelTone.RESTRICTED -> Color(0xFF6366F1) to Color(0xFFEEF2FF)
    ChannelTone.SKIPPED -> SilverEyeColors.InkMuted to SilverEyeColors.SurfaceSubtle
}
