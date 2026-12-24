package com.silvereye.app.ui.components

import androidx.compose.animation.AnimatedVisibilityScope
import androidx.compose.animation.ExperimentalSharedTransitionApi
import androidx.compose.animation.SharedTransitionScope
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.silvereye.app.accessibility.JournalColors
import com.silvereye.app.accessibility.JournalHighlightedText
import com.silvereye.app.accessibility.JournalStickerBadge
import com.silvereye.app.accessibility.SensoryCompensationFormatter
import com.silvereye.app.accessibility.channelToneColors
import com.silvereye.app.model.FullDetectionReport
import com.silvereye.app.model.PerfTelemetry
import com.silvereye.app.model.VerdictLevel
import com.silvereye.app.ui.motion.LiquidMotion
import com.silvereye.app.ui.motion.springPress
import com.silvereye.app.ui.theme.SilverEyeColors
import io.github.neoruaa.glasmio.icons.SfIcon
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * 风险等级的克制白灰蓝语义视觉映射（仅用于状态点、徽标与局部提示条，绝不破坏白灰蓝主基调）。
 */
data class VerdictVisual(
    val accent: Color,
    val softBg: Color,
    val badgeText: String,
    val shortTag: String,
    val iconName: String,
)

fun verdictVisualOf(level: VerdictLevel): VerdictVisual = when (level) {
    VerdictLevel.HIGH -> VerdictVisual(
        accent = SilverEyeColors.AlertRed,
        softBg = SilverEyeColors.AlertRedSoft,
        badgeText = "高风险 · AI 合成特征显著",
        shortTag = "高风险",
        iconName = "exclamationmark.triangle.fill",
    )
    VerdictLevel.MEDIUM -> VerdictVisual(
        accent = SilverEyeColors.WarnAmber,
        softBg = SilverEyeColors.WarnAmberSoft,
        badgeText = "中度提示 · 建议核实",
        shortTag = "需核实",
        iconName = "exclamationmark.triangle.fill",
    )
    VerdictLevel.LOW -> VerdictVisual(
        accent = SilverEyeColors.SafeGreen,
        softBg = SilverEyeColors.SafeGreenSoft,
        badgeText = "低风险 · 符合实拍特征",
        shortTag = "安全",
        iconName = "checkmark.circle.fill",
    )
    VerdictLevel.INSUFFICIENT -> VerdictVisual(
        accent = SilverEyeColors.InkSecondary,
        softBg = SilverEyeColors.SurfaceSubtle,
        badgeText = "证据不足 · 暂不强行下结论",
        shortTag = "待确认",
        iconName = "info.circle",
    )
}

/**
 * 纯平白灰蓝内容卡片（严格禁止在平铺内容层使用液态玻璃，凸显悬浮交互层职责）。
 */
@Composable
fun FlatSectionCard(
    modifier: Modifier = Modifier,
    containerColor: Color = SilverEyeColors.SurfacePure,
    borderColor: Color = SilverEyeColors.Hairline,
    paddingDp: Dp = 18.dp,
    content: @Composable ColumnScope.() -> Unit,
) {
    Surface(
        modifier = modifier.fillMaxWidth(),
        shape = RoundedCornerShape(22.dp),
        color = containerColor,
        border = BorderStroke(0.8.dp, borderColor),
        shadowElevation = 0.dp,
    ) {
        Column(
            modifier = Modifier.padding(paddingDp),
            content = content,
        )
    }
}

/**
 * 平铺分区标题行。
 */
@Composable
fun SectionHeader(
    title: String,
    trailing: String? = null,
    onTrailingClick: (() -> Unit)? = null,
    modifier: Modifier = Modifier,
) {
    Row(
        modifier = modifier
            .fillMaxWidth()
            .padding(horizontal = 4.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(
            text = title,
            fontSize = 14.sp,
            fontWeight = FontWeight.SemiBold,
            color = SilverEyeColors.InkSecondary,
            letterSpacing = 0.2.sp,
        )
        if (trailing != null) {
            Text(
                text = trailing,
                fontSize = 13.sp,
                fontWeight = FontWeight.Medium,
                color = if (onTrailingClick != null) SilverEyeColors.TechBlue else SilverEyeColors.InkMuted,
                modifier = if (onTrailingClick != null) {
                    Modifier.springPress(onClick = onTrailingClick)
                } else {
                    Modifier
                },
            )
        }
    }
}

/**
 * 可点击进入详情页的平铺检测摘要卡（完整接入 SharedTransition 共享元素！）：
 * 点击后，卡片外框、风险徽标、结论主标题、音画文案三态芯片均平滑飞入《检测报告详情页》。
 */
@OptIn(ExperimentalSharedTransitionApi::class)
@Composable
fun CompactReportCard(
    report: FullDetectionReport,
    sharedKeyPrefix: String,
    isDeveloperMode: Boolean,
    sharedTransitionScope: SharedTransitionScope,
    animatedVisibilityScope: AnimatedVisibilityScope,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val v = report.verdict
    val vis = verdictVisualOf(v.level)
    val sensory = SensoryCompensationFormatter.format(report)
    val key = "${sharedKeyPrefix}_${report.id}"
    val timeLabel = SimpleDateFormat("HH:mm", Locale.getDefault()).format(Date(report.timestampMs))

    with(sharedTransitionScope) {
        FlatSectionCard(
            modifier = modifier
                .sharedBounds(
                    sharedContentState = rememberSharedContentState(key = "card_$key"),
                    animatedVisibilityScope = animatedVisibilityScope,
                    boundsTransform = LiquidMotion.SharedBoundsTransform,
                )
                .springPress(pressedScale = 0.975f, onClick = onClick),
            containerColor = SilverEyeColors.SurfacePure,
            borderColor = if (v.level == VerdictLevel.HIGH) vis.accent.copy(alpha = 0.28f) else SilverEyeColors.Hairline,
            paddingDp = 16.dp,
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Row(
                    modifier = Modifier
                        .sharedElement(
                            sharedContentState = rememberSharedContentState(key = "badge_$key"),
                            animatedVisibilityScope = animatedVisibilityScope,
                            boundsTransform = LiquidMotion.SharedBoundsTransform,
                        )
                        .clip(CircleShape)
                        .background(vis.softBg)
                        .padding(horizontal = 10.dp, vertical = 4.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(5.dp),
                ) {
                    SfIcon(
                        systemName = vis.iconName,
                        contentDescription = null,
                        tint = vis.accent,
                        size = 13.dp,
                        weight = FontWeight.SemiBold,
                    )
                    Text(
                        text = if (isDeveloperMode) vis.badgeText else sensory.statusBadge,
                        color = vis.accent,
                        fontSize = 12.sp,
                        fontWeight = FontWeight.SemiBold,
                        maxLines = 1,
                    )
                }

                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(4.dp),
                ) {
                    Text(
                        text = timeLabel,
                        fontSize = 12.sp,
                        fontFamily = FontFamily.Monospace,
                        color = SilverEyeColors.InkMuted,
                    )
                    SfIcon(
                        systemName = "chevron.right",
                        contentDescription = "查看详情",
                        tint = SilverEyeColors.InkMuted,
                        size = 12.dp,
                        weight = FontWeight.SemiBold,
                    )
                }
            }

            Spacer(Modifier.height(10.dp))

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(12.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                val thumb = report.vision?.frames?.firstOrNull()?.thumbnail
                if (thumb != null) {
                    Image(
                        bitmap = thumb.asImageBitmap(),
                        contentDescription = null,
                        contentScale = ContentScale.Crop,
                        modifier = Modifier
                            .sharedElement(
                                sharedContentState = rememberSharedContentState(key = "thumb_$key"),
                                animatedVisibilityScope = animatedVisibilityScope,
                                boundsTransform = LiquidMotion.SharedBoundsTransform,
                            )
                            .size(58.dp)
                            .clip(RoundedCornerShape(14.dp))
                            .border(0.8.dp, SilverEyeColors.Hairline, RoundedCornerShape(14.dp)),
                    )
                }

                Column(
                    modifier = Modifier.weight(1f),
                    verticalArrangement = Arrangement.spacedBy(4.dp),
                ) {
                    Text(
                        text = if (isDeveloperMode) v.headline else sensory.mainTitle,
                        style = MaterialTheme.typography.titleMedium.copy(
                            fontSize = if (isDeveloperMode) 16.sp else 17.5.sp,
                            fontWeight = FontWeight.Bold,
                            color = SilverEyeColors.InkPrimary,
                        ),
                        maxLines = 2,
                        overflow = TextOverflow.Ellipsis,
                        modifier = Modifier.sharedBounds(
                            sharedContentState = rememberSharedContentState(key = "title_$key"),
                            animatedVisibilityScope = animatedVisibilityScope,
                            boundsTransform = LiquidMotion.SharedBoundsTransform,
                        ),
                    )
                    Text(
                        text = if (isDeveloperMode) v.elderAdvice else sensory.calmGuidance,
                        fontSize = if (isDeveloperMode) 13.sp else 13.5.sp,
                        color = SilverEyeColors.InkSecondary,
                        maxLines = 2,
                        overflow = TextOverflow.Ellipsis,
                    )
                    if (!isDeveloperMode && sensory.liveSubtitle.isNotBlank()) {
                        JournalHighlightedText(
                            text = "字幕：${sensory.liveSubtitle}",
                            keywords = sensory.highlightedWords,
                            fontSize = 12.sp,
                            lineHeight = 17.sp,
                            baseColor = SilverEyeColors.TechBlueDeep,
                            maxLines = 1,
                        )
                    }
                }
            }

            Spacer(Modifier.height(12.dp))

            ReportPartTripletRow(
                report = report,
                isDeveloperMode = isDeveloperMode,
                modifier = Modifier.sharedBounds(
                    sharedContentState = rememberSharedContentState(key = "parts_$key"),
                    animatedVisibilityScope = animatedVisibilityScope,
                    boundsTransform = LiquidMotion.SharedBoundsTransform,
                ),
            )
        }
    }
}

/**
 * 画面 / 声音 / 文案 三分路状态芯片行（共享元素可复用模块）。
 */
@Composable
fun ReportPartTripletRow(
    report: FullDetectionReport,
    isDeveloperMode: Boolean,
    modifier: Modifier = Modifier,
) {
    val v = report.verdict
    val sensory = SensoryCompensationFormatter.format(report)
    Row(
        modifier = modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        if (isDeveloperMode) {
            PartStatusBadge(
                title = report.vision?.takeIf { it.available && it.effectId > 0 && it.effectConf >= 0.55f }
                    ?.let { "画面·${it.effectName.take(4)}" } ?: "画面",
                available = v.hasVision,
                alert = v.visionAlert,
                prob = v.visionProbGated,
                showNumber = true,
                modifier = Modifier.weight(1f),
            )
            PartStatusBadge(
                title = report.audio?.takeIf { it.available && it.effectId > 0 && it.effectConf >= 0.55f }
                    ?.let { "声音·${it.effectName.take(4)}" } ?: "声音",
                available = v.hasAudio,
                alert = v.audioAlert,
                prob = v.audioProbGated,
                showNumber = true,
                modifier = Modifier.weight(1f),
            )
            PartStatusBadge(
                title = if (report.text?.riskFlagged == true) report.text.fraudTypeName.take(6) else (report.text?.sceneName ?: "文案"),
                available = report.text != null,
                alert = report.text?.riskFlagged == true,
                prob = report.text?.riskProb,
                showNumber = true,
                modifier = Modifier.weight(1f),
            )
        } else {
            listOf(sensory.visionBadge, sensory.audioBadge, sensory.textBadge).forEach { badge ->
                val (fg, softBg) = channelToneColors(badge.tone)
                Column(
                    modifier = Modifier
                        .weight(1f)
                        .clip(RoundedCornerShape(12.dp))
                        .background(softBg.copy(alpha = 0.72f))
                        .border(0.8.dp, fg.copy(alpha = 0.24f), RoundedCornerShape(12.dp))
                        .padding(horizontal = 6.dp, vertical = 7.dp),
                    horizontalAlignment = Alignment.CenterHorizontally,
                ) {
                    Text(
                        text = "${badge.iconGlyph} ${badge.channelName}",
                        fontSize = 11.sp,
                        color = SilverEyeColors.InkSecondary,
                        fontWeight = FontWeight.SemiBold,
                        maxLines = 1,
                    )
                    Spacer(Modifier.height(2.dp))
                    Text(
                        text = badge.statusPhrase,
                        fontSize = 12.sp,
                        color = fg,
                        fontWeight = FontWeight.Bold,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
            }
        }
    }
}

@Composable
fun PartStatusBadge(
    title: String,
    available: Boolean,
    alert: Boolean,
    prob: Float?,
    showNumber: Boolean,
    modifier: Modifier = Modifier,
) {
    val bg = when {
        !available -> SilverEyeColors.SurfaceSubtle
        alert -> SilverEyeColors.AlertRedSoft
        else -> SilverEyeColors.Canvas
    }
    val fg = when {
        !available -> SilverEyeColors.InkMuted
        alert -> SilverEyeColors.AlertRed
        else -> SilverEyeColors.SafeGreen
    }
    Column(
        modifier = modifier
            .clip(RoundedCornerShape(12.dp))
            .background(bg)
            .border(0.8.dp, if (alert) fg.copy(alpha = 0.25f) else SilverEyeColors.Hairline, RoundedCornerShape(12.dp))
            .padding(horizontal = 8.dp, vertical = 8.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        Text(
            text = title,
            fontSize = 12.sp,
            color = SilverEyeColors.InkSecondary,
            fontWeight = FontWeight.Medium,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
        )
        Spacer(Modifier.height(2.dp))
        val statusText = when {
            !available -> "已跳过"
            showNumber && prob != null -> "${"%.1f".format(prob * 100f)}%"
            alert -> "疑似异常"
            else -> "正常"
        }
        Text(
            text = statusText,
            fontSize = 14.sp,
            color = fg,
            fontWeight = FontWeight.Bold,
            fontFamily = FontFamily.Monospace,
        )
    }
}

@Composable
fun DeveloperTelemetryCard(t: PerfTelemetry) {
    FlatSectionCard {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text("6 阶段端侧性能遥测", fontSize = 15.sp, fontWeight = FontWeight.SemiBold, color = SilverEyeColors.InkPrimary)
            Text(
                text = "${t.totalMs} ms",
                fontFamily = FontFamily.Monospace,
                fontWeight = FontWeight.Bold,
                fontSize = 15.sp,
                color = SilverEyeColors.TechBlue,
            )
        }
        Spacer(Modifier.height(4.dp))
        Text(
            text = "${t.modelVersion} · ${t.activeTierName} · ${t.activeBackendLabel}",
            fontSize = 11.sp,
            fontFamily = FontFamily.Monospace,
            color = SilverEyeColors.InkMuted,
        )
        Spacer(Modifier.height(12.dp))
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            MetricChip("PSS 内存", "${"%.0f".format(t.pssMemoryMb)} MB", Modifier.weight(1f))
            MetricChip("电池温度", "${"%.1f".format(t.batteryTempC)} °C", Modifier.weight(1f))
            MetricChip("硬件加速", if (t.qnnDriverDetected) "QNN 就绪" else "XNNPACK", Modifier.weight(1f))
        }
        Spacer(Modifier.height(14.dp))
        HorizontalDivider(color = SilverEyeColors.Hairline)
        Spacer(Modifier.height(12.dp))
        val stages = listOf(
            Triple("解码抽帧", t.decodeMs, Color(0xFF64748B)),
            Triple("Vision 双视角", t.visionMs, SilverEyeColors.TechBlue),
            Triple("PP-OCRv4", t.ocrMs, Color(0xFF0284C7)),
            Triple("Audio 声学", t.audioMs, SilverEyeColors.SafeGreen),
            Triple("Paraformer", t.asrMs, Color(0xFF6366F1)),
            Triple("Text+Fusion", t.textMs + t.fusionMs, SilverEyeColors.InkPrimary),
        )
        val denom = t.totalMs.coerceAtLeast(1L).toFloat()
        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            stages.forEach { (name, ms, col) ->
                Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.fillMaxWidth()) {
                    Text(name, fontSize = 12.sp, color = SilverEyeColors.InkSecondary, modifier = Modifier.width(92.dp))
                    Box(
                        modifier = Modifier
                            .weight(1f)
                            .height(7.dp)
                            .clip(CircleShape)
                            .background(SilverEyeColors.SurfaceSubtle),
                    ) {
                        val frac = (ms / denom).coerceIn(0f, 1f)
                        Box(
                            modifier = Modifier
                                .fillMaxWidth(frac)
                                .height(7.dp)
                                .clip(CircleShape)
                                .background(col),
                        )
                    }
                    Spacer(Modifier.width(8.dp))
                    Text(
                        text = "${ms}ms",
                        fontSize = 11.sp,
                        fontFamily = FontFamily.Monospace,
                        color = SilverEyeColors.InkSecondary,
                        modifier = Modifier.width(50.dp),
                    )
                }
            }
        }
    }
}

@Composable
private fun MetricChip(label: String, value: String, modifier: Modifier = Modifier) {
    Column(
        modifier = modifier
            .clip(RoundedCornerShape(12.dp))
            .background(SilverEyeColors.Canvas)
            .padding(horizontal = 10.dp, vertical = 8.dp),
    ) {
        Text(label, fontSize = 10.sp, color = SilverEyeColors.InkMuted)
        Spacer(Modifier.height(2.dp))
        Text(
            text = value,
            fontSize = 13.sp,
            fontWeight = FontWeight.Bold,
            fontFamily = FontFamily.Monospace,
            color = SilverEyeColors.InkPrimary,
        )
    }
}

@Composable
fun M1M2M3ComparisonCard(report: FullDetectionReport) {
    val v = report.verdict
    fun fmt(x: Float?) = x?.let { "${"%.1f".format(it * 100f)}%" } ?: "跳过"
    FlatSectionCard {
        Text("M1 简单平均 · M2 分路 · M3 质量门控", fontSize = 15.sp, fontWeight = FontWeight.SemiBold, color = SilverEyeColors.InkPrimary)
        Spacer(Modifier.height(4.dp))
        Text(
            "红线: 画 ${fmt(v.visionThreshold)} / 音 ${fmt(v.audioThreshold)}  |  观察线: 画 ${fmt(v.visionWatchThreshold)} / 音 ${fmt(v.audioWatchThreshold)}",
            fontSize = 11.sp,
            fontFamily = FontFamily.Monospace,
            color = SilverEyeColors.InkMuted,
        )
        Spacer(Modifier.height(10.dp))
        HorizontalDivider(thickness = 1.dp, color = SilverEyeColors.Outline)
        BooktabsRow("M1 · 简单平均", fmt(v.m1SimpleAvg), if (v.m1SimpleAvg == null) "--" else if (v.m1Alert) "触发" else "未触发")
        HorizontalDivider(color = SilverEyeColors.Hairline)
        BooktabsRow("M2 · 分路独立", "画 ${fmt(v.visionProbSingle)} / 音 ${fmt(v.audioProbSingle)}", if (v.m2SplitAlert) "触发" else "未触发")
        HorizontalDivider(color = SilverEyeColors.Hairline)
        BooktabsRow("M3 · 质量门控", "画 ${fmt(v.visionProbGated)} / 音 ${fmt(v.audioProbGated)}", if (v.m3GatedAlert) "触发" else "未触发")
        HorizontalDivider(thickness = 1.dp, color = SilverEyeColors.Outline)
    }
}

@Composable
private fun BooktabsRow(col1: String, col2: String, col3: String) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(vertical = 8.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(col1, fontSize = 12.sp, fontWeight = FontWeight.Medium, color = SilverEyeColors.InkPrimary, modifier = Modifier.weight(1.1f))
        Text(col2, fontSize = 12.sp, fontFamily = FontFamily.Monospace, color = SilverEyeColors.InkSecondary, modifier = Modifier.weight(1.4f))
        Text(
            col3,
            fontSize = 12.sp,
            fontWeight = FontWeight.Bold,
            color = if (col3 == "触发") SilverEyeColors.AlertRed else SilverEyeColors.SafeGreen,
        )
    }
}

@Composable
fun OcrAsrTextDebugCard(report: FullDetectionReport) {
    FlatSectionCard {
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            Text("OCR / ASR / 无障碍文本（物理隔离）", fontSize = 15.sp, fontWeight = FontWeight.SemiBold, color = SilverEyeColors.InkPrimary)
            Text(report.text?.sceneName ?: "无文本", fontSize = 12.sp, color = SilverEyeColors.TechBlue, fontWeight = FontWeight.SemiBold)
        }
        Spacer(Modifier.height(8.dp))
        val ocrStr = report.ocr?.mergedText?.ifBlank { report.ocr.note ?: "无" } ?: "未执行"
        val asrStr = report.asr?.transcript?.ifBlank { report.asr.note ?: "无" } ?: "未执行"
        Text("PP-OCRv4 (${report.ocr?.boxCount ?: 0}框): $ocrStr", fontSize = 12.sp, color = SilverEyeColors.InkSecondary)
        Spacer(Modifier.height(4.dp))
        Text("Paraformer ASR: $asrStr", fontSize = 12.sp, color = SilverEyeColors.InkSecondary)
        if (report.text != null) {
            Spacer(Modifier.height(8.dp))
            val t = report.text
            val aiStr = t.aiTextProb?.let { "${"%.1f".format(it * 100f)}%" } ?: (t.aiTextNote ?: "--")
            val ftStr = if (t.riskFlagged) " | 套路: ${t.fraudTypeName}(${(t.fraudTypeConf * 100).toInt()}%)" else ""
            Text(
                "来源: ${t.sourceSummary} | 风险分: ${"%.1f".format(t.riskProb * 100f)}%$ftStr | AI文案: $aiStr",
                fontSize = 11.sp,
                fontFamily = FontFamily.Monospace,
                color = SilverEyeColors.InkMuted,
            )
        }
        val vEff = report.vision?.takeIf { it.available }?.let { "视觉加工: ${it.effectName}(${(it.effectConf * 100).toInt()}%) ${it.strengthName}" }
        val aEff = report.audio?.takeIf { it.available }?.let { "声学加工: ${it.effectName}(${(it.effectConf * 100).toInt()}%) ${it.strengthName}" }
        val effLine = listOfNotNull(vEff, aEff).joinToString("  |  ")
        if (effLine.isNotBlank()) {
            Spacer(Modifier.height(6.dp))
            Text(effLine, fontSize = 11.sp, fontFamily = FontFamily.Monospace, color = SilverEyeColors.TechBlueDeep)
        }
    }
}

@Composable
fun VisionFramesStrip(report: FullDetectionReport) {
    val frames = report.vision?.frames ?: return
    FlatSectionCard {
        Text(
            "逐帧视觉抽检明细（${if (report.vision.usedDualView) "整图 + 中心高清双视角" else "单视角整图"}）",
            fontSize = 14.sp,
            fontWeight = FontWeight.SemiBold,
            color = SilverEyeColors.InkPrimary,
        )
        Spacer(Modifier.height(10.dp))
        Row(
            modifier = Modifier.horizontalScroll(rememberScrollState()),
            horizontalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            frames.forEach { f ->
                val isHi = f.probSingle >= report.verdict.visionThreshold
                Column(
                    modifier = Modifier
                        .width(122.dp)
                        .clip(RoundedCornerShape(14.dp))
                        .border(
                            if (isHi) 1.6.dp else 0.8.dp,
                            if (isHi) SilverEyeColors.AlertRed else SilverEyeColors.Hairline,
                            RoundedCornerShape(14.dp),
                        )
                        .background(SilverEyeColors.Canvas),
                ) {
                    f.thumbnail?.let { bmp ->
                        Image(
                            bitmap = bmp.asImageBitmap(),
                            contentDescription = "frame",
                            contentScale = ContentScale.Crop,
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(84.dp),
                        )
                    }
                    Column(modifier = Modifier.padding(8.dp)) {
                        Text(
                            "${"%.1f".format(f.timeSec)}s · ${"%.1f".format(f.probSingle * 100f)}%",
                            fontSize = 11.sp,
                            fontFamily = FontFamily.Monospace,
                            fontWeight = FontWeight.Bold,
                            color = if (isHi) SilverEyeColors.AlertRed else SilverEyeColors.InkPrimary,
                        )
                        if (f.probCrop != null) {
                            Text(
                                "局部 ${(f.probCrop * 100f).toInt()}%",
                                fontSize = 10.sp,
                                fontFamily = FontFamily.Monospace,
                                color = SilverEyeColors.InkMuted,
                            )
                        }
                    }
                }
            }
        }
    }
}

/**
 * 研发模式专属全量权重、原始 Logit、Top-3 后期与 7 类话术概率明细卡。
 */
@Composable
fun DeveloperWeightsAndProbsCard(report: FullDetectionReport) {
    val v = report.verdict
    FlatSectionCard {
        Text("研发明细 · 原始 Logit / 元素融合权重 / 概率分布", fontSize = 15.sp, fontWeight = FontWeight.SemiBold, color = SilverEyeColors.InkPrimary)
        Spacer(Modifier.height(8.dp))

        val vLogit = v.visionRawLogit?.let { "${"%.3f".format(it)} (T=${v.visionTemp})" } ?: "跳过"
        val aLogit = v.audioRawLogit?.let { "${"%.3f".format(it)} (T=${v.audioTemp})" } ?: "跳过"
        Text(
            text = "Vision Logit: $vLogit  |  Audio Logit: $aLogit",
            fontSize = 11.5.sp,
            fontFamily = FontFamily.Monospace,
            color = SilverEyeColors.TechBlueDeep,
        )

        report.audio?.let { a ->
            Spacer(Modifier.height(4.dp))
            Text(
                text = if (a.available) {
                    "Silero VAD 占比: ${(a.vadSpeechRatio * 100).toInt()}% | 均置信: ${"%.2f".format(a.vadActiveMeanProb)} | SNR: ${"%.1f".format(a.snrDb)} dB | 带宽: ${a.specBandwidthHz.toInt()} Hz"
                } else {
                    "声学通道跳过原因: ${a.skipReason ?: "无有效人声"}"
                },
                fontSize = 11.sp,
                fontFamily = FontFamily.Monospace,
                color = SilverEyeColors.InkSecondary,
            )
        }

        val elems = report.vision?.pageElements.orEmpty()
        if (elems.isNotEmpty()) {
            Spacer(Modifier.height(10.dp))
            HorizontalDivider(color = SilverEyeColors.Hairline)
            Spacer(Modifier.height(8.dp))
            Text("视觉多元素融合权重（面积 × 中心 × 清晰度）", fontSize = 12.5.sp, fontWeight = FontWeight.SemiBold, color = SilverEyeColors.InkPrimary)
            Spacer(Modifier.height(4.dp))
            elems.forEach { el ->
                Text(
                    text = "• #${el.index} [${el.label}] AI=${"%.1f".format(el.prob * 100f)}% | L=${"%.2f".format(el.logit)} | 权重w=${"%.2f".format(el.weight)} | 面积=${(el.areaRatio * 100).toInt()}% | 质量=${"%.2f".format(el.availWeight)}",
                    fontSize = 11.sp,
                    fontFamily = FontFamily.Monospace,
                    color = if (el.prob >= v.visionThreshold) SilverEyeColors.AlertRed else SilverEyeColors.InkSecondary,
                )
            }
        }

        val vTop = report.vision?.topEffects.orEmpty()
        val aTop = report.audio?.topEffects.orEmpty()
        val fProbs = report.text?.fraudProbs.orEmpty()
        if (vTop.isNotEmpty() || aTop.isNotEmpty() || fProbs.isNotEmpty()) {
            Spacer(Modifier.height(10.dp))
            HorizontalDivider(color = SilverEyeColors.Hairline)
            Spacer(Modifier.height(8.dp))
            if (vTop.isNotEmpty()) {
                Text(
                    text = "视觉后期 Top-3: " + vTop.joinToString(" · ") { "${it.first} ${"%.1f".format(it.second * 100f)}%" },
                    fontSize = 11.sp,
                    fontFamily = FontFamily.Monospace,
                    color = SilverEyeColors.InkSecondary,
                )
            }
            if (aTop.isNotEmpty()) {
                Spacer(Modifier.height(3.dp))
                Text(
                    text = "声学后期 Top-3: " + aTop.joinToString(" · ") { "${it.first} ${"%.1f".format(it.second * 100f)}%" },
                    fontSize = 11.sp,
                    fontFamily = FontFamily.Monospace,
                    color = SilverEyeColors.InkSecondary,
                )
            }
            if (fProbs.isNotEmpty()) {
                Spacer(Modifier.height(3.dp))
                val topFraud = fProbs.entries.sortedByDescending { it.value }.take(4)
                    .joinToString(" · ") { "${it.key.substringBefore("/")} ${"%.1f".format(it.value * 100f)}%" }
                Text(
                    text = "7类话术 Top-4: $topFraud",
                    fontSize = 11.sp,
                    fontFamily = FontFamily.Monospace,
                    color = SilverEyeColors.TechBlueDeep,
                )
            }
        }
    }
}
