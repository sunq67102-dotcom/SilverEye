package com.silvereye.app.ui.components

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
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
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Code
import androidx.compose.material.icons.rounded.Person
import androidx.compose.material.icons.rounded.VolumeUp
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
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
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.silvereye.app.config.AppMode
import com.silvereye.app.model.FullDetectionReport
import com.silvereye.app.model.PerfTelemetry
import com.silvereye.app.model.VerdictLevel
import com.silvereye.app.ui.theme.SilverEyeColors

/**
 * 顶栏常驻「普通用户 / 开发者」双模式一键切换胶囊开关。
 */
@Composable
fun ModeSwitchPill(
    mode: AppMode,
    onSelect: (AppMode) -> Unit,
    modifier: Modifier = Modifier,
) {
    Row(
        modifier = modifier
            .clip(RoundedCornerShape(999.dp))
            .background(SilverEyeColors.SubtleSand)
            .border(1.dp, SilverEyeColors.BorderStrong, RoundedCornerShape(999.dp))
            .padding(3.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        AppMode.entries.forEach { item ->
            val selected = item == mode
            val bg = if (selected) {
                if (item == AppMode.DEVELOPER) SilverEyeColors.InkPrimary else SilverEyeColors.Terracotta
            } else Color.Transparent
            val fg = if (selected) Color.White else SilverEyeColors.InkSecondary
            Row(
                modifier = Modifier
                    .clip(RoundedCornerShape(999.dp))
                    .background(bg)
                    .clickable { onSelect(item) }
                    .padding(horizontal = 10.dp, vertical = 6.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(4.dp),
            ) {
                Icon(
                    imageVector = if (item == AppMode.DEVELOPER) Icons.Rounded.Code else Icons.Rounded.Person,
                    contentDescription = item.label,
                    tint = fg,
                    modifier = Modifier.size(13.dp),
                )
                Text(
                    text = item.label,
                    color = fg,
                    fontSize = 12.sp,
                    maxLines = 1,
                    softWrap = false,
                    fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Medium,
                )
            }
        }
    }
}

@Composable
fun EditorialCard(
    modifier: Modifier = Modifier,
    bgColor: Color = SilverEyeColors.SurfaceIvory,
    borderColor: Color = SilverEyeColors.BorderHairline,
    content: @Composable () -> Unit,
) {
    Surface(
        modifier = modifier.fillMaxWidth(),
        shape = RoundedCornerShape(16.dp),
        color = bgColor,
        border = BorderStroke(1.dp, borderColor),
        shadowElevation = 1.dp,
    ) {
        Box(modifier = Modifier.padding(16.dp)) {
            content()
        }
    }
}

/**
 * 统一全链路检测结果呈现卡：
 * - 普通用户模式：超大字号结论 + 部位明示 + 适老核实建议 + 一键语音朗读；
 * - 开发者模式：同步展开 6 阶段耗时瀑布、M1/M2/M3 三线对照、OCR/ASR/无障碍原文与逐帧双视角明细！
 */
@Composable
fun DetectionReportCard(
    report: FullDetectionReport,
    isDeveloperMode: Boolean,
    onSpeakAdvice: (String) -> Unit,
) {
    val v = report.verdict
    val (bg, border, accent, tagText) = when (v.level) {
        VerdictLevel.HIGH -> Quad(SilverEyeColors.CrimsonSoft, SilverEyeColors.Crimson.copy(alpha = 0.45f), SilverEyeColors.Crimson, "高风险预警 · AI 合成特征显著")
        VerdictLevel.MEDIUM -> Quad(SilverEyeColors.TerracottaSoft, SilverEyeColors.Terracotta.copy(alpha = 0.5f), SilverEyeColors.TerracottaDeep, "中度提示 · 建议谨慎核实")
        VerdictLevel.LOW -> Quad(SilverEyeColors.SageSoft, SilverEyeColors.Sage.copy(alpha = 0.4f), SilverEyeColors.Sage, "低风险 · 整体符合实拍特征")
        VerdictLevel.INSUFFICIENT -> Quad(SilverEyeColors.SubtleSand, SilverEyeColors.BorderStrong, SilverEyeColors.InkSecondary, "证据不足 · 暂不强行下结论")
    }

    Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
        // 1. 适老化主结论卡（普通模式与开发者模式均置顶，字号大且一眼看懂）
        EditorialCard(bgColor = bg, borderColor = border) {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(
                        text = tagText,
                        color = accent,
                        fontSize = 12.sp,
                        fontWeight = FontWeight.Bold,
                        letterSpacing = 0.5.sp,
                    )
                    Surface(
                        shape = RoundedCornerShape(999.dp),
                        color = SilverEyeColors.SurfaceIvory,
                        border = BorderStroke(1.dp, border),
                        modifier = Modifier.clickable { onSpeakAdvice("${v.headline}。${v.elderAdvice}") },
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 10.dp, vertical = 5.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(4.dp),
                        ) {
                            Icon(Icons.Rounded.VolumeUp, contentDescription = "朗读", tint = accent, modifier = Modifier.size(16.dp))
                            Text("语音播报", color = accent, fontSize = 12.sp, fontWeight = FontWeight.SemiBold)
                        }
                    }
                }

                Text(
                    text = v.headline,
                    style = MaterialTheme.typography.titleLarge.copy(
                        fontSize = if (isDeveloperMode) 20.sp else 23.sp,
                        color = SilverEyeColors.InkPrimary,
                    ),
                )

                Text(
                    text = v.elderAdvice,
                    style = MaterialTheme.typography.bodyLarge.copy(
                        fontSize = if (isDeveloperMode) 15.sp else 17.sp,
                        lineHeight = if (isDeveloperMode) 23.sp else 27.sp,
                    ),
                )

                // 分部位状态芯片（让长辈一眼看清是画面、声音还是话术出了问题）
                Row(
                    modifier = Modifier.fillMaxWidth().padding(top = 4.dp),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    PartStatusBadge(
                        title = report.vision?.takeIf { it.available && it.effectId > 0 && it.effectConf >= 0.55f }?.let { "画面·${it.effectName.take(4)}" } ?: "画面",
                        available = v.hasVision,
                        alert = v.visionAlert,
                        prob = v.visionProbGated,
                        showNumber = isDeveloperMode,
                        modifier = Modifier.weight(1f),
                    )
                    PartStatusBadge(
                        title = report.audio?.takeIf { it.available && it.effectId > 0 && it.effectConf >= 0.55f }?.let { "声音·${it.effectName.take(4)}" } ?: "声音",
                        available = v.hasAudio,
                        alert = v.audioAlert,
                        prob = v.audioProbGated,
                        showNumber = isDeveloperMode,
                        modifier = Modifier.weight(1f),
                    )
                    PartStatusBadge(
                        title = if (report.text?.riskFlagged == true) (report.text.fraudTypeName.take(6)) else (report.text?.sceneName ?: "文案"),
                        available = report.text != null,
                        alert = report.text?.riskFlagged == true,
                        prob = report.text?.riskProb,
                        showNumber = isDeveloperMode,
                        modifier = Modifier.weight(1f),
                    )
                }

                if (v.verifyTips.isNotEmpty()) {
                    HorizontalDivider(color = border.copy(alpha = 0.5f), modifier = Modifier.padding(vertical = 4.dp))
                    Text("核实建议", fontSize = 13.sp, fontWeight = FontWeight.SemiBold, color = SilverEyeColors.InkSecondary)
                    v.verifyTips.forEach { tip ->
                        Text("• $tip", fontSize = if (isDeveloperMode) 13.sp else 15.sp, color = SilverEyeColors.InkPrimary)
                    }
                }
            }
        }

        // 2. 开发者模式专属深度遥测与多模态对照区
        if (isDeveloperMode) {
            DeveloperTelemetryCard(report.telemetry)
            M1M2M3ComparisonCard(report)
            OcrAsrTextDebugCard(report)
            if (report.vision != null && report.vision.frames.isNotEmpty()) {
                VisionFramesStrip(report)
            }
        }
    }
}

@Composable
private fun PartStatusBadge(
    title: String,
    available: Boolean,
    alert: Boolean,
    prob: Float?,
    showNumber: Boolean,
    modifier: Modifier = Modifier,
) {
    val bg = when {
        !available -> SilverEyeColors.SubtleSand
        alert -> SilverEyeColors.Crimson.copy(alpha = 0.14f)
        else -> SilverEyeColors.SurfaceIvory
    }
    val fg = when {
        !available -> SilverEyeColors.InkMuted
        alert -> SilverEyeColors.Crimson
        else -> SilverEyeColors.Sage
    }
    Column(
        modifier = modifier
            .clip(RoundedCornerShape(10.dp))
            .background(bg)
            .border(1.dp, fg.copy(alpha = 0.25f), RoundedCornerShape(10.dp))
            .padding(horizontal = 8.dp, vertical = 7.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        Text(title, fontSize = 12.sp, color = SilverEyeColors.InkSecondary, fontWeight = FontWeight.Medium, maxLines = 1)
        val statusText = when {
            !available -> "已跳过"
            showNumber && prob != null -> "${"%.1f".format(prob * 100f)}%"
            alert -> "疑似异常"
            else -> "正常"
        }
        Text(statusText, fontSize = 14.sp, color = fg, fontWeight = FontWeight.Bold, fontFamily = FontFamily.Monospace)
    }
}

@Composable
fun DeveloperTelemetryCard(t: PerfTelemetry) {
    EditorialCard {
        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                Text("开发者性能遥测 · 6 阶段端侧耗时", fontSize = 14.sp, fontWeight = FontWeight.SemiBold)
                Text("${t.totalMs} ms", fontFamily = FontFamily.Monospace, fontWeight = FontWeight.Bold, color = SilverEyeColors.TerracottaDeep)
            }
            Text(
                text = "${t.modelVersion} · ${t.activeTierName} · ${t.activeBackendLabel}",
                fontSize = 11.sp,
                fontFamily = FontFamily.Monospace,
                color = SilverEyeColors.InkMuted,
            )
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                MetricChip("PSS 内存", "${"%.0f".format(t.pssMemoryMb)} MB", Modifier.weight(1f))
                MetricChip("电池温度", "${"%.1f".format(t.batteryTempC)} °C", Modifier.weight(1f))
                MetricChip("QNN 驱动", if (t.qnnDriverDetected) "已检测到" else "CPU/NNAPI", Modifier.weight(1f))
            }
            HorizontalDivider(color = SilverEyeColors.BorderHairline)
            val stages = listOf(
                Triple("解码抽帧", t.decodeMs, SilverEyeColors.Slate),
                Triple("Vision 双视角", t.visionMs, SilverEyeColors.Terracotta),
                Triple("PP-OCRv4", t.ocrMs, SilverEyeColors.TerracottaDeep),
                Triple("Audio 抗压缩", t.audioMs, SilverEyeColors.Sage),
                Triple("Paraformer ASR", t.asrMs, Color(0xFF6B5B95)),
                Triple("Text+Fusion", t.textMs + t.fusionMs, SilverEyeColors.InkPrimary),
            )
            val denom = t.totalMs.coerceAtLeast(1L).toFloat()
            stages.forEach { (name, ms, col) ->
                Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.fillMaxWidth()) {
                    Text(name, fontSize = 12.sp, color = SilverEyeColors.InkSecondary, modifier = Modifier.width(100.dp))
                    Box(
                        modifier = Modifier
                            .weight(1f)
                            .height(8.dp)
                            .clip(RoundedCornerShape(999.dp))
                            .background(SilverEyeColors.SubtleSand),
                    ) {
                        val frac = (ms / denom).coerceIn(0f, 1f)
                        Box(
                            modifier = Modifier
                                .fillMaxWidth(frac)
                                .height(8.dp)
                                .clip(RoundedCornerShape(999.dp))
                                .background(col),
                        )
                    }
                    Spacer(Modifier.width(8.dp))
                    Text("${ms}ms", fontSize = 11.sp, fontFamily = FontFamily.Monospace, modifier = Modifier.width(52.dp))
                }
            }
        }
    }
}

@Composable
private fun MetricChip(label: String, value: String, modifier: Modifier = Modifier) {
    Column(
        modifier = modifier
            .clip(RoundedCornerShape(10.dp))
            .background(SilverEyeColors.CanvasWarm)
            .padding(horizontal = 8.dp, vertical = 6.dp),
    ) {
        Text(label, fontSize = 10.sp, color = SilverEyeColors.InkMuted)
        Text(value, fontSize = 13.sp, fontWeight = FontWeight.Bold, fontFamily = FontFamily.Monospace)
    }
}

@Composable
fun M1M2M3ComparisonCard(report: FullDetectionReport) {
    val v = report.verdict
    fun fmt(x: Float?) = x?.let { "${"%.1f".format(it * 100f)}%" } ?: "跳过"
    EditorialCard {
        Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
            Text("M1 简单平均 vs M2 分路 vs M3 质量门控（同屏对照）", fontSize = 14.sp, fontWeight = FontWeight.SemiBold)
            Text(
                "红线: 画 ${fmt(v.visionThreshold)} / 音 ${fmt(v.audioThreshold)}  |  观察线: 画 ${fmt(v.visionWatchThreshold)} / 音 ${fmt(v.audioWatchThreshold)}",
                fontSize = 11.sp,
                fontFamily = FontFamily.Monospace,
                color = SilverEyeColors.InkMuted,
            )
            HorizontalDivider(thickness = 1.5.dp, color = SilverEyeColors.InkPrimary)
            BooktabsRow("M1 · 简单平均", fmt(v.m1SimpleAvg), if (v.m1SimpleAvg == null) "--" else if (v.m1Alert) "触发" else "未触发")
            HorizontalDivider(color = SilverEyeColors.BorderHairline)
            BooktabsRow("M2 · 分路独立", "画 ${fmt(v.visionProbSingle)} / 音 ${fmt(v.audioProbSingle)}", if (v.m2SplitAlert) "触发" else "未触发")
            HorizontalDivider(color = SilverEyeColors.BorderHairline)
            BooktabsRow("M3 · 质量门控", "画 ${fmt(v.visionProbGated)} / 音 ${fmt(v.audioProbGated)}", if (v.m3GatedAlert) "触发" else "未触发")
            HorizontalDivider(thickness = 1.5.dp, color = SilverEyeColors.InkPrimary)
        }
    }
}

@Composable
private fun BooktabsRow(col1: String, col2: String, col3: String) {
    Row(modifier = Modifier.fillMaxWidth().padding(vertical = 4.dp), verticalAlignment = Alignment.CenterVertically) {
        Text(col1, fontSize = 12.sp, fontWeight = FontWeight.Medium, modifier = Modifier.weight(1.1f))
        Text(col2, fontSize = 12.sp, fontFamily = FontFamily.Monospace, modifier = Modifier.weight(1.4f))
        Text(
            col3,
            fontSize = 12.sp,
            fontWeight = FontWeight.Bold,
            color = if (col3 == "触发") SilverEyeColors.Crimson else SilverEyeColors.Sage,
        )
    }
}

@Composable
fun OcrAsrTextDebugCard(report: FullDetectionReport) {
    EditorialCard {
        Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                Text("OCR / ASR / 无障碍文本全链路（物理隔离）", fontSize = 14.sp, fontWeight = FontWeight.SemiBold)
                Text(report.text?.sceneName ?: "无文本", fontSize = 12.sp, color = SilverEyeColors.TerracottaDeep, fontWeight = FontWeight.SemiBold)
            }
            val ocrStr = report.ocr?.mergedText?.ifBlank { report.ocr.note ?: "无" } ?: "未执行"
            val asrStr = report.asr?.transcript?.ifBlank { report.asr.note ?: "无" } ?: "未执行"
            Text("PP-OCRv4 (${report.ocr?.boxCount ?: 0}框): $ocrStr", fontSize = 12.sp, color = SilverEyeColors.InkSecondary)
            Text("Paraformer ASR: $asrStr", fontSize = 12.sp, color = SilverEyeColors.InkSecondary)
            if (report.text != null) {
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
                Text(effLine, fontSize = 11.sp, fontFamily = FontFamily.Monospace, color = SilverEyeColors.TerracottaDeep)
            }
        }
    }
}

@Composable
private fun VisionFramesStrip(report: FullDetectionReport) {
    val frames = report.vision?.frames ?: return
    EditorialCard {
        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text(
                "逐帧视觉抽检明细（${if (report.vision.usedDualView) "已启用整图+中心高清双视角" else "单视角整图"}）",
                fontSize = 13.sp,
                fontWeight = FontWeight.SemiBold,
            )
            Row(
                modifier = Modifier.horizontalScroll(rememberScrollState()),
                horizontalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                frames.forEach { f ->
                    val isHi = f.probSingle >= report.verdict.visionThreshold
                    Column(
                        modifier = Modifier
                            .width(120.dp)
                            .clip(RoundedCornerShape(10.dp))
                            .border(
                                if (isHi) 2.dp else 1.dp,
                                if (isHi) SilverEyeColors.Crimson else SilverEyeColors.BorderHairline,
                                RoundedCornerShape(10.dp),
                            )
                            .background(SilverEyeColors.CanvasWarm),
                    ) {
                        f.thumbnail?.let { bmp ->
                            Image(
                                bitmap = bmp.asImageBitmap(),
                                contentDescription = "frame",
                                contentScale = ContentScale.Crop,
                                modifier = Modifier.fillMaxWidth().height(84.dp),
                            )
                        }
                        Column(modifier = Modifier.padding(6.dp)) {
                            Text(
                                "${"%.1f".format(f.timeSec)}s · ${"%.1f".format(f.probSingle * 100f)}%",
                                fontSize = 11.sp,
                                fontFamily = FontFamily.Monospace,
                                fontWeight = FontWeight.Bold,
                                color = if (isHi) SilverEyeColors.Crimson else SilverEyeColors.InkPrimary,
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
}

private data class Quad<A, B, C, D>(val first: A, val second: B, val third: C, val fourth: D)
