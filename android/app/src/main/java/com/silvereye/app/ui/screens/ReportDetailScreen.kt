package com.silvereye.app.ui.screens

import androidx.compose.animation.AnimatedVisibilityScope
import androidx.compose.animation.ExperimentalSharedTransitionApi
import androidx.compose.animation.SharedTransitionScope
import androidx.compose.animation.core.Animatable
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.silvereye.app.accessibility.JournalColors
import com.silvereye.app.accessibility.JournalHighlightedText
import com.silvereye.app.accessibility.JournalStickerBadge
import com.silvereye.app.accessibility.SensoryCompensationFormatter
import com.silvereye.app.model.FullDetectionReport
import com.silvereye.app.service.AudioFrameRiskStrip
import com.silvereye.app.ui.components.DeveloperTelemetryCard
import com.silvereye.app.ui.components.DeveloperWeightsAndProbsCard
import com.silvereye.app.ui.components.FlatSectionCard
import com.silvereye.app.ui.components.M1M2M3ComparisonCard
import com.silvereye.app.ui.components.OcrAsrTextDebugCard
import com.silvereye.app.ui.components.ReportPartTripletRow
import com.silvereye.app.ui.components.VisionFramesStrip
import com.silvereye.app.ui.components.verdictVisualOf
import com.silvereye.app.ui.motion.LiquidMotion
import com.silvereye.app.ui.motion.mistLayer
import com.silvereye.app.ui.theme.SilverEyeColors
import io.github.neoruaa.glasmio.icons.SfIcon
import kotlinx.coroutines.delay
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * 全链路检测报告二级详情页（白灰蓝纯平内容层 + 共享元素无缝承接 + 非共享区雾聚入场）：
 * - 共享元素：外框卡片、风险等级胶囊、首帧缩略图、结论主标题、画面/声音/文案三态芯片；
 * - 顶部返回胶囊与底部语音播报胶囊位于外层悬浮液态玻璃交互层，随侧滑可预测性返回实时雾散。
 */
@OptIn(ExperimentalSharedTransitionApi::class)
@Composable
fun ReportDetailScreen(
    report: FullDetectionReport,
    sharedKeyPrefix: String,
    isDeveloperMode: Boolean,
    contentPadding: PaddingValues,
    backProgress: Float,
    sharedTransitionScope: SharedTransitionScope,
    animatedVisibilityScope: AnimatedVisibilityScope,
) {
    val v = report.verdict
    val vis = verdictVisualOf(v.level)
    val sensory = SensoryCompensationFormatter.format(report)
    val key = "${sharedKeyPrefix}_${report.id}"
    val timeText = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.getDefault()).format(Date(report.timestampMs))

    // 详情补充区块采用光学雾聚渐入，并在侧滑预测性返回时随进度实时雾散
    val bodyMist = remember(report.id) { Animatable(0f) }
    LaunchedEffect(report.id) {
        delay(55L)
        bodyMist.animateTo(1f, LiquidMotion.mistSpring())
    }
    val effectiveBodyMist = (bodyMist.value * (1f - backProgress * 1.15f)).coerceIn(0f, 1f)

    with(sharedTransitionScope) {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .background(SilverEyeColors.Canvas)
                .verticalScroll(rememberScrollState())
                .padding(contentPadding)
                .padding(horizontal = 16.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp),
        ) {
            // 1. 共享元素主结论白灰蓝纯平卡片
            FlatSectionCard(
                modifier = Modifier.sharedBounds(
                    sharedContentState = rememberSharedContentState(key = "card_$key"),
                    animatedVisibilityScope = animatedVisibilityScope,
                    boundsTransform = LiquidMotion.SharedBoundsTransform,
                ),
                containerColor = SilverEyeColors.SurfacePure,
                borderColor = vis.accent.copy(alpha = 0.25f),
                paddingDp = 20.dp,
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
                            .padding(horizontal = 12.dp, vertical = 6.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(6.dp),
                    ) {
                        SfIcon(
                            systemName = vis.iconName,
                            contentDescription = null,
                            tint = vis.accent,
                            size = 14.dp,
                            weight = FontWeight.SemiBold,
                        )
                        Text(
                            text = if (isDeveloperMode) vis.badgeText else sensory.statusBadge,
                            color = vis.accent,
                            fontSize = 13.sp,
                            fontWeight = FontWeight.Bold,
                        )
                    }

                    Text(
                        text = report.sourceLabel,
                        fontSize = 12.sp,
                        color = SilverEyeColors.InkMuted,
                        maxLines = 1,
                    )
                }

                Spacer(Modifier.height(14.dp))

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
                            .fillMaxWidth()
                            .height(188.dp)
                            .clip(RoundedCornerShape(16.dp))
                            .border(0.8.dp, SilverEyeColors.Hairline, RoundedCornerShape(16.dp)),
                    )
                    Spacer(Modifier.height(14.dp))
                }

                if (!isDeveloperMode) {
                    JournalStickerBadge(
                        text = "✦ ${sensory.journalSticker}",
                        accentColor = vis.accent,
                        markerBg = if (sensory.isHighRisk) JournalColors.MarkerCoral.copy(alpha = 0.35f) else JournalColors.MarkerMint.copy(alpha = 0.38f),
                    )
                    Spacer(Modifier.height(10.dp))
                }

                Text(
                    text = if (isDeveloperMode) v.headline else sensory.mainTitle,
                    style = MaterialTheme.typography.headlineMedium.copy(
                        fontSize = if (isDeveloperMode) 22.sp else 24.sp,
                        lineHeight = if (isDeveloperMode) 29.sp else 32.sp,
                        color = SilverEyeColors.InkPrimary,
                    ),
                    modifier = Modifier.sharedBounds(
                        sharedContentState = rememberSharedContentState(key = "title_$key"),
                        animatedVisibilityScope = animatedVisibilityScope,
                        boundsTransform = LiquidMotion.SharedBoundsTransform,
                    ),
                )

                Spacer(Modifier.height(8.dp))

                Text(
                    text = if (isDeveloperMode) v.elderAdvice else sensory.calmGuidance,
                    style = MaterialTheme.typography.bodyLarge.copy(
                        fontSize = if (isDeveloperMode) 15.sp else 16.sp,
                        lineHeight = if (isDeveloperMode) 23.sp else 25.sp,
                        color = SilverEyeColors.InkSecondary,
                    ),
                )

                Spacer(Modifier.height(16.dp))

                ReportPartTripletRow(
                    report = report,
                    isDeveloperMode = isDeveloperMode,
                    modifier = Modifier.sharedBounds(
                        sharedContentState = rememberSharedContentState(key = "parts_$key"),
                        animatedVisibilityScope = animatedVisibilityScope,
                        boundsTransform = LiquidMotion.SharedBoundsTransform,
                    ),
                )

                Spacer(Modifier.height(12.dp))
                Text(
                    text = "检测时间：$timeText · 离线本地完成",
                    fontSize = 11.sp,
                    fontFamily = FontFamily.Monospace,
                    color = SilverEyeColors.InkMuted,
                )
            }

            // 2. 非共享细节区块（核实建议 + 后期提示 + 开发者遥测），统一雾聚入场、侧滑雾散
            Column(
                modifier = Modifier.mistLayer(
                    visibility = effectiveBodyMist,
                    maxBlurDp = 12.dp,
                    minScale = 0.96f,
                    translationYDp = 14.dp,
                ),
                verticalArrangement = Arrangement.spacedBy(14.dp),
            ) {
                if (v.verifyTips.isNotEmpty()) {
                    FlatSectionCard {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                        ) {
                            Box(
                                modifier = Modifier
                                    .size(28.dp)
                                    .clip(CircleShape)
                                    .background(SilverEyeColors.TechBlueSoft),
                                contentAlignment = Alignment.Center,
                            ) {
                                SfIcon(
                                    systemName = "checkmark.circle.fill",
                                    contentDescription = null,
                                    tint = SilverEyeColors.TechBlue,
                                    size = 15.dp,
                                    weight = FontWeight.SemiBold,
                                )
                            }
                            Text(
                                text = "核实与防骗建议",
                                fontSize = 16.sp,
                                fontWeight = FontWeight.Bold,
                                color = SilverEyeColors.InkPrimary,
                            )
                        }
                        Spacer(Modifier.height(12.dp))
                        v.verifyTips.forEachIndexed { idx, tip ->
                            if (idx > 0) {
                                HorizontalDivider(
                                    color = SilverEyeColors.Hairline,
                                    modifier = Modifier.padding(vertical = 8.dp),
                                )
                            }
                            Row(
                                horizontalArrangement = Arrangement.spacedBy(10.dp),
                                verticalAlignment = Alignment.Top,
                            ) {
                                Text(
                                    text = "${idx + 1}",
                                    fontSize = 12.sp,
                                    fontWeight = FontWeight.Bold,
                                    color = SilverEyeColors.TechBlue,
                                    modifier = Modifier
                                        .clip(CircleShape)
                                        .background(SilverEyeColors.TechBlueSoft)
                                        .padding(horizontal = 7.dp, vertical = 2.dp),
                                )
                                Text(
                                    text = tip,
                                    fontSize = if (isDeveloperMode) 14.sp else 16.sp,
                                    lineHeight = if (isDeveloperMode) 21.sp else 24.sp,
                                    color = SilverEyeColors.InkPrimary,
                                    modifier = Modifier.weight(1f),
                                )
                            }
                        }
                    }
                }

                val asrText = v.rollingSubtitle.ifBlank { report.asr?.transcript.orEmpty() }
                val ocrText = report.ocr?.mergedText.orEmpty()
                if (asrText.isNotBlank() || ocrText.isNotBlank()) {
                    FlatSectionCard(
                        containerColor = JournalColors.PaperBg,
                        borderColor = JournalColors.PaperBorder,
                    ) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Text(
                                text = "✦ 听觉实况转写与画面字幕对照",
                                fontSize = 15.sp,
                                fontWeight = FontWeight.Bold,
                                color = SilverEyeColors.InkPrimary,
                            )
                            if (sensory.highlightedWords.isNotEmpty()) {
                                Text(
                                    text = "荧光圈出 ${sensory.highlightedWords.size} 词",
                                    fontSize = 11.5.sp,
                                    fontWeight = FontWeight.Bold,
                                    color = SilverEyeColors.AlertRed,
                                )
                            }
                        }
                        if (asrText.isNotBlank()) {
                            Spacer(Modifier.height(10.dp))
                            Text("口播转写（离线 ASR）：", fontSize = 12.sp, fontWeight = FontWeight.SemiBold, color = SilverEyeColors.TechBlueDeep)
                            Spacer(Modifier.height(4.dp))
                            JournalHighlightedText(
                                text = asrText,
                                keywords = sensory.highlightedWords,
                                fontSize = 14.5.sp,
                                lineHeight = 22.sp,
                            )
                        }
                        if (ocrText.isNotBlank()) {
                            Spacer(Modifier.height(10.dp))
                            Text("画面文字（离线 OCR）：", fontSize = 12.sp, fontWeight = FontWeight.SemiBold, color = SilverEyeColors.InkSecondary)
                            Spacer(Modifier.height(4.dp))
                            JournalHighlightedText(
                                text = ocrText,
                                keywords = sensory.highlightedWords,
                                fontSize = 14.sp,
                                lineHeight = 21.sp,
                                markerColor = JournalColors.MarkerYellow,
                            )
                        }
                    }
                }

                val notes = listOfNotNull(v.visionEffectNote, v.audioEffectNote)
                if (notes.isNotEmpty()) {
                    FlatSectionCard(containerColor = SilverEyeColors.SurfacePure) {
                        Text("音画加工与后期线索", fontSize = 15.sp, fontWeight = FontWeight.SemiBold, color = SilverEyeColors.InkPrimary)
                        Spacer(Modifier.height(8.dp))
                        notes.forEach { n ->
                            Text("• $n", fontSize = 14.sp, color = SilverEyeColors.InkSecondary)
                        }
                    }
                }

                // v3.5.1 声学 24 槽（125ms）局部热力图 + v3.6 视频跨帧时序复核披露卡
                val repAudioMap = report.audio?.frameRiskMap ?: v.audioFrameRiskMap
                val repVtProb = report.vision?.temporalProb ?: v.temporalProb
                val repVtFrames = report.vision?.temporalFrameCount ?: v.temporalFrameCount
                if ((repAudioMap != null && repAudioMap.size >= 8) || (repVtProb != null && repVtFrames >= 4)) {
                    FlatSectionCard(containerColor = SilverEyeColors.SurfacePure) {
                        Text(
                            text = "v3.6 局部与跨帧时序证据",
                            fontSize = 15.sp,
                            fontWeight = FontWeight.Bold,
                            color = SilverEyeColors.InkPrimary,
                        )
                        if (repAudioMap != null && repAudioMap.size >= 8) {
                            Spacer(Modifier.height(10.dp))
                            AudioFrameRiskStrip(
                                frameRiskMap = repAudioMap,
                                alertTh = v.audioThreshold,
                                watchTh = v.audioWatchThreshold,
                                localPeak = report.audio?.localPeakProb ?: 0f,
                                darkTheme = false,
                            )
                        }
                        if (repVtProb != null && repVtFrames >= 4) {
                            Spacer(Modifier.height(10.dp))
                            val vtPct = (repVtProb * 100f).toInt().coerceIn(0, 99)
                            val vtTag = when {
                                v.temporalAlert -> "高危跨帧运动伪影（Sora/可灵类）"
                                v.temporalWatch -> "轻度跨帧纹理闪烁/漂移"
                                else -> "跨帧运动连贯，未见文生视频伪影"
                            }
                            Text(
                                text = "Motion-Decoupled Temporal-Diff（$repVtFrames 帧）：$vtPct% · $vtTag",
                                fontSize = 13.sp,
                                fontWeight = FontWeight.SemiBold,
                                color = if (v.temporalAlert) SilverEyeColors.AlertRed else if (v.temporalWatch) SilverEyeColors.WarnAmber else SilverEyeColors.SafeGreen,
                            )
                        }
                    }
                }

                if (isDeveloperMode) {
                    DeveloperWeightsAndProbsCard(report)
                    DeveloperTelemetryCard(report.telemetry)
                    M1M2M3ComparisonCard(report)
                    OcrAsrTextDebugCard(report)
                    if (report.vision != null && report.vision.frames.isNotEmpty()) {
                        VisionFramesStrip(report)
                    }
                }
            }

            Spacer(Modifier.height(24.dp))
        }
    }
}
