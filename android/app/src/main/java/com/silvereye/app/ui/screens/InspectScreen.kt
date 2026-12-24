package com.silvereye.app.ui.screens

import androidx.compose.animation.AnimatedVisibilityScope
import androidx.compose.animation.ExperimentalSharedTransitionApi
import androidx.compose.animation.SharedTransitionScope
import androidx.compose.foundation.ScrollState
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
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.silvereye.app.model.FullDetectionReport
import com.silvereye.app.ui.components.CompactReportCard
import com.silvereye.app.ui.components.FlatSectionCard
import com.silvereye.app.ui.components.SectionHeader
import com.silvereye.app.ui.motion.MistVisibility
import com.silvereye.app.ui.motion.springPress
import com.silvereye.app.ui.theme.SilverEyeColors
import io.github.neoruaa.glasmio.icons.SfIcon

/**
 * 本地文件全链路精检台（纯平白灰蓝内容层）：
 * - 媒体选择、话术输入、分析进度与历次历史报告均以克制平铺排版呈现；
 * - 点击当前或历史检测卡，通过共享元素平滑展开《检测报告详情页》，支持可预测性返回。
 */
@OptIn(ExperimentalSharedTransitionApi::class)
@Composable
fun InspectScreen(
    isDeveloperMode: Boolean,
    isAnalyzing: Boolean,
    statusMessage: String,
    report: FullDetectionReport?,
    history: List<FullDetectionReport>,
    scrollState: ScrollState,
    contentPadding: PaddingValues,
    sharedTransitionScope: SharedTransitionScope,
    animatedVisibilityScope: AnimatedVisibilityScope,
    onPickVideo: (String) -> Unit,
    onPickImage: (String) -> Unit,
    onPickAudio: (String) -> Unit,
    onAnalyzeTextOnly: (String) -> Unit,
    onOpenReportDetail: (FullDetectionReport, String) -> Unit,
) {
    var manualText by remember { mutableStateOf("") }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(SilverEyeColors.Canvas)
            .verticalScroll(scrollState)
            .padding(contentPadding)
            .padding(horizontal = 16.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp),
    ) {
        // 1. 媒体与话术输入平铺工作台
        FlatSectionCard(paddingDp = 18.dp) {
            Text(
                text = "选择本地媒体离线精检",
                fontSize = 18.sp,
                fontWeight = FontWeight.Bold,
                color = SilverEyeColors.InkPrimary,
            )
            Spacer(Modifier.height(4.dp))
            Text(
                text = "离线并行执行画面双视角、PP-OCRv4、抗压缩声学与 Paraformer 中文转写",
                fontSize = 12.sp,
                color = SilverEyeColors.InkSecondary,
            )

            Spacer(Modifier.height(14.dp))

            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                MediaActionTile(
                    iconName = "video.fill",
                    title = "选短视频",
                    sub = "音画 + 字幕全链路",
                    accentBg = SilverEyeColors.TechBlue,
                    contentColor = Color.White,
                    subColor = Color.White.copy(alpha = 0.82f),
                    enabled = !isAnalyzing,
                    onClick = { onPickVideo(manualText) },
                    modifier = Modifier.weight(1f),
                )
                MediaActionTile(
                    iconName = "photo.fill",
                    title = "选图片/截图",
                    sub = "双视角 + OCR 文字",
                    accentBg = SilverEyeColors.TechBlueSoft,
                    contentColor = SilverEyeColors.TechBlueDeep,
                    subColor = SilverEyeColors.TechBlue.copy(alpha = 0.80f),
                    enabled = !isAnalyzing,
                    onClick = { onPickImage(manualText) },
                    modifier = Modifier.weight(1f),
                )
            }

            Spacer(Modifier.height(10.dp))

            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                MediaActionTile(
                    iconName = "waveform",
                    title = "选音频文件",
                    sub = "VAD + 声学 + 转写",
                    accentBg = SilverEyeColors.Canvas,
                    contentColor = SilverEyeColors.InkPrimary,
                    subColor = SilverEyeColors.InkMuted,
                    enabled = !isAnalyzing,
                    onClick = { onPickAudio(manualText) },
                    modifier = Modifier.weight(1f),
                )
                MediaActionTile(
                    iconName = "text.quote",
                    title = "仅查话术风险",
                    sub = "物理隔离文本分支",
                    accentBg = SilverEyeColors.Canvas,
                    contentColor = if (manualText.isNotBlank()) SilverEyeColors.TechBlue else SilverEyeColors.InkMuted,
                    subColor = SilverEyeColors.InkMuted,
                    enabled = !isAnalyzing && manualText.isNotBlank(),
                    onClick = { if (manualText.isNotBlank()) onAnalyzeTextOnly(manualText) },
                    modifier = Modifier.weight(1f),
                )
            }

            Spacer(Modifier.height(14.dp))

            OutlinedTextField(
                value = manualText,
                onValueChange = { manualText = it },
                modifier = Modifier.fillMaxWidth(),
                minLines = 2,
                maxLines = 4,
                shape = RoundedCornerShape(14.dp),
                colors = OutlinedTextFieldDefaults.colors(
                    focusedBorderColor = SilverEyeColors.TechBlue,
                    unfocusedBorderColor = SilverEyeColors.Hairline,
                    focusedContainerColor = SilverEyeColors.Canvas,
                    unfocusedContainerColor = SilverEyeColors.Canvas,
                    cursorColor = SilverEyeColors.TechBlue,
                ),
                placeholder = {
                    Text(
                        text = "可选：粘贴视频标题或可疑推销话术（例如：三天根治、限时免费领…）",
                        fontSize = 13.sp,
                        color = SilverEyeColors.InkMuted,
                    )
                },
            )
        }

        // 2. 分析中多阶段光学雾聚进度卡
        MistVisibility(visible = isAnalyzing, maxBlurDp = 12.dp) {
            FlatSectionCard(
                containerColor = SilverEyeColors.SurfacePure,
                borderColor = SilverEyeColors.TechBlue.copy(alpha = 0.35f),
                paddingDp = 16.dp,
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    Box(
                        modifier = Modifier
                            .size(32.dp)
                            .clip(CircleShape)
                            .background(SilverEyeColors.TechBlueSoft),
                        contentAlignment = Alignment.Center,
                    ) {
                        SfIcon(
                            systemName = "sparkle.magnifyingglass",
                            contentDescription = null,
                            tint = SilverEyeColors.TechBlue,
                            size = 16.dp,
                            weight = FontWeight.SemiBold,
                        )
                    }
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = "端侧多模态推理中",
                            fontSize = 15.sp,
                            fontWeight = FontWeight.SemiBold,
                            color = SilverEyeColors.InkPrimary,
                        )
                        Text(
                            text = statusMessage.ifBlank { "正在本地 ONNX 引擎全链路分析…" },
                            fontSize = 12.sp,
                            color = SilverEyeColors.InkSecondary,
                        )
                    }
                }
                Spacer(Modifier.height(12.dp))
                LinearProgressIndicator(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(5.dp)
                        .clip(CircleShape),
                    color = SilverEyeColors.TechBlue,
                    trackColor = SilverEyeColors.TechBlueSoft,
                )
            }
        }

        // 3. 当前精检最新结论卡（点击共享元素展开全量溯源详情）
        if (report != null) {
            SectionHeader(title = "本次检测结论", trailing = "点卡片看完整报告")
            CompactReportCard(
                report = report,
                sharedKeyPrefix = "inspect_latest",
                isDeveloperMode = isDeveloperMode,
                sharedTransitionScope = sharedTransitionScope,
                animatedVisibilityScope = animatedVisibilityScope,
                onClick = { onOpenReportDetail(report, "inspect_latest") },
            )
        }

        // 4. 历次检测历史列表（全部支持共享元素展开与可预测性返回）
        val pastItems = history.filterNot { it.id == report?.id }
        if (pastItems.isNotEmpty()) {
            SectionHeader(title = "历史精检记录", trailing = "${pastItems.size} 条")
            pastItems.forEach { item ->
                CompactReportCard(
                    report = item,
                    sharedKeyPrefix = "inspect_hist",
                    isDeveloperMode = isDeveloperMode,
                    sharedTransitionScope = sharedTransitionScope,
                    animatedVisibilityScope = animatedVisibilityScope,
                    onClick = { onOpenReportDetail(item, "inspect_hist") },
                )
            }
        }

        Spacer(Modifier.height(12.dp))
    }
}

@Composable
private fun MediaActionTile(
    iconName: String,
    title: String,
    sub: String,
    accentBg: Color,
    contentColor: Color,
    subColor: Color,
    enabled: Boolean,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    Column(
        modifier = modifier
            .clip(RoundedCornerShape(16.dp))
            .background(if (enabled) accentBg else accentBg.copy(alpha = 0.55f))
            .border(
                width = 0.8.dp,
                color = if (accentBg == SilverEyeColors.Canvas) SilverEyeColors.Hairline else Color.Transparent,
                shape = RoundedCornerShape(16.dp),
            )
            .springPress(enabled = enabled, pressedScale = 0.96f, onClick = onClick)
            .padding(horizontal = 14.dp, vertical = 13.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        SfIcon(
            systemName = iconName,
            contentDescription = title,
            tint = contentColor,
            size = 18.dp,
            weight = FontWeight.SemiBold,
        )
        Spacer(Modifier.height(2.dp))
        Text(title, fontSize = 15.sp, fontWeight = FontWeight.Bold, color = contentColor, maxLines = 1)
        Text(sub, fontSize = 11.sp, color = subColor, maxLines = 1)
    }
}
