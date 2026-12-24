package com.silvereye.app.ui.screens

import android.os.Build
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
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.silvereye.app.accessibility.HapticSemantic
import com.silvereye.app.accessibility.JournalColors
import com.silvereye.app.config.ExecutionBackend
import com.silvereye.app.config.PerformanceTier
import com.silvereye.app.config.SettingsState
import com.silvereye.app.ui.components.FlatSectionCard
import com.silvereye.app.ui.components.SectionHeader
import com.silvereye.app.ui.motion.MistVisibility
import com.silvereye.app.ui.motion.springPress
import com.silvereye.app.ui.theme.SilverEyeColors
import io.github.neoruaa.glasmio.icons.SfIcon
import io.github.neoruaa.glasmio.ui.GlasmioSwitch

/**
 * 静鉴（SilentLens）配置页：
 * - 无声视觉辅助 & 50%–100% 无级震动引擎（含 4 档语义互动试震台）；
 * - 端侧性能档位与研发模式全量 ONNX 资产、执行后端与基准导出。
 */
@Composable
fun SettingsScreen(
    settings: SettingsState,
    isDeveloperMode: Boolean,
    historyCount: Int,
    scrollState: ScrollState,
    contentPadding: PaddingValues,
    onSelectTier: (PerformanceTier) -> Unit,
    onSelectBackend: (ExecutionBackend) -> Unit,
    onToggleHaptic: (Boolean) -> Unit,
    onToggleHapticRepeat: (Boolean) -> Unit,
    onToggleJournalHighlight: (Boolean) -> Unit,
    onToggleAlwaysSubtitles: (Boolean) -> Unit,
    onPreviewHaptic: (HapticSemantic, Float) -> Unit,
    onToggleTts: (Boolean) -> Unit,
    onToggleAlertOnce: (Boolean) -> Unit,
    onToggleMicFallback: (Boolean) -> Unit,
    onExportBenchmark: () -> Unit,
) {
    val socLabel = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) Build.SOC_MODEL else Build.HARDWARE

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(SilverEyeColors.Canvas)
            .verticalScroll(scrollState)
            .padding(contentPadding)
            .padding(horizontal = 16.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp),
    ) {
        // 1. 静鉴核心：无声视觉辅助与 50%–100% 无级语义震动
        SectionHeader(title = "静鉴 · 听障与无声视觉辅助")
        FlatSectionCard(paddingDp = 16.dp) {
            GlasmioSettingToggleRow(
                title = "50%–100% 无级语义震动反馈",
                desc = "AI 率低于 50% 静默，50%→100% 振幅无级拉升；配音假/画面假/话术高危各有固定节奏",
                checked = settings.hapticAlertEnabled,
                onCheckedChange = onToggleHaptic,
            )
            HorizontalDivider(color = SilverEyeColors.Hairline, modifier = Modifier.padding(vertical = 12.dp))
            GlasmioSettingToggleRow(
                title = "高危二段重提醒",
                desc = "高危时强震约 2 秒后停顿一下，若未划走或未点击确认则再提醒一次（点胶囊即刻止震）",
                checked = settings.hapticHighRiskRepeat,
                onCheckedChange = onToggleHapticRepeat,
            )
            HorizontalDivider(color = SilverEyeColors.Hairline, modifier = Modifier.padding(vertical = 12.dp))
            GlasmioSettingToggleRow(
                title = "画面异常手帐荧光高亮",
                desc = "仅在画面疑似 AI 生成/换脸时温和亮框提醒；仅配音异常时保持屏幕洁净不画框",
                checked = settings.journalVisualHighlight,
                onCheckedChange = onToggleJournalHighlight,
            )
            HorizontalDivider(color = SilverEyeColors.Hairline, modifier = Modifier.padding(vertical = 12.dp))
            GlasmioSettingToggleRow(
                title = "常开离线滚动字幕与高危词圈画",
                desc = "只要 Silero VAD 检测到人声即离线转写并滚动展示，用荧光笔自动圈出诈骗关键词",
                checked = settings.alwaysOnSubtitles,
                onCheckedChange = onToggleAlwaysSubtitles,
            )

            Spacer(Modifier.height(14.dp))
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(14.dp))
                    .background(JournalColors.PaperBg)
                    .border(0.8.dp, JournalColors.PaperBorder, RoundedCornerShape(14.dp))
                    .padding(12.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Text(
                    text = "✦ 手心震感预览（点击亲手体验 50%→100% 无级语义节奏）",
                    fontSize = 12.sp,
                    fontWeight = FontWeight.Bold,
                    color = SilverEyeColors.InkPrimary,
                )
                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    HapticPreviewChip(
                        title = "62% 轻提示",
                        sub = "轻柔指尖",
                        accent = SilverEyeColors.WarnAmber,
                        onClick = { onPreviewHaptic(HapticSemantic.AUDIO_ONLY_AI, 0.62f) },
                        modifier = Modifier.weight(1f),
                    )
                    HapticPreviewChip(
                        title = "86% 假配音",
                        sub = "声波起伏",
                        accent = SilverEyeColors.AlertRed,
                        onClick = { onPreviewHaptic(HapticSemantic.AUDIO_ONLY_AI, 0.86f) },
                        modifier = Modifier.weight(1f),
                    )
                }
                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    HapticPreviewChip(
                        title = "84% 假画面",
                        sub = "快门三连",
                        accent = SilverEyeColors.AlertRed,
                        onClick = { onPreviewHaptic(HapticSemantic.VISION_ONLY_AI, 0.84f) },
                        modifier = Modifier.weight(1f),
                    )
                    HapticPreviewChip(
                        title = "98% 双高危",
                        sub = "交错重锤",
                        accent = Color(0xFF9F1239),
                        onClick = { onPreviewHaptic(HapticSemantic.BOTH_AV_AI, 0.98f) },
                        modifier = Modifier.weight(1f),
                    )
                }
                HapticPreviewChip(
                    title = "话术高危 · 沉稳敲门（双敲提醒）",
                    sub = "区分于 AI 伪造，提醒核对字幕荧光高亮词",
                    accent = SilverEyeColors.TechBlueDeep,
                    onClick = { onPreviewHaptic(HapticSemantic.TEXT_RISK, 0.88f) },
                    modifier = Modifier.fillMaxWidth(),
                )
            }
        }

        // 2. 端侧性能档位平铺分组
        SectionHeader(
            title = "端侧性能档位",
            trailing = "${Build.MODEL} · $socLabel",
        )
        FlatSectionCard(paddingDp = 14.dp) {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                PerformanceTier.entries.forEach { tier ->
                    val selected = settings.selectedTier == tier
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(15.dp))
                            .background(if (selected) SilverEyeColors.TechBlueSoft else SilverEyeColors.Canvas)
                            .border(
                                width = if (selected) 1.4.dp else 0.8.dp,
                                color = if (selected) SilverEyeColors.TechBlue else SilverEyeColors.Hairline,
                                shape = RoundedCornerShape(15.dp),
                            )
                            .springPress(pressedScale = 0.975f, onClick = { onSelectTier(tier) })
                            .padding(horizontal = 14.dp, vertical = 12.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(10.dp),
                    ) {
                        Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(3.dp)) {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.SpaceBetween,
                                verticalAlignment = Alignment.CenterVertically,
                            ) {
                                Text(
                                    text = tier.displayName,
                                    fontSize = 15.sp,
                                    fontWeight = FontWeight.Bold,
                                    color = if (selected) SilverEyeColors.TechBlueDeep else SilverEyeColors.InkPrimary,
                                )
                                Text(
                                    text = "${tier.badge} · 首判 ${tier.targetFirstAlertSec}",
                                    fontSize = 11.sp,
                                    fontFamily = FontFamily.Monospace,
                                    color = if (selected) SilverEyeColors.TechBlue else SilverEyeColors.InkMuted,
                                )
                            }
                            Text("适配：${tier.targetDevices}", fontSize = 12.sp, color = SilverEyeColors.InkSecondary)
                            Text(tier.description, fontSize = 12.sp, color = SilverEyeColors.InkMuted)
                        }
                        if (selected) {
                            SfIcon(
                                systemName = "checkmark.circle.fill",
                                contentDescription = "已选中",
                                tint = SilverEyeColors.TechBlue,
                                size = 18.dp,
                                weight = FontWeight.SemiBold,
                            )
                        }
                    }
                }
            }
        }

        // 3. 播报与音频采集兼容策略
        SectionHeader(title = "语音播报与采音策略")
        FlatSectionCard(paddingDp = 16.dp) {
            GlasmioSettingToggleRow(
                title = "高危自动语音外放朗读（默认关闭）",
                desc = "无声与听障场景建议保持关闭，需要时可在卡片点击小喇叭手动朗读",
                checked = settings.ttsAutoReadHighRisk,
                onCheckedChange = onToggleTts,
            )
            HorizontalDivider(color = SilverEyeColors.Hairline, modifier = Modifier.padding(vertical = 12.dp))
            GlasmioSettingToggleRow(
                title = "每条视频仅主动震动/提醒一次",
                desc = "避免反复打扰，划到下一条视频即刻止震并清除旧结果",
                checked = settings.alertOncePerVideo,
                onCheckedChange = onToggleAlertOnce,
            )
            HorizontalDivider(color = SilverEyeColors.Hairline, modifier = Modifier.padding(vertical = 12.dp))
            GlasmioSettingToggleRow(
                title = "跨应用内录受限时尝试麦克风兜底",
                desc = "外放观看且个别 App 禁止内录时自动拾音；手机静音时自动诚实提示受限",
                checked = settings.preferMicFallbackWhenCaptureMuted,
                onCheckedChange = onToggleMicFallback,
            )
        }

        // 4. 研发模式专属区（切模式时以光学雾聚/雾散平滑进退场）
        MistVisibility(visible = isDeveloperMode, maxBlurDp = 14.dp) {
            Column(verticalArrangement = Arrangement.spacedBy(14.dp)) {
                SectionHeader(title = "研发 · ONNX 执行后端")
                FlatSectionCard(paddingDp = 14.dp) {
                    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        ExecutionBackend.entries.forEach { bk ->
                            val selected = settings.backend == bk
                            Row(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .clip(RoundedCornerShape(14.dp))
                                    .background(if (selected) SilverEyeColors.TechBlueSoft else SilverEyeColors.Canvas)
                                    .border(
                                        if (selected) 1.4.dp else 0.8.dp,
                                        if (selected) SilverEyeColors.TechBlue else SilverEyeColors.Hairline,
                                        RoundedCornerShape(14.dp),
                                    )
                                    .springPress(pressedScale = 0.975f, onClick = { onSelectBackend(bk) })
                                    .padding(12.dp),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(10.dp),
                            ) {
                                Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                                    Text(
                                        text = bk.label,
                                        fontSize = 14.sp,
                                        fontWeight = FontWeight.Bold,
                                        color = if (selected) SilverEyeColors.TechBlueDeep else SilverEyeColors.InkPrimary,
                                    )
                                    Text(bk.desc, fontSize = 12.sp, color = SilverEyeColors.InkSecondary)
                                }
                                if (selected) {
                                    SfIcon(
                                        systemName = "checkmark.circle.fill",
                                        contentDescription = "已启用",
                                        tint = SilverEyeColors.TechBlue,
                                        size = 18.dp,
                                        weight = FontWeight.SemiBold,
                                    )
                                }
                            }
                        }
                    }
                }

                SectionHeader(title = "离线模型资产与基准日志")
                FlatSectionCard(paddingDp = 16.dp) {
                    Text(
                        text = "• 视觉鉴伪：v3.2-mid DINOv2-Small FP16 + NPRLite（41.8 MB）\n" +
                            "• 声学鉴伪：v3.1-mid WavLM-6L MM8 + SpecAux（76.6 MB）\n" +
                            "• 人声门控：Silero VAD v5 LSTM（2.14 MB，零 ConvInteger）\n" +
                            "• 文本风控：v3.1 MiniRBT-h256 INT8（26.0 MB，物理隔离）\n" +
                            "• 辅助引擎：PP-OCRv4（14.9 MB）+ Paraformer-zh INT8（78.0 MB）",
                        fontSize = 11.5.sp,
                        lineHeight = 18.5.sp,
                        fontFamily = FontFamily.Monospace,
                        color = SilverEyeColors.InkSecondary,
                    )
                    Spacer(Modifier.height(14.dp))
                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(48.dp)
                            .clip(RoundedCornerShape(14.dp))
                            .background(if (historyCount > 0) SilverEyeColors.TechBlue else SilverEyeColors.SurfaceMuted)
                            .springPress(enabled = historyCount > 0, onClick = onExportBenchmark),
                        contentAlignment = Alignment.Center,
                    ) {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(7.dp),
                        ) {
                            SfIcon(
                                systemName = "square.and.arrow.up",
                                contentDescription = null,
                                tint = if (historyCount > 0) Color.White else SilverEyeColors.InkMuted,
                                size = 15.dp,
                                weight = FontWeight.SemiBold,
                            )
                            Text(
                                text = "导出静鉴实验基准 JSON（已录 $historyCount 条）",
                                fontSize = 14.sp,
                                fontWeight = FontWeight.SemiBold,
                                color = if (historyCount > 0) Color.White else SilverEyeColors.InkMuted,
                            )
                        }
                    }
                }
            }
        }

        Spacer(Modifier.height(12.dp))
    }
}

@Composable
private fun HapticPreviewChip(
    title: String,
    sub: String,
    accent: Color,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    Column(
        modifier = modifier
            .clip(RoundedCornerShape(12.dp))
            .background(Color.White)
            .border(0.9.dp, accent.copy(alpha = 0.28f), RoundedCornerShape(12.dp))
            .springPress(pressedScale = 0.96f, withHaptic = false, onClick = onClick)
            .padding(horizontal = 10.dp, vertical = 8.dp),
        verticalArrangement = Arrangement.spacedBy(2.dp),
    ) {
        Text(title, fontSize = 12.5.sp, fontWeight = FontWeight.Bold, color = accent)
        Text(sub, fontSize = 10.5.sp, color = SilverEyeColors.InkSecondary)
    }
}

@Composable
private fun GlasmioSettingToggleRow(
    title: String,
    desc: String,
    checked: Boolean,
    onCheckedChange: (Boolean) -> Unit,
) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
            Text(title, fontSize = 15.sp, fontWeight = FontWeight.SemiBold, color = SilverEyeColors.InkPrimary)
            Text(desc, fontSize = 12.sp, lineHeight = 18.sp, color = SilverEyeColors.InkSecondary)
        }
        GlasmioSwitch(
            checked = checked,
            onCheckedChange = onCheckedChange,
            onTintColor = SilverEyeColors.TechBlue,
        )
    }
}
