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
import androidx.compose.foundation.shape.CircleShape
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
 * 性能与适老配置页（纯平白灰蓝分组排版 + Glasmio 原生弹簧开关 + 开发者区雾聚展开）。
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
        // 1. 端侧性能档位平铺分组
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

        // 2. 适老化提醒与音频策略（接入 Glasmio 原生弹簧开关）
        SectionHeader(title = "适老化提醒与音频策略")
        FlatSectionCard(paddingDp = 16.dp) {
            GlasmioSettingToggleRow(
                title = "高危结果自动语音播报",
                desc = "检出高度疑似 AI 合成时，用中文语音清晰提醒长辈",
                checked = settings.ttsAutoReadHighRisk,
                onCheckedChange = onToggleTts,
            )
            HorizontalDivider(color = SilverEyeColors.Hairline, modifier = Modifier.padding(vertical = 12.dp))
            GlasmioSettingToggleRow(
                title = "每条视频只主动提醒一次",
                desc = "避免连续弹窗打扰，划到下一条视频自动清除旧结果",
                checked = settings.alertOncePerVideo,
                onCheckedChange = onToggleAlertOnce,
            )
            HorizontalDivider(color = SilverEyeColors.Hairline, modifier = Modifier.padding(vertical = 12.dp))
            GlasmioSettingToggleRow(
                title = "跨应用内录受限时启用麦克风拾音",
                desc = "当个别 App 禁止系统内录音频时，自动通过扬声器外录人声鉴伪",
                checked = settings.preferMicFallbackWhenCaptureMuted,
                onCheckedChange = onToggleMicFallback,
            )
        }

        // 3. 开发者模式专属区（切模式时以光学雾聚/雾散平滑进退场）
        MistVisibility(visible = isDeveloperMode, maxBlurDp = 14.dp) {
            Column(verticalArrangement = Arrangement.spacedBy(14.dp)) {
                SectionHeader(title = "开发者 · ONNX 执行后端")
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
                        text = "• SilverEye-Base 鉴伪底座（4 ONNX 子图，INT8 ~11.5 MB）\n" +
                            "• 屏幕文字 OCR：PP-OCRv4 Mobile ONNX（14.9 MB）\n" +
                            "• 中文语音 ASR：Paraformer-zh-small INT8 ONNX（78.0 MB）",
                        fontSize = 12.sp,
                        lineHeight = 19.sp,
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
                                text = "导出实验基准 JSON（已录 $historyCount 条）",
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
