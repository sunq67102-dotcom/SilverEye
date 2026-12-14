package com.silvereye.app.ui.screens

import android.os.Build
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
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
import com.silvereye.app.ui.components.EditorialCard
import com.silvereye.app.ui.theme.SilverEyeColors

@Composable
fun SettingsScreen(
    settings: SettingsState,
    isDeveloperMode: Boolean,
    historyCount: Int,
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
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 16.dp, vertical = 12.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp),
    ) {
        Text("性能等级与适老配置", style = MaterialTheme.typography.titleLarge)

        // 四档性能等级区分配置卡片
        EditorialCard {
            Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Text("端侧性能等级配置（按机型分级控温提速）", fontSize = 15.sp, fontWeight = FontWeight.SemiBold)
                Text(
                    "本机芯片：${Build.MODEL} / $socLabel · 当前生效：${settings.effectiveTier.displayName}",
                    fontSize = 12.sp,
                    fontFamily = FontFamily.Monospace,
                    color = SilverEyeColors.InkMuted,
                )
                PerformanceTier.entries.forEach { tier ->
                    val selected = settings.selectedTier == tier
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(12.dp))
                            .background(if (selected) SilverEyeColors.TerracottaSoft else SilverEyeColors.CanvasWarm)
                            .border(
                                width = if (selected) 1.5.dp else 1.dp,
                                color = if (selected) SilverEyeColors.Terracotta else SilverEyeColors.BorderHairline,
                                shape = RoundedCornerShape(12.dp),
                            )
                            .clickable { onSelectTier(tier) }
                            .padding(12.dp),
                        verticalArrangement = Arrangement.spacedBy(4.dp),
                    ) {
                        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                            Text(tier.displayName, fontSize = 15.sp, fontWeight = FontWeight.Bold, color = SilverEyeColors.InkPrimary)
                            Text(
                                "${tier.badge} · 首判 ${tier.targetFirstAlertSec}",
                                fontSize = 11.sp,
                                fontFamily = FontFamily.Monospace,
                                color = if (selected) SilverEyeColors.TerracottaDeep else SilverEyeColors.InkMuted,
                            )
                        }
                        Text("适配：${tier.targetDevices}", fontSize = 12.sp, color = SilverEyeColors.InkSecondary)
                        Text(tier.description, fontSize = 12.sp, color = SilverEyeColors.InkMuted)
                    }
                }
            }
        }

        // 适老守护行为开关
        EditorialCard {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("适老化提醒与音频策略", fontSize = 15.sp, fontWeight = FontWeight.SemiBold)
                SettingToggleRow(
                    title = "高危结果自动语音播报",
                    desc = "检出高度疑似 AI 合成时，用中文语音大声提醒长辈",
                    checked = settings.ttsAutoReadHighRisk,
                    onCheckedChange = onToggleTts,
                )
                HorizontalDivider(color = SilverEyeColors.BorderHairline)
                SettingToggleRow(
                    title = "每条视频只主动提醒一次",
                    desc = "避免连续弹窗打扰，划到下一条视频自动清除旧结果",
                    checked = settings.alertOncePerVideo,
                    onCheckedChange = onToggleAlertOnce,
                )
                HorizontalDivider(color = SilverEyeColors.BorderHairline)
                SettingToggleRow(
                    title = "跨应用内录受限时启用麦克风拾音",
                    desc = "当个别 App 禁止系统内录音频时，通过手机扬声器外录人声鉴伪",
                    checked = settings.preferMicFallbackWhenCaptureMuted,
                    onCheckedChange = onToggleMicFallback,
                )
            }
        }

        // 开发者专属：执行后端切换 + 内置模型清单 + 导出实验 JSON
        if (isDeveloperMode) {
            EditorialCard {
                Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    Text("开发者 · ONNX 执行后端与硬件加速", fontSize = 15.sp, fontWeight = FontWeight.SemiBold)
                    ExecutionBackend.entries.forEach { bk ->
                        val selected = settings.backend == bk
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .clip(RoundedCornerShape(10.dp))
                                .background(if (selected) SilverEyeColors.SlateSoft else SilverEyeColors.CanvasWarm)
                                .border(
                                    if (selected) 1.5.dp else 1.dp,
                                    if (selected) SilverEyeColors.Slate else SilverEyeColors.BorderHairline,
                                    RoundedCornerShape(10.dp),
                                )
                                .clickable { onSelectBackend(bk) }
                                .padding(12.dp),
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Column(modifier = Modifier.weight(1f)) {
                                Text(bk.label, fontSize = 14.sp, fontWeight = FontWeight.Bold)
                                Text(bk.desc, fontSize = 12.sp, color = SilverEyeColors.InkSecondary)
                            }
                            if (selected) {
                                Text("已启用", fontSize = 12.sp, fontWeight = FontWeight.Bold, color = SilverEyeColors.Slate)
                            }
                        }
                    }
                }
            }

            EditorialCard {
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text("内置全离线模型资产清单（零网络依赖）", fontSize = 15.sp, fontWeight = FontWeight.SemiBold)
                    Text(
                        "• SilverEye-Base v2 鉴伪底座（4 ONNX 子图，INT8 ~11.5 MB）\n" +
                            "• 屏幕文字 OCR：PP-OCRv4 Mobile ONNX（det 4.5 MB + rec 10.4 MB）\n" +
                            "• 中文语音 ASR：Paraformer-zh-small INT8 ONNX（78.0 MB）",
                        fontSize = 12.sp,
                        fontFamily = FontFamily.Monospace,
                        color = SilverEyeColors.InkSecondary,
                    )
                    Button(
                        onClick = onExportBenchmark,
                        enabled = historyCount > 0,
                        modifier = Modifier.fillMaxWidth(),
                        shape = RoundedCornerShape(12.dp),
                        colors = ButtonDefaults.buttonColors(containerColor = SilverEyeColors.InkPrimary, contentColor = Color.White),
                    ) {
                        Text("导出开发者 JSON 基准实验日志（已录 $historyCount 条）")
                    }
                }
            }
        }

        Spacer(Modifier.height(16.dp))
    }
}

@Composable
private fun SettingToggleRow(
    title: String,
    desc: String,
    checked: Boolean,
    onCheckedChange: (Boolean) -> Unit,
) {
    Row(
        modifier = Modifier.fillMaxWidth().padding(vertical = 4.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        Column(modifier = Modifier.weight(1f)) {
            Text(title, fontSize = 14.sp, fontWeight = FontWeight.SemiBold)
            Text(desc, fontSize = 12.sp, color = SilverEyeColors.InkSecondary)
        }
        Switch(
            checked = checked,
            onCheckedChange = onCheckedChange,
            colors = SwitchDefaults.colors(
                checkedThumbColor = Color.White,
                checkedTrackColor = SilverEyeColors.Terracotta,
            ),
        )
    }
}
