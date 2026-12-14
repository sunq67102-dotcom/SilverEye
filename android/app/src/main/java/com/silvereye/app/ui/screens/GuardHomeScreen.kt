package com.silvereye.app.ui.screens

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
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
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.CheckCircle
import androidx.compose.material.icons.rounded.PlayArrow
import androidx.compose.material.icons.rounded.Security
import androidx.compose.material.icons.rounded.Stop
import androidx.compose.material.icons.rounded.VideoLibrary
import androidx.compose.material.icons.rounded.WarningAmber
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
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
import com.silvereye.app.config.SettingsState
import com.silvereye.app.model.FullDetectionReport
import com.silvereye.app.service.SilverEyeAccessibilityService
import com.silvereye.app.ui.components.DetectionReportCard
import com.silvereye.app.ui.components.EditorialCard
import com.silvereye.app.ui.theme.SilverEyeColors

data class PermissionStatus(
    val overlayGranted: Boolean,
    val accessibilityEnabled: Boolean,
    val audioGranted: Boolean,
    val mediaAndNotifGranted: Boolean,
)

@Composable
fun GuardHomeScreen(
    settings: SettingsState,
    isDeveloperMode: Boolean,
    isGuardRunning: Boolean,
    modelsReady: Boolean,
    permStatus: PermissionStatus,
    a11ySnapshot: SilverEyeAccessibilityService.A11yContextSnapshot,
    latestReport: FullDetectionReport?,
    onToggleGuard: () -> Unit,
    onRequestOverlay: () -> Unit,
    onRequestAccessibility: () -> Unit,
    onRequestRuntimePerms: () -> Unit,
    onOpenFeed: () -> Unit,
    onOpenInspect: () -> Unit,
    onSpeak: (String) -> Unit,
) {
    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 16.dp, vertical = 12.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp),
    ) {
        // 主守护开关卡
        EditorialCard(
            bgColor = if (isGuardRunning) SilverEyeColors.SageSoft else SilverEyeColors.SurfaceIvory,
            borderColor = if (isGuardRunning) SilverEyeColors.Sage.copy(alpha = 0.45f) else SilverEyeColors.BorderStrong,
        ) {
            Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                    Box(
                        modifier = Modifier
                            .size(52.dp)
                            .clip(CircleShape)
                            .background(if (isGuardRunning) SilverEyeColors.Sage else SilverEyeColors.Terracotta),
                        contentAlignment = Alignment.Center,
                    ) {
                        Icon(Icons.Rounded.Security, contentDescription = null, tint = Color.White, modifier = Modifier.size(28.dp))
                    }
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = if (isGuardRunning) "跨应用实时守护已开启" else "一键开启短视频防伪守护",
                            style = MaterialTheme.typography.titleLarge.copy(fontSize = 20.sp),
                        )
                        Text(
                            text = if (isGuardRunning) {
                                "正在离线监测画面、配音与话术（当前：${a11ySnapshot.foregroundAppLabel}）"
                            } else {
                                "完全在手机本地离线运行，绝不上传您的隐私视频与声音"
                            },
                            style = MaterialTheme.typography.bodyMedium,
                        )
                    }
                }

                Button(
                    onClick = onToggleGuard,
                    modifier = Modifier.fillMaxWidth().height(54.dp),
                    shape = RoundedCornerShape(14.dp),
                    colors = ButtonDefaults.buttonColors(
                        containerColor = if (isGuardRunning) SilverEyeColors.Crimson else SilverEyeColors.InkPrimary,
                        contentColor = Color.White,
                    ),
                ) {
                    Icon(if (isGuardRunning) Icons.Rounded.Stop else Icons.Rounded.PlayArrow, contentDescription = null)
                    Spacer(Modifier.size(8.dp))
                    Text(
                        text = if (isGuardRunning) "停止跨应用悬浮守护" else "开启悬浮窗全链路守护",
                        fontSize = 17.sp,
                        fontWeight = FontWeight.SemiBold,
                    )
                }

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(
                        text = "性能档位：${settings.effectiveTier.displayName}（${settings.effectiveTier.sampleFps} fps）",
                        fontSize = 12.sp,
                        fontFamily = FontFamily.Monospace,
                        color = SilverEyeColors.InkSecondary,
                    )
                    Text(
                        text = if (modelsReady) "全链路离线模型就绪" else "首次加载模型中…",
                        fontSize = 12.sp,
                        color = if (modelsReady) SilverEyeColors.Sage else SilverEyeColors.TerracottaDeep,
                        fontWeight = FontWeight.SemiBold,
                    )
                }
            }
        }

        // 快捷双入口（本机连播台 & 相册精检）
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(12.dp)) {
            QuickEntryCard(
                title = "本机短视频连播",
                sub = "上下滑切视频实时检测",
                onClick = onOpenFeed,
                modifier = Modifier.weight(1f),
            )
            QuickEntryCard(
                title = "相册视频/图/音精检",
                sub = "完整全链路报告与溯源",
                onClick = onOpenInspect,
                modifier = Modifier.weight(1f),
            )
        }

        // 全权限引导状态面板（点击即去系统页授权）
        EditorialCard {
            Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Text("系统权限配置（保障跨应用全链路守护）", fontSize = 15.sp, fontWeight = FontWeight.SemiBold)
                PermRow(
                    title = "全局悬浮窗权限",
                    desc = "刷短视频时在屏幕边缘展示适老提醒胶囊",
                    granted = permStatus.overlayGranted,
                    onClick = onRequestOverlay,
                )
                PermRow(
                    title = "无障碍守护服务",
                    desc = "自动感知滑屏切换（切视频即清旧结果）并抓取商品/标题文字",
                    granted = permStatus.accessibilityEnabled,
                    onClick = onRequestAccessibility,
                )
                PermRow(
                    title = "麦克风与媒体存储权限",
                    desc = "读取本机视频/音频及跨应用内录受限时拾音兜底",
                    granted = permStatus.audioGranted && permStatus.mediaAndNotifGranted,
                    onClick = onRequestRuntimePerms,
                )
            }
        }

        // 最近一次实时守护结果
        if (latestReport != null) {
            Text("最近一次实时守护结论", style = MaterialTheme.typography.titleMedium)
            DetectionReportCard(
                report = latestReport,
                isDeveloperMode = isDeveloperMode,
                onSpeakAdvice = onSpeak,
            )
        }

        Spacer(Modifier.height(16.dp))
    }
}

@Composable
private fun QuickEntryCard(
    title: String,
    sub: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    Surface(
        modifier = modifier.clickable { onClick() },
        shape = RoundedCornerShape(14.dp),
        color = SilverEyeColors.SurfaceIvory,
        border = BorderStroke(1.dp, SilverEyeColors.BorderHairline),
    ) {
        Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
            Icon(Icons.Rounded.VideoLibrary, contentDescription = null, tint = SilverEyeColors.TerracottaDeep, modifier = Modifier.size(22.dp))
            Text(title, fontSize = 15.sp, fontWeight = FontWeight.SemiBold, color = SilverEyeColors.InkPrimary)
            Text(sub, fontSize = 12.sp, color = SilverEyeColors.InkMuted)
        }
    }
}

@Composable
private fun PermRow(
    title: String,
    desc: String,
    granted: Boolean,
    onClick: () -> Unit,
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(12.dp))
            .background(if (granted) SilverEyeColors.SageSoft else SilverEyeColors.CanvasWarm)
            .clickable(enabled = !granted) { onClick() }
            .padding(horizontal = 12.dp, vertical = 10.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        Icon(
            imageVector = if (granted) Icons.Rounded.CheckCircle else Icons.Rounded.WarningAmber,
            contentDescription = null,
            tint = if (granted) SilverEyeColors.Sage else SilverEyeColors.TerracottaDeep,
            modifier = Modifier.size(22.dp),
        )
        Column(modifier = Modifier.weight(1f)) {
            Text(title, fontSize = 14.sp, fontWeight = FontWeight.SemiBold, color = SilverEyeColors.InkPrimary)
            Text(desc, fontSize = 12.sp, color = SilverEyeColors.InkSecondary)
        }
        if (!granted) {
            OutlinedButton(
                onClick = onClick,
                shape = RoundedCornerShape(999.dp),
                border = BorderStroke(1.dp, SilverEyeColors.Terracotta),
            ) {
                Text("去开启", fontSize = 12.sp, color = SilverEyeColors.TerracottaDeep)
            }
        } else {
            Text("已就绪", fontSize = 12.sp, fontWeight = FontWeight.SemiBold, color = SilverEyeColors.Sage)
        }
    }
}
