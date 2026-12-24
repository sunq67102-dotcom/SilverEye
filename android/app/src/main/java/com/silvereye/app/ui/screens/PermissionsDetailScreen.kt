package com.silvereye.app.ui.screens

import androidx.compose.animation.AnimatedVisibilityScope
import androidx.compose.animation.ExperimentalSharedTransitionApi
import androidx.compose.animation.SharedTransitionScope
import androidx.compose.animation.core.Animatable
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
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.silvereye.app.ui.components.FlatSectionCard
import com.silvereye.app.ui.motion.LiquidMotion
import com.silvereye.app.ui.motion.mistLayer
import com.silvereye.app.ui.motion.springPress
import com.silvereye.app.ui.theme.SilverEyeColors
import io.github.neoruaa.glasmio.icons.SfIcon
import kotlinx.coroutines.delay

/**
 * 系统权限体检二级详情页（与首页权限摘要卡片共享元素展开 + 可预测性返回）：
 * 从系统设置开启返回 App 后自动刷新状态，无需手动切 Tab。
 */
@OptIn(ExperimentalSharedTransitionApi::class)
@Composable
fun PermissionsDetailScreen(
    permStatus: PermissionStatus,
    contentPadding: PaddingValues,
    backProgress: Float,
    sharedTransitionScope: SharedTransitionScope,
    animatedVisibilityScope: AnimatedVisibilityScope,
    onRequestOverlay: () -> Unit,
    onRequestAccessibility: () -> Unit,
    onRequestRuntimePerms: () -> Unit,
    onRequestBatteryUnrestricted: () -> Unit,
) {
    val bodyMist = remember { Animatable(0f) }
    LaunchedEffect(Unit) {
        delay(50L)
        bodyMist.animateTo(1f, LiquidMotion.mistSpring())
    }
    val effectiveMist = (bodyMist.value * (1f - backProgress * 1.15f)).coerceIn(0f, 1f)
    val readyCount = permStatus.readyCount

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
            // 共享元素顶部概览卡
            FlatSectionCard(
                modifier = Modifier.sharedBounds(
                    sharedContentState = rememberSharedContentState(key = "perm_summary_card"),
                    animatedVisibilityScope = animatedVisibilityScope,
                    boundsTransform = LiquidMotion.SharedBoundsTransform,
                ),
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(14.dp),
                ) {
                    Box(
                        modifier = Modifier
                            .sharedElement(
                                sharedContentState = rememberSharedContentState(key = "perm_summary_icon"),
                                animatedVisibilityScope = animatedVisibilityScope,
                                boundsTransform = LiquidMotion.SharedBoundsTransform,
                            )
                            .size(48.dp)
                            .clip(CircleShape)
                            .background(if (permStatus.allReady) SilverEyeColors.SafeGreenSoft else SilverEyeColors.TechBlueSoft),
                        contentAlignment = Alignment.Center,
                    ) {
                        SfIcon(
                            systemName = if (permStatus.allReady) "checkmark.circle.fill" else "hand.raised.fill",
                            contentDescription = null,
                            tint = if (permStatus.allReady) SilverEyeColors.SafeGreen else SilverEyeColors.TechBlue,
                            size = 22.dp,
                            weight = FontWeight.SemiBold,
                        )
                    }
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = if (permStatus.allReady) "守护权限全部就绪" else "系统守护权限配置（$readyCount/4）",
                            fontSize = 18.sp,
                            fontWeight = FontWeight.Bold,
                            color = SilverEyeColors.InkPrimary,
                            modifier = Modifier.sharedBounds(
                                sharedContentState = rememberSharedContentState(key = "perm_summary_title"),
                                animatedVisibilityScope = animatedVisibilityScope,
                                boundsTransform = LiquidMotion.SharedBoundsTransform,
                            ),
                        )
                        Spacer(Modifier.height(3.dp))
                        Text(
                            text = "全流程严格在手机端侧离线执行，绝不上传任何画面、声音与文字。",
                            fontSize = 13.sp,
                            color = SilverEyeColors.InkSecondary,
                        )
                    }
                }
            }

            // 权限明细项（雾聚入场）
            FlatSectionCard(
                modifier = Modifier.mistLayer(
                    visibility = effectiveMist,
                    maxBlurDp = 12.dp,
                    minScale = 0.96f,
                    translationYDp = 14.dp,
                ),
                paddingDp = 16.dp,
            ) {
                PermissionActionRow(
                    iconName = "eye.fill",
                    title = "全局悬浮窗权限",
                    desc = "刷短视频时在屏幕边缘展示液态玻璃守护胶囊与大字提醒",
                    granted = permStatus.overlayGranted,
                    onClick = onRequestOverlay,
                )
                HorizontalDivider(color = SilverEyeColors.Hairline, modifier = Modifier.padding(vertical = 12.dp))
                PermissionActionRow(
                    iconName = "shield.lefthalf.filled",
                    title = "无障碍守护服务",
                    desc = "自动感知滑屏切换（切视频即刻清除旧结果）并辅助识别商品标题",
                    granted = permStatus.accessibilityEnabled,
                    onClick = onRequestAccessibility,
                )
                HorizontalDivider(color = SilverEyeColors.Hairline, modifier = Modifier.padding(vertical = 12.dp))
                PermissionActionRow(
                    iconName = "waveform",
                    title = "麦克风与媒体存储权限",
                    desc = "读取本机视频/音频并在系统内录受限时自动启用扬声器拾音兜底",
                    granted = permStatus.audioGranted && permStatus.mediaAndNotifGranted,
                    onClick = onRequestRuntimePerms,
                )
                HorizontalDivider(color = SilverEyeColors.Hairline, modifier = Modifier.padding(vertical = 12.dp))
                PermissionActionRow(
                    iconName = "shield.checkered",
                    title = "电池无限制（后台防杀）",
                    desc = "关闭系统省电冻结与后台清理，确保刷抖音/小红书时悬浮守护稳定常驻",
                    granted = permStatus.batteryUnrestricted,
                    onClick = onRequestBatteryUnrestricted,
                )
            }

            Spacer(Modifier.height(24.dp))
        }
    }
}

@Composable
private fun PermissionActionRow(
    iconName: String,
    title: String,
    desc: String,
    granted: Boolean,
    onClick: () -> Unit,
) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Box(
            modifier = Modifier
                .size(40.dp)
                .clip(RoundedCornerShape(12.dp))
                .background(if (granted) SilverEyeColors.SafeGreenSoft else SilverEyeColors.SurfaceSubtle),
            contentAlignment = Alignment.Center,
        ) {
            SfIcon(
                systemName = if (granted) "checkmark.circle.fill" else iconName,
                contentDescription = null,
                tint = if (granted) SilverEyeColors.SafeGreen else SilverEyeColors.TechBlue,
                size = 18.dp,
                weight = FontWeight.SemiBold,
            )
        }
        Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
            Text(title, fontSize = 15.sp, fontWeight = FontWeight.SemiBold, color = SilverEyeColors.InkPrimary)
            Text(desc, fontSize = 12.sp, lineHeight = 18.sp, color = SilverEyeColors.InkSecondary)
        }
        if (granted) {
            Text(
                text = "已就绪",
                fontSize = 12.sp,
                fontWeight = FontWeight.SemiBold,
                color = SilverEyeColors.SafeGreen,
                modifier = Modifier
                    .clip(CircleShape)
                    .background(SilverEyeColors.SafeGreenSoft)
                    .padding(horizontal = 10.dp, vertical = 5.dp),
            )
        } else {
            Text(
                text = "去开启",
                fontSize = 13.sp,
                fontWeight = FontWeight.SemiBold,
                color = Color.White,
                modifier = Modifier
                    .clip(CircleShape)
                    .background(SilverEyeColors.TechBlue)
                    .border(0.5.dp, SilverEyeColors.TechBlueDeep.copy(alpha = 0.25f), CircleShape)
                    .springPress(onClick = onClick)
                    .padding(horizontal = 14.dp, vertical = 7.dp),
            )
        }
    }
}
