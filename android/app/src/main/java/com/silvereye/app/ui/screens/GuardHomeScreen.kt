package com.silvereye.app.ui.screens

import androidx.compose.animation.AnimatedVisibilityScope
import androidx.compose.animation.ExperimentalSharedTransitionApi
import androidx.compose.animation.SharedTransitionScope
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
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
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.silvereye.app.config.ComputeMode
import com.silvereye.app.config.SettingsState
import com.silvereye.app.model.FullDetectionReport
import com.silvereye.app.service.SilverEyeAccessibilityService
import com.silvereye.app.ui.components.CompactReportCard
import com.silvereye.app.ui.components.FlatSectionCard
import com.silvereye.app.ui.components.SectionHeader
import com.silvereye.app.ui.motion.LiquidMotion
import com.silvereye.app.ui.motion.springPress
import com.silvereye.app.ui.theme.SilverEyeColors
import io.github.neoruaa.glasmio.icons.SfIcon

data class PermissionStatus(
    val overlayGranted: Boolean,
    val accessibilityEnabled: Boolean,
    val audioGranted: Boolean,
    val mediaAndNotifGranted: Boolean,
    val batteryUnrestricted: Boolean = false,
) {
    val runtimeGranted: Boolean get() = audioGranted && mediaAndNotifGranted
    val readyCount: Int
        get() = (if (overlayGranted) 1 else 0) +
            (if (accessibilityEnabled) 1 else 0) +
            (if (runtimeGranted) 1 else 0) +
            (if (batteryUnrestricted) 1 else 0)
    val allReady: Boolean get() = readyCount == 4
}

/**
 * 守护首页（纯平白灰蓝内容层）：
 * - 绝不使用液态玻璃作为内容底板，滚动时自然穿过顶栏与底栏液态玻璃交互层下方；
 * - 权限面板与检测报告卡片均支持点击通过共享元素平滑展开为二级详情页，并支持侧滑可预测性返回。
 */
@OptIn(ExperimentalSharedTransitionApi::class)
@Composable
fun GuardHomeScreen(
    settings: SettingsState,
    isDeveloperMode: Boolean,
    isGuardRunning: Boolean,
    modelsReady: Boolean,
    permStatus: PermissionStatus,
    a11ySnapshot: SilverEyeAccessibilityService.A11yContextSnapshot,
    latestReport: FullDetectionReport?,
    recentHistory: List<FullDetectionReport>,
    scrollState: ScrollState,
    contentPadding: PaddingValues,
    sharedTransitionScope: SharedTransitionScope,
    animatedVisibilityScope: AnimatedVisibilityScope,
    onToggleGuard: () -> Unit,
    onOpenPermissions: () -> Unit,
    onOpenFeed: () -> Unit,
    onOpenInspect: () -> Unit,
    onOpenReportDetail: (FullDetectionReport, String) -> Unit,
) {
    val pulseTransition = rememberInfiniteTransition(label = "guard_pulse")
    val pulseScale by pulseTransition.animateFloat(
        initialValue = 1f,
        targetValue = if (isGuardRunning) 1.24f else 1f,
        animationSpec = infiniteRepeatable(
            animation = tween(1500),
            repeatMode = RepeatMode.Reverse,
        ),
        label = "pulse_scale",
    )
    val pulseAlpha by pulseTransition.animateFloat(
        initialValue = if (isGuardRunning) 0.28f else 0f,
        targetValue = 0f,
        animationSpec = infiniteRepeatable(
            animation = tween(1500),
            repeatMode = RepeatMode.Reverse,
        ),
        label = "pulse_alpha",
    )

    with(sharedTransitionScope) {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .background(SilverEyeColors.Canvas)
                .verticalScroll(scrollState)
                .padding(contentPadding)
                .padding(horizontal = 16.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp),
        ) {
            // 1. 守护核心状态平铺主卡
            FlatSectionCard(
                containerColor = SilverEyeColors.SurfacePure,
                borderColor = if (isGuardRunning) SilverEyeColors.TechBlue.copy(alpha = 0.35f) else SilverEyeColors.Hairline,
                paddingDp = 20.dp,
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(14.dp),
                ) {
                    Box(contentAlignment = Alignment.Center, modifier = Modifier.size(58.dp)) {
                        if (isGuardRunning) {
                            Box(
                                modifier = Modifier
                                    .size(56.dp)
                                    .graphicsLayer {
                                        scaleX = pulseScale
                                        scaleY = pulseScale
                                        alpha = pulseAlpha
                                    }
                                    .clip(CircleShape)
                                    .background(SilverEyeColors.TechBlue),
                            )
                        }
                        Box(
                            modifier = Modifier
                                .size(54.dp)
                                .clip(CircleShape)
                                .background(if (isGuardRunning) SilverEyeColors.TechBlue else SilverEyeColors.TechBlueSoft),
                            contentAlignment = Alignment.Center,
                        ) {
                            SfIcon(
                                systemName = if (isGuardRunning) "shield.checkered" else "shield.fill",
                                contentDescription = null,
                                tint = if (isGuardRunning) Color.White else SilverEyeColors.TechBlue,
                                size = 25.dp,
                                weight = FontWeight.SemiBold,
                            )
                        }
                    }

                    Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                        Text(
                            text = if (isGuardRunning) "静鉴 · 无声守护中" else "静鉴 · 无声之处明辨真伪",
                            fontSize = 20.sp,
                            fontWeight = FontWeight.Bold,
                            color = SilverEyeColors.InkPrimary,
                        )
                        Text(
                            text = if (isGuardRunning) {
                                "离线识别音画真伪 + 滚动字幕 + 无级震动 · ${a11ySnapshot.foregroundAppLabel}"
                            } else {
                                "面向听障与静音场景：100% 手机离线运行，用文字、荧光批注与手心震动代偿听觉"
                            },
                            fontSize = 13.sp,
                            lineHeight = 19.sp,
                            color = SilverEyeColors.InkSecondary,
                        )
                    }
                }

                Spacer(Modifier.height(16.dp))

                // 清透科技蓝主启停按钮（纯平高对比，弹簧微缩触感）
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(54.dp)
                        .clip(RoundedCornerShape(16.dp))
                        .background(if (isGuardRunning) SilverEyeColors.AlertRed else SilverEyeColors.TechBlue)
                        .springPress(pressedScale = 0.97f, onClick = onToggleGuard),
                    contentAlignment = Alignment.Center,
                ) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        SfIcon(
                            systemName = if (isGuardRunning) "stop.fill" else "play.fill",
                            contentDescription = null,
                            tint = Color.White,
                            size = 16.dp,
                            weight = FontWeight.SemiBold,
                        )
                        Text(
                            text = if (isGuardRunning) "停止静鉴悬浮守护" else "开启静鉴全链路悬浮守护",
                            color = Color.White,
                            fontSize = 16.sp,
                            fontWeight = FontWeight.SemiBold,
                        )
                    }
                }

                Spacer(Modifier.height(14.dp))

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    val isCloud = settings.computeMode == ComputeMode.CLOUD_MODAL
                    Text(
                        text = if (isCloud) "☁ 云端 Modal GPU 模式" else "${settings.effectiveTier.displayName} · ${settings.effectiveTier.sampleFps} fps",
                        fontSize = 12.sp,
                        fontFamily = FontFamily.Monospace,
                        color = if (isCloud) SilverEyeColors.TechBlueDeep else SilverEyeColors.InkSecondary,
                        modifier = Modifier
                            .clip(CircleShape)
                            .background(if (isCloud) SilverEyeColors.TechBlueSoft else SilverEyeColors.Canvas)
                            .padding(horizontal = 10.dp, vertical = 4.dp),
                    )
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(5.dp),
                    ) {
                        Box(
                            modifier = Modifier
                                .size(7.dp)
                                .clip(CircleShape)
                                .background(if (isCloud || modelsReady) SilverEyeColors.SafeGreen else SilverEyeColors.TechBlue),
                        )
                        Text(
                            text = when {
                                isCloud -> "云端全托管推理"
                                modelsReady -> "离线模型已就绪"
                                else -> "正在预热模型…"
                            },
                            fontSize = 12.sp,
                            fontWeight = FontWeight.SemiBold,
                            color = if (isCloud || modelsReady) SilverEyeColors.SafeGreen else SilverEyeColors.TechBlue,
                        )
                    }
                }
            }

            // 2. 权限摘要平铺条（共享元素入口：全部就绪自动精简，点击平滑展开权限体检详情页）
            FlatSectionCard(
                modifier = Modifier
                    .sharedBounds(
                        sharedContentState = rememberSharedContentState(key = "perm_summary_card"),
                        animatedVisibilityScope = animatedVisibilityScope,
                        boundsTransform = LiquidMotion.SharedBoundsTransform,
                    )
                    .springPress(pressedScale = 0.975f, onClick = onOpenPermissions),
                containerColor = SilverEyeColors.SurfacePure,
                borderColor = if (permStatus.allReady) SilverEyeColors.Hairline else SilverEyeColors.TechBlue.copy(alpha = 0.30f),
                paddingDp = 14.dp,
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(12.dp),
                ) {
                    Box(
                        modifier = Modifier
                            .sharedElement(
                                sharedContentState = rememberSharedContentState(key = "perm_summary_icon"),
                                animatedVisibilityScope = animatedVisibilityScope,
                                boundsTransform = LiquidMotion.SharedBoundsTransform,
                            )
                            .size(38.dp)
                            .clip(CircleShape)
                            .background(if (permStatus.allReady) SilverEyeColors.SafeGreenSoft else SilverEyeColors.TechBlueSoft),
                        contentAlignment = Alignment.Center,
                    ) {
                        SfIcon(
                            systemName = if (permStatus.allReady) "checkmark.circle.fill" else "hand.raised.fill",
                            contentDescription = null,
                            tint = if (permStatus.allReady) SilverEyeColors.SafeGreen else SilverEyeColors.TechBlue,
                            size = 18.dp,
                            weight = FontWeight.SemiBold,
                        )
                    }
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = if (permStatus.allReady) "守护权限全部就绪" else "系统权限待配置（${permStatus.readyCount}/4）",
                            fontSize = 15.sp,
                            fontWeight = FontWeight.SemiBold,
                            color = SilverEyeColors.InkPrimary,
                            modifier = Modifier.sharedBounds(
                                sharedContentState = rememberSharedContentState(key = "perm_summary_title"),
                                animatedVisibilityScope = animatedVisibilityScope,
                                boundsTransform = LiquidMotion.SharedBoundsTransform,
                            ),
                        )
                        Text(
                            text = if (permStatus.allReady) "悬浮窗、无障碍、音频与电池无限制已就绪" else "点击一键开启权限与电池无限制（防止后台被杀）",
                            fontSize = 12.sp,
                            color = SilverEyeColors.InkSecondary,
                        )
                    }
                    SfIcon(
                        systemName = "chevron.right",
                        contentDescription = null,
                        tint = SilverEyeColors.InkMuted,
                        size = 13.dp,
                        weight = FontWeight.SemiBold,
                    )
                }
            }

            // 3. 快捷双入口（清晰区分图标与层次）
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                QuickFlatEntryCard(
                    iconName = "play.rectangle.fill",
                    iconBg = SilverEyeColors.TechBlueSoft,
                    iconTint = SilverEyeColors.TechBlue,
                    title = "静音连播演示",
                    sub = "静音也抓假配音 + 出字幕",
                    onClick = onOpenFeed,
                    modifier = Modifier.weight(1f),
                )
                QuickFlatEntryCard(
                    iconName = "doc.text.magnifyingglass",
                    iconBg = SilverEyeColors.SurfaceSubtle,
                    iconTint = SilverEyeColors.InkPrimary,
                    title = "相册全链路精检",
                    sub = "视频、图片、音频与话术",
                    onClick = onOpenInspect,
                    modifier = Modifier.weight(1f),
                )
            }

            // 4. 最近一次实时守护结论（点击通过共享元素平滑展开详情）
            if (latestReport != null) {
                SectionHeader(title = "实时守护最新结论", trailing = "点卡片看溯源")
                CompactReportCard(
                    report = latestReport,
                    sharedKeyPrefix = "home_live",
                    isDeveloperMode = isDeveloperMode,
                    sharedTransitionScope = sharedTransitionScope,
                    animatedVisibilityScope = animatedVisibilityScope,
                    onClick = { onOpenReportDetail(latestReport, "home_live") },
                )
            }

            // 5. 最近精检记录（共享元素列表）
            val displayHistory = recentHistory.filterNot { it.id == latestReport?.id }.take(4)
            if (displayHistory.isNotEmpty()) {
                SectionHeader(
                    title = "最近检测记录",
                    trailing = "共 ${recentHistory.size} 条",
                    onTrailingClick = onOpenInspect,
                )
                displayHistory.forEach { item ->
                    CompactReportCard(
                        report = item,
                        sharedKeyPrefix = "home_hist",
                        isDeveloperMode = isDeveloperMode,
                        sharedTransitionScope = sharedTransitionScope,
                        animatedVisibilityScope = animatedVisibilityScope,
                        onClick = { onOpenReportDetail(item, "home_hist") },
                    )
                }
            }

            Spacer(Modifier.height(12.dp))
        }
    }
}

@Composable
private fun QuickFlatEntryCard(
    iconName: String,
    iconBg: Color,
    iconTint: Color,
    title: String,
    sub: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    FlatSectionCard(
        modifier = modifier.springPress(pressedScale = 0.965f, onClick = onClick),
        paddingDp = 16.dp,
    ) {
        Box(
            modifier = Modifier
                .size(40.dp)
                .clip(RoundedCornerShape(12.dp))
                .background(iconBg),
            contentAlignment = Alignment.Center,
        ) {
            SfIcon(
                systemName = iconName,
                contentDescription = null,
                tint = iconTint,
                size = 19.dp,
                weight = FontWeight.SemiBold,
            )
        }
        Spacer(Modifier.height(12.dp))
        Text(
            text = title,
            fontSize = 15.sp,
            fontWeight = FontWeight.Bold,
            color = SilverEyeColors.InkPrimary,
        )
        Spacer(Modifier.height(3.dp))
        Text(
            text = sub,
            fontSize = 12.sp,
            color = SilverEyeColors.InkMuted,
            maxLines = 1,
        )
    }
}
