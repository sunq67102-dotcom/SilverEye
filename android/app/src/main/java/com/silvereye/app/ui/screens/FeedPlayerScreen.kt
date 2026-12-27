package com.silvereye.app.ui.screens

import android.net.Uri
import android.view.ViewGroup
import androidx.compose.animation.AnimatedVisibilityScope
import androidx.compose.animation.ExperimentalSharedTransitionApi
import androidx.compose.animation.SharedTransitionScope
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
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
import androidx.compose.foundation.pager.VerticalPager
import androidx.compose.foundation.pager.rememberPagerState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.media3.common.MediaItem
import androidx.media3.common.Player
import androidx.media3.exoplayer.ExoPlayer
import androidx.media3.ui.PlayerView
import com.silvereye.app.accessibility.HapticAlertManager
import com.silvereye.app.accessibility.JournalColors
import com.silvereye.app.accessibility.JournalHighlightedText
import com.silvereye.app.accessibility.SensoryCompensationFormatter
import com.silvereye.app.config.SettingsState
import com.silvereye.app.engine.FullPipelineCoordinator
import com.silvereye.app.model.FullDetectionReport
import com.silvereye.app.model.VerdictLevel
import com.silvereye.app.ui.components.FlatSectionCard
import com.silvereye.app.ui.components.verdictVisualOf
import com.silvereye.app.ui.motion.FloatingGlassCapsule
import com.silvereye.app.ui.motion.FloatingGlassIconButton
import com.silvereye.app.ui.motion.LiquidMotion
import com.silvereye.app.ui.motion.MistVisibility
import com.silvereye.app.ui.motion.springPress
import com.silvereye.app.ui.theme.SilverEyeColors
import io.github.neoruaa.glasmio.glass.NavigationGlassMaterial
import io.github.neoruaa.glasmio.icons.SfIcon
import kotlinx.coroutines.delay

/**
 * 沉浸式本机短视频连播检测台：
 * - 隐藏原生黑灰控制栏，支持轻触画面暂停/播放（居中雾聚液态玻璃图标）与底部细进度条；
 * - 顶部视频计数、换片按钮与实时鉴伪结论严格作为悬浮液态玻璃交互层浮于视频上方；
 * - 点击顶部结论玻璃胶囊，通过共享元素平滑变形展开完整《检测报告详情页》，支持可预测性返回！
 */
@OptIn(ExperimentalSharedTransitionApi::class)
@Composable
fun FeedPlayerScreen(
    videos: List<Uri>,
    settings: SettingsState,
    isDeveloperMode: Boolean,
    coordinator: FullPipelineCoordinator,
    contentPadding: PaddingValues,
    sharedTransitionScope: SharedTransitionScope,
    animatedVisibilityScope: AnimatedVisibilityScope,
    onAddVideos: () -> Unit,
    onSpeak: (String) -> Unit,
    onOpenReportDetail: (FullDetectionReport, String) -> Unit,
    isBuiltInStageActive: Boolean = false,
    onSetBuiltInStageActive: (Boolean) -> Unit = {},
) {
    if (isBuiltInStageActive) {
        CompetitionDemoStageScreen(
            settings = settings,
            isDeveloperMode = isDeveloperMode,
            coordinator = coordinator,
            contentPadding = contentPadding,
            sharedTransitionScope = sharedTransitionScope,
            animatedVisibilityScope = animatedVisibilityScope,
            onExitStage = { onSetBuiltInStageActive(false) },
            onPickCustomVideos = {
                onSetBuiltInStageActive(false)
                onAddVideos()
            },
            onSpeak = onSpeak,
            onOpenReportDetail = onOpenReportDetail,
        )
        return
    }

    if (videos.isEmpty()) {
        Box(
            modifier = Modifier
                .fillMaxSize()
                .background(SilverEyeColors.Canvas)
                .padding(contentPadding)
                .padding(horizontal = 20.dp),
            contentAlignment = Alignment.Center,
        ) {
            FlatSectionCard(paddingDp = 24.dp) {
                Box(
                    modifier = Modifier
                        .size(56.dp)
                        .clip(RoundedCornerShape(18.dp))
                        .background(SilverEyeColors.TechBlueSoft)
                        .align(Alignment.CenterHorizontally),
                    contentAlignment = Alignment.Center,
                ) {
                    SfIcon(
                        systemName = "play.rectangle.fill",
                        contentDescription = null,
                        tint = SilverEyeColors.TechBlue,
                        size = 26.dp,
                        weight = FontWeight.SemiBold,
                    )
                }
                Spacer(Modifier.height(16.dp))
                Text(
                    text = "静鉴 · 静音连播与赛场演示台",
                    fontSize = 19.sp,
                    fontWeight = FontWeight.Bold,
                    color = SilverEyeColors.InkPrimary,
                    modifier = Modifier.align(Alignment.CenterHorizontally),
                )
                Spacer(Modifier.height(8.dp))
                Text(
                    text = "内置 4 大典型场景（假养老金 AI 配音、AI 假养生操、聊天荧光上下文对照、正常美颜定心丸），100% 实时调用手机本地模型，一键静音即可完整录屏或现场演示。",
                    fontSize = 13.5.sp,
                    lineHeight = 20.5.sp,
                    color = SilverEyeColors.InkSecondary,
                )
                Spacer(Modifier.height(18.dp))
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(52.dp)
                        .clip(RoundedCornerShape(16.dp))
                        .background(SilverEyeColors.TechBlue)
                        .springPress(onClick = { onSetBuiltInStageActive(true) }),
                    contentAlignment = Alignment.Center,
                ) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        SfIcon(
                            systemName = "play.fill",
                            contentDescription = null,
                            tint = Color.White,
                            size = 15.dp,
                            weight = FontWeight.SemiBold,
                        )
                        Text(
                            text = "启动 55 秒赛场全真演示剧场",
                            color = Color.White,
                            fontSize = 15.5.sp,
                            fontWeight = FontWeight.Bold,
                        )
                    }
                }
                Spacer(Modifier.height(10.dp))
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(46.dp)
                        .clip(RoundedCornerShape(14.dp))
                        .background(SilverEyeColors.SurfaceSubtle)
                        .springPress(onClick = onAddVideos),
                    contentAlignment = Alignment.Center,
                ) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(6.dp),
                    ) {
                        SfIcon(
                            systemName = "plus",
                            contentDescription = null,
                            tint = SilverEyeColors.InkPrimary,
                            size = 14.dp,
                            weight = FontWeight.SemiBold,
                        )
                        Text(
                            text = "或从相册导入自定义短视频",
                            color = SilverEyeColors.InkPrimary,
                            fontSize = 14.sp,
                            fontWeight = FontWeight.SemiBold,
                        )
                    }
                }
            }
        }
        return
    }

    val context = LocalContext.current
    val hapticManager = remember { HapticAlertManager(context.applicationContext) }
    val pagerState = rememberPagerState(pageCount = { videos.size })
    val reportsByIndex = remember { mutableStateMapOf<Int, FullDetectionReport>() }
    var analyzingIndex by remember { mutableStateOf<Int?>(null) }
    var isPaused by remember { mutableStateOf(false) }
    var isMutedDemo by remember { mutableStateOf(true) }
    var playbackProgress by remember { mutableFloatStateOf(0f) }

    val exoPlayer = remember {
        ExoPlayer.Builder(context).build().apply {
            repeatMode = Player.REPEAT_MODE_ONE
            playWhenReady = true
            volume = 0f
        }
    }

    LaunchedEffect(isMutedDemo) {
        exoPlayer.volume = if (isMutedDemo) 0f else 1f
    }

    DisposableEffect(Unit) {
        onDispose {
            hapticManager.cancel()
            exoPlayer.release()
        }
    }

    // 轻量级播放进度条刷新
    LaunchedEffect(exoPlayer) {
        while (true) {
            val dur = exoPlayer.duration
            playbackProgress = if (dur > 0L) {
                (exoPlayer.currentPosition.toFloat() / dur.toFloat()).coerceIn(0f, 1f)
            } else {
                0f
            }
            delay(180L)
        }
    }

    // 切换页面 -> 立即止震 + 切播 + 清除旧状态 + 离线解码原视频音轨全链路鉴伪（静音演示同样 100% 拿音轨！）
    LaunchedEffect(pagerState.currentPage, videos) {
        val page = pagerState.currentPage
        val uri = videos.getOrNull(page) ?: return@LaunchedEffect
        hapticManager.cancel()
        isPaused = false
        exoPlayer.setMediaItem(MediaItem.fromUri(uri))
        exoPlayer.prepare()
        exoPlayer.volume = if (isMutedDemo) 0f else 1f
        exoPlayer.playWhenReady = true

        if (!reportsByIndex.containsKey(page)) {
            analyzingIndex = page
            val rep = runCatching {
                coordinator.analyzeVideoUri(uri, sourceLabel = "静鉴连播 #${page + 1}")
            }.getOrNull()
            if (rep != null) {
                reportsByIndex[page] = rep
                if (pagerState.currentPage == page) {
                    val sensory = SensoryCompensationFormatter.format(rep)
                    if (!isDeveloperMode && settings.hapticAlertEnabled && sensory.hapticSemantic != null && sensory.hapticScore >= 0.50f) {
                        hapticManager.triggerContinuousAlert(
                            score = sensory.hapticScore,
                            semantic = sensory.hapticSemantic,
                            highRiskRepeatEnabled = settings.hapticHighRiskRepeat,
                            isHigh = sensory.isHighRisk,
                        )
                    }
                    if (settings.ttsAutoReadHighRisk && rep.verdict.level == VerdictLevel.HIGH) {
                        onSpeak(sensory.mainTitle)
                    }
                }
            }
            if (analyzingIndex == page) analyzingIndex = null
        }
    }

    with(sharedTransitionScope) {
        Box(modifier = Modifier.fillMaxSize().background(SilverEyeColors.VideoBackdrop)) {
            VerticalPager(state = pagerState, modifier = Modifier.fillMaxSize()) { page ->
                val isCurrent = pagerState.currentPage == page
                val report = reportsByIndex[page]
                Box(
                    modifier = Modifier
                        .fillMaxSize()
                        .clickable(
                            interactionSource = remember { MutableInteractionSource() },
                            indication = null,
                        ) {
                            if (isCurrent) {
                                val nextPaused = !isPaused
                                isPaused = nextPaused
                                exoPlayer.playWhenReady = !nextPaused
                            }
                        },
                ) {
                    if (isCurrent) {
                        AndroidView(
                            factory = { ctx ->
                                PlayerView(ctx).apply {
                                    player = exoPlayer
                                    useController = false
                                    layoutParams = ViewGroup.LayoutParams(
                                        ViewGroup.LayoutParams.MATCH_PARENT,
                                        ViewGroup.LayoutParams.MATCH_PARENT,
                                    )
                                }
                            },
                            modifier = Modifier.fillMaxSize(),
                        )
                    }

                    // 暂停时居中雾聚浮现安全微光播放钮（规避 Backdrop 源树内自递归 RenderNode）
                    MistVisibility(
                        visible = isCurrent && isPaused,
                        modifier = Modifier.align(Alignment.Center),
                        maxBlurDp = 10.dp,
                    ) {
                        SafeFrostedOverlayPill(
                            modifier = Modifier.size(68.dp),
                            shape = CircleShape,
                            containerColor = Color(0xBB0F172A),
                        ) {
                            SfIcon(
                                systemName = "play.fill",
                                contentDescription = "继续播放",
                                tint = Color.White,
                                size = 26.dp,
                                weight = FontWeight.SemiBold,
                            )
                        }
                    }

                    // 顶部悬浮微光状态与实时鉴伪胶囊层
                    Column(
                        modifier = Modifier
                            .align(Alignment.TopCenter)
                            .fillMaxWidth()
                            .padding(top = contentPadding.calculateTopPadding() + 4.dp)
                            .padding(horizontal = 14.dp),
                        verticalArrangement = Arrangement.spacedBy(10.dp),
                    ) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            SafeFrostedOverlayPill(
                                shape = CircleShape,
                                containerColor = Color(0xCC0F172A),
                            ) {
                                Text(
                                    text = "${page + 1} / ${videos.size} · ${settings.effectiveTier.displayName}",
                                    color = Color.White,
                                    fontSize = 12.sp,
                                    fontFamily = FontFamily.Monospace,
                                    fontWeight = FontWeight.Medium,
                                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 7.dp),
                                )
                            }

                            Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
                                SafeFrostedOverlayPill(
                                    shape = CircleShape,
                                    containerColor = if (isMutedDemo) Color(0xCC0F172A) else Color(0xDD059669),
                                    onClick = { isMutedDemo = !isMutedDemo },
                                ) {
                                    Text(
                                        text = if (isMutedDemo) "🔇 静音演示" else "🔊 已开声",
                                        color = Color.White,
                                        fontSize = 11.5.sp,
                                        fontWeight = FontWeight.SemiBold,
                                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 7.dp),
                                    )
                                }
                                SafeFrostedOverlayPill(
                                    shape = CircleShape,
                                    containerColor = Color(0xDD1D4ED8),
                                    onClick = onAddVideos,
                                ) {
                                    Row(
                                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 7.dp),
                                        verticalAlignment = Alignment.CenterVertically,
                                        horizontalArrangement = Arrangement.spacedBy(4.dp),
                                    ) {
                                        SfIcon(
                                            systemName = "plus",
                                            contentDescription = null,
                                            tint = Color.White,
                                            size = 12.dp,
                                            weight = FontWeight.SemiBold,
                                        )
                                        Text(
                                            text = "换/添视频",
                                            color = Color.White,
                                            fontSize = 12.sp,
                                            fontWeight = FontWeight.SemiBold,
                                        )
                                    }
                                }
                            }
                        }

                        // 检测中微光扫描胶囊
                        MistVisibility(visible = analyzingIndex == page && report == null, maxBlurDp = 8.dp) {
                            SafeFrostedOverlayPill(
                                modifier = Modifier.fillMaxWidth(),
                                shape = RoundedCornerShape(20.dp),
                                containerColor = Color(0xCC0F172A),
                            ) {
                                Row(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .padding(horizontal = 14.dp, vertical = 12.dp),
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                                ) {
                                    CircularProgressIndicator(
                                        modifier = Modifier.size(18.dp),
                                        strokeWidth = 2.dp,
                                        color = SilverEyeColors.TechBlueBright,
                                    )
                                    Text(
                                        text = "正在离线分析画面、人声与字幕…",
                                        fontSize = 13.sp,
                                        color = Color.White,
                                        fontWeight = FontWeight.Medium,
                                    )
                                }
                            }
                        }

                        // 已出结果：安全微光结论胶囊
                        if (report != null) {
                            val v = report.verdict
                            val vis = verdictVisualOf(v.level)
                            val sensory = SensoryCompensationFormatter.format(report)
                            val key = "feed_${report.id}"
                            SafeFrostedOverlayPill(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .sharedBounds(
                                        sharedContentState = rememberSharedContentState(key = "card_$key"),
                                        animatedVisibilityScope = animatedVisibilityScope,
                                        boundsTransform = LiquidMotion.SharedBoundsTransform,
                                    ),
                                shape = RoundedCornerShape(22.dp),
                                containerColor = Color(0xD90F172A),
                                borderColor = vis.accent.copy(alpha = 0.55f),
                                onClick = {
                                    hapticManager.cancel()
                                    onOpenReportDetail(report, "feed")
                                },
                            ) {
                                Column(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .padding(horizontal = 14.dp, vertical = 12.dp),
                                    verticalArrangement = Arrangement.spacedBy(6.dp),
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
                                                .background(vis.accent.copy(alpha = 0.88f))
                                                .padding(horizontal = 9.dp, vertical = 3.dp),
                                            verticalAlignment = Alignment.CenterVertically,
                                            horizontalArrangement = Arrangement.spacedBy(4.dp),
                                        ) {
                                            Text(
                                                text = if (isDeveloperMode) vis.shortTag else sensory.statusBadge,
                                                color = Color.White,
                                                fontSize = 11.sp,
                                                fontWeight = FontWeight.Bold,
                                            )
                                        }

                                        Row(
                                            verticalAlignment = Alignment.CenterVertically,
                                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                                        ) {
                                            Text(
                                                text = if (isDeveloperMode) "点击展开详情" else sensory.capsuleStage2Issue,
                                                color = Color(0xFF7DD3FC),
                                                fontSize = 11.sp,
                                                fontWeight = FontWeight.SemiBold,
                                            )
                                            Box(
                                                modifier = Modifier
                                                    .size(32.dp)
                                                    .clip(CircleShape)
                                                    .background(Color.White.copy(alpha = 0.16f))
                                                    .springPress(onClick = { onSpeak("${sensory.mainTitle}。${sensory.calmGuidance}") }),
                                                contentAlignment = Alignment.Center,
                                            ) {
                                                SfIcon(
                                                    systemName = "speaker.wave.2.fill",
                                                    contentDescription = "按需朗读",
                                                    tint = Color.White,
                                                    size = 14.dp,
                                                    weight = FontWeight.SemiBold,
                                                )
                                            }
                                        }
                                    }

                                    Text(
                                        text = if (isDeveloperMode) v.headline else sensory.mainTitle,
                                        fontSize = 16.sp,
                                        fontWeight = FontWeight.Bold,
                                        color = Color.White,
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
                                        fontSize = 12.5.sp,
                                        color = Color.White.copy(alpha = 0.86f),
                                        maxLines = 2,
                                        overflow = TextOverflow.Ellipsis,
                                    )

                                    if (!isDeveloperMode && sensory.liveSubtitle.isNotBlank()) {
                                        Box(
                                            modifier = Modifier
                                                .fillMaxWidth()
                                                .clip(RoundedCornerShape(10.dp))
                                                .background(Color.Black.copy(alpha = 0.28f))
                                                .padding(horizontal = 9.dp, vertical = 6.dp),
                                        ) {
                                            JournalHighlightedText(
                                                text = "🎙 ${sensory.liveSubtitle}",
                                                keywords = sensory.highlightedWords,
                                                fontSize = 12.sp,
                                                lineHeight = 17.sp,
                                                baseColor = Color.White.copy(alpha = 0.94f),
                                                markerColor = JournalColors.MarkerCoral.copy(alpha = 0.72f),
                                                underlineColor = Color(0xFFFFE4E6),
                                                maxLines = 2,
                                            )
                                        }
                                    }

                                    if (isDeveloperMode) {
                                        val t = report.telemetry
                                        val pv = v.visionProbGated?.let { "${"%.1f".format(it * 100f)}%" } ?: "--"
                                        val pa = v.audioProbGated?.let { "${"%.1f".format(it * 100f)}%" } ?: "--"
                                        Text(
                                            text = "DEV | 画 $pv · 音 $pa · ${report.text?.sceneName ?: "--"} | ${t.totalMs}ms · ${t.pssMemoryMb.toInt()}MB ${t.batteryTempC}°C",
                                            fontSize = 10.sp,
                                            fontFamily = FontFamily.Monospace,
                                            color = Color.White.copy(alpha = 0.68f),
                                        )
                                    }
                                }
                            }
                        }
                    }

                    // 底部细进度条（紧贴悬浮玻璃 Dock 上方）
                    if (isCurrent) {
                        LinearProgressIndicator(
                            progress = { playbackProgress },
                            modifier = Modifier
                                .align(Alignment.BottomCenter)
                                .fillMaxWidth()
                                .padding(bottom = contentPadding.calculateBottomPadding() - 4.dp)
                                .padding(horizontal = 24.dp)
                                .height(3.dp)
                                .clip(CircleShape),
                            color = SilverEyeColors.TechBlueBright,
                            trackColor = Color.White.copy(alpha = 0.22f),
                        )
                    }
                }
            }
        }
    }
}
