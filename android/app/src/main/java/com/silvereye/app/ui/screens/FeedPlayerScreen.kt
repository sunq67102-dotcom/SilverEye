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
) {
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
                    text = "本机短视频连播实测台",
                    fontSize = 20.sp,
                    fontWeight = FontWeight.Bold,
                    color = SilverEyeColors.InkPrimary,
                    modifier = Modifier.align(Alignment.CenterHorizontally),
                )
                Spacer(Modifier.height(8.dp))
                Text(
                    text = "一次从相册导入多条短视频，上下滑动沉浸连播；每次切视频自动清空旧结果并离线运行全链路鉴伪。",
                    fontSize = 14.sp,
                    lineHeight = 21.sp,
                    color = SilverEyeColors.InkSecondary,
                )
                Spacer(Modifier.height(20.dp))
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(52.dp)
                        .clip(RoundedCornerShape(16.dp))
                        .background(SilverEyeColors.TechBlue)
                        .springPress(onClick = onAddVideos),
                    contentAlignment = Alignment.Center,
                ) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        SfIcon(
                            systemName = "plus",
                            contentDescription = null,
                            tint = Color.White,
                            size = 16.dp,
                            weight = FontWeight.SemiBold,
                        )
                        Text(
                            text = "从相册导入多条短视频",
                            color = Color.White,
                            fontSize = 16.sp,
                            fontWeight = FontWeight.SemiBold,
                        )
                    }
                }
            }
        }
        return
    }

    val context = LocalContext.current
    val pagerState = rememberPagerState(pageCount = { videos.size })
    val reportsByIndex = remember { mutableStateMapOf<Int, FullDetectionReport>() }
    var analyzingIndex by remember { mutableStateOf<Int?>(null) }
    var isPaused by remember { mutableStateOf(false) }
    var playbackProgress by remember { mutableFloatStateOf(0f) }

    val exoPlayer = remember {
        ExoPlayer.Builder(context).build().apply {
            repeatMode = Player.REPEAT_MODE_ONE
            playWhenReady = true
        }
    }

    DisposableEffect(Unit) {
        onDispose { exoPlayer.release() }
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

    // 切换页面 -> 立即切播 + 清除旧状态 + 若未检测则异步离线推理
    LaunchedEffect(pagerState.currentPage, videos) {
        val page = pagerState.currentPage
        val uri = videos.getOrNull(page) ?: return@LaunchedEffect
        isPaused = false
        exoPlayer.setMediaItem(MediaItem.fromUri(uri))
        exoPlayer.prepare()
        exoPlayer.playWhenReady = true

        if (!reportsByIndex.containsKey(page)) {
            analyzingIndex = page
            val rep = runCatching {
                coordinator.analyzeVideoUri(uri, sourceLabel = "连播视频 #${page + 1}")
            }.getOrNull()
            if (rep != null) {
                reportsByIndex[page] = rep
                if (settings.ttsAutoReadHighRisk && rep.verdict.level == VerdictLevel.HIGH && pagerState.currentPage == page) {
                    onSpeak(rep.verdict.headline)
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

                    // 暂停时居中雾聚浮现液态玻璃播放钮
                    MistVisibility(
                        visible = isCurrent && isPaused,
                        modifier = Modifier.align(Alignment.Center),
                        maxBlurDp = 16.dp,
                    ) {
                        FloatingGlassCapsule(
                            modifier = Modifier.size(68.dp),
                            shape = CircleShape,
                            material = NavigationGlassMaterial.Clear,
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

                    // 顶部悬浮液态玻璃状态与实时鉴伪胶囊层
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
                            FloatingGlassCapsule(
                                shape = CircleShape,
                                material = NavigationGlassMaterial.Clear,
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

                            FloatingGlassCapsule(
                                shape = CircleShape,
                                surfaceTint = SilverEyeColors.TechBlue.copy(alpha = 0.85f),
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

                        // 检测中雾聚玻璃扫描胶囊
                        MistVisibility(visible = analyzingIndex == page && report == null, maxBlurDp = 12.dp) {
                            FloatingGlassCapsule(
                                modifier = Modifier.fillMaxWidth(),
                                shape = RoundedCornerShape(20.dp),
                                material = NavigationGlassMaterial.Clear,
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

                        // 已出结果：悬浮液态玻璃结论胶囊（点击通过共享元素平滑展开为完整详情页！）
                        if (report != null) {
                            val v = report.verdict
                            val vis = verdictVisualOf(v.level)
                            val key = "feed_${report.id}"
                            FloatingGlassCapsule(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .sharedBounds(
                                        sharedContentState = rememberSharedContentState(key = "card_$key"),
                                        animatedVisibilityScope = animatedVisibilityScope,
                                        boundsTransform = LiquidMotion.SharedBoundsTransform,
                                    ),
                                shape = RoundedCornerShape(22.dp),
                                material = NavigationGlassMaterial.RegularMedium,
                                onClick = { onOpenReportDetail(report, "feed") },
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
                                                .background(vis.accent.copy(alpha = 0.22f))
                                                .padding(horizontal = 9.dp, vertical = 3.dp),
                                            verticalAlignment = Alignment.CenterVertically,
                                            horizontalArrangement = Arrangement.spacedBy(4.dp),
                                        ) {
                                            SfIcon(
                                                systemName = vis.iconName,
                                                contentDescription = null,
                                                tint = Color.White,
                                                size = 11.dp,
                                                weight = FontWeight.SemiBold,
                                            )
                                            Text(
                                                text = vis.shortTag,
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
                                                text = "点击展开详情",
                                                color = SilverEyeColors.TechBlueBright,
                                                fontSize = 11.sp,
                                                fontWeight = FontWeight.SemiBold,
                                            )
                                            FloatingGlassIconButton(
                                                systemIcon = "speaker.wave.2.fill",
                                                contentDescription = "播报",
                                                onClick = { onSpeak("${v.headline}。${v.elderAdvice}") },
                                                tint = Color.White,
                                                size = 32.dp,
                                                iconSize = 14.dp,
                                                surfaceTint = Color(0x66FFFFFF),
                                            )
                                        }
                                    }

                                    Text(
                                        text = v.headline,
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
                                        text = v.elderAdvice,
                                        fontSize = 13.sp,
                                        color = Color.White.copy(alpha = 0.84f),
                                        maxLines = 2,
                                        overflow = TextOverflow.Ellipsis,
                                    )

                                    if (isDeveloperMode) {
                                        val t = report.telemetry
                                        val pv = v.visionProbGated?.let { "${(it * 100).toInt()}%" } ?: "--"
                                        val pa = v.audioProbGated?.let { "${(it * 100).toInt()}%" } ?: "--"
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
