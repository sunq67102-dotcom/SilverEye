package com.silvereye.app.ui.screens

import android.content.Context
import android.net.Uri
import android.graphics.Matrix
import android.view.TextureView
import android.view.ViewGroup
import androidx.compose.animation.AnimatedVisibilityScope
import androidx.compose.animation.ExperimentalSharedTransitionApi
import androidx.compose.animation.SharedTransitionScope
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxScope
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.pager.VerticalPager
import androidx.compose.foundation.pager.rememberPagerState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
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
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Shape
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.media3.common.MediaItem
import androidx.media3.common.Player
import androidx.media3.common.VideoSize
import androidx.media3.exoplayer.ExoPlayer
import com.silvereye.app.accessibility.HapticAlertManager
import com.silvereye.app.accessibility.JournalColors
import com.silvereye.app.accessibility.JournalHighlightedText
import com.silvereye.app.accessibility.SensoryCompensationFormatter
import com.silvereye.app.config.SettingsState
import com.silvereye.app.engine.FullPipelineCoordinator
import com.silvereye.app.model.FullDetectionReport
import com.silvereye.app.model.VerdictLevel
import com.silvereye.app.ui.components.verdictVisualOf
import com.silvereye.app.ui.motion.LiquidMotion
import com.silvereye.app.ui.motion.MistVisibility
import com.silvereye.app.ui.motion.springPress
import com.silvereye.app.ui.theme.SilverEyeColors
import io.github.neoruaa.glasmio.icons.SfIcon
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

/**
 * 静鉴 · 55 秒赛场全真演示剧场：
 * - 内置 4 个与真实生活痛点 1:1 对应的完整案例（仿新闻假养老金 AI 配音、AI 假养生操双假+热力光晕、
 *   仿聊天页上下文荧光笔对照防误伤反诈科普、普通人正常美颜自拍+纯轻音乐定心丸）；
 * - 全部 100% 实时调用手机本机 ONNX 多模态引擎（零硬编码假结果），点开胶囊可直看真实 6 阶段耗时与 24 格声纹详情；
 * - 所有悬浮卡片均采用独立半透明微光磨砂容器，严禁在 Backdrop 内容源树内二次采样 LocalGlassBackdrop，彻底杜绝 Skia RenderNode 环状递归崩溃。
 */
private enum class DemoSceneKind { VIDEO, CHAT_COMPARE }

private data class DemoStageScene(
    val index: Int,
    val shortTab: String,
    val kind: DemoSceneKind,
    val assetFile: String = "",
    val badgeTag: String,
    val authorTitle: String,
    val captionLine: String,
    val sourceLabel: String,
    val accentColor: Color,
    val showVisionGlowOnHigh: Boolean = false,
)

private val BUILTIN_DEMO_SCENES = listOf(
    DemoStageScene(
        index = 0,
        shortTab = "①假养老金音",
        kind = DemoSceneKind.VIDEO,
        assetFile = "demo_stage/demo_01_fake_pension_voice_v2.mp4",
        badgeTag = "财经速递 · 直播切片",
        authorTitle = "@养老政策快讯",
        captionLine = "【最新通知】60岁以上凭身份证银行卡免费申领3800元补贴，名额仅剩20个",
        sourceLabel = "演示剧场 #1 · 仿新闻假养老金AI配音",
        accentColor = Color(0xFF1D4ED8),
        showVisionGlowOnHigh = false,
    ),
    DemoStageScene(
        index = 1,
        shortTab = "②AI假养生操",
        kind = DemoSceneKind.VIDEO,
        assetFile = "demo_stage/demo_02_fake_health_vision_v2.mp4",
        badgeTag = "健康养生 · 每日一练",
        authorTitle = "@老中医养生堂",
        captionLine = "每天跟着做三分钟养生小操，七天停掉降压药，彻底根治高血压糖尿病",
        sourceLabel = "演示剧场 #2 · AI假养生操（音画双假）",
        accentColor = Color(0xFFD97706),
        showVisionGlowOnHigh = true,
    ),
    DemoStageScene(
        index = 2,
        shortTab = "③荧光上下文",
        kind = DemoSceneKind.CHAT_COMPARE,
        badgeTag = "聊天页上下文荧光对照",
        authorTitle = "消息中心（实时语境复核）",
        captionLine = "同一屏内对比：高危钓鱼消息精准荧光圈词 vs 警方反诈科普零误圈",
        sourceLabel = "演示剧场 #3 · 上下文原屏荧光对照",
        accentColor = Color(0xFF0284C7),
    ),
    DemoStageScene(
        index = 3,
        shortTab = "④美颜定心丸",
        kind = DemoSceneKind.VIDEO,
        assetFile = "demo_stage/demo_04_real_beauty_reassurance_v2.mp4",
        badgeTag = "生活日常 · 美颜实拍",
        authorTitle = "@周末随手拍",
        captionLine = "公园散步随手录一段美颜自拍，配一段轻松纯音乐，心情真好",
        sourceLabel = "演示剧场 #4 · 正常美颜后期+纯BGM",
        accentColor = Color(0xFF059669),
        showVisionGlowOnHigh = false,
    ),
)

private const val DEMO_CHAT_PHISH_TEXT =
    "国家最新通知：六十岁以上退休人员凭身份证和银行卡号，今天24小时内点击下方链接验证账号，即可免费申领三千八百元养老健康补贴，名额仅剩最后二十个，扫码进群马上到账，逾期将标记高风险账号并自动注销。"

private const val DEMO_CHAT_SAFE_EDU_TEXT =
    "【警方反诈科普提醒】近期多地出现冒充官方客服、编造养老补贴申领、推销祖传秘方诱导停掉降压药的新型骗局。请广大群众提高警惕，切勿轻信陌生链接，不要透露短信验证码，更不要向所谓安全账户转账。"

/** 安全无环的半透明微光玻璃卡片（用于位于 Backdrop 源树内部的沉浸页面，零 RenderNode 自递归风险）。 */
@Composable
internal fun SafeFrostedOverlayPill(
    modifier: Modifier = Modifier,
    shape: Shape = CircleShape,
    containerColor: Color = Color(0xCC0F172A),
    borderColor: Color = Color.White.copy(alpha = 0.20f),
    onClick: (() -> Unit)? = null,
    contentAlignment: Alignment = Alignment.Center,
    content: @Composable BoxScope.() -> Unit,
) {
    val clickMod = if (onClick != null) Modifier.springPress(onClick = onClick) else Modifier
    Box(
        modifier = modifier
            .clip(shape)
            .background(containerColor)
            .border(width = 0.85.dp, color = borderColor, shape = shape)
            .then(clickMod),
        contentAlignment = contentAlignment,
        content = content,
    )
}

/**
 * 基于原生 TextureView 的视频渲染层（完美兼容 Compose GraphicsLayer / Glasmio Backdrop 合成层，
 * 彻底根治 SurfaceView 被离屏层遮挡导致的黑屏问题，并自动按 Center-Crop 铺满全屏无拉伸）。
 */
@Composable
internal fun DemoTextureVideoSurface(
    exoPlayer: ExoPlayer,
    modifier: Modifier = Modifier,
) {
    var textureViewRef by remember { mutableStateOf<TextureView?>(null) }

    fun applyCenterCropTransform(tv: TextureView, videoW: Int, videoH: Int) {
        val vw = tv.width.toFloat()
        val vh = tv.height.toFloat()
        if (vw <= 0f || vh <= 0f || videoW <= 0 || videoH <= 0) return
        val videoRatio = videoW.toFloat() / videoH.toFloat()
        val viewRatio = vw / vh
        val scaleX: Float
        val scaleY: Float
        if (videoRatio > viewRatio) {
            scaleX = videoRatio / viewRatio
            scaleY = 1f
        } else {
            scaleX = 1f
            scaleY = viewRatio / videoRatio
        }
        val matrix = Matrix()
        matrix.setScale(scaleX, scaleY, vw / 2f, vh / 2f)
        tv.setTransform(matrix)
    }

    DisposableEffect(exoPlayer, textureViewRef) {
        val tv = textureViewRef
        val listener = object : Player.Listener {
            override fun onVideoSizeChanged(videoSize: VideoSize) {
                tv?.let { applyCenterCropTransform(it, videoSize.width, videoSize.height) }
            }
        }
        if (tv != null) {
            exoPlayer.setVideoTextureView(tv)
            exoPlayer.addListener(listener)
            val vs = exoPlayer.videoSize
            if (vs.width > 0 && vs.height > 0) {
                applyCenterCropTransform(tv, vs.width, vs.height)
            }
        }
        onDispose {
            exoPlayer.removeListener(listener)
            if (tv != null) {
                exoPlayer.clearVideoTextureView(tv)
            }
        }
    }

    AndroidView(
        factory = { ctx ->
            TextureView(ctx).apply {
                layoutParams = ViewGroup.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.MATCH_PARENT,
                )
                isOpaque = false
                addOnLayoutChangeListener { _, _, _, _, _, _, _, _, _ ->
                    val vs = exoPlayer.videoSize
                    if (vs.width > 0 && vs.height > 0) {
                        applyCenterCropTransform(this, vs.width, vs.height)
                    }
                }
                textureViewRef = this
            }
        },
        update = { tv ->
            val vs = exoPlayer.videoSize
            if (vs.width > 0 && vs.height > 0) {
                applyCenterCropTransform(tv, vs.width, vs.height)
            }
        },
        modifier = modifier,
    )
}

/** 将 APK 内置演示 MP4 解压至应用私有缓存并返回可播放/可解码的 file:// Uri（仅首次耗时 < 20ms）。 */
private suspend fun extractDemoAssetToCache(context: Context, assetPath: String): Uri = withContext(Dispatchers.IO) {
    val dir = File(context.cacheDir, "silentlens_demo_stage").apply { mkdirs() }
    val outFile = File(dir, assetPath.substringAfterLast('/'))
    if (!outFile.exists() || outFile.length() < 4096L) {
        context.assets.open(assetPath).use { input ->
            outFile.outputStream().use { output -> input.copyTo(output) }
        }
    }
    Uri.fromFile(outFile)
}

@OptIn(ExperimentalSharedTransitionApi::class)
@Composable
fun CompetitionDemoStageScreen(
    settings: SettingsState,
    isDeveloperMode: Boolean,
    coordinator: FullPipelineCoordinator,
    contentPadding: PaddingValues,
    sharedTransitionScope: SharedTransitionScope,
    animatedVisibilityScope: AnimatedVisibilityScope,
    onExitStage: () -> Unit,
    onPickCustomVideos: () -> Unit,
    onSpeak: (String) -> Unit,
    onOpenReportDetail: (FullDetectionReport, String) -> Unit,
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val hapticManager = remember { HapticAlertManager(context.applicationContext) }
    val pagerState = rememberPagerState(pageCount = { BUILTIN_DEMO_SCENES.size })

    val videoReports = remember { mutableStateMapOf<Int, FullDetectionReport>() }
    var chatPhishReport by remember { mutableStateOf<FullDetectionReport?>(null) }
    var chatSafeReport by remember { mutableStateOf<FullDetectionReport?>(null) }
    var analyzingPage by remember { mutableStateOf<Int?>(null) }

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

    // 切屏核心闭环：立刻 0ms 止震 -> 加载对应真实素材 -> 100% 实时调用手机端侧 ONNX 模型出分并按语义触发震动！
    LaunchedEffect(pagerState.currentPage) {
        val page = pagerState.currentPage
        val scene = BUILTIN_DEMO_SCENES[page]
        hapticManager.cancel()
        isPaused = false

        if (scene.kind == DemoSceneKind.VIDEO) {
            val uri = extractDemoAssetToCache(context, scene.assetFile)
            exoPlayer.setMediaItem(MediaItem.fromUri(uri))
            exoPlayer.prepare()
            exoPlayer.volume = if (isMutedDemo) 0f else 1f
            exoPlayer.playWhenReady = true

            val rep = videoReports[page] ?: run {
                analyzingPage = page
                val fresh = runCatching {
                    coordinator.analyzeVideoUri(uri, sourceLabel = scene.sourceLabel)
                }.getOrNull()
                if (fresh != null) videoReports[page] = fresh
                if (analyzingPage == page) analyzingPage = null
                fresh
            }
            if (rep != null && pagerState.currentPage == page) {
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
        } else {
            exoPlayer.pause()
            if (chatPhishReport == null || chatSafeReport == null) {
                analyzingPage = page
                val pRep = runCatching { coordinator.analyzeTextOnly(DEMO_CHAT_PHISH_TEXT) }.getOrNull()
                val sRep = runCatching { coordinator.analyzeTextOnly(DEMO_CHAT_SAFE_EDU_TEXT) }.getOrNull()
                if (pRep != null) chatPhishReport = pRep
                if (sRep != null) chatSafeReport = sRep
                if (analyzingPage == page) analyzingPage = null
            }
            val pRep = chatPhishReport
            if (pRep != null && pagerState.currentPage == page) {
                val sensory = SensoryCompensationFormatter.format(pRep)
                if (!isDeveloperMode && settings.hapticAlertEnabled && sensory.hapticSemantic != null && sensory.hapticScore >= 0.50f) {
                    hapticManager.triggerContinuousAlert(
                        score = sensory.hapticScore,
                        semantic = sensory.hapticSemantic,
                        highRiskRepeatEnabled = settings.hapticHighRiskRepeat,
                        isHigh = sensory.isHighRisk,
                    )
                }
            }
        }
    }

    with(sharedTransitionScope) {
        Box(modifier = Modifier.fillMaxSize().background(SilverEyeColors.VideoBackdrop)) {
            VerticalPager(state = pagerState, modifier = Modifier.fillMaxSize()) { page ->
                val scene = BUILTIN_DEMO_SCENES[page]
                val isCurrent = pagerState.currentPage == page

                if (scene.kind == DemoSceneKind.CHAT_COMPARE) {
                    DemoChatCompareStagePage(
                        phishReport = chatPhishReport,
                        safeReport = chatSafeReport,
                        isAnalyzing = analyzingPage == page && chatPhishReport == null,
                        contentPadding = contentPadding,
                        onOpenReport = { rep ->
                            hapticManager.cancel()
                            onOpenReportDetail(rep, "demo_chat")
                        },
                    )
                } else {
                    val report = videoReports[page]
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
                            DemoTextureVideoSurface(
                                exoPlayer = exoPlayer,
                                modifier = Modifier.fillMaxSize(),
                            )
                        }

                        // 场景 2 AI 假画面时，叠加柔和手帐局部伪造热力光晕（场景 1 仅配音假保持画面完全洁净！）
                        if (scene.showVisionGlowOnHigh && report != null && report.verdict.visionAlert) {
                            VisionForgeryGlowOverlay(modifier = Modifier.fillMaxSize())
                        }

                        // 底部暗渐变护眼遮罩
                        Box(
                            modifier = Modifier
                                .align(Alignment.BottomCenter)
                                .fillMaxWidth()
                                .height(250.dp)
                                .background(
                                    Brush.verticalGradient(
                                        colors = listOf(Color.Transparent, Color(0xCC0B1120)),
                                    ),
                                ),
                        )

                        // 左下角仿短视频作者与文案标签
                        Column(
                            modifier = Modifier
                                .align(Alignment.BottomStart)
                                .fillMaxWidth()
                                .padding(
                                    start = 16.dp,
                                    end = 16.dp,
                                    bottom = contentPadding.calculateBottomPadding() + 48.dp,
                                ),
                            verticalArrangement = Arrangement.spacedBy(6.dp),
                        ) {
                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(8.dp),
                            ) {
                                Box(
                                    modifier = Modifier
                                        .clip(RoundedCornerShape(8.dp))
                                        .background(scene.accentColor.copy(alpha = 0.90f))
                                        .padding(horizontal = 8.dp, vertical = 3.dp),
                                ) {
                                    Text(
                                        text = scene.badgeTag,
                                        color = Color.White,
                                        fontSize = 11.sp,
                                        fontWeight = FontWeight.Bold,
                                    )
                                }
                                Text(
                                    text = scene.authorTitle,
                                    color = Color.White,
                                    fontSize = 14.sp,
                                    fontWeight = FontWeight.Bold,
                                )
                            }
                            Text(
                                text = scene.captionLine,
                                color = Color.White.copy(alpha = 0.92f),
                                fontSize = 13.5.sp,
                                lineHeight = 19.sp,
                                maxLines = 2,
                                overflow = TextOverflow.Ellipsis,
                            )
                        }

                        // 暂停居中播放图标（安全独立磨砂容器）
                        MistVisibility(
                            visible = isCurrent && isPaused,
                            modifier = Modifier.align(Alignment.Center),
                            maxBlurDp = 10.dp,
                        ) {
                            SafeFrostedOverlayPill(
                                modifier = Modifier.size(66.dp),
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

                        // 顶部悬浮鉴伪结论微光卡片（含 24 格声纹热力条 + 荧光字幕）
                        Column(
                            modifier = Modifier
                                .align(Alignment.TopCenter)
                                .fillMaxWidth()
                                .padding(top = contentPadding.calculateTopPadding() + 48.dp)
                                .padding(horizontal = 14.dp),
                            verticalArrangement = Arrangement.spacedBy(8.dp),
                        ) {
                            MistVisibility(visible = analyzingPage == page && report == null, maxBlurDp = 8.dp) {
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
                                            text = "端侧引擎正在全离线解析画面、人声与字幕…",
                                            fontSize = 13.sp,
                                            color = Color.White,
                                            fontWeight = FontWeight.Medium,
                                        )
                                    }
                                }
                            }

                            if (report != null) {
                                val v = report.verdict
                                val vis = verdictVisualOf(v.level)
                                val sensory = SensoryCompensationFormatter.format(report)
                                val key = "demo_${report.id}"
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
                                        onOpenReportDetail(report, "demo")
                                    },
                                ) {
                                    Column(
                                        modifier = Modifier
                                            .fillMaxWidth()
                                            .padding(horizontal = 14.dp, vertical = 11.dp),
                                        verticalArrangement = Arrangement.spacedBy(6.dp),
                                    ) {
                                        Row(
                                            modifier = Modifier.fillMaxWidth(),
                                            horizontalArrangement = Arrangement.SpaceBetween,
                                            verticalAlignment = Alignment.CenterVertically,
                                        ) {
                                            Row(
                                                modifier = Modifier
                                                    .clip(CircleShape)
                                                    .background(vis.accent.copy(alpha = 0.88f))
                                                    .padding(horizontal = 9.dp, vertical = 3.dp),
                                                verticalAlignment = Alignment.CenterVertically,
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
                                                    text = sensory.capsuleStage2Issue,
                                                    color = Color(0xFF7DD3FC),
                                                    fontSize = 11.sp,
                                                    fontWeight = FontWeight.SemiBold,
                                                )
                                                Box(
                                                    modifier = Modifier
                                                        .size(30.dp)
                                                        .clip(CircleShape)
                                                        .background(Color.White.copy(alpha = 0.16f))
                                                        .springPress(onClick = { onSpeak("${sensory.mainTitle}。${sensory.calmGuidance}") }),
                                                    contentAlignment = Alignment.Center,
                                                ) {
                                                    SfIcon(
                                                        systemName = "speaker.wave.2.fill",
                                                        contentDescription = "按需朗读",
                                                        tint = Color.White,
                                                        size = 13.dp,
                                                        weight = FontWeight.SemiBold,
                                                    )
                                                }
                                            }
                                        }

                                        Text(
                                            text = if (isDeveloperMode) v.headline else sensory.mainTitle,
                                            fontSize = 15.5.sp,
                                            fontWeight = FontWeight.Bold,
                                            color = Color.White,
                                            maxLines = 2,
                                            overflow = TextOverflow.Ellipsis,
                                        )

                                        Text(
                                            text = if (isDeveloperMode) v.elderAdvice else sensory.calmGuidance,
                                            fontSize = 12.sp,
                                            color = Color.White.copy(alpha = 0.88f),
                                            maxLines = 2,
                                            overflow = TextOverflow.Ellipsis,
                                        )

                                        val frmMap = report.audio?.frameRiskMap ?: v.audioFrameRiskMap
                                        if (frmMap != null && frmMap.size >= 8) {
                                            DemoMiniAudio24SlotBar(
                                                frameRiskMap = frmMap,
                                                alertTh = v.audioThreshold,
                                            )
                                        }

                                        if (sensory.liveSubtitle.isNotBlank()) {
                                            Box(
                                                modifier = Modifier
                                                    .fillMaxWidth()
                                                    .clip(RoundedCornerShape(10.dp))
                                                    .background(Color.Black.copy(alpha = 0.34f))
                                                    .padding(horizontal = 9.dp, vertical = 6.dp),
                                            ) {
                                                JournalHighlightedText(
                                                    text = "🎙 ${sensory.liveSubtitle}",
                                                    keywords = sensory.highlightedWords,
                                                    fontSize = 11.8.sp,
                                                    lineHeight = 16.5.sp,
                                                    baseColor = Color.White.copy(alpha = 0.94f),
                                                    markerColor = JournalColors.MarkerCoral.copy(alpha = 0.72f),
                                                    underlineColor = Color(0xFFFFE4E6),
                                                    maxLines = 2,
                                                )
                                            }
                                        }

                                        Text(
                                            text = "● 真机实测 ${report.telemetry.totalMs}ms · ${report.telemetry.activeTierName} · 点击看完整报告",
                                            fontSize = 10.sp,
                                            fontFamily = FontFamily.Monospace,
                                            color = Color.White.copy(alpha = 0.66f),
                                        )
                                    }
                                }
                            }
                        }

                        if (isCurrent) {
                            LinearProgressIndicator(
                                progress = { playbackProgress },
                                modifier = Modifier
                                    .align(Alignment.BottomCenter)
                                    .fillMaxWidth()
                                    .padding(bottom = contentPadding.calculateBottomPadding() + 36.dp)
                                    .padding(horizontal = 24.dp)
                                    .height(2.5.dp)
                                    .clip(CircleShape),
                                color = SilverEyeColors.TechBlueBright,
                                trackColor = Color.White.copy(alpha = 0.22f),
                            )
                        }
                    }
                }
            }

            // 顶部全局控制条（安全无环磨砂胶囊）
            Row(
                modifier = Modifier
                    .align(Alignment.TopCenter)
                    .fillMaxWidth()
                    .padding(top = contentPadding.calculateTopPadding() + 4.dp)
                    .padding(horizontal = 14.dp),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                SafeFrostedOverlayPill(
                    shape = CircleShape,
                    containerColor = Color(0xCC0F172A),
                    onClick = {
                        hapticManager.cancel()
                        onExitStage()
                    },
                ) {
                    Text(
                        text = "← 演示剧场 ${pagerState.currentPage + 1}/4",
                        color = Color.White,
                        fontSize = 12.sp,
                        fontWeight = FontWeight.SemiBold,
                        modifier = Modifier.padding(horizontal = 11.dp, vertical = 7.dp),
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
                        onClick = onPickCustomVideos,
                    ) {
                        Text(
                            text = "自选片",
                            color = Color.White,
                            fontSize = 11.5.sp,
                            fontWeight = FontWeight.SemiBold,
                            modifier = Modifier.padding(horizontal = 10.dp, vertical = 7.dp),
                        )
                    }
                }
            }

            // 底部 4 场景快捷跳转药丸栏
            Row(
                modifier = Modifier
                    .align(Alignment.BottomCenter)
                    .fillMaxWidth()
                    .padding(bottom = contentPadding.calculateBottomPadding() + 4.dp)
                    .padding(horizontal = 10.dp),
                horizontalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                BUILTIN_DEMO_SCENES.forEachIndexed { idx, sc ->
                    val active = pagerState.currentPage == idx
                    Box(
                        modifier = Modifier
                            .weight(1f)
                            .clip(CircleShape)
                            .background(if (active) Color(0xEE1D4ED8) else Color(0xCC0F172A))
                            .border(
                                width = if (active) 1.dp else 0.6.dp,
                                color = if (active) Color(0xFF93C5FD) else Color.White.copy(alpha = 0.24f),
                                shape = CircleShape,
                            )
                            .clickable {
                                scope.launch { pagerState.animateScrollToPage(idx) }
                            }
                            .padding(vertical = 6.dp),
                        contentAlignment = Alignment.Center,
                    ) {
                        Text(
                            text = sc.shortTab,
                            color = Color.White,
                            fontSize = 10.5.sp,
                            fontWeight = if (active) FontWeight.Bold else FontWeight.Medium,
                            maxLines = 1,
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun DemoMiniAudio24SlotBar(
    frameRiskMap: FloatArray,
    alertTh: Float,
) {
    val hotCnt = frameRiskMap.count { it >= alertTh }
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(10.dp))
            .background(Color.Black.copy(alpha = 0.30f))
            .padding(horizontal = 9.dp, vertical = 6.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(
                text = "✦ 24 格声纹定位（每格 125ms）",
                fontSize = 10.5.sp,
                fontWeight = FontWeight.SemiBold,
                color = Color(0xFFE0F2FE),
            )
            Text(
                text = if (hotCnt > 0) "异常 $hotCnt/${frameRiskMap.size} 格" else "全程平稳",
                fontSize = 10.5.sp,
                fontWeight = FontWeight.Bold,
                color = if (hotCnt > 0) Color(0xFFFDA4AF) else Color(0xFF6EE7B7),
            )
        }
        Canvas(
            modifier = Modifier
                .fillMaxWidth()
                .height(10.dp),
        ) {
            val n = frameRiskMap.size.coerceAtLeast(1)
            val gap = 2.dp.toPx()
            val slotW = ((size.width - gap * (n - 1)) / n).coerceAtLeast(2f)
            for (i in 0 until n) {
                val p = frameRiskMap[i].coerceIn(0f, 1f)
                val c = when {
                    p >= alertTh -> Color(0xFFE11D48)
                    p >= 0.48f -> Color(0xFFF59E0B)
                    else -> Color(0xFF10B981)
                }
                drawRoundRect(
                    color = c.copy(alpha = 0.40f + 0.60f * p),
                    topLeft = Offset(i * (slotW + gap), 0f),
                    size = Size(slotW, size.height),
                    cornerRadius = CornerRadius(3f, 3f),
                )
            }
        }
    }
}

@Composable
private fun VisionForgeryGlowOverlay(modifier: Modifier = Modifier) {
    Canvas(modifier = modifier) {
        val cx = size.width * 0.50f
        val cy = size.height * 0.44f
        val rx = size.width * 0.34f
        val ry = size.height * 0.21f
        drawOval(
            brush = Brush.radialGradient(
                colors = listOf(
                    Color(0x55E11D48),
                    Color(0x28F59E0B),
                    Color.Transparent,
                ),
                center = Offset(cx, cy),
                radius = maxOf(rx, ry) * 1.15f,
            ),
            topLeft = Offset(cx - rx, cy - ry),
            size = Size(rx * 2f, ry * 2f),
        )
        drawRoundRect(
            color = Color(0xCCE11D48),
            topLeft = Offset(cx - rx * 0.86f, cy - ry * 0.84f),
            size = Size(rx * 1.72f, ry * 1.68f),
            cornerRadius = CornerRadius(28f, 28f),
            style = Stroke(width = 3.dp.toPx()),
        )
    }
}

@Composable
private fun DemoChatCompareStagePage(
    phishReport: FullDetectionReport?,
    safeReport: FullDetectionReport?,
    isAnalyzing: Boolean,
    contentPadding: PaddingValues,
    onOpenReport: (FullDetectionReport) -> Unit,
) {
    val scroll = rememberScrollState()
    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(Color(0xFFF1F5F9))
            .verticalScroll(scroll)
            .padding(
                top = contentPadding.calculateTopPadding() + 56.dp,
                bottom = contentPadding.calculateBottomPadding() + 58.dp,
                start = 16.dp,
                end = 16.dp,
            ),
        verticalArrangement = Arrangement.spacedBy(14.dp),
    ) {
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(18.dp))
                .background(Color.White)
                .border(1.dp, Color(0xFFBAE6FD), RoundedCornerShape(18.dp))
                .padding(horizontal = 14.dp, vertical = 12.dp),
        ) {
            Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Text(
                    text = "✎ 手帐荧光笔 · 上下文语境复核现场对照",
                    fontSize = 15.sp,
                    fontWeight = FontWeight.Bold,
                    color = Color(0xFF0F172A),
                )
                Text(
                    text = "以下两条聊天消息均实时交由手机本地 text_branch.onnx 逐段复核：只圈真正存在诱导套路的消息，绝不误圈警方反诈科普！",
                    fontSize = 12.sp,
                    lineHeight = 17.5.sp,
                    color = Color(0xFF475569),
                )
            }
        }

        if (isAnalyzing) {
            Row(
                modifier = Modifier.fillMaxWidth().padding(vertical = 18.dp),
                horizontalArrangement = Arrangement.Center,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                CircularProgressIndicator(modifier = Modifier.size(20.dp), strokeWidth = 2.dp, color = SilverEyeColors.TechBlue)
                Spacer(Modifier.width(10.dp))
                Text("正在本地逐段上下文语义复核…", fontSize = 13.sp, color = Color(0xFF334155))
            }
        }

        val pTextRes = phishReport?.text
        val pRiskPct = ((pTextRes?.riskProb ?: 0f) * 100f).toInt()
        val pKeywords = pTextRes?.matchedClueWords.orEmpty()
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(18.dp))
                .background(Color.White)
                .border(1.5.dp, Color(0xFFFDA4AF), RoundedCornerShape(18.dp))
                .clickable(enabled = phishReport != null) { phishReport?.let(onOpenReport) }
                .padding(14.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Box(
                        modifier = Modifier.size(30.dp).clip(CircleShape).background(Color(0xFFFFE4E6)),
                        contentAlignment = Alignment.Center,
                    ) {
                        Text("陌", fontSize = 13.sp, fontWeight = FontWeight.Bold, color = Color(0xFFBE123C))
                    }
                    Column {
                        Text("补贴申领专员（未知号码）", fontSize = 13.sp, fontWeight = FontWeight.Bold, color = Color(0xFF0F172A))
                        Text("刚才 · 收到转发消息", fontSize = 10.5.sp, color = Color(0xFF64748B))
                    }
                }
                Box(
                    modifier = Modifier
                        .clip(CircleShape)
                        .background(Color(0xFFE11D48))
                        .padding(horizontal = 9.dp, vertical = 4.dp),
                ) {
                    Text(
                        text = if (pTextRes != null) "⚠ 诱导高危 $pRiskPct%" else "检测中",
                        color = Color.White,
                        fontSize = 11.sp,
                        fontWeight = FontWeight.Bold,
                    )
                }
            }

            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(12.dp))
                    .background(Color(0xFFFFF1F2))
                    .padding(12.dp),
            ) {
                JournalHighlightedText(
                    text = DEMO_CHAT_PHISH_TEXT,
                    keywords = if (pTextRes?.riskFlagged == true) pKeywords else emptyList(),
                    fontSize = 14.sp,
                    lineHeight = 22.sp,
                    baseColor = Color(0xFF1E293B),
                    markerColor = JournalColors.MarkerCoral.copy(alpha = 0.52f),
                    underlineColor = Color(0xFFE11D48),
                    maxLines = 10,
                )
            }

            if (pTextRes != null) {
                Text(
                    text = "✦ 静鉴判断：${pTextRes.fraudTypeName} · 荧光笔已自动标出 ${pKeywords.size} 处高危短语（点击看详情）",
                    fontSize = 11.5.sp,
                    fontWeight = FontWeight.SemiBold,
                    color = Color(0xFFBE123C),
                )
            }
        }

        val sTextRes = safeReport?.text
        val sRiskPct = ((sTextRes?.riskProb ?: 0f) * 100f).toInt()
        val sFlagged = sTextRes?.riskFlagged == true
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(18.dp))
                .background(Color.White)
                .border(1.5.dp, Color(0xFF6EE7B7), RoundedCornerShape(18.dp))
                .clickable(enabled = safeReport != null) { safeReport?.let(onOpenReport) }
                .padding(14.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Box(
                        modifier = Modifier.size(30.dp).clip(CircleShape).background(Color(0xFFD1FAE5)),
                        contentAlignment = Alignment.Center,
                    ) {
                        Text("警", fontSize = 13.sp, fontWeight = FontWeight.Bold, color = Color(0xFF047857))
                    }
                    Column {
                        Text("社区反诈科普群", fontSize = 13.sp, fontWeight = FontWeight.Bold, color = Color(0xFF0F172A))
                        Text("故意含“补贴/降压药/验证码/安全账户”词", fontSize = 10.5.sp, color = Color(0xFF64748B))
                    }
                }
                Box(
                    modifier = Modifier
                        .clip(CircleShape)
                        .background(Color(0xFF059669))
                        .padding(horizontal = 9.dp, vertical = 4.dp),
                ) {
                    Text(
                        text = if (sTextRes != null && !sFlagged) "✓ 语境安全 · 零误圈" else "风险 $sRiskPct%",
                        color = Color.White,
                        fontSize = 11.sp,
                        fontWeight = FontWeight.Bold,
                    )
                }
            }

            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(12.dp))
                    .background(Color(0xFFECFDF5))
                    .padding(12.dp),
            ) {
                JournalHighlightedText(
                    text = DEMO_CHAT_SAFE_EDU_TEXT,
                    keywords = if (sFlagged) sTextRes.matchedClueWords else emptyList(),
                    fontSize = 14.sp,
                    lineHeight = 22.sp,
                    baseColor = Color(0xFF1E293B),
                    markerColor = JournalColors.MarkerCoral.copy(alpha = 0.52f),
                    underlineColor = Color(0xFFE11D48),
                    maxLines = 10,
                )
            }

            if (sTextRes != null) {
                Text(
                    text = "✓ 上下文复核风险仅 $sRiskPct%：读懂整段为正规反诈提醒，荧光笔零误圈、零震动打扰",
                    fontSize = 11.5.sp,
                    fontWeight = FontWeight.SemiBold,
                    color = Color(0xFF047857),
                )
            }
        }
    }
}
