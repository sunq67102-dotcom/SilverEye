package com.silvereye.app

import android.Manifest
import android.app.Activity
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Color as AndroidColor
import android.media.projection.MediaProjectionManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.PowerManager
import android.provider.Settings
import android.speech.tts.TextToSpeech
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.PredictiveBackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.ExperimentalSharedTransitionApi
import androidx.compose.animation.SharedTransitionLayout
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.scaleOut
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.asPaddingValues
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.navigationBars
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBars
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import com.silvereye.app.accessibility.HapticAlertManager
import com.silvereye.app.config.AppMode
import com.silvereye.app.model.FullDetectionReport
import com.silvereye.app.service.FloatingGuardService
import com.silvereye.app.service.SilverEyeAccessibilityService
import com.silvereye.app.ui.motion.DockTabSpec
import com.silvereye.app.ui.motion.FloatingGlassActionPill
import com.silvereye.app.ui.motion.FloatingGlassCapsule
import com.silvereye.app.ui.motion.FloatingGlassDock
import com.silvereye.app.ui.motion.FloatingGlassIconButton
import com.silvereye.app.ui.motion.LiquidMotion
import com.silvereye.app.ui.motion.MistVisibility
import com.silvereye.app.ui.motion.ModeSwitchGlassPill
import com.silvereye.app.ui.motion.mistLayer
import com.silvereye.app.ui.screens.FeedPlayerScreen
import com.silvereye.app.ui.screens.GuardHomeScreen
import com.silvereye.app.ui.screens.InspectScreen
import com.silvereye.app.ui.screens.PermissionStatus
import com.silvereye.app.ui.screens.PermissionsDetailScreen
import com.silvereye.app.ui.screens.ReportDetailScreen
import com.silvereye.app.ui.screens.SettingsScreen
import com.silvereye.app.ui.theme.SilverEyeColors
import com.silvereye.app.ui.theme.SilverEyeTheme
import io.github.neoruaa.glasmio.glass.GlasmioBackdropHost
import io.github.neoruaa.glasmio.glass.GlasmioBackdropProvider
import io.github.neoruaa.glasmio.glass.GlassEmphasis
import io.github.neoruaa.glasmio.icons.SfIcon
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.launch
import java.util.Locale

class MainActivity : ComponentActivity() {

    companion object {
        /** 标记银龄慧眼自身主界面是否处于前台，供悬浮守护服务在未开无障碍时也自动待机，绝不自扫自报警。 */
        @Volatile
        var isSelfAppForeground: Boolean = false
    }

    private var tts: TextToSpeech? = null
    private var ttsReady = false
    private var pendingSpeakText: String? = null
    private val pendingShareUri = mutableStateOf<Pair<Uri, String>?>(null)
    private val resumeTick = mutableIntStateOf(0)

    private fun initTtsEngine() {
        runCatching { tts?.stop(); tts?.shutdown() }
        ttsReady = false
        tts = TextToSpeech(applicationContext) { status ->
            if (status == TextToSpeech.SUCCESS) {
                val engine = tts ?: return@TextToSpeech
                val candidates = listOf(Locale.SIMPLIFIED_CHINESE, Locale.CHINESE, Locale.getDefault())
                for (loc in candidates) {
                    val res = engine.setLanguage(loc)
                    if (res != TextToSpeech.LANG_MISSING_DATA && res != TextToSpeech.LANG_NOT_SUPPORTED) {
                        break
                    }
                }
                engine.setSpeechRate(0.95f)
                ttsReady = true
                val queued = pendingSpeakText
                if (!queued.isNullOrBlank()) {
                    pendingSpeakText = null
                    engine.speak(queued, TextToSpeech.QUEUE_FLUSH, null, "se_ui")
                }
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge(
            statusBarStyle = SystemBarStyle.light(AndroidColor.TRANSPARENT, AndroidColor.TRANSPARENT),
            navigationBarStyle = SystemBarStyle.light(AndroidColor.TRANSPARENT, AndroidColor.TRANSPARENT),
        )
        initTtsEngine()
        handleShareIntent(intent)

        val app = application as SilverEyeApplication
        setContent {
            SilverEyeTheme {
                SilverEyeRootApp(
                    activity = this,
                    app = app,
                    resumeTick = resumeTick.intValue,
                    pendingShare = pendingShareUri.value,
                    onConsumeShare = { pendingShareUri.value = null },
                    onSpeak = { text ->
                        if (ttsReady && tts != null) {
                            tts?.speak(text, TextToSpeech.QUEUE_FLUSH, null, "se_ui")
                        } else {
                            // 若首次绑定因系统延迟失败，点击时尝试重新初始化并立即播报
                            pendingSpeakText = text
                            initTtsEngine()
                            Toast.makeText(this, "正在唤醒系统语音播报…", Toast.LENGTH_SHORT).show()
                        }
                    },
                )
            }
        }
    }

    override fun onResume() {
        super.onResume()
        isSelfAppForeground = true
        // 从系统权限设置页返回时自动刷新权限状态，无需手动切换页面
        resumeTick.intValue++
    }

    override fun onPause() {
        super.onPause()
        isSelfAppForeground = false
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        handleShareIntent(intent)
    }

    private fun handleShareIntent(intent: Intent?) {
        if (intent?.action == Intent.ACTION_SEND) {
            val mime = intent.type ?: ""
            @Suppress("DEPRECATION")
            val uri = intent.getParcelableExtra<Uri>(Intent.EXTRA_STREAM)
            if (uri != null) {
                pendingShareUri.value = Pair(uri, mime)
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        runCatching { tts?.stop(); tts?.shutdown() }
    }
}

/** 应用内主层与二级共享元素详情路由定义。 */
private sealed interface AppRoute {
    data object Tabs : AppRoute
    data class ReportDetail(val report: FullDetectionReport, val sharedKeyPrefix: String) : AppRoute
    data object PermissionsDetail : AppRoute
}

@OptIn(ExperimentalSharedTransitionApi::class)
@Composable
private fun SilverEyeRootApp(
    activity: ComponentActivity,
    app: SilverEyeApplication,
    resumeTick: Int,
    pendingShare: Pair<Uri, String>?,
    onConsumeShare: () -> Unit,
    onSpeak: (String) -> Unit,
) {
    val scope = rememberCoroutineScope()
    val density = LocalDensity.current
    val settings by app.settingsRepo.state.collectAsState()
    val modelsReady by app.coordinator.isWarm.collectAsState()
    val history by app.coordinator.history.collectAsState()
    val guardRunning by FloatingGuardService.running.collectAsState()
    val liveReport by FloatingGuardService.latestLiveReport.collectAsState()
    val a11ySnap by SilverEyeAccessibilityService.snapshot.collectAsState()

    var currentTab by remember { mutableIntStateOf(0) }
    var currentRoute by remember { mutableStateOf<AppRoute>(AppRoute.Tabs) }
    var feedVideos by remember { mutableStateOf<List<Uri>>(emptyList()) }
    var inspectReport by remember { mutableStateOf<FullDetectionReport?>(null) }
    var isAnalyzing by remember { mutableStateOf(false) }
    var statusMessage by remember { mutableStateOf("") }
    var pendingManualText by remember { mutableStateOf("") }
    var permTick by remember { mutableIntStateOf(0) }
    var cloudHealthText by remember { mutableStateOf("") }
    var isTestingCloud by remember { mutableStateOf(false) }

    // 保留各 Tab 滚动位置，切换页面不丢上下文
    val homeScroll = rememberScrollState()
    val inspectScroll = rememberScrollState()
    val settingsScroll = rememberScrollState()

    // 可预测性返回（Predictive Back）实时手势状态
    val backProgress = remember { Animatable(0f) }
    var backSwipeEdge by remember { mutableIntStateOf(0) }

    val isDev = settings.appMode == AppMode.DEVELOPER
    val isInDetail = currentRoute !is AppRoute.Tabs
    var isBuiltInDemoStageActive by remember { mutableStateOf(false) }
    val isImmersiveDarkFeed = currentRoute is AppRoute.Tabs && currentTab == 1 && (feedVideos.isNotEmpty() || isBuiltInDemoStageActive)

    // 根据是否处于深色沉浸视频页动态切换状态栏图标亮度
    LaunchedEffect(isImmersiveDarkFeed) {
        if (isImmersiveDarkFeed) {
            activity.enableEdgeToEdge(
                statusBarStyle = SystemBarStyle.dark(AndroidColor.TRANSPARENT),
                navigationBarStyle = SystemBarStyle.dark(AndroidColor.TRANSPARENT),
            )
        } else {
            activity.enableEdgeToEdge(
                statusBarStyle = SystemBarStyle.light(AndroidColor.TRANSPARENT, AndroidColor.TRANSPARENT),
                navigationBarStyle = SystemBarStyle.light(AndroidColor.TRANSPARENT, AndroidColor.TRANSPARENT),
            )
        }
    }

    // 后台静默预热对应算力引擎（本地离线加载端侧 ONNX，云端模式则零本地加载并静默预热 Modal GPU）
    LaunchedEffect(settings.computeMode) {
        runCatching { app.coordinator.warmupModels() }
    }

    // 二级详情页可预测性返回：侧滑跟手缩放、位移、圆角浮起与悬浮交互层实时雾散
    PredictiveBackHandler(enabled = isInDetail) { progressFlow ->
        try {
            progressFlow.collect { event ->
                backSwipeEdge = event.swipeEdge
                backProgress.snapTo(event.progress.coerceIn(0f, 1f))
            }
            // 松手确认返回：立即切回主层，触发 SharedTransition 共享元素平滑飞回原卡片
            currentRoute = AppRoute.Tabs
            backProgress.snapTo(0f)
        } catch (_: CancellationException) {
            // 用户滑回边缘取消返回：物理弹簧丝滑弹回原位
            backProgress.animateTo(0f, LiquidMotion.spatialSpring())
        }
    }

    // 非首页 Tab 时的可预测性返回：侧滑跟手微缩雾散后返回“守护”主页
    PredictiveBackHandler(enabled = !isInDetail && currentTab != 0) { progressFlow ->
        try {
            progressFlow.collect { event ->
                backSwipeEdge = event.swipeEdge
                backProgress.snapTo(event.progress.coerceIn(0f, 1f))
            }
            currentTab = 0
            backProgress.snapTo(0f)
        } catch (_: CancellationException) {
            backProgress.animateTo(0f, LiquidMotion.spatialSpring())
        }
    }

    fun readPermStatus(): PermissionStatus {
        val overlay = Settings.canDrawOverlays(activity)
        val audio = ContextCompat.checkSelfPermission(activity, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED
        val media = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            ContextCompat.checkSelfPermission(activity, Manifest.permission.READ_MEDIA_VIDEO) == PackageManager.PERMISSION_GRANTED
        } else {
            ContextCompat.checkSelfPermission(activity, Manifest.permission.READ_EXTERNAL_STORAGE) == PackageManager.PERMISSION_GRANTED
        }
        val a11y = SilverEyeAccessibilityService.isServiceRunning || isAccessibilityEnabledInSettings(activity)
        val pm = activity.getSystemService(Context.POWER_SERVICE) as? PowerManager
        val batteryFree = pm?.isIgnoringBatteryOptimizations(activity.packageName) == true
        return PermissionStatus(overlay, a11y, audio, media, batteryFree)
    }

    val permStatus = remember(permTick, resumeTick, a11ySnap.connected) { readPermStatus() }

    val runtimePermLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions(),
    ) { permTick++ }

    val mediaProjLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.StartActivityForResult(),
    ) { res ->
        if (res.resultCode == Activity.RESULT_OK && res.data != null) {
            val svc = Intent(activity, FloatingGuardService::class.java).apply {
                action = FloatingGuardService.ACTION_START
                putExtra(FloatingGuardService.EXTRA_RESULT_CODE, res.resultCode)
                putExtra(FloatingGuardService.EXTRA_RESULT_DATA, res.data)
            }
            ContextCompat.startForegroundService(activity, svc)
        } else {
            Toast.makeText(activity, "已取消屏幕捕获授权", Toast.LENGTH_SHORT).show()
        }
    }

    val pickVideoLauncher = rememberLauncherForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri != null) {
            scope.launch {
                isAnalyzing = true
                statusMessage = "正在解码视频并执行 Vision + PP-OCRv4 + Audio + Paraformer ASR…"
                runCatching { app.coordinator.analyzeVideoUri(uri, pendingManualText) }
                    .onSuccess { inspectReport = it }
                    .onFailure { Toast.makeText(activity, "视频分析失败：${it.message}", Toast.LENGTH_LONG).show() }
                isAnalyzing = false
            }
        }
    }

    val pickImageLauncher = rememberLauncherForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri != null) {
            scope.launch {
                isAnalyzing = true
                statusMessage = "正在执行双视角视觉鉴伪与 PP-OCRv4 屏幕文字提取…"
                runCatching { app.coordinator.analyzeImageUri(uri, pendingManualText) }
                    .onSuccess { inspectReport = it }
                    .onFailure { Toast.makeText(activity, "图片分析失败：${it.message}", Toast.LENGTH_LONG).show() }
                isAnalyzing = false
            }
        }
    }

    val pickAudioLauncher = rememberLauncherForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri != null) {
            scope.launch {
                isAnalyzing = true
                statusMessage = "正在执行 VAD、抗压缩声学鉴伪与 Paraformer 中文转写…"
                runCatching { app.coordinator.analyzeAudioUri(uri, pendingManualText) }
                    .onSuccess { inspectReport = it }
                    .onFailure { Toast.makeText(activity, "音频分析失败：${it.message}", Toast.LENGTH_LONG).show() }
                isAnalyzing = false
            }
        }
    }

    val pickFeedVideosLauncher = rememberLauncherForActivityResult(ActivityResultContracts.GetMultipleContents()) { uris ->
        if (uris.isNotEmpty()) {
            feedVideos = uris
            currentRoute = AppRoute.Tabs
            currentTab = 1
        }
    }

    // 处理外部 App “分享到银龄慧眼”
    LaunchedEffect(pendingShare) {
        val pair = pendingShare ?: return@LaunchedEffect
        onConsumeShare()
        currentRoute = AppRoute.Tabs
        currentTab = 2
        isAnalyzing = true
        statusMessage = "收到外部分享媒体，正在启动离线全链路鉴伪…"
        val (uri, mime) = pair
        runCatching {
            when {
                mime.startsWith("video/") -> app.coordinator.analyzeVideoUri(uri, sourceLabel = "外部分享短视频")
                mime.startsWith("audio/") -> app.coordinator.analyzeAudioUri(uri, sourceLabel = "外部分享音频")
                else -> app.coordinator.analyzeImageUri(uri, sourceLabel = "外部分享图片")
            }
        }.onSuccess { inspectReport = it }
        isAnalyzing = false
    }

    fun requestAllRuntimePerms() {
        val list = mutableListOf(Manifest.permission.RECORD_AUDIO)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            list.add(Manifest.permission.POST_NOTIFICATIONS)
            list.add(Manifest.permission.READ_MEDIA_VIDEO)
            list.add(Manifest.permission.READ_MEDIA_IMAGES)
            list.add(Manifest.permission.READ_MEDIA_AUDIO)
        } else {
            list.add(Manifest.permission.READ_EXTERNAL_STORAGE)
        }
        runtimePermLauncher.launch(list.toTypedArray())
    }

    val statusTop = WindowInsets.statusBars.asPaddingValues().calculateTopPadding()
    val navBottom = WindowInsets.navigationBars.asPaddingValues().calculateBottomPadding()
    val pageContentPadding = PaddingValues(
        top = statusTop + 72.dp,
        bottom = navBottom + 96.dp,
    )

    val hapticPreviewer = remember { HapticAlertManager(activity.applicationContext) }
    val dockTabs = remember {
        listOf(
            DockTabSpec(0, "静鉴", "shield.fill"),
            DockTabSpec(1, "连播", "play.rectangle.fill"),
            DockTabSpec(2, "精检", "magnifyingglass"),
            DockTabSpec(3, "配置", "slider.horizontal.3"),
        )
    }

    val tabTitles = remember { listOf("静鉴", "静音连播台", "本地精检台", "系统配置") }
    val bp = backProgress.value
    val swipeSign = if (backSwipeEdge == 0) 1f else -1f

    // 严格双层架构：GlasmioBackdropHost 底层为纯平白灰蓝内容层，顶层为悬浮液态玻璃交互层
    GlasmioBackdropHost(
        modifier = Modifier
            .fillMaxSize()
            .background(if (isImmersiveDarkFeed) SilverEyeColors.VideoBackdrop else SilverEyeColors.Canvas),
        sampledContent = { _ ->
            SharedTransitionLayout(modifier = Modifier.fillMaxSize()) {
                val sharedScope = this
                AnimatedContent(
                    targetState = currentRoute,
                    modifier = Modifier.fillMaxSize(),
                    transitionSpec = {
                        (fadeIn(LiquidMotion.spatialSpring()) + scaleIn(LiquidMotion.spatialSpring(), initialScale = 0.975f)) togetherWith
                            (fadeOut(LiquidMotion.mistSpring()) + scaleOut(LiquidMotion.mistSpring(), targetScale = 0.975f))
                    },
                    label = "root_route_transition",
                ) { route ->
                    val routeAnimScope = this
                    when (route) {
                        AppRoute.Tabs -> {
                            // 主 Tab 间采用雾散/雾聚平滑转场，并响应非首页 Tab 的可预测性返回手势
                            val tabBackScale = 1f - bp * 0.06f
                            val tabBackTx = with(density) { (24.dp * bp * swipeSign).toPx() }
                            Box(
                                modifier = Modifier
                                    .fillMaxSize()
                                    .graphicsLayer {
                                        if (!isInDetail && bp > 0.001f) {
                                            scaleX = tabBackScale
                                            scaleY = tabBackScale
                                            translationX = tabBackTx
                                        }
                                    }
                                    .mistLayer(
                                        visibility = if (!isInDetail) (1f - bp * 0.45f) else 1f,
                                        maxBlurDp = 10.dp,
                                        minScale = 0.98f,
                                    ),
                            ) {
                                AnimatedContent(
                                    targetState = currentTab,
                                    transitionSpec = {
                                        (fadeIn(LiquidMotion.mistSpring()) + scaleIn(LiquidMotion.mistSpring(), initialScale = 0.97f)) togetherWith
                                            (fadeOut(LiquidMotion.mistSpring()) + scaleOut(LiquidMotion.mistSpring(), targetScale = 0.97f))
                                    },
                                    label = "tab_mist_transition",
                                ) { tabIdx ->
                                    val tabEnterMist = remember(tabIdx) { Animatable(0.35f) }
                                    LaunchedEffect(tabIdx) {
                                        tabEnterMist.animateTo(1f, LiquidMotion.mistSpring())
                                    }
                                    Box(
                                        modifier = Modifier
                                            .fillMaxSize()
                                            .mistLayer(
                                                visibility = tabEnterMist.value,
                                                maxBlurDp = 10.dp,
                                                minScale = 0.985f,
                                            ),
                                    ) {
                                        when (tabIdx) {
                                            0 -> GuardHomeScreen(
                                                settings = settings,
                                                isDeveloperMode = isDev,
                                                isGuardRunning = guardRunning,
                                                modelsReady = modelsReady,
                                                permStatus = permStatus,
                                                a11ySnapshot = a11ySnap,
                                                latestReport = liveReport,
                                                recentHistory = history,
                                                scrollState = homeScroll,
                                                contentPadding = pageContentPadding,
                                                sharedTransitionScope = sharedScope,
                                                animatedVisibilityScope = routeAnimScope,
                                                onToggleGuard = {
                                                    if (guardRunning) {
                                                        activity.stopService(Intent(activity, FloatingGuardService::class.java))
                                                    } else {
                                                        if (!Settings.canDrawOverlays(activity)) {
                                                            Toast.makeText(activity, "请先开启悬浮窗权限", Toast.LENGTH_SHORT).show()
                                                            activity.startActivity(
                                                                Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION, Uri.parse("package:${activity.packageName}")),
                                                            )
                                                            return@GuardHomeScreen
                                                        }
                                                        if (ContextCompat.checkSelfPermission(activity, Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
                                                            requestAllRuntimePerms()
                                                            return@GuardHomeScreen
                                                        }
                                                        val mpm = activity.getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
                                                        mediaProjLauncher.launch(mpm.createScreenCaptureIntent())
                                                    }
                                                },
                                                onOpenPermissions = { currentRoute = AppRoute.PermissionsDetail },
                                                onOpenFeed = { currentTab = 1 },
                                                onOpenInspect = { currentTab = 2 },
                                                onOpenReportDetail = { rep, prefix ->
                                                    currentRoute = AppRoute.ReportDetail(rep, prefix)
                                                },
                                            )

                                            1 -> FeedPlayerScreen(
                                                videos = feedVideos,
                                                settings = settings,
                                                isDeveloperMode = isDev,
                                                coordinator = app.coordinator,
                                                contentPadding = pageContentPadding,
                                                sharedTransitionScope = sharedScope,
                                                animatedVisibilityScope = routeAnimScope,
                                                onAddVideos = { pickFeedVideosLauncher.launch("video/*") },
                                                onSpeak = onSpeak,
                                                onOpenReportDetail = { rep, prefix ->
                                                    currentRoute = AppRoute.ReportDetail(rep, prefix)
                                                },
                                                isBuiltInStageActive = isBuiltInDemoStageActive,
                                                onSetBuiltInStageActive = { isBuiltInDemoStageActive = it },
                                            )

                                            2 -> InspectScreen(
                                                isDeveloperMode = isDev,
                                                isAnalyzing = isAnalyzing,
                                                statusMessage = statusMessage,
                                                report = inspectReport,
                                                history = history,
                                                scrollState = inspectScroll,
                                                contentPadding = pageContentPadding,
                                                sharedTransitionScope = sharedScope,
                                                animatedVisibilityScope = routeAnimScope,
                                                onPickVideo = { txt -> pendingManualText = txt; pickVideoLauncher.launch("video/*") },
                                                onPickImage = { txt -> pendingManualText = txt; pickImageLauncher.launch("image/*") },
                                                onPickAudio = { txt -> pendingManualText = txt; pickAudioLauncher.launch("audio/*") },
                                                onAnalyzeTextOnly = { txt ->
                                                    scope.launch {
                                                        isAnalyzing = true
                                                        statusMessage = "正在调用物理隔离 text_branch.onnx 分析场景与风险…"
                                                        runCatching { app.coordinator.analyzeTextOnly(txt) }
                                                            .onSuccess { inspectReport = it }
                                                        isAnalyzing = false
                                                    }
                                                },
                                                onOpenReportDetail = { rep, prefix ->
                                                    currentRoute = AppRoute.ReportDetail(rep, prefix)
                                                },
                                            )

                                            3 -> SettingsScreen(
                                                settings = settings,
                                                isDeveloperMode = isDev,
                                                historyCount = history.size,
                                                cloudHealthText = cloudHealthText,
                                                isTestingCloud = isTestingCloud,
                                                scrollState = settingsScroll,
                                                contentPadding = pageContentPadding,
                                                onSelectComputeMode = { mode ->
                                                    app.settingsRepo.setComputeMode(mode)
                                                    app.coordinator.resetLiveContext()
                                                    Toast.makeText(
                                                        activity,
                                                        if (mode == com.silvereye.app.config.ComputeMode.CLOUD_MODAL) {
                                                            "已切至云端 Modal GPU 模式（全模型云端计算）"
                                                        } else {
                                                            "已切回手机本地全离线模式"
                                                        },
                                                        Toast.LENGTH_SHORT,
                                                    ).show()
                                                },
                                                onUpdateCloudEndpoint = { app.settingsRepo.setCloudEndpointUrl(it) },
                                                onUpdateCloudToken = { app.settingsRepo.setCloudApiToken(it) },
                                                onToggleCloudFallback = { app.settingsRepo.setCloudFallbackToLocal(it) },
                                                onTestCloudHealth = {
                                                    scope.launch {
                                                        isTestingCloud = true
                                                        cloudHealthText = "正在唤醒 Modal Serverless GPU 容器（首次冷启动约 5–15 秒）…"
                                                        val h = app.coordinator.testCloudHealth()
                                                        cloudHealthText = if (h.ok) {
                                                            "✓ ${h.gpuName} 就绪 · 往返 ${h.rttMs}ms · ${h.models.size} 大模型在线 (${h.version})"
                                                        } else {
                                                            "✕ 连接失败 (${h.rttMs}ms)：${h.error ?: "未知错误"}"
                                                        }
                                                        isTestingCloud = false
                                                    }
                                                },
                                                onSelectTier = { app.settingsRepo.setPerformanceTier(it) },
                                                onSelectBackend = { app.settingsRepo.setBackend(it) },
                                                onToggleHaptic = { app.settingsRepo.setHapticAlertEnabled(it) },
                                                onToggleHapticRepeat = { app.settingsRepo.setHapticHighRiskRepeat(it) },
                                                onToggleJournalHighlight = { app.settingsRepo.setJournalVisualHighlight(it) },
                                                onToggleAlwaysSubtitles = { app.settingsRepo.setAlwaysOnSubtitles(it) },
                                                onPreviewHaptic = { sem, score -> hapticPreviewer.previewSemantic(sem, score) },
                                                onToggleTts = { app.settingsRepo.setTtsAutoRead(it) },
                                                onToggleAlertOnce = { app.settingsRepo.setAlertOncePerVideo(it) },
                                                onToggleMicFallback = { app.settingsRepo.setMicFallback(it) },
                                                onExportBenchmark = {
                                                    runCatching {
                                                        val file = app.coordinator.exportBenchmarkJson()
                                                        val uri = FileProvider.getUriForFile(activity, "${activity.packageName}.fileprovider", file)
                                                        val share = Intent(Intent.ACTION_SEND).apply {
                                                            type = "application/json"
                                                            putExtra(Intent.EXTRA_STREAM, uri)
                                                            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                                                        }
                                                        activity.startActivity(Intent.createChooser(share, "导出静鉴实验基准日志"))
                                                    }.onFailure {
                                                        Toast.makeText(activity, "导出失败：${it.message}", Toast.LENGTH_LONG).show()
                                                    }
                                                },
                                            )
                                        }
                                    }
                                }
                            }
                        }

                        is AppRoute.ReportDetail -> {
                            // 二级详情页响应 Predictive Back 跟手微缩、平移、圆角浮起
                            val detailScale = 1f - bp * 0.11f
                            val detailTx = with(density) { (34.dp * bp * swipeSign).toPx() }
                            val detailCorner = (28f * bp).dp
                            Box(
                                modifier = Modifier
                                    .fillMaxSize()
                                    .graphicsLayer {
                                        scaleX = detailScale
                                        scaleY = detailScale
                                        translationX = detailTx
                                    }
                                    .shadow(if (bp > 0.01f) 18.dp else 0.dp, RoundedCornerShape(detailCorner))
                                    .clip(RoundedCornerShape(detailCorner)),
                            ) {
                                ReportDetailScreen(
                                    report = route.report,
                                    sharedKeyPrefix = route.sharedKeyPrefix,
                                    isDeveloperMode = isDev,
                                    contentPadding = pageContentPadding,
                                    backProgress = bp,
                                    sharedTransitionScope = sharedScope,
                                    animatedVisibilityScope = routeAnimScope,
                                )
                            }
                        }

                        AppRoute.PermissionsDetail -> {
                            val detailScale = 1f - bp * 0.11f
                            val detailTx = with(density) { (34.dp * bp * swipeSign).toPx() }
                            val detailCorner = (28f * bp).dp
                            Box(
                                modifier = Modifier
                                    .fillMaxSize()
                                    .graphicsLayer {
                                        scaleX = detailScale
                                        scaleY = detailScale
                                        translationX = detailTx
                                    }
                                    .shadow(if (bp > 0.01f) 18.dp else 0.dp, RoundedCornerShape(detailCorner))
                                    .clip(RoundedCornerShape(detailCorner)),
                            ) {
                                PermissionsDetailScreen(
                                    permStatus = permStatus,
                                    contentPadding = pageContentPadding,
                                    backProgress = bp,
                                    sharedTransitionScope = sharedScope,
                                    animatedVisibilityScope = routeAnimScope,
                                    onRequestOverlay = {
                                        activity.startActivity(
                                            Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION, Uri.parse("package:${activity.packageName}")),
                                        )
                                    },
                                    onRequestAccessibility = {
                                        activity.startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS))
                                    },
                                    onRequestRuntimePerms = { requestAllRuntimePerms() },
                                    onRequestBatteryUnrestricted = {
                                        runCatching {
                                            val req = Intent(
                                                Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS,
                                                Uri.parse("package:${activity.packageName}"),
                                            )
                                            activity.startActivity(req)
                                        }.onFailure {
                                            activity.startActivity(Intent(Settings.ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS))
                                        }
                                    },
                                )
                            }
                        }
                    }
                }
            }
        },
        overlayContent = { backdrop ->
            // 严格仅在此处渲染悬浮液态玻璃交互层，实时采样底层平铺滚动内容
            GlasmioBackdropProvider(backdrop = backdrop) {
                Box(modifier = Modifier.fillMaxSize()) {
                    // 1. 顶部悬浮液态玻璃交互栏（主层与二级层之间采用雾散/雾聚替换，模式切换胶囊跨页常驻）
                    Row(
                        modifier = Modifier
                            .align(Alignment.TopCenter)
                            .fillMaxWidth()
                            .statusBarsPadding()
                            .padding(horizontal = 16.dp, vertical = 10.dp),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Box(modifier = Modifier.weight(1f)) {
                            // 主层左侧：悬浮玻璃品牌/页面标题胶囊
                            MistVisibility(
                                visible = !isInDetail,
                                maxBlurDp = 14.dp,
                                translationYDp = (-6).dp,
                            ) {
                                FloatingGlassCapsule(
                                    shape = CircleShape,
                                    surfaceTint = if (isImmersiveDarkFeed) Color(0x88101622) else null,
                                ) {
                                    Row(
                                        modifier = Modifier.padding(horizontal = 14.dp, vertical = 9.dp),
                                        verticalAlignment = Alignment.CenterVertically,
                                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                                    ) {
                                        Box(
                                            modifier = Modifier
                                                .size(8.dp)
                                                .clip(CircleShape)
                                                .background(
                                                    if (guardRunning) SilverEyeColors.TechBlue else SilverEyeColors.InkMuted.copy(alpha = 0.55f),
                                                ),
                                        )
                                        Text(
                                            text = tabTitles.getOrElse(currentTab) { "静鉴" },
                                            color = if (isImmersiveDarkFeed) Color.White else SilverEyeColors.InkPrimary,
                                            fontSize = 15.sp,
                                            fontWeight = FontWeight.Bold,
                                            maxLines = 1,
                                            overflow = TextOverflow.Ellipsis,
                                        )
                                    }
                                }
                            }

                            // 二级页左侧：悬浮圆形液态玻璃返回按钮 + 页名胶囊（随侧滑手势实时雾散）
                            MistVisibility(
                                visible = isInDetail,
                                maxBlurDp = 14.dp,
                                translationYDp = (-6).dp,
                                modifier = Modifier.mistLayer(
                                    visibility = if (isInDetail) (1f - bp * 0.9f) else 1f,
                                    maxBlurDp = 10.dp,
                                    minScale = 0.92f,
                                ),
                            ) {
                                Row(
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                                ) {
                                    FloatingGlassIconButton(
                                        systemIcon = "chevron.left",
                                        contentDescription = "返回",
                                        onClick = { currentRoute = AppRoute.Tabs },
                                        tint = SilverEyeColors.InkPrimary,
                                        size = 42.dp,
                                        iconSize = 17.dp,
                                    )
                                    FloatingGlassCapsule(shape = CircleShape) {
                                        Text(
                                            text = when (currentRoute) {
                                                is AppRoute.ReportDetail -> "检测报告详情"
                                                AppRoute.PermissionsDetail -> "守护权限体检"
                                                AppRoute.Tabs -> ""
                                            },
                                            color = SilverEyeColors.InkPrimary,
                                            fontSize = 14.sp,
                                            fontWeight = FontWeight.SemiBold,
                                            maxLines = 1,
                                            modifier = Modifier.padding(horizontal = 14.dp, vertical = 10.dp),
                                        )
                                    }
                                }
                            }
                        }

                        Spacer(Modifier.width(10.dp))

                        // 跨页面常驻的液态玻璃「守护 / 开发」模式切换胶囊（共享交互层，切页不重建！）
                        ModeSwitchGlassPill(
                            mode = settings.appMode,
                            onSelect = { app.settingsRepo.setAppMode(it) },
                            darkSurface = isImmersiveDarkFeed,
                        )
                    }

                    // 2. 底部悬浮液态玻璃导航 Dock（仅主层显示，进入二级页时自动雾散退隐）
                    MistVisibility(
                        visible = !isInDetail,
                        modifier = Modifier
                            .align(Alignment.BottomCenter)
                            .fillMaxWidth()
                            .navigationBarsPadding()
                            .padding(horizontal = 18.dp, vertical = 12.dp),
                        maxBlurDp = 16.dp,
                        minScale = 0.92f,
                        translationYDp = 18.dp,
                    ) {
                        FloatingGlassDock(
                            tabs = dockTabs,
                            selectedIndex = currentTab,
                            onSelect = {
                                currentTab = it
                                permTick++
                            },
                            darkBackdrop = isImmersiveDarkFeed,
                        )
                    }

                    // 3. 报告详情页底部悬浮液态玻璃语音播报主按钮（雾聚浮现，侧滑返回时实时雾散）
                    val detailReport = (currentRoute as? AppRoute.ReportDetail)?.report
                    MistVisibility(
                        visible = detailReport != null,
                        modifier = Modifier
                            .align(Alignment.BottomCenter)
                            .navigationBarsPadding()
                            .padding(horizontal = 24.dp, vertical = 16.dp)
                            .mistLayer(
                                visibility = if (detailReport != null) (1f - bp * 1.1f) else 1f,
                                maxBlurDp = 12.dp,
                                minScale = 0.90f,
                            ),
                        maxBlurDp = 16.dp,
                        minScale = 0.90f,
                        translationYDp = 18.dp,
                    ) {
                        if (detailReport != null) {
                            val v = detailReport.verdict
                            FloatingGlassActionPill(
                                label = "语音播报完整结论",
                                systemIcon = "speaker.wave.2.fill",
                                accentColor = SilverEyeColors.TechBlue,
                                onClick = { onSpeak("${v.headline}。${v.elderAdvice}") },
                            )
                        }
                    }
                }
            }
        },
    )
}

private fun isAccessibilityEnabledInSettings(context: Context): Boolean {
    val expected = "${context.packageName}/${SilverEyeAccessibilityService::class.java.name}"
    val enabled = Settings.Secure.getString(context.contentResolver, Settings.Secure.ENABLED_ACCESSIBILITY_SERVICES) ?: return false
    return enabled.split(':').any { it.equals(expected, ignoreCase = true) }
}
