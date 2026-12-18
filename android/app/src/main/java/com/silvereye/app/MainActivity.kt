package com.silvereye.app

import android.Manifest
import android.app.Activity
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.media.projection.MediaProjectionManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.Settings
import android.speech.tts.TextToSpeech
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.PlayCircle
import androidx.compose.material.icons.rounded.Search
import androidx.compose.material.icons.rounded.Security
import androidx.compose.material.icons.rounded.Tune
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.NavigationBarItemDefaults
import androidx.compose.material3.Scaffold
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
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import com.silvereye.app.config.AppMode
import com.silvereye.app.model.FullDetectionReport
import com.silvereye.app.service.FloatingGuardService
import com.silvereye.app.service.SilverEyeAccessibilityService
import com.silvereye.app.ui.components.ModeSwitchPill
import com.silvereye.app.ui.screens.FeedPlayerScreen
import com.silvereye.app.ui.screens.GuardHomeScreen
import com.silvereye.app.ui.screens.InspectScreen
import com.silvereye.app.ui.screens.PermissionStatus
import com.silvereye.app.ui.screens.SettingsScreen
import com.silvereye.app.ui.theme.SilverEyeColors
import com.silvereye.app.ui.theme.SilverEyeTheme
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
    private val pendingShareUri = mutableStateOf<Pair<Uri, String>?>(null)

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge(
            statusBarStyle = SystemBarStyle.light(android.graphics.Color.parseColor("#F4F1EA"), android.graphics.Color.parseColor("#F4F1EA")),
            navigationBarStyle = SystemBarStyle.light(android.graphics.Color.parseColor("#FCFBF8"), android.graphics.Color.parseColor("#FCFBF8")),
        )
        tts = TextToSpeech(this) { status ->
            if (status == TextToSpeech.SUCCESS) {
                tts?.language = Locale.SIMPLIFIED_CHINESE
                ttsReady = true
            }
        }
        handleShareIntent(intent)

        val app = application as SilverEyeApplication
        setContent {
            SilverEyeTheme {
                SilverEyeRootApp(
                    activity = this,
                    app = app,
                    pendingShare = pendingShareUri.value,
                    onConsumeShare = { pendingShareUri.value = null },
                    onSpeak = { text ->
                        if (ttsReady) {
                            tts?.speak(text, TextToSpeech.QUEUE_FLUSH, null, "se_ui")
                        } else {
                            Toast.makeText(this, "语音播报引擎初始化中", Toast.LENGTH_SHORT).show()
                        }
                    },
                )
            }
        }
    }

    override fun onResume() {
        super.onResume()
        isSelfAppForeground = true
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

@Composable
private fun SilverEyeRootApp(
    activity: ComponentActivity,
    app: SilverEyeApplication,
    pendingShare: Pair<Uri, String>?,
    onConsumeShare: () -> Unit,
    onSpeak: (String) -> Unit,
) {
    val scope = rememberCoroutineScope()
    val settings by app.settingsRepo.state.collectAsState()
    val modelsReady by app.coordinator.isWarm.collectAsState()
    val history by app.coordinator.history.collectAsState()
    val guardRunning by FloatingGuardService.running.collectAsState()
    val liveReport by FloatingGuardService.latestLiveReport.collectAsState()
    val a11ySnap by SilverEyeAccessibilityService.snapshot.collectAsState()

    var currentTab by remember { mutableIntStateOf(0) }
    var feedVideos by remember { mutableStateOf<List<Uri>>(emptyList()) }
    var inspectReport by remember { mutableStateOf<FullDetectionReport?>(null) }
    var isAnalyzing by remember { mutableStateOf(false) }
    var statusMessage by remember { mutableStateOf("") }
    var pendingManualText by remember { mutableStateOf("") }
    var permTick by remember { mutableIntStateOf(0) }

    val isDev = settings.appMode == AppMode.DEVELOPER

    // 后台静默预热所有内置离线模型（SilverEye-Base v2 + PP-OCRv4 + Paraformer-zh-small）
    LaunchedEffect(Unit) {
        runCatching { app.coordinator.warmupModels() }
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
        return PermissionStatus(overlay, a11y, audio, media)
    }

    val permStatus = remember(permTick, a11ySnap.connected) { readPermStatus() }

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
            currentTab = 1
        }
    }

    // 处理外部 App “分享到银龄慧眼”
    LaunchedEffect(pendingShare) {
        val pair = pendingShare ?: return@LaunchedEffect
        onConsumeShare()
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

    Scaffold(
        containerColor = SilverEyeColors.CanvasWarm,
        topBar = {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .background(SilverEyeColors.CanvasWarm)
                    .statusBarsPadding(),
            ) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 16.dp, vertical = 10.dp),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = "银龄慧眼",
                            fontFamily = FontFamily.Serif,
                            fontSize = 21.sp,
                            fontWeight = FontWeight.Bold,
                            color = SilverEyeColors.InkPrimary,
                            maxLines = 1,
                        )
                        Text(
                            text = if (isDev) "BASE v3.1.1-hybrid · DEV" else "离线 AI 视频防伪守护",
                            fontSize = 11.sp,
                            fontFamily = if (isDev) FontFamily.Monospace else FontFamily.SansSerif,
                            color = if (isDev) SilverEyeColors.TerracottaDeep else SilverEyeColors.InkMuted,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                    }
                    Spacer(Modifier.width(8.dp))
                    ModeSwitchPill(
                        mode = settings.appMode,
                        onSelect = { app.settingsRepo.setAppMode(it) },
                    )
                }
                HorizontalDivider(color = SilverEyeColors.BorderHairline)
            }
        },
        bottomBar = {
            NavigationBar(containerColor = SilverEyeColors.SurfaceIvory, tonalElevation = 0.dp) {
                val tabs = listOf(
                    Triple("守护", Icons.Rounded.Security, 0),
                    Triple("连播", Icons.Rounded.PlayCircle, 1),
                    Triple("精检", Icons.Rounded.Search, 2),
                    Triple("配置", Icons.Rounded.Tune, 3),
                )
                tabs.forEach { (label, icon, idx) ->
                    NavigationBarItem(
                        selected = currentTab == idx,
                        onClick = { currentTab = idx; permTick++ },
                        icon = { Icon(icon, contentDescription = label) },
                        label = { Text(label, fontSize = 12.sp, fontWeight = if (currentTab == idx) FontWeight.Bold else FontWeight.Normal) },
                        colors = NavigationBarItemDefaults.colors(
                            selectedIconColor = SilverEyeColors.TerracottaDeep,
                            selectedTextColor = SilverEyeColors.TerracottaDeep,
                            indicatorColor = SilverEyeColors.TerracottaSoft,
                            unselectedIconColor = SilverEyeColors.InkMuted,
                            unselectedTextColor = SilverEyeColors.InkMuted,
                        ),
                    )
                }
            }
        },
    ) { innerPadding ->
        Box(modifier = Modifier.fillMaxSize().padding(innerPadding)) {
            when (currentTab) {
                0 -> GuardHomeScreen(
                    settings = settings,
                    isDeveloperMode = isDev,
                    isGuardRunning = guardRunning,
                    modelsReady = modelsReady,
                    permStatus = permStatus,
                    a11ySnapshot = a11ySnap,
                    latestReport = liveReport,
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
                    onRequestOverlay = {
                        activity.startActivity(
                            Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION, Uri.parse("package:${activity.packageName}")),
                        )
                    },
                    onRequestAccessibility = {
                        activity.startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS))
                    },
                    onRequestRuntimePerms = { requestAllRuntimePerms() },
                    onOpenFeed = { currentTab = 1 },
                    onOpenInspect = { currentTab = 2 },
                    onSpeak = onSpeak,
                )

                1 -> FeedPlayerScreen(
                    videos = feedVideos,
                    settings = settings,
                    isDeveloperMode = isDev,
                    coordinator = app.coordinator,
                    onAddVideos = { pickFeedVideosLauncher.launch("video/*") },
                    onSpeak = onSpeak,
                )

                2 -> InspectScreen(
                    isDeveloperMode = isDev,
                    isAnalyzing = isAnalyzing,
                    statusMessage = statusMessage,
                    report = inspectReport,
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
                    onSpeak = onSpeak,
                )

                3 -> SettingsScreen(
                    settings = settings,
                    isDeveloperMode = isDev,
                    historyCount = history.size,
                    onSelectTier = { app.settingsRepo.setPerformanceTier(it) },
                    onSelectBackend = { app.settingsRepo.setBackend(it) },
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
                            activity.startActivity(Intent.createChooser(share, "导出银龄慧眼实验基准日志"))
                        }.onFailure {
                            Toast.makeText(activity, "导出失败：${it.message}", Toast.LENGTH_LONG).show()
                        }
                    },
                )
            }
        }
    }
}

private fun isAccessibilityEnabledInSettings(context: Context): Boolean {
    val expected = "${context.packageName}/${SilverEyeAccessibilityService::class.java.name}"
    val enabled = Settings.Secure.getString(context.contentResolver, Settings.Secure.ENABLED_ACCESSIBILITY_SERVICES) ?: return false
    return enabled.split(':').any { it.equals(expected, ignoreCase = true) }
}
