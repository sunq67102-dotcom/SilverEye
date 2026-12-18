package com.silvereye.app.service

import android.annotation.SuppressLint
import android.app.Activity
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.PixelFormat
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.hardware.display.DisplayManager
import android.hardware.display.VirtualDisplay
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioPlaybackCaptureConfiguration
import android.media.AudioRecord
import android.media.ImageReader
import android.media.MediaRecorder
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.speech.tts.TextToSpeech
import android.util.DisplayMetrics
import android.util.Log
import android.util.TypedValue
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.WindowManager
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.core.app.NotificationCompat
import com.silvereye.app.MainActivity
import com.silvereye.app.SilverEyeApplication
import com.silvereye.app.config.AppMode
import com.silvereye.app.engine.VisionQuality
import com.silvereye.app.model.FullDetectionReport
import com.silvereye.app.model.VerdictLevel
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.Locale
import kotlin.math.abs
import kotlin.math.max

/**
 * 银龄慧眼跨应用实时全链路守护服务（v2.1 深度重构版）：
 * 1. 严格遵循 Android 14/15 规范：在 createVirtualDisplay 前注册 MediaProjection.Callback，彻底根治闪退；
 * 2. 开发者模式：屏幕左上角/右上角常驻极简实时概率徽章（● AI 84% · 画84 音12 · 152ms ▾），
 *    点击、长按或向下拖动即可平滑展开完整悬浮监控面板（概率/6阶段延迟/PSS内存/温度/OCR/ASR/无障碍原文）；
 * 3. 普通用户模式：平时极简暖白守护胶囊不打扰，检出中/高风险自动展开醒目大字适老警示弹窗（含部位提醒+建议+语音朗读），
 *    切视频（无障碍或画面巨变）自动收起并清空旧结果。
 */
class FloatingGuardService : Service() {

    companion object {
        private const val TAG = "SilverEyeGuard"
        const val ACTION_START = "com.silvereye.app.action.START_GUARD"
        const val ACTION_STOP = "com.silvereye.app.action.STOP_GUARD"
        const val EXTRA_RESULT_CODE = "extra_result_code"
        const val EXTRA_RESULT_DATA = "extra_result_data"
        private const val CHANNEL_ID = "silvereye_guard_channel"
        private const val NOTIF_ID = 7861

        private val _running = MutableStateFlow(false)
        val running: StateFlow<Boolean> = _running.asStateFlow()

        private val _latestLiveReport = MutableStateFlow<FullDetectionReport?>(null)
        val latestLiveReport: StateFlow<FullDetectionReport?> = _latestLiveReport.asStateFlow()
    }

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private val mainHandler = Handler(Looper.getMainLooper())
    private var monitorJob: Job? = null
    private var domTrackJob: Job? = null
    private var visualTrackJob: Job? = null
    private var audioCaptureJob: Job? = null
    private var settingsWatchJob: Job? = null

    // 独立后台 3 秒环形音频缓冲（主检测循环 0ms 零等待直接读取，告别同步录 2.4s 阻塞！）
    private val audioRingLock = Any()
    private val audioRingBuf = FloatArray(16000 * 3)
    private var audioRingWritePos = 0
    private var audioRingFilled = 0
    @Volatile private var audioRouteResetToken: Long = 0L
    @Volatile private var isInNonMediaStandby: Boolean = false
    @Volatile private var standbyReason: String = ""

    private var windowManager: WindowManager? = null
    private var devOverlayView: DevElementOverlayView? = null
    private var rootContainer: LinearLayout? = null
    private var miniPill: LinearLayout? = null
    private var miniDot: TextView? = null
    private var miniText: TextView? = null
    private var miniArrow: TextView? = null

    private var expandedPanel: LinearLayout? = null
    private var panelHeaderTitle: TextView? = null
    private var panelBodyPrimary: TextView? = null
    private var panelBodyMetrics: TextView? = null
    private var panelBodyTexts: TextView? = null
    private var panelBtnSpeak: TextView? = null
    private var panelBtnActionRow: LinearLayout? = null

    private var overlayParams: WindowManager.LayoutParams? = null
    private var isExpanded: Boolean = false
    private var dockedRight: Boolean = false
    private var screenWidthPx: Int = 1080
    private var statusBarHeightPx: Int = 96

    private var mediaProjection: MediaProjection? = null
    private var projectionCallback: MediaProjection.Callback? = null
    private var virtualDisplay: VirtualDisplay? = null
    private var imageReader: ImageReader? = null
    private var tts: TextToSpeech? = null
    private var ttsReady = false

    private var lastAlertVideoKey: Long = -1L
    private var currentVideoKey: Long = 0L
    private var lastObservedSwitchToken: Long = -1L
    private var lastSceneSignature: FloatArray? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        createNotificationChannel()
        statusBarHeightPx = resolveStatusBarHeight()
        tts = TextToSpeech(this) { status ->
            if (status == TextToSpeech.SUCCESS) {
                tts?.language = Locale.SIMPLIFIED_CHINESE
                ttsReady = true
            }
        }
    }

    private fun resolveStatusBarHeight(): Int {
        val resId = resources.getIdentifier("status_bar_height", "dimen", "android")
        return if (resId > 0) resources.getDimensionPixelSize(resId) else dp(32)
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_STOP) {
            stopSelf()
            return START_NOT_STICKY
        }

        val notif = buildNotification("银龄慧眼正在本地离线监测画面、声音与话术")
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                val fgType = ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION or ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE
                startForeground(NOTIF_ID, notif, fgType)
            } else {
                startForeground(NOTIF_ID, notif)
            }
        } catch (e: Exception) {
            Log.e(TAG, "startForeground dual-type failed, retrying projection-only", e)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                startForeground(NOTIF_ID, notif, ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION)
            } else {
                startForeground(NOTIF_ID, notif)
            }
        }

        val resCode = intent?.getIntExtra(EXTRA_RESULT_CODE, Activity.RESULT_CANCELED) ?: Activity.RESULT_CANCELED
        @Suppress("DEPRECATION")
        val resData = intent?.getParcelableExtra<Intent>(EXTRA_RESULT_DATA)
        if (resCode == Activity.RESULT_OK && resData != null) {
            val ok = setupProjection(resCode, resData)
            if (!ok) {
                Log.e(TAG, "setupProjection failed; stopping guard service gracefully")
                stopSelf()
                return START_NOT_STICKY
            }
        }

        showFloatingOverlay()
        _running.value = true
        watchSettingsChanges()
        startContinuousAudioCapture()
        startRealTimeElementTrackers()
        startMonitorLoop()
        return START_NOT_STICKY
    }

    private fun setupProjection(resultCode: Int, data: Intent): Boolean {
        releaseProjection()
        return try {
            val mgr = getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
            val proj = mgr.getMediaProjection(resultCode, data) ?: return false

            // Android 14/15 强制要求：在 createVirtualDisplay 之前必须注册 MediaProjection.Callback！
            val cb = object : MediaProjection.Callback() {
                override fun onStop() {
                    Log.i(TAG, "MediaProjection stopped by system/user")
                    releaseProjection()
                    stopSelf()
                }
            }
            proj.registerCallback(cb, mainHandler)
            mediaProjection = proj
            projectionCallback = cb

            val dm = DisplayMetrics()
            @Suppress("DEPRECATION")
            (getSystemService(Context.WINDOW_SERVICE) as WindowManager).defaultDisplay.getRealMetrics(dm)
            screenWidthPx = dm.widthPixels.coerceAtLeast(720)

            val scale = (540f / max(1, dm.widthPixels)).coerceAtMost(1.0f)
            val capW = max(320, (dm.widthPixels * scale).toInt() and 0xFFFE)
            val capH = max(480, (dm.heightPixels * scale).toInt() and 0xFFFE)

            val reader = ImageReader.newInstance(capW, capH, PixelFormat.RGBA_8888, 2)
            imageReader = reader
            virtualDisplay = proj.createVirtualDisplay(
                "SilverEyeGuardDisplay",
                capW, capH, dm.densityDpi,
                DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
                reader.surface, null, mainHandler,
            )
            true
        } catch (e: Exception) {
            Log.e(TAG, "setupProjection exception", e)
            releaseProjection()
            false
        }
    }

    private fun appendAudioToRing(samples: ShortArray, count: Int) {
        synchronized(audioRingLock) {
            val cap = audioRingBuf.size
            for (i in 0 until count) {
                audioRingBuf[audioRingWritePos] = samples[i] / 32768f
                audioRingWritePos = (audioRingWritePos + 1) % cap
            }
            audioRingFilled = minOf(cap, audioRingFilled + count)
        }
    }

    private fun clearAudioRing() {
        synchronized(audioRingLock) {
            audioRingWritePos = 0
            audioRingFilled = 0
        }
    }

    /** 0ms 非阻塞读取最近 durationSec 秒音频（不足 0.8s 时返回 null）。 */
    private fun snapshotAudioRing(durationSec: Float = 2.6f): FloatArray? {
        val want = (durationSec * 16000f).toInt().coerceIn(12800, audioRingBuf.size)
        synchronized(audioRingLock) {
            if (audioRingFilled < 12800) return null
            val take = minOf(want, audioRingFilled)
            val cap = audioRingBuf.size
            val out = FloatArray(take)
            val start = (audioRingWritePos - take + cap) % cap
            val firstPart = minOf(take, cap - start)
            System.arraycopy(audioRingBuf, start, out, 0, firstPart)
            if (firstPart < take) {
                System.arraycopy(audioRingBuf, 0, out, firstPart, take - firstPart)
            }
            return out
        }
    }

    /**
     * 后台独立持续拾音协程（v3.0 防锁死重构版）：
     * 1. 始终以系统无损 AudioPlaybackCapture 内录为主通道；
     * 2. 严格通过 AudioManager.isMusicActive 区分「当前无媒体播放（纯静音页）」与「有媒体播放但 App 禁止内录」：
     *    仅当 isMusicActive == true 且非屏蔽页、且内录连续 3.5 秒静音时，才临时启用麦克风兜底；
     * 3. 一旦切页（audioRouteResetToken 变更）、进入非媒体屏蔽页或 isMusicActive 变为 false，
     *    立即退出麦克风兜底、清空环形缓冲并自动恢复 AudioPlaybackCapture 主通道，彻底根治永久锁死麦克风 Bug。
     */
    @SuppressLint("MissingPermission")
    private fun startContinuousAudioCapture() {
        audioCaptureJob?.cancel()
        val app = application as SilverEyeApplication
        val audioManager = getSystemService(Context.AUDIO_SERVICE) as AudioManager
        audioCaptureJob = scope.launch(Dispatchers.IO) {
            val sr = 16000
            val minBuf = AudioRecord.getMinBufferSize(sr, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
            val bufBytes = max(minBuf * 2, sr)
            val chunk = ShortArray(1600) // 100ms 一块
            var useMic = false

            while (isActive) {
                // 非媒体待机页或无媒体播放时，若此前处于临时麦克风兜底态则立刻回退至内录主通道
                if (useMic && (isInNonMediaStandby || !audioManager.isMusicActive || !app.settingsRepo.state.value.preferMicFallbackWhenCaptureMuted)) {
                    useMic = false
                    clearAudioRing()
                }
                if (isInNonMediaStandby) {
                    delay(350L)
                    continue
                }

                val capturedResetToken = audioRouteResetToken
                val proj = mediaProjection
                val allowMic = app.settingsRepo.state.value.preferMicFallbackWhenCaptureMuted
                val rec: AudioRecord? = runCatching {
                    if (!useMic && Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q && proj != null) {
                        val cfg = AudioPlaybackCaptureConfiguration.Builder(proj)
                            .addMatchingUsage(AudioAttributes.USAGE_MEDIA)
                            .addMatchingUsage(AudioAttributes.USAGE_GAME)
                            .addMatchingUsage(AudioAttributes.USAGE_UNKNOWN)
                            .build()
                        val fmt = AudioFormat.Builder()
                            .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                            .setSampleRate(sr)
                            .setChannelMask(AudioFormat.CHANNEL_IN_MONO)
                            .build()
                        AudioRecord.Builder()
                            .setAudioFormat(fmt)
                            .setBufferSizeInBytes(bufBytes)
                            .setAudioPlaybackCaptureConfig(cfg)
                            .build()
                    } else if (useMic && allowMic && audioManager.isMusicActive) {
                        AudioRecord(
                            MediaRecorder.AudioSource.MIC,
                            sr,
                            AudioFormat.CHANNEL_IN_MONO,
                            AudioFormat.ENCODING_PCM_16BIT,
                            bufBytes,
                        )
                    } else {
                        null
                    }
                }.getOrNull()

                if (rec == null || rec.state != AudioRecord.STATE_INITIALIZED) {
                    runCatching { rec?.release() }
                    if (!useMic && allowMic && audioManager.isMusicActive && !isInNonMediaStandby) {
                        useMic = true
                    } else {
                        useMic = false
                        delay(600L)
                    }
                    continue
                }

                var silentBlocks = 0
                var micNoMusicBlocks = 0
                try {
                    rec.startRecording()
                    while (isActive) {
                        // 临时麦克风兜底态实时监控：一旦切页、进入非媒体待机页或媒体停播，立刻释放麦克风并恢复系统无损内录！
                        if (useMic) {
                            val musicNow = audioManager.isMusicActive
                            if (!musicNow) micNoMusicBlocks++ else micNoMusicBlocks = 0
                            val routeChanged = audioRouteResetToken != capturedResetToken
                            val micDisallowed = !app.settingsRepo.state.value.preferMicFallbackWhenCaptureMuted
                            if (routeChanged || isInNonMediaStandby || micDisallowed || micNoMusicBlocks >= 3) {
                                useMic = false
                                clearAudioRing()
                                break
                            }
                        } else if (isInNonMediaStandby) {
                            silentBlocks = 0
                            delay(250L)
                            continue
                        }

                        val n = rec.read(chunk, 0, chunk.size)
                        if (n <= 0) break

                        if (!isInNonMediaStandby) {
                            appendAudioToRing(chunk, n)
                        }
                        var pk = 0
                        for (i in 0 until n) {
                            val a = abs(chunk[i].toInt())
                            if (a > pk) pk = a
                        }
                        if (pk < 64) {
                            if (!useMic) {
                                // 关键判别：仅在系统明确处于媒体播放中（isMusicActive == true）且内录全静音时累加计数；
                                // 微信/桌面/图文静音页时 isMusicActive == false，绝不触发麦克风切换！
                                if (audioManager.isMusicActive && !isInNonMediaStandby) {
                                    silentBlocks++
                                    // 仅等待 1.6s（16 块 × 100ms）确认内录被 App 禁止即切换麦克风兜底，大幅缩短前几秒声音真空期
                                    if (silentBlocks >= 16 && app.settingsRepo.state.value.preferMicFallbackWhenCaptureMuted) {
                                        useMic = true
                                        clearAudioRing()
                                        break
                                    }
                                } else {
                                    silentBlocks = 0
                                }
                            }
                        } else {
                            silentBlocks = 0
                        }
                    }
                } catch (_: Throwable) {
                } finally {
                    runCatching { rec.stop() }
                    runCatching { rec.release() }
                }
                delay(180L)
            }
        }
    }

    private val imageReaderLock = Any()
    @Volatile private var lastFrameCopy: Bitmap? = null
    @Volatile private var lastFrameAtMs: Long = 0L
    @Volatile private var settleUntilMs: Long = 0L
    @Volatile private var videoSwitchedAtMs: Long = 0L

    /** 切视频或待机时立刻清空上一帧缓存，防止旧视频残留截图串台成为新视频第 1 帧。 */
    private fun clearLastFrameCache() {
        synchronized(imageReaderLock) {
            val prev = lastFrameCopy
            lastFrameCopy = null
            lastFrameAtMs = 0L
            if (prev != null && !prev.isRecycled) prev.recycle()
            runCatching { imageReader?.acquireLatestImage()?.close() }
        }
    }

    private fun acquireLatestScreenBitmap(allowReuseMs: Long = 0L): Bitmap? {
        synchronized(imageReaderLock) {
            val img = runCatching { imageReader?.acquireLatestImage() }.getOrNull()
            if (img != null) {
                val bmp = try {
                    val plane = img.planes[0]
                    val buf = plane.buffer
                    val pixelStride = plane.pixelStride
                    val rowStride = plane.rowStride
                    val rowPadding = rowStride - pixelStride * img.width
                    val raw = Bitmap.createBitmap(img.width + rowPadding / pixelStride, img.height, Bitmap.Config.ARGB_8888)
                    raw.copyPixelsFromBuffer(buf)
                    if (raw.width != img.width) {
                        Bitmap.createBitmap(raw, 0, 0, img.width, img.height).also { raw.recycle() }
                    } else {
                        raw
                    }
                } catch (_: Exception) {
                    null
                } finally {
                    img.close()
                }
                if (bmp != null) {
                    val prev = lastFrameCopy
                    lastFrameCopy = runCatching { bmp.copy(Bitmap.Config.ARGB_8888, false) }.getOrNull()
                    lastFrameAtMs = System.currentTimeMillis()
                    if (prev != null && !prev.isRecycled) prev.recycle()
                }
                return bmp
            }
            if (allowReuseMs > 0L && (System.currentTimeMillis() - lastFrameAtMs) <= allowReuseMs) {
                val cached = lastFrameCopy
                if (cached != null && !cached.isRecycled) {
                    return runCatching { cached.copy(Bitmap.Config.ARGB_8888, false) }.getOrNull()
                }
            }
            return null
        }
    }

    private fun watchSettingsChanges() {
        settingsWatchJob?.cancel()
        val app = application as SilverEyeApplication
        settingsWatchJob = scope.launch {
            app.settingsRepo.state.collect { st ->
                val isDev = st.appMode == AppMode.DEVELOPER
                val rep = _latestLiveReport.value
                withContext(Dispatchers.Main) {
                    if (isInNonMediaStandby) {
                        renderStandbyOverlay(standbyReason.ifBlank { "非媒体页" }, isDev)
                    } else {
                        renderOverlayForState(rep, isDev)
                    }
                }
            }
        }
    }

    /**
     * 高频几何跟踪协程（Tracking 与 Detection 彻底解耦）：
     * 1. 路线 A 优先：订阅 SilverEyeAccessibilityService.liveBoxesFlow (~30Hz)，实时把已检出 >=50% 的红框坐标跟手挪到最新控件位置；
     * 2. 轻量视觉平移补强：开发者模式下每 45ms 抽检 1D 垂直行轮廓估算滚动位移 Δy，哪怕自绘 App 未发 DOM 坐标也让红框丝滑跟着图片滚！
     */
    private fun startRealTimeElementTrackers() {
        domTrackJob?.cancel()
        visualTrackJob?.cancel()
        val app = application as SilverEyeApplication

        domTrackJob = scope.launch {
            SilverEyeAccessibilityService.liveBoxesFlow.collect { (_, domBoxes) ->
                val isDev = app.settingsRepo.state.value.appMode == AppMode.DEVELOPER
                if (!isDev) return@collect
                if (isInNonMediaStandby || SilverEyeAccessibilityService.snapshot.value.isNonMediaUiPage) {
                    withContext(Dispatchers.Main) {
                        devOverlayView?.clearBoxes()
                    }
                    return@collect
                }
                val updatedAlerts = app.coordinator.elementTracker.onDomBoxesUpdated(domBoxes)
                val thHigh = app.coordinator.ortEngine.calibration.th_m3_v
                withContext(Dispatchers.Main) {
                    devOverlayView?.visibility = View.VISIBLE
                    devOverlayView?.updateBoxes(updatedAlerts, thHigh, 0.50f)
                }
            }
        }

        visualTrackJob = scope.launch {
            while (isActive) {
                delay(45L)
                val isDev = app.settingsRepo.state.value.appMode == AppMode.DEVELOPER
                if (!isDev || isInNonMediaStandby) continue
                if (app.coordinator.elementTracker.getAlertBoxes().isEmpty()) continue
                val bmp = acquireLatestScreenBitmap(allowReuseMs = 180L) ?: continue
                val shiftedAlerts = try {
                    val prof = VisionQuality.computeVerticalStripProfile(bmp)
                    app.coordinator.elementTracker.onVisualFrameProfile(prof)
                } finally {
                    bmp.recycle()
                }
                if (shiftedAlerts != null) {
                    val thHigh = app.coordinator.ortEngine.calibration.th_m3_v
                    withContext(Dispatchers.Main) {
                        devOverlayView?.visibility = View.VISIBLE
                        devOverlayView?.updateBoxes(shiftedAlerts, thHigh, 0.50f)
                    }
                }
            }
        }
    }

    private fun startMonitorLoop() {
        monitorJob?.cancel()
        val app = application as SilverEyeApplication
        monitorJob = scope.launch {
            // 先预热模型并在悬浮窗告知进度
            withContext(Dispatchers.Main) {
                setMiniStatus("#D97757", "加载模型中…", darkStyle = app.settingsRepo.state.value.appMode == AppMode.DEVELOPER)
            }
            runCatching { app.coordinator.warmupModels() }
                .onFailure { e ->
                    Log.e(TAG, "warmupModels failed", e)
                    withContext(Dispatchers.Main) {
                        setMiniStatus("#B85042", "模型加载失败", darkStyle = app.settingsRepo.state.value.appMode == AppMode.DEVELOPER)
                    }
                }

            while (isActive) {
                val settings = app.settingsRepo.state.value
                val isDev = settings.appMode == AppMode.DEVELOPER
                val tier = settings.effectiveTier
                val a11y = SilverEyeAccessibilityService.snapshot.value

                // 0. 银龄慧眼自身前台或非媒体纯 UI 页面自动屏蔽（不依赖无障碍也能防自扫）：零视觉推理、零红框、进入静默待机
                val selfForeground = com.silvereye.app.MainActivity.isSelfAppForeground
                if (selfForeground || a11y.isNonMediaUiPage) {
                    val reasonLabel = if (selfForeground) "银龄慧眼主界面" else a11y.nonMediaReason.ifBlank { "非媒体页" }
                    val enteringStandby = !isInNonMediaStandby || a11y.videoSwitchToken != lastObservedSwitchToken
                    isInNonMediaStandby = true
                    standbyReason = reasonLabel
                    if (enteringStandby) {
                        lastObservedSwitchToken = a11y.videoSwitchToken
                        currentVideoKey += 1L
                        audioRouteResetToken += 1L
                        app.coordinator.resetLiveContext()
                        clearAudioRing()
                        clearLastFrameCache()
                        lastSceneSignature = null
                    }
                    withContext(Dispatchers.Main) {
                        renderStandbyOverlay(reasonLabel, isDev)
                    }
                    delay(450L)
                    continue
                }

                if (isInNonMediaStandby) {
                    isInNonMediaStandby = false
                    standbyReason = ""
                    val nowEnter = System.currentTimeMillis()
                    videoSwitchedAtMs = nowEnter
                    settleUntilMs = nowEnter + 380L
                }

                // 1. 感知点击、滑动、切页、或屏幕信息实质变更 -> 清空旧帧与防抖，并设置 420ms 滑屏稳帧静默期避开拖影/片头黑屏！
                if (a11y.videoSwitchToken != lastObservedSwitchToken) {
                    lastObservedSwitchToken = a11y.videoSwitchToken
                    currentVideoKey += 1L
                    audioRouteResetToken += 1L
                    app.coordinator.resetLiveContext()
                    clearAudioRing()
                    clearLastFrameCache()
                    lastSceneSignature = null
                    val nowSw = System.currentTimeMillis()
                    videoSwitchedAtMs = nowSw
                    settleUntilMs = nowSw + 420L
                    val reason = a11y.lastSwitchReason.ifBlank { "切屏" }
                    withContext(Dispatchers.Main) {
                        devOverlayView?.clearBoxes()
                        if (!isDev && isExpanded) toggleExpanded(false)
                        setMiniStatus("#64748B", if (isDev) "采样稳帧中 · ${reason}" else "采样分析中…", darkStyle = isDev)
                    }
                    delay(180L)
                    continue
                }

                val nowTick = System.currentTimeMillis()
                if (nowTick < settleUntilMs) {
                    delay(minOf(180L, settleUntilMs - nowTick))
                    continue
                }

                val bmp = acquireLatestScreenBitmap(allowReuseMs = 150L)
                if (bmp != null) {
                    // 2. 仅在单视频全屏模式且未开无障碍时，通过画面巨变兜底感知切视频（多图列表滚动绝不误清红框！）
                    val sig = VisionQuality.computeFrameSignature(bmp)
                    val sceneDiff = VisionQuality.signatureDiff(lastSceneSignature, sig)
                    val isMultiFeed = a11y.mediaElements.size >= 2
                    if (!isMultiFeed && lastSceneSignature != null && sceneDiff > 0.25f) {
                        currentVideoKey += 1L
                        audioRouteResetToken += 1L
                        app.coordinator.resetLiveContext()
                        clearAudioRing()
                        clearLastFrameCache()
                        lastSceneSignature = sig
                        val nowCut = System.currentTimeMillis()
                        videoSwitchedAtMs = nowCut
                        settleUntilMs = nowCut + 380L
                        bmp.recycle()
                        withContext(Dispatchers.Main) {
                            devOverlayView?.clearBoxes()
                            if (!isDev && isExpanded) toggleExpanded(false)
                            setMiniStatus("#64748B", if (isDev) "采样稳帧中 · 切画" else "采样分析中…", darkStyle = isDev)
                        }
                        delay(180L)
                        continue
                    }
                    // 刚切进新视频前 2 秒内若仍处于剧烈快切/转场摇晃（sceneDiff > 0.14），本帧跳过不污染平滑窗口
                    val inEarlyOpening = (System.currentTimeMillis() - videoSwitchedAtMs) < 2000L
                    if (!isMultiFeed && inEarlyOpening && lastSceneSignature != null && sceneDiff > 0.14f) {
                        lastSceneSignature = sig
                        bmp.recycle()
                        delay(160L)
                        continue
                    }
                    lastSceneSignature = sig

                    // 0ms 零阻塞直接从后台持续环形缓冲取最近 3.0 秒音频（满窗对齐 v3 声学 3s 波形窗口）
                    val audioPcm = snapshotAudioRing(durationSec = 3.0f)

                    val report = runCatching {
                        app.coordinator.analyzeLiveSnapshot(
                            frame = bmp,
                            pcm16k = audioPcm,
                            a11yText = a11y.extractedScreenText,
                            sourceLabel = "跨应用守护 · ${a11y.foregroundAppLabel}",
                            mediaBoundsNorm = a11y.primaryMediaBoundsNorm,
                            mediaElements = a11y.mediaElements,
                        )
                    }.onFailure { e ->
                        Log.e(TAG, "analyzeLiveSnapshot failed", e)
                    }.getOrNull()
                    bmp.recycle()

                    if (report != null) {
                        _latestLiveReport.value = report
                        withContext(Dispatchers.Main) {
                            renderOverlayForState(report, isDev)

                            // 普通用户模式：检出中/高风险时自动展开大字适老警示弹窗（每条视频只主动弹出一次）
                            val isRisk = report.verdict.level == VerdictLevel.HIGH || report.verdict.level == VerdictLevel.MEDIUM
                            if (!isDev && isRisk && (!settings.alertOncePerVideo || lastAlertVideoKey != currentVideoKey)) {
                                lastAlertVideoKey = currentVideoKey
                                toggleExpanded(true)
                                if (report.verdict.level == VerdictLevel.HIGH && settings.ttsAutoReadHighRisk && ttsReady) {
                                    tts?.speak(report.verdict.headline, TextToSpeech.QUEUE_FLUSH, null, "se_alert")
                                }
                            }
                        }
                    }
                }

                val intervalMs = (1000f / tier.sampleFps).toLong().coerceIn(200L, 1200L) + tier.cooldownMs
                delay(intervalMs)
            }
        }
    }

    /** 命中非媒体纯 UI 页面时的静默待机态渲染：清空全部红框，胶囊柔和提示已暂停。 */
    private fun renderStandbyOverlay(reason: String, isDev: Boolean) {
        if (rootContainer == null) return
        devOverlayView?.clearBoxes()
        devOverlayView?.visibility = View.GONE
        if (!isDev && isExpanded) toggleExpanded(false)
        setMiniStatus(
            dotHex = "#847E73",
            label = if (isDev) "待机 · $reason · 画-- 音--" else "静默待机 · $reason",
            darkStyle = isDev,
        )
        panelHeaderTitle?.text = if (isDev) "SilverEye · 非媒体页待机" else "🛡 银龄慧眼 · 静默待机"
        panelBodyPrimary?.apply {
            text = "当前处于「$reason」非内容消费页面，已自动暂停画面与音频检测（零红框打扰），切回短视频、视频号或图文大图后将自动恢复实时守护。"
            setTextSize(TypedValue.COMPLEX_UNIT_SP, if (isDev) 12f else 14f)
            typeface = if (isDev) Typeface.MONOSPACE else Typeface.DEFAULT
        }
        panelBodyMetrics?.visibility = View.GONE
        panelBodyTexts?.visibility = View.GONE
        panelBtnSpeak?.visibility = View.GONE
        applyExpandedCardStyle(VerdictLevel.INSUFFICIENT, isDev = isDev)
    }

    private fun renderOverlayForState(report: FullDetectionReport?, isDev: Boolean) {
        if (rootContainer == null) return
        if (report == null) {
            devOverlayView?.visibility = if (isDev) View.VISIBLE else View.GONE
            devOverlayView?.clearBoxes()
            setMiniStatus("#4C7A61", if (isDev) "AI --% · 监测中" else "守护中 · 等待画面", darkStyle = isDev)
            panelHeaderTitle?.text = if (isDev) "SilverEye v3 · DEV 实时面板" else "银龄慧眼 v3 · 守护状态"
            panelBodyPrimary?.text = "正在离线采集屏幕画面与音频，请打开任意短视频播放即可实时显示结果。"
            panelBodyMetrics?.text = ""
            panelBodyTexts?.text = ""
            return
        }

        val v = report.verdict
        val t = report.telemetry
        val pv = v.visionProbGated
        val pa = v.audioProbGated
        val maxAi = max(pv ?: 0f, pa ?: 0f)
        val pvPct = pv?.let { "${(it * 100).toInt()}%" } ?: "--"
        val paPct = pa?.let { "${(it * 100).toInt()}%" } ?: "--"
        val maxPct = "${(maxAi * 100).toInt()}%"

        val dotCol = when {
            v.level == VerdictLevel.HIGH -> "#E05A47"
            v.textRiskFlagged -> "#F59E0B"
            v.level == VerdictLevel.MEDIUM -> "#E69156"
            v.level == VerdictLevel.LOW -> "#57A67D"
            else -> "#9E978B"
        }

        if (isDev) {
            val isWarmup = v.level == VerdictLevel.INSUFFICIENT && pv == null && pa == null
            val allElems = report.vision?.pageElements.orEmpty()
            // 统一单视频红框与平滑总分口径：
            // 1) 预热期或单视频未达观察线/处于 LOW 状态时不画红框；
            // 2) 单视频仅 1 个框时同步显示平滑后视觉分 pv，消除胶囊与红框数字打架。
            val allowDrawBoxes = !isWarmup && (allElems.size >= 2 || (pv != null && pv >= v.visionWatchThreshold && v.level != VerdictLevel.LOW))
            val alertElems = if (allowDrawBoxes) {
                allElems.map { e ->
                    if (allElems.size == 1 && pv != null) e.copy(prob = pv) else e
                }.filter { it.prob >= v.visionWatchThreshold }
            } else emptyList()
            devOverlayView?.visibility = View.VISIBLE
            devOverlayView?.updateBoxes(alertElems, v.visionThreshold, v.visionWatchThreshold)

            // 开发者胶囊边框色与显示分严格对齐，避免出现“绿框写 AI 80%”视觉冲突
            val maxRaw = maxOf(pv ?: 0f, pa ?: 0f)
            val devDotCol = when {
                isWarmup -> "#9E978B"
                v.level == VerdictLevel.HIGH || maxRaw >= minOf(v.visionThreshold, v.audioThreshold) -> "#E05A47"
                v.textRiskFlagged -> "#F59E0B"
                v.level == VerdictLevel.MEDIUM || maxRaw >= minOf(v.visionWatchThreshold, v.audioWatchThreshold) -> "#E69156"
                else -> "#57A67D"
            }

            val elemCountTag = if (alertElems.isNotEmpty()) " · 圈${alertElems.size}/${allElems.size}" else if (allElems.size > 1) " · 扫${allElems.size}图" else ""
            val riskChip = if (v.textRiskFlagged) " · 话术高危" else ""
            val devMini = if (isWarmup) "采样稳帧中… · ${t.totalMs}ms" else "AI $maxPct · 画$pvPct 音$paPct$elemCountTag$riskChip · ${t.totalMs}ms"
            setMiniStatus(devDotCol, devMini, darkStyle = true)
            panelHeaderTitle?.text = if (v.isV3Isolated) "SilverEye v3 · 开发者监控 (零串扰)" else "SilverEye v2.1 · 开发者悬浮监控"
            val elemSummary = if (allElems.isNotEmpty()) {
                "元素(≥50%圈${alertElems.size}/共${allElems.size}): " + allElems.take(6).joinToString(" | ") { e ->
                    val mark = if (e.prob >= 0.50f) "★" else ""
                    "$mark#${e.index}${e.label}(${(e.areaRatio * 100).toInt()}%) ${(e.prob * 100).toInt()}%"
                } + "\n"
            } else ""
            val vEffStr = report.vision?.takeIf { it.available }?.let { "${it.effectName}(${(it.effectConf * 100).toInt()}%)" } ?: "--"
            val aEffStr = report.audio?.takeIf { it.available }?.let { "${it.effectName}(${(it.effectConf * 100).toInt()}%)" } ?: "--"
            panelBodyPrimary?.apply {
                text = "综合最高 AI: $maxPct   |   结论: ${v.level.name}\n" +
                    elemSummary +
                    "画面: $pvPct (红线 ${(v.visionThreshold * 100).toInt()}%) | 加工: $vEffStr\n" +
                    "声音: $paPct (红线 ${(v.audioThreshold * 100).toInt()}%) | 加工: $aEffStr\n" +
                    "物理隔离: ${if (v.isV3Isolated) "v3双轨硬隔离(0.0)" else "v2门控"} | M3:${if (v.m3GatedAlert) "触发" else "否"}"
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
                typeface = Typeface.MONOSPACE
            }
            panelBodyMetrics?.apply {
                visibility = View.VISIBLE
                text = "快通道 ${t.totalMs}ms  [V:${t.visionMs} A:${t.audioMs} T+F:${t.textMs + t.fusionMs}]\n" +
                    "异步语义 [OCR:${t.ocrMs}ms  ASR:${t.asrMs}ms]  |  ${t.activeTierName}\n" +
                    "PSS ${t.pssMemoryMb.toInt()} MB  |  温度 ${"%.1f".format(t.batteryTempC)}°C  |  ${t.activeBackendLabel}"
            }
            val ocrTxt = report.ocr?.mergedText?.ifBlank { "无" }?.take(48) ?: "跳过"
            val asrTxt = report.asr?.transcript?.ifBlank { "无" }?.take(48) ?: "跳过"
            val a11yTxt = report.text?.a11yText?.ifBlank { "无" }?.take(48) ?: "无"
            val sceneTxt = report.text?.let {
                val ft = if (it.riskFlagged) " / 套路:${it.fraudTypeName}" else ""
                "${it.sceneName}(风险${(it.riskProb * 100).toInt()}%$ft)"
            } ?: "无文本"
            panelBodyTexts?.apply {
                visibility = View.VISIBLE
                text = "场景/话术: $sceneTxt\nOCR字幕: $ocrTxt\nASR口播: $asrTxt\n无障碍: $a11yTxt"
            }
            panelBtnSpeak?.visibility = View.GONE
            applyExpandedCardStyle(v.level, isDev = true)
        } else {
            devOverlayView?.visibility = View.GONE
            devOverlayView?.clearBoxes()
            val effMini = listOfNotNull(
                report.vision?.takeIf { it.available && it.effectId > 0 && it.effectConf >= 0.55f }?.effectName,
                report.audio?.takeIf { it.available && it.effectId > 0 && it.effectConf >= 0.55f }?.effectName,
            ).firstOrNull()
            val shortFraudTag = when {
                v.textFraudTypeName == null -> "高危话术"
                v.textFraudTypeName.contains("公检法") || v.textFraudTypeName.contains("客服") -> "仿冒诈骗"
                v.textFraudTypeName.contains("理财") || v.textFraudTypeName.contains("荐股") -> "理财骗局"
                v.textFraudTypeName.contains("杀猪盘") || v.textFraudTypeName.contains("情感") -> "情感诱导"
                v.textFraudTypeName.contains("刷单") || v.textFraudTypeName.contains("购物") -> "刷单返利"
                v.textFraudTypeName.contains("神医") || v.textFraudTypeName.contains("养生") -> "神医神药"
                v.textFraudTypeName.contains("引流") || v.textFraudTypeName.contains("赌博") -> "虚假引流"
                else -> "高危话术"
            }
            val miniLabel = when {
                v.level == VerdictLevel.HIGH -> "警惕！疑似 AI 合成"
                v.textRiskFlagged -> "⚠ 警惕：$shortFraudTag"
                v.level == VerdictLevel.MEDIUM -> "提示 · 建议核实"
                v.level == VerdictLevel.LOW && effMini != null -> "守护中 · $effMini"
                v.level == VerdictLevel.LOW -> "守护中 · 暂未见异常"
                v.headline.contains("采样") -> "采样分析中…"
                else -> "守护中 · 等待声音/画面"
            }
            setMiniStatus(dotCol, miniLabel, darkStyle = false)
            panelHeaderTitle?.text = when {
                v.level == VerdictLevel.HIGH -> "⚠ 高风险防骗提醒（AI 伪造）"
                v.textRiskFlagged -> "⚠ 高危话术防骗提醒"
                v.level == VerdictLevel.MEDIUM -> "！谨慎核实提醒"
                else -> "🛡 银龄慧眼守护状态"
            }
            panelBodyPrimary?.apply {
                text = "${v.headline}\n\n${v.elderAdvice}"
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f)
                typeface = Typeface.DEFAULT_BOLD
            }
            panelBodyMetrics?.apply {
                visibility = View.VISIBLE
                val tipStr = v.verifyTips.joinToString("\n") { "• $it" }
                text = if (tipStr.isNotBlank()) "核实建议：\n$tipStr" else ""
            }
            panelBodyTexts?.visibility = View.GONE
            panelBtnSpeak?.visibility = View.VISIBLE
            panelBtnSpeak?.setOnClickListener {
                if (ttsReady) {
                    tts?.speak("${v.headline}。${v.elderAdvice}", TextToSpeech.QUEUE_FLUSH, null, "se_panel")
                }
            }
            applyExpandedCardStyle(v.level, isDev = false)
        }
    }

    private fun setMiniStatus(dotHex: String, label: String, darkStyle: Boolean) {
        miniDot?.setTextColor(Color.parseColor(dotHex))
        miniText?.text = label
        miniArrow?.text = if (isExpanded) "▲" else "▾"
        val bg = miniPill?.background as? GradientDrawable
        if (darkStyle) {
            bg?.setColor(Color.parseColor("#E6161615"))
            bg?.setStroke(dp(1), Color.parseColor(dotHex))
            miniText?.setTextColor(Color.parseColor("#FAF8F4"))
            miniArrow?.setTextColor(Color.parseColor("#CFC8B8"))
        } else {
            bg?.setColor(Color.parseColor("#F5FCFBF8"))
            bg?.setStroke(dp(1), Color.parseColor(dotHex))
            miniText?.setTextColor(Color.parseColor("#141413"))
            miniArrow?.setTextColor(Color.parseColor("#847E73"))
        }
    }

    private fun applyExpandedCardStyle(level: VerdictLevel, isDev: Boolean) {
        val bg = expandedPanel?.background as? GradientDrawable ?: return
        if (isDev) {
            bg.setColor(Color.parseColor("#F21C1B19"))
            bg.setStroke(dp(1), Color.parseColor("#D97757"))
            panelHeaderTitle?.setTextColor(Color.parseColor("#F4F1EA"))
            panelBodyPrimary?.setTextColor(Color.parseColor("#FAF8F4"))
            panelBodyMetrics?.setTextColor(Color.parseColor("#D9C7B0"))
            panelBodyTexts?.setTextColor(Color.parseColor("#B8B2A6"))
        } else {
            val (fill, stroke) = when (level) {
                VerdictLevel.HIGH -> Pair("#FCF2F0", "#B84A39")
                VerdictLevel.MEDIUM -> Pair("#FDF6EE", "#D97757")
                else -> Pair("#FCFBF8", "#4C7A61")
            }
            bg.setColor(Color.parseColor(fill))
            bg.setStroke(dp(2), Color.parseColor(stroke))
            panelHeaderTitle?.setTextColor(Color.parseColor(stroke))
            panelBodyPrimary?.setTextColor(Color.parseColor("#141413"))
            panelBodyMetrics?.setTextColor(Color.parseColor("#534F47"))
        }
    }

    private fun toggleExpanded(expand: Boolean) {
        isExpanded = expand
        expandedPanel?.visibility = if (expand) View.VISIBLE else View.GONE
        miniArrow?.text = if (expand) "▲" else "▾"
        rootContainer?.let { root ->
            overlayParams?.let { p ->
                runCatching { windowManager?.updateViewLayout(root, p) }
            }
        }
    }

    @SuppressLint("ClickableViewAccessibility")
    private fun showFloatingOverlay() {
        if (rootContainer != null) return
        val wm = getSystemService(Context.WINDOW_SERVICE) as WindowManager
        windowManager = wm

        // 0. 开发者模式全屏透明穿透红框层（先于胶囊添加，确保位于胶囊下方且 100% 不拦截任何触摸！）
        val boxLayer = DevElementOverlayView(this).apply {
            val isDevInit = (application as SilverEyeApplication).settingsRepo.state.value.appMode == AppMode.DEVELOPER
            visibility = if (isDevInit) View.VISIBLE else View.GONE
        }
        val boxParams = WindowManager.LayoutParams(
            WindowManager.LayoutParams.MATCH_PARENT,
            WindowManager.LayoutParams.MATCH_PARENT,
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY
            else @Suppress("DEPRECATION") WindowManager.LayoutParams.TYPE_PHONE,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE or
                WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN or
                WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS,
            PixelFormat.TRANSLUCENT,
        ).apply {
            gravity = Gravity.TOP or Gravity.START
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                layoutInDisplayCutoutMode = WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES
            }
        }
        runCatching {
            wm.addView(boxLayer, boxParams)
            devOverlayView = boxLayer
        }

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
        }

        // 1. 顶部常驻极简胶囊（点击/长按/向下拖动展开详细面板）
        val pill = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(11), dp(7), dp(11), dp(7))
            background = GradientDrawable().apply {
                setColor(Color.parseColor("#E6161615"))
                cornerRadius = dp(20).toFloat()
                setStroke(dp(1), Color.parseColor("#D97757"))
            }
            elevation = dp(6).toFloat()
        }
        val dot = TextView(this).apply {
            text = "●"
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            setTextColor(Color.parseColor("#57A67D"))
            setPadding(0, 0, dp(6), 0)
        }
        val tvMini = TextView(this).apply {
            text = "银龄慧眼启动中…"
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            setTextColor(Color.WHITE)
            typeface = Typeface.MONOSPACE
            maxLines = 1
        }
        val tvArrow = TextView(this).apply {
            text = "▾"
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            setTextColor(Color.parseColor("#CFC8B8"))
            setPadding(dp(6), 0, 0, 0)
        }
        pill.addView(dot)
        pill.addView(tvMini)
        pill.addView(tvArrow)

        // 2. 可展开悬浮详情面板（开发者模式看全套遥测；普通模式看适老大字弹窗）
        val panel = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            visibility = View.GONE
            setPadding(dp(14), dp(12), dp(14), dp(12))
            background = GradientDrawable().apply {
                setColor(Color.parseColor("#F21C1B19"))
                cornerRadius = dp(16).toFloat()
                setStroke(dp(1), Color.parseColor("#D97757"))
            }
            elevation = dp(8).toFloat()
            layoutParams = LinearLayout.LayoutParams(dp(306), LinearLayout.LayoutParams.WRAP_CONTENT).apply {
                topMargin = dp(6)
            }
        }

        val headerRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        val tvHeader = TextView(this).apply {
            text = "SilverEye v3 · 实时面板"
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f)
            setTextColor(Color.parseColor("#F4F1EA"))
            paint.isFakeBoldText = true
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
        }
        val btnDock = makeChipButton("左右角", "#44627B") {
            dockedRight = !dockedRight
            overlayParams?.let { p ->
                p.x = if (dockedRight) max(dp(8), screenWidthPx - dp(240)) else dp(10)
                runCatching { wm.updateViewLayout(root, p) }
            }
        }
        val btnCollapse = makeChipButton("收起", "#534F47") { toggleExpanded(false) }
        headerRow.addView(tvHeader)
        headerRow.addView(btnDock)
        headerRow.addView(btnCollapse)

        val scroll = ScrollView(this).apply {
            layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
                topMargin = dp(8)
            }
        }
        val contentCol = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        val tvPrimary = TextView(this).apply {
            text = "正在等待首次采样…"
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
            setTextColor(Color.WHITE)
            setLineSpacing(dp(3).toFloat(), 1f)
        }
        val tvMetrics = TextView(this).apply {
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
            setTextColor(Color.parseColor("#D9C7B0"))
            typeface = Typeface.MONOSPACE
            setPadding(0, dp(8), 0, 0)
            setLineSpacing(dp(2).toFloat(), 1f)
        }
        val tvTexts = TextView(this).apply {
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
            setTextColor(Color.parseColor("#B8B2A6"))
            setPadding(0, dp(8), 0, 0)
            setLineSpacing(dp(2).toFloat(), 1f)
        }
        contentCol.addView(tvPrimary)
        contentCol.addView(tvMetrics)
        contentCol.addView(tvTexts)
        scroll.addView(contentCol)

        val actionRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.END
            setPadding(0, dp(10), 0, 0)
        }
        val btnSpeak = makeChipButton("🔊 语音播报", "#D97757") {}
        val btnOpenHome = makeChipButton("回主界面", "#4C7A61") {
            val open = Intent(this, MainActivity::class.java).apply {
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_SINGLE_TOP)
            }
            startActivity(open)
        }
        val btnStop = makeChipButton("停止守护", "#B84A39") { stopSelf() }
        actionRow.addView(btnSpeak)
        actionRow.addView(btnOpenHome)
        actionRow.addView(btnStop)

        panel.addView(headerRow)
        panel.addView(scroll)
        panel.addView(actionRow)

        root.addView(pill)
        root.addView(panel)

        val params = WindowManager.LayoutParams(
            WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE,
            PixelFormat.TRANSLUCENT,
        ).apply {
            gravity = Gravity.TOP or Gravity.START
            x = dp(10)
            y = statusBarHeightPx + dp(8) // 严格避开顶部状态栏！
        }

        // 手势：单击 / 长按 / 向下拉动(>28dp) -> 展开或收起悬浮面板；自由拖动可任意挪到左上/右上/边缘！
        var downX = 0f
        var downY = 0f
        var startX = 0
        var startY = 0
        var moved = false
        var longPressFired = false
        val longPressRunnable = Runnable {
            longPressFired = true
            toggleExpanded(!isExpanded)
        }

        pill.setOnTouchListener { _, ev ->
            when (ev.action) {
                MotionEvent.ACTION_DOWN -> {
                    downX = ev.rawX; downY = ev.rawY
                    startX = params.x; startY = params.y
                    moved = false
                    longPressFired = false
                    mainHandler.postDelayed(longPressRunnable, 420L)
                    true
                }
                MotionEvent.ACTION_MOVE -> {
                    val dx = (ev.rawX - downX).toInt()
                    val dy = (ev.rawY - downY).toInt()
                    if (abs(dx) > dp(6) || abs(dy) > dp(6)) {
                        moved = true
                        mainHandler.removeCallbacks(longPressRunnable)
                    }
                    params.x = (startX + dx).coerceAtLeast(0)
                    params.y = (startY + dy).coerceAtLeast(statusBarHeightPx)
                    runCatching { wm.updateViewLayout(root, params) }
                    true
                }
                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                    mainHandler.removeCallbacks(longPressRunnable)
                    val dx = ev.rawX - downX
                    val dy = ev.rawY - downY
                    if (!longPressFired) {
                        if (!moved) {
                            // 单击直接切换展开/收起
                            toggleExpanded(!isExpanded)
                        } else if (!isExpanded && dy > dp(28) && abs(dy) > abs(dx) * 1.3f) {
                            // 明显向下拉动胶囊 -> 展开详情悬浮窗并回弹回顶部位置
                            params.x = startX
                            params.y = startY
                            toggleExpanded(true)
                        }
                    }
                    true
                }
                else -> false
            }
        }

        runCatching { wm.addView(root, params) }
        rootContainer = root
        miniPill = pill
        miniDot = dot
        miniText = tvMini
        miniArrow = tvArrow
        expandedPanel = panel
        panelHeaderTitle = tvHeader
        panelBodyPrimary = tvPrimary
        panelBodyMetrics = tvMetrics
        panelBodyTexts = tvTexts
        panelBtnSpeak = btnSpeak
        panelBtnActionRow = actionRow
        overlayParams = params
    }

    private fun makeChipButton(label: String, bgHex: String, onClick: () -> Unit): TextView {
        return TextView(this).apply {
            text = label
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
            setTextColor(Color.WHITE)
            setPadding(dp(9), dp(5), dp(9), dp(5))
            background = GradientDrawable().apply {
                setColor(Color.parseColor(bgHex))
                cornerRadius = dp(999).toFloat()
            }
            layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
                marginStart = dp(6)
            }
            setOnClickListener { onClick() }
        }
    }

    private fun dp(v: Int): Int = (v * resources.displayMetrics.density).toInt()

    private fun createNotificationChannel() {
        val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        val ch = NotificationChannel(CHANNEL_ID, "银龄慧眼守护服务", NotificationManager.IMPORTANCE_LOW)
        nm.createNotificationChannel(ch)
    }

    private fun buildNotification(text: String): Notification {
        val openIntent = PendingIntent.getActivity(
            this, 0, Intent(this, MainActivity::class.java), PendingIntent.FLAG_IMMUTABLE,
        )
        val stopIntent = PendingIntent.getService(
            this, 1, Intent(this, FloatingGuardService::class.java).apply { action = ACTION_STOP }, PendingIntent.FLAG_IMMUTABLE,
        )
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setContentTitle("银龄慧眼 · 离线守护运行中")
            .setContentText(text)
            .setSmallIcon(android.R.drawable.ic_lock_idle_lock)
            .setContentIntent(openIntent)
            .addAction(android.R.drawable.ic_menu_close_clear_cancel, "停止守护", stopIntent)
            .setOngoing(true)
            .build()
    }

    private fun releaseProjection() {
        runCatching { virtualDisplay?.release() }
        runCatching { imageReader?.close() }
        runCatching {
            projectionCallback?.let { mediaProjection?.unregisterCallback(it) }
            mediaProjection?.stop()
        }
        virtualDisplay = null; imageReader = null; projectionCallback = null; mediaProjection = null
        synchronized(imageReaderLock) {
            lastFrameCopy?.let { if (!it.isRecycled) it.recycle() }
            lastFrameCopy = null
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        _running.value = false
        monitorJob?.cancel()
        domTrackJob?.cancel()
        visualTrackJob?.cancel()
        audioCaptureJob?.cancel()
        settingsWatchJob?.cancel()
        scope.cancel()
        releaseProjection()
        devOverlayView?.let { runCatching { windowManager?.removeView(it) } }
        devOverlayView = null
        rootContainer?.let { runCatching { windowManager?.removeView(it) } }
        rootContainer = null
        runCatching { tts?.stop(); tts?.shutdown() }
    }
}
