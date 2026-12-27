package com.silvereye.app.service

import android.animation.ValueAnimator
import android.annotation.SuppressLint
import android.app.Activity
import android.app.Dialog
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
import android.os.PowerManager
import android.speech.tts.TextToSpeech
import android.util.DisplayMetrics
import android.util.Log
import android.view.ContextThemeWrapper
import android.view.Gravity
import android.view.View
import android.view.Window
import android.view.WindowManager
import android.view.animation.DecelerateInterpolator
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.platform.ComposeView
import androidx.core.app.NotificationCompat
import com.silvereye.app.R
import com.silvereye.app.MainActivity
import com.silvereye.app.SilverEyeApplication
import com.silvereye.app.accessibility.HapticAlertManager
import com.silvereye.app.accessibility.SensoryCompensationFormatter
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

    // 独立后台 3 秒环形音频缓冲（本地模式 0ms 取整窗；云端模式仅取自上次游标以来的无损增量片段，流量直降 9 倍！）
    private val audioRingLock = Any()
    private val audioRingBuf = FloatArray(16000 * 3)
    private var audioRingWritePos = 0
    private var audioRingFilled = 0
    private var audioRingTotalWritten: Long = 0L
    private var lastCloudAudioCursor: Long = 0L
    @Volatile private var audioRouteResetToken: Long = 0L
    @Volatile private var isInNonMediaStandby: Boolean = false
    @Volatile private var standbyReason: String = ""
    @Volatile private var audioCaptureRestricted: Boolean = false

    private lateinit var hapticManager: HapticAlertManager
    private var lastHapticVideoKey: Long = -1L
    private var lastHapticShotId: Int = -1
    private var lastHapticScore: Float = 0f
    private var lastHapticWasHigh: Boolean = false

    private var windowManager: WindowManager? = null
    private var devOverlayView: DevElementOverlayView? = null
    private var overlayLifecycleOwner: OverlayWindowLifecycleOwner? = null
    private var overlayDialog: Dialog? = null
    private var overlayGlassBgDrawable: GradientDrawable? = null
    private var dismissOverlayView: ComposeView? = null
    private val overlayUiState = MutableStateFlow(OverlayUiState())

    private var overlayParams: WindowManager.LayoutParams? = null
    private var morphAnimator: ValueAnimator? = null
    private var snapAnimator: ValueAnimator? = null
    private var hideDismissRunnable: Runnable? = null
    private var wakeLock: PowerManager.WakeLock? = null
    private var isExpanded: Boolean = false
    @Volatile private var expandedByUser: Boolean = false
    @Volatile private var lastOverlayMorphAtMs: Long = 0L
    private var dockedRight: Boolean = true
    private var screenWidthPx: Int = 1080
    private var screenHeightPx: Int = 2400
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
        hapticManager = HapticAlertManager(applicationContext)
        createNotificationChannel()
        statusBarHeightPx = resolveStatusBarHeight()
        initTtsEngine()
    }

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
            }
        }
    }

    private fun speakText(text: String, utteranceId: String = "se_overlay") {
        if (ttsReady && tts != null) {
            tts?.speak(text, TextToSpeech.QUEUE_FLUSH, null, utteranceId)
        } else {
            initTtsEngine()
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

        val notif = buildNotification("静鉴正在本地离线守护画面、配音与实时字幕")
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
        acquireKeepAliveWakeLock()
        _running.value = true
        watchSettingsChanges()
        startContinuousAudioCapture()
        startRealTimeElementTrackers()
        startMonitorLoop()
        return START_REDELIVER_INTENT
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
            screenHeightPx = dm.heightPixels.coerceAtLeast(1280)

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
            audioRingTotalWritten += count.toLong()
        }
    }

    private fun clearAudioRing() {
        synchronized(audioRingLock) {
            audioRingWritePos = 0
            audioRingFilled = 0
            audioRingTotalWritten = 0L
            lastCloudAudioCursor = 0L
        }
    }

    /**
     * 云端极速增量音频读取：
     * - 首帧或跨度过长时最多发送最近 1.6s 初始窗（isDelta=false）；
     * - 后续连续帧仅发送自上次以来的无损增量样本（如 0.35s ≈ 8KB GZIP，零音质损失，包体暴降 9 倍！）；
     * - 若本间隔内新样本不足 0.1s 或全静音，返回 null 让云端复用服务端环形窗（0 字节音频传输）。
     */
    private fun snapshotAudioDeltaForCloud(firstMaxSec: Float = 1.6f, deltaMaxSec: Float = 2.0f): Pair<FloatArray?, Boolean> {
        synchronized(audioRingLock) {
            if (audioRingFilled <= 0 || audioRingTotalWritten <= 0L) return null to true
            val cap = audioRingBuf.size
            val newCount = audioRingTotalWritten - lastCloudAudioCursor
            val isFullInit = lastCloudAudioCursor == 0L || newCount > cap.toLong()
            val want = if (isFullInit) {
                if (audioRingFilled < 4800) return null to true // 不足 0.3s 暂不空发
                minOf(audioRingFilled, (firstMaxSec * 16000f).toInt().coerceAtMost(cap))
            } else {
                if (newCount < 1600L) return null to true // 不足 0.1s 新音频无需重复传
                minOf(newCount.toInt(), audioRingFilled, (deltaMaxSec * 16000f).toInt().coerceAtMost(cap))
            }
            val out = FloatArray(want)
            val start = (audioRingWritePos - want + cap) % cap
            val firstPart = minOf(want, cap - start)
            System.arraycopy(audioRingBuf, start, out, 0, firstPart)
            if (firstPart < want) {
                System.arraycopy(audioRingBuf, 0, out, firstPart, want - firstPart)
            }
            lastCloudAudioCursor = audioRingTotalWritten
            // 快速峰值门控：纯静音增量免传输，但初始窗保留以便服务端知晓状态
            if (!isFullInit) {
                var peak = 0f
                for (i in out.indices step 4) {
                    val a = abs(out[i])
                    if (a > peak) peak = a
                }
                if (peak < 0.002f) return null to true
            }
            return out to (!isFullInit)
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
                                    if (silentBlocks >= 10) {
                                        audioCaptureRestricted = true
                                    }
                                    // 仅等待 1.6s（16 块 × 100ms）确认内录被 App 禁止即切换麦克风兜底，大幅缩短前几秒声音真空期
                                    if (silentBlocks >= 16 && app.settingsRepo.state.value.preferMicFallbackWhenCaptureMuted) {
                                        useMic = true
                                        clearAudioRing()
                                        break
                                    }
                                } else {
                                    silentBlocks = 0
                                    audioCaptureRestricted = false
                                }
                            } else {
                                // 麦克风兜底态依然全静音（例如用户手机完全静音播放），诚实标记采集受限
                                if (audioManager.isMusicActive && !isInNonMediaStandby) {
                                    audioCaptureRestricted = true
                                }
                            }
                        } else {
                            silentBlocks = 0
                            audioCaptureRestricted = false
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

    /** 切视频或待机时清空上一帧软件缓存，保留 ImageReader 最新表面帧以防静止页永久无帧可取。 */
    private fun clearLastFrameCache() {
        synchronized(imageReaderLock) {
            val prev = lastFrameCopy
            lastFrameCopy = null
            lastFrameAtMs = 0L
            if (prev != null && !prev.isRecycled) prev.recycle()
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
                    syncOverlayWindowAppearance(isDev = isDev, expanded = isExpanded, animate = false)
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
                        devOverlayView?.visibility = View.GONE
                    }
                    return@collect
                }
                val updatedAlerts = app.coordinator.elementTracker.onDomBoxesUpdated(domBoxes)
                val thHigh = app.coordinator.ortEngine.calibration.th_m3_v
                withContext(Dispatchers.Main) {
                    devOverlayView?.updateBoxes(updatedAlerts, thHigh, 0.50f)
                    devOverlayView?.visibility = if (updatedAlerts.isNotEmpty()) View.VISIBLE else View.GONE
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
                        devOverlayView?.updateBoxes(shiftedAlerts, thHigh, 0.50f)
                        devOverlayView?.visibility = if (shiftedAlerts.isNotEmpty()) View.VISIBLE else View.GONE
                    }
                }
            }
        }
    }

    private fun startMonitorLoop() {
        monitorJob?.cancel()
        val app = application as SilverEyeApplication
        monitorJob = scope.launch {
            // 先预热模型并同步悬浮状态
            withContext(Dispatchers.Main) {
                overlayUiState.value = overlayUiState.value.copy(
                    isDev = app.settingsRepo.state.value.appMode == AppMode.DEVELOPER,
                    isStandby = false,
                    report = null,
                )
            }
            runCatching { app.coordinator.warmupModels() }
                .onFailure { e ->
                    Log.e(TAG, "warmupModels failed", e)
                    withContext(Dispatchers.Main) {
                        overlayUiState.value = overlayUiState.value.copy(
                            isStandby = true,
                            standbyReason = "模型加载异常",
                        )
                    }
                }

            while (isActive) {
                val settings = app.settingsRepo.state.value
                val isDev = settings.appMode == AppMode.DEVELOPER
                val tier = settings.effectiveTier
                val a11y = SilverEyeAccessibilityService.snapshot.value

                // 0. 静鉴自身前台或非媒体纯 UI 页面自动屏蔽（不依赖无障碍也能防自扫）：零视觉推理、零框、立刻止震进入待机
                val selfForeground = com.silvereye.app.MainActivity.isSelfAppForeground
                if (selfForeground || a11y.isNonMediaUiPage) {
                    val reasonLabel = if (selfForeground) "静鉴主界面" else a11y.nonMediaReason.ifBlank { "非媒体页" }
                    val enteringStandby = !isInNonMediaStandby || a11y.videoSwitchToken != lastObservedSwitchToken
                    isInNonMediaStandby = true
                    standbyReason = reasonLabel
                    if (enteringStandby) {
                        hapticManager.cancel()
                        lastObservedSwitchToken = a11y.videoSwitchToken
                        currentVideoKey += 1L
                        audioRouteResetToken += 1L
                        audioCaptureRestricted = false
                        app.coordinator.resetLiveContext()
                        clearAudioRing()
                        clearLastFrameCache()
                        lastSceneSignature = null
                    }
                    withContext(Dispatchers.Main) {
                        renderStandbyOverlay(reasonLabel, isDev, enteringStandby = enteringStandby)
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

                // 1. 感知点击、滑动、切页、或屏幕信息实质变更 -> 立刻止震、清空旧帧与防抖，并设置 420ms 滑屏稳帧静默期
                if (a11y.videoSwitchToken != lastObservedSwitchToken) {
                    hapticManager.cancel()
                    lastObservedSwitchToken = a11y.videoSwitchToken
                    currentVideoKey += 1L
                    audioRouteResetToken += 1L
                    audioCaptureRestricted = false
                    app.coordinator.resetLiveContext()
                    clearAudioRing()
                    clearLastFrameCache()
                    lastSceneSignature = null
                    val nowSw = System.currentTimeMillis()
                    videoSwitchedAtMs = nowSw
                    settleUntilMs = nowSw + 420L
                    withContext(Dispatchers.Main) {
                        devOverlayView?.clearBoxes()
                        if (!isDev && isExpanded && !expandedByUser) toggleExpanded(false, byUser = false)
                        overlayUiState.value = overlayUiState.value.copy(
                            isDev = isDev,
                            isStandby = false,
                            report = null,
                        )
                    }
                    delay(180L)
                    continue
                }

                val nowTick = System.currentTimeMillis()
                if (nowTick < settleUntilMs) {
                    delay(minOf(180L, settleUntilMs - nowTick))
                    continue
                }

                val tFrameLoopStart = System.currentTimeMillis()
                val isCloudMode = settings.computeMode == com.silvereye.app.config.ComputeMode.CLOUD_MODAL
                val bmp = acquireLatestScreenBitmap(allowReuseMs = 8000L)
                if (bmp != null) {
                    // 2. 仅在单视频全屏模式且未开无障碍时，通过画面巨变兜底感知切视频（多图列表滚动绝不误清红框！）
                    val sig = VisionQuality.computeFrameSignature(bmp)
                    val sceneDiff = VisionQuality.signatureDiff(lastSceneSignature, sig)
                    val isMultiFeed = a11y.mediaElements.size >= 2
                    val justMorphedOverlay = (System.currentTimeMillis() - lastOverlayMorphAtMs) < 900L
                    if (!isMultiFeed && !justMorphedOverlay && lastSceneSignature != null && sceneDiff > 0.25f) {
                        hapticManager.cancel()
                        currentVideoKey += 1L
                        audioRouteResetToken += 1L
                        audioCaptureRestricted = false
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
                            if (!isDev && isExpanded && !expandedByUser) toggleExpanded(false, byUser = false)
                            overlayUiState.value = overlayUiState.value.copy(
                                isDev = isDev,
                                isStandby = false,
                                report = null,
                            )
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

                    // 本地模式 0ms 取满 3.0s 波形窗；云端模式仅取自上次游标以来的无损增量片段（流量降 9 倍！）
                    val (audioPcm, audioIsDelta) = if (isCloudMode) {
                        snapshotAudioDeltaForCloud()
                    } else {
                        snapshotAudioRing(durationSec = 3.0f) to false
                    }

                    val report = runCatching {
                        app.coordinator.analyzeLiveSnapshot(
                            frame = bmp,
                            pcm16k = audioPcm,
                            a11yText = a11y.extractedScreenText,
                            sourceLabel = "跨应用静鉴 · ${a11y.foregroundAppLabel}",
                            mediaBoundsNorm = a11y.primaryMediaBoundsNorm,
                            mediaElements = a11y.mediaElements,
                            audioCaptureRestricted = audioCaptureRestricted,
                            a11yTextBoxes = a11y.textBoxes,
                            pcmIsDelta = audioIsDelta,
                        )
                    }.onFailure { e ->
                        Log.e(TAG, "analyzeLiveSnapshot failed", e)
                    }.getOrNull()
                    bmp.recycle()

                    if (report != null) {
                        publishLiveReport(report, settings, isDev)
                    }
                } else if (a11y.extractedScreenText.length >= 12 && (System.currentTimeMillis() - videoSwitchedAtMs) >= 850L) {
                    // 静止聊天/文字页无新视频帧时的即时兜底：直接依据无障碍文字与坐标输出结论并在原屏荧光笔圈词！
                    val textFallback = runCatching {
                        app.coordinator.analyzeLiveTextFallback(
                            a11yText = a11y.extractedScreenText,
                            a11yTextBoxes = a11y.textBoxes,
                            sourceLabel = "跨应用静鉴 · ${a11y.foregroundAppLabel}",
                        )
                    }.getOrNull()
                    if (textFallback != null) {
                        publishLiveReport(textFallback, settings, isDev)
                    }
                }

                val loopElapsedMs = System.currentTimeMillis() - tFrameLoopStart
                val intervalMs = if (isCloudMode) {
                    // 云端模式零死等节流：若单帧网络往返已 >=245ms 则仅隔 15ms 立刻发下一帧，彻底告别发完硬睡 260ms！
                    (260L - loopElapsedMs).coerceAtLeast(15L)
                } else {
                    (1000f / tier.sampleFps).toLong().coerceIn(200L, 1200L) + tier.cooldownMs
                }
                delay(intervalMs)
            }
        }
    }

    private suspend fun publishLiveReport(
        report: FullDetectionReport,
        settings: com.silvereye.app.config.SettingsState,
        isDev: Boolean,
    ) {
        _latestLiveReport.value = report
        withContext(Dispatchers.Main) {
            renderOverlayForState(report, isDev)

            // 静鉴模式核心触觉代偿：50%~100% 无级振幅 + 镜头分段同步（切回实拍瞬时止震，切入新 AI 镜头即刻预警！）
            val presentation = SensoryCompensationFormatter.format(report)
            val semantic = presentation.hapticSemantic
            val curShotId = report.verdict.spliceSummary?.currentShotId ?: 1
            if (!isDev && settings.hapticAlertEnabled && semantic != null && presentation.hapticScore >= 0.50f) {
                val isNewVideo = lastHapticVideoKey != currentVideoKey
                val isNewShot = lastHapticShotId != curShotId
                val escalatedToHigh = presentation.isHighRisk && !lastHapticWasHigh
                val jumpedStronger = (presentation.hapticScore - lastHapticScore) >= 0.14f
                val shouldVibrate = isNewVideo || isNewShot || escalatedToHigh || (!settings.alertOncePerVideo && jumpedStronger)
                if (shouldVibrate) {
                    lastHapticVideoKey = currentVideoKey
                    lastHapticShotId = curShotId
                    lastHapticScore = presentation.hapticScore
                    lastHapticWasHigh = presentation.isHighRisk
                    hapticManager.triggerContinuousAlert(
                        score = presentation.hapticScore,
                        semantic = semantic,
                        highRiskRepeatEnabled = settings.hapticHighRiskRepeat,
                        isHigh = presentation.isHighRisk,
                    )
                }
            } else if (!isDev && (semantic == null || presentation.hapticScore < 0.50f)) {
                // 混剪视频切回实拍安全镜头时立刻止震并复位，杜绝拖尾震动误导听障用户！
                if (lastHapticWasHigh || lastHapticScore >= 0.50f) {
                    hapticManager.cancel()
                    lastHapticWasHigh = false
                    lastHapticScore = 0f
                }
            }

            // 检出高风险时：语音外放默认关闭（仅用户显式开启时朗读）
            val isHighOrFraud = report.verdict.level == VerdictLevel.HIGH || report.verdict.textRiskFlagged
            if (!isDev && isHighOrFraud && (!settings.alertOncePerVideo || lastAlertVideoKey != currentVideoKey)) {
                lastAlertVideoKey = currentVideoKey
                if (settings.ttsAutoReadHighRisk) {
                    speakText(presentation.mainTitle, "se_alert")
                }
            }
        }
    }

    /** 命中非媒体纯 UI 页面时的静默待机态渲染：清空全部红框，胶囊柔和提示已暂停。 */
    private fun renderStandbyOverlay(reason: String, isDev: Boolean, enteringStandby: Boolean = false) {
        if (overlayDialog == null) return
        devOverlayView?.clearBoxes()
        devOverlayView?.visibility = View.GONE
        // 绝不强行合拢用户手动点开的卡片；仅在从媒体页刚切进待机页时收起高风险自动弹窗
        if (enteringStandby && !isDev && isExpanded && !expandedByUser) {
            toggleExpanded(false, byUser = false)
        }
        overlayUiState.value = overlayUiState.value.copy(
            isDev = isDev,
            isStandby = true,
            standbyReason = reason,
        )
    }

    private fun renderOverlayForState(report: FullDetectionReport?, isDev: Boolean) {
        if (overlayDialog == null) return
        if (report == null) {
            devOverlayView?.clearBoxes()
            devOverlayView?.visibility = View.GONE
            overlayUiState.value = overlayUiState.value.copy(
                isDev = isDev,
                isStandby = false,
                report = null,
            )
            return
        }

        val v = report.verdict
        val pv = v.visionProbGated
        val pa = v.audioProbGated

        val settings = (application as SilverEyeApplication).settingsRepo.state.value
        val isWarmup = v.level == VerdictLevel.INSUFFICIENT &&
            pv == null &&
            pa == null &&
            !v.textRiskFlagged &&
            v.headline.contains("采样稳帧")
        val allElems = report.vision?.pageElements.orEmpty()
        val screenKws = if (!isWarmup && (isDev || settings.journalVisualHighlight)) {
            report.screenKeywordHighlights
        } else {
            emptyList()
        }
        if (isDev) {
            val allowDrawBoxes = !isWarmup && (allElems.size >= 2 || (pv != null && pv >= v.visionWatchThreshold && v.level != VerdictLevel.LOW))
            val alertElems = if (allowDrawBoxes) {
                allElems.map { e ->
                    if (allElems.size == 1 && pv != null) e.copy(prob = pv) else e
                }.filter { it.prob >= v.visionWatchThreshold }
            } else emptyList()
            devOverlayView?.updateBoxes(alertElems, v.visionThreshold, v.visionWatchThreshold, journalMode = false, keywords = screenKws)
            devOverlayView?.visibility = if (alertElems.isNotEmpty() || screenKws.isNotEmpty()) View.VISIBLE else View.GONE
        } else {
            // 静鉴普通模式：直接在原屏幕上圈画【疑似 AI 图片/视频】与【手帐荧光笔高危关键词】；仅配音异常时绝不乱框图片
            val presentation = SensoryCompensationFormatter.format(report)
            val allowJournalBox = !isWarmup && settings.journalVisualHighlight && presentation.shouldHighlightVisionOnScreen
            val alertElems = if (allowJournalBox) {
                allElems.map { e ->
                    if (allElems.size == 1 && pv != null) e.copy(prob = pv) else e
                }.filter { it.prob >= v.visionWatchThreshold }
            } else emptyList()
            devOverlayView?.updateBoxes(alertElems, v.visionThreshold, v.visionWatchThreshold, journalMode = true, keywords = screenKws)
            devOverlayView?.visibility = if (alertElems.isNotEmpty() || screenKws.isNotEmpty()) View.VISIBLE else View.GONE
        }

        overlayUiState.value = overlayUiState.value.copy(
            isDev = isDev,
            isStandby = false,
            report = report,
        )
    }

    private fun targetSizePx(isDev: Boolean, expanded: Boolean): Pair<Int, Int> = when {
        expanded && isDev -> Pair(dp(318), dp(404))
        expanded -> Pair(dp(308), dp(388))
        isDev -> Pair(dp(132), dp(38))
        else -> Pair(dp(166), dp(42))
    }

    private fun updateWindowGlassBackground(isDev: Boolean, cornerRadiusPx: Float, rebindWindow: Boolean = true) {
        val bg = overlayGlassBgDrawable ?: return
        bg.cornerRadius = cornerRadiusPx
        // 给 SurfaceFlinger 硬件局部背景模糊提供极清透玻璃底色（确保圆角轮廓完整进入硬件模糊区域，窗外 100% 透明！）
        bg.setColor(if (isDev) Color.parseColor("#8C0F172A") else Color.parseColor("#78F8FAFF"))
        bg.invalidateSelf()
        if (!rebindWindow) return
        val win = overlayDialog?.window ?: return
        runCatching {
            win.setBackgroundDrawable(bg)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                win.setBackgroundBlurRadius(dp(26))
            }
        }
    }

    private fun syncOverlayWindowAppearance(isDev: Boolean, expanded: Boolean, animate: Boolean) {
        val win = overlayDialog?.window ?: return
        val params = overlayParams ?: return
        val (targetW, targetH) = targetSizePx(isDev, expanded)
        val targetCorner = if (expanded) dp(26).toFloat() else (targetH / 2f)
        val margin = dp(10)
        val targetX = if (dockedRight) {
            (screenWidthPx - targetW - margin).coerceAtLeast(margin)
        } else {
            margin
        }
        val targetY = params.y.coerceIn(
            statusBarHeightPx + dp(10),
            (screenHeightPx - targetH - dp(24)).coerceAtLeast(statusBarHeightPx + dp(10)),
        )

        morphAnimator?.cancel()
        snapAnimator?.cancel()

        if (!animate) {
            params.width = targetW
            params.height = targetH
            params.x = targetX
            params.y = targetY
            updateWindowGlassBackground(isDev, targetCorner)
            runCatching { win.attributes = params }
            return
        }

        val startW = params.width.coerceAtLeast(dp(40))
        val startH = params.height.coerceAtLeast(dp(38))
        val startX = params.x
        val startY = params.y
        val startCorner = if (expanded) (startH / 2f) else dp(26).toFloat()

        morphAnimator = ValueAnimator.ofFloat(0f, 1f).apply {
            duration = 230L
            interpolator = DecelerateInterpolator(2.1f)
            addUpdateListener { anim ->
                val t = anim.animatedValue as Float
                params.width = (startW + (targetW - startW) * t).toInt()
                params.height = (startH + (targetH - startH) * t).toInt()
                params.x = (startX + (targetX - startX) * t).toInt()
                params.y = (startY + (targetY - startY) * t).toInt()
                updateWindowGlassBackground(
                    isDev = isDev,
                    cornerRadiusPx = startCorner + (targetCorner - startCorner) * t,
                    rebindWindow = (t >= 0.99f),
                )
                runCatching { win.attributes = params }
            }
            start()
        }
    }

    private fun toggleExpanded(expand: Boolean, byUser: Boolean = true) {
        if (byUser) {
            // 用户主动点开或收起悬浮窗即视为已确认，立刻停止震动与二次重提醒
            hapticManager.cancel()
        }
        if (expand == isExpanded) {
            if (expand && byUser) expandedByUser = true
            return
        }
        isExpanded = expand
        expandedByUser = if (expand) byUser else false
        lastOverlayMorphAtMs = System.currentTimeMillis()
        lastSceneSignature = null
        val isDev = overlayUiState.value.isDev
        overlayUiState.value = overlayUiState.value.copy(
            isExpanded = expand,
            dockedRight = dockedRight,
        )
        syncOverlayWindowAppearance(isDev = isDev, expanded = expand, animate = true)
    }

    private fun animateSnapToEdge(targetX: Int) {
        val win = overlayDialog?.window ?: return
        val params = overlayParams ?: return
        snapAnimator?.cancel()
        val startX = params.x
        if (startX == targetX) return
        snapAnimator = ValueAnimator.ofInt(startX, targetX).apply {
            duration = 220L
            interpolator = DecelerateInterpolator(1.6f)
            addUpdateListener { anim ->
                params.x = anim.animatedValue as Int
                runCatching { win.attributes = params }
            }
            start()
        }
    }

    @SuppressLint("ClickableViewAccessibility")
    private fun showFloatingOverlay() {
        if (overlayDialog != null) return
        val wm = getSystemService(Context.WINDOW_SERVICE) as WindowManager
        windowManager = wm

        val dm = DisplayMetrics()
        @Suppress("DEPRECATION")
        wm.defaultDisplay.getRealMetrics(dm)
        screenWidthPx = dm.widthPixels.coerceAtLeast(720)
        screenHeightPx = dm.heightPixels.coerceAtLeast(1280)

        val initIsDev = (application as SilverEyeApplication).settingsRepo.state.value.appMode == AppMode.DEVELOPER
        dockedRight = true
        overlayUiState.value = OverlayUiState(isDev = initIsDev, dockedRight = true)

        val owner = OverlayWindowLifecycleOwner().also { it.onCreate() }
        overlayLifecycleOwner = owner

        // 0. 开发者模式全屏透明穿透瞄准框层（默认 GONE，仅实际有框时显示，且 alpha=0.76f 严格低于 Android 12+ 0.80f 触摸遮挡阈值！）
        val boxLayer = DevElementOverlayView(this).apply {
            visibility = View.GONE
        }
        val boxParams = WindowManager.LayoutParams(
            WindowManager.LayoutParams.MATCH_PARENT,
            WindowManager.LayoutParams.MATCH_PARENT,
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE or
                WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN or
                WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS,
            PixelFormat.TRANSLUCENT,
        ).apply {
            gravity = Gravity.TOP or Gravity.START
            alpha = 0.76f
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                layoutInDisplayCutoutMode = WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES
            }
        }
        runCatching {
            wm.addView(boxLayer, boxParams)
            devOverlayView = boxLayer
        }

        // 1. 底部磁吸关闭区（局部小窗 + 默认 GONE，绝不盖全屏、绝不与 devOverlayView 叠加触发 Untrusted Touch 封锁！）
        val dismissView = ComposeView(this).apply {
            visibility = View.GONE
            owner.attachToView(this)
            setContent {
                val ui by overlayUiState.collectAsState()
                FloatingDismissZoneOverlay(
                    visible = ui.isDragging,
                    isHovering = ui.isOverDismissZone,
                )
            }
        }
        val dismissParams = WindowManager.LayoutParams(
            dp(280),
            dp(148),
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE or
                WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
            PixelFormat.TRANSLUCENT,
        ).apply {
            gravity = Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL
            alpha = 0.78f
        }
        runCatching {
            wm.addView(dismissView, dismissParams)
            dismissOverlayView = dismissView
        }

        // 2. 主悬浮窗：基于 Dialog(TYPE_APPLICATION_OVERLAY) + Window.setBackgroundBlurRadius
        //    由 Android SurfaceFlinger 硬件合成器 120fps 真·实时局部模糊圆角卡片正后方的画面，窗外 100% 锐利不糊全屏！
        val themedCtx = ContextThemeWrapper(this, R.style.Theme_SilverEye)
        val dialog = Dialog(themedCtx)
        dialog.requestWindowFeature(Window.FEATURE_NO_TITLE)
        dialog.setCancelable(false)
        dialog.setCanceledOnTouchOutside(false)

        val (initW, initH) = targetSizePx(initIsDev, expanded = false)
        val glassDrawable = GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = initH / 2f
            setColor(if (initIsDev) Color.parseColor("#8C0F172A") else Color.parseColor("#78F8FAFF"))
        }
        overlayGlassBgDrawable = glassDrawable

        val win = dialog.window!!
        win.setType(WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY)
        win.clearFlags(WindowManager.LayoutParams.FLAG_DIM_BEHIND)
        win.clearFlags(WindowManager.LayoutParams.FLAG_BLUR_BEHIND)
        win.addFlags(
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                WindowManager.LayoutParams.FLAG_NOT_TOUCH_MODAL or
                WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS,
        )

        val params = win.attributes.apply {
            gravity = Gravity.TOP or Gravity.START
            width = initW
            height = initH
            x = (screenWidthPx - initW - dp(10)).coerceAtLeast(dp(10))
            y = (screenHeightPx * 0.24f).toInt().coerceAtLeast(statusBarHeightPx + dp(24))
            format = PixelFormat.TRANSLUCENT
            dimAmount = 0f
        }
        win.attributes = params
        overlayParams = params

        val overlayCompose = ComposeView(themedCtx).apply {
            setContent {
                val ui by overlayUiState.collectAsState()
                FloatingOverlayContent(
                    state = ui,
                    onRequestExpand = { toggleExpanded(true) },
                    onRequestCollapse = { toggleExpanded(false) },
                    onSpeak = { text -> speakText(text, "se_panel") },
                    onOpenHome = {
                        toggleExpanded(false)
                        val open = Intent(this@FloatingGuardService, MainActivity::class.java).apply {
                            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_SINGLE_TOP)
                        }
                        startActivity(open)
                    },
                    onDragStart = {
                        morphAnimator?.cancel()
                        snapAnimator?.cancel()
                        hideDismissRunnable?.let { mainHandler.removeCallbacks(it) }
                        hideDismissRunnable = null
                        dismissOverlayView?.visibility = View.VISIBLE
                        overlayUiState.value = overlayUiState.value.copy(
                            isDragging = true,
                            isOverDismissZone = false,
                        )
                    },
                    onDragDelta = { dx, dy ->
                        val curW = params.width.coerceAtLeast(dp(40))
                        val curH = params.height.coerceAtLeast(dp(38))
                        params.x = (params.x + dx.toInt()).coerceIn(dp(4), (screenWidthPx - curW - dp(4)).coerceAtLeast(dp(4)))
                        params.y = (params.y + dy.toInt()).coerceIn(statusBarHeightPx + dp(8), (screenHeightPx - curH - dp(12)).coerceAtLeast(statusBarHeightPx + dp(8)))
                        runCatching { win.attributes = params }

                        val centerX = params.x + curW / 2
                        val centerY = params.y + curH / 2
                        val inDismiss = centerY > screenHeightPx - dp(150) &&
                            abs(centerX - screenWidthPx / 2) < dp(105)
                        if (overlayUiState.value.isOverDismissZone != inDismiss) {
                            overlayUiState.value = overlayUiState.value.copy(isOverDismissZone = inDismiss)
                        }
                    },
                    onDragEnd = {
                        val shouldDismiss = overlayUiState.value.isOverDismissZone
                        overlayUiState.value = overlayUiState.value.copy(
                            isDragging = false,
                            isOverDismissZone = false,
                        )
                        val hideTask = Runnable { dismissOverlayView?.visibility = View.GONE }
                        hideDismissRunnable = hideTask
                        mainHandler.postDelayed(hideTask, 260L)
                        if (shouldDismiss) {
                            stopSelf()
                        } else {
                            val curW = params.width.coerceAtLeast(dp(40))
                            val margin = dp(10)
                            val snapRight = (params.x + curW / 2) >= screenWidthPx / 2
                            dockedRight = snapRight
                            overlayUiState.value = overlayUiState.value.copy(dockedRight = snapRight)
                            val targetX = if (snapRight) {
                                (screenWidthPx - curW - margin).coerceAtLeast(margin)
                            } else {
                                margin
                            }
                            animateSnapToEdge(targetX)
                        }
                    },
                )
            }
        }

        // 先挂载内容以初始化 PhoneWindow.mDecor，再设置圆角背景与局部硬件背景模糊（避免 setBackgroundBlurRadius NPE）
        dialog.setContentView(
            overlayCompose,
            android.view.ViewGroup.LayoutParams(
                android.view.ViewGroup.LayoutParams.MATCH_PARENT,
                android.view.ViewGroup.LayoutParams.MATCH_PARENT,
            ),
        )
        owner.attachToView(win.decorView)
        owner.attachToView(overlayCompose)
        win.setBackgroundDrawable(glassDrawable)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            // 仅模糊当前窗口圆角轮廓内部背后的实时画面（120fps 硬件级实时透射，绝不糊全屏、绝无套娃！）
            runCatching { win.setBackgroundBlurRadius(dp(26)) }
                .onFailure { Log.w(TAG, "setBackgroundBlurRadius failed", it) }
        }
        runCatching {
            dialog.show()
            // show() 之后再同步一次窗口参数与局部模糊，防止 ROM Dialog.onStart 重置窗口尺寸或背景
            win.attributes = params
            win.setBackgroundDrawable(glassDrawable)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                runCatching { win.setBackgroundBlurRadius(dp(26)) }
            }
            overlayDialog = dialog
        }.onFailure {
            Log.e(TAG, "showFloatingOverlay dialog.show failed", it)
        }
    }

    private fun acquireKeepAliveWakeLock() {
        runCatching {
            if (wakeLock?.isHeld == true) return
            val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
            wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "SilverEye:GuardKeepAlive").apply {
                setReferenceCounted(false)
                acquire(60 * 60 * 1000L)
            }
        }
    }

    private fun releaseKeepAliveWakeLock() {
        runCatching {
            if (wakeLock?.isHeld == true) wakeLock?.release()
            wakeLock = null
        }
    }

    private fun dp(v: Int): Int = (v * resources.displayMetrics.density).toInt()

    private fun createNotificationChannel() {
        val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        val ch = NotificationChannel(CHANNEL_ID, "静鉴 · 无声守护服务", NotificationManager.IMPORTANCE_DEFAULT).apply {
            setSound(null, null)
            enableVibration(false)
            setShowBadge(false)
        }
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
            .setContentTitle("静鉴 · 离线无声守护中")
            .setContentText(text)
            .setSmallIcon(android.R.drawable.ic_lock_idle_lock)
            .setCategory(NotificationCompat.CATEGORY_SERVICE)
            .setPriority(NotificationCompat.PRIORITY_DEFAULT)
            .setForegroundServiceBehavior(NotificationCompat.FOREGROUND_SERVICE_IMMEDIATE)
            .setSilent(true)
            .setContentIntent(openIntent)
            .addAction(android.R.drawable.ic_menu_close_clear_cancel, "停止静鉴", stopIntent)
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
        if (::hapticManager.isInitialized) {
            hapticManager.cancel()
        }
        monitorJob?.cancel()
        domTrackJob?.cancel()
        visualTrackJob?.cancel()
        audioCaptureJob?.cancel()
        settingsWatchJob?.cancel()
        scope.cancel()
        releaseProjection()
        releaseKeepAliveWakeLock()
        morphAnimator?.cancel()
        snapAnimator?.cancel()
        hideDismissRunnable?.let { mainHandler.removeCallbacks(it) }
        hideDismissRunnable = null
        devOverlayView?.let { runCatching { windowManager?.removeView(it) } }
        devOverlayView = null
        dismissOverlayView?.let { runCatching { windowManager?.removeView(it) } }
        dismissOverlayView = null
        overlayDialog?.let { runCatching { it.dismiss() } }
        overlayDialog = null
        overlayGlassBgDrawable = null
        overlayLifecycleOwner?.onDestroy()
        overlayLifecycleOwner = null
        runCatching { tts?.stop(); tts?.shutdown() }
    }
}
