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
import android.graphics.drawable.GradientDrawable
import android.hardware.display.DisplayManager
import android.hardware.display.VirtualDisplay
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioPlaybackCaptureConfiguration
import android.media.AudioRecord
import android.media.ImageReader
import android.media.MediaRecorder
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.os.Build
import android.os.IBinder
import android.speech.tts.TextToSpeech
import android.util.DisplayMetrics
import android.util.TypedValue
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.WindowManager
import android.widget.LinearLayout
import android.widget.TextView
import androidx.core.app.NotificationCompat
import com.silvereye.app.MainActivity
import com.silvereye.app.SilverEyeApplication
import com.silvereye.app.config.AppMode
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
 * 跨应用实时全链路守护前台服务：
 * - MediaProjection 定时按性能档位抓取当前屏幕画面；
 * - Android 10+ AudioPlaybackCapture 内录系统声音（若遇到禁止内录的应用且允许麦克风兜底，自动切换拾音）；
 * - 联动无障碍服务感知切视频事件：切换即清除旧结论，每条视频原则上只主动弹出一次大字适老警示；
 * - Anthropic 暖纸风格可拖动全局悬浮胶囊（普通模式看大字提示，开发者模式一眼看延迟与分数）。
 */
class FloatingGuardService : Service() {

    companion object {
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
    private var monitorJob: Job? = null
    private var windowManager: WindowManager? = null
    private var overlayRoot: LinearLayout? = null
    private var badgeDot: TextView? = null
    private var titleText: TextView? = null
    private var subText: TextView? = null
    private var overlayParams: WindowManager.LayoutParams? = null

    private var mediaProjection: MediaProjection? = null
    private var virtualDisplay: VirtualDisplay? = null
    private var imageReader: ImageReader? = null
    private var tts: TextToSpeech? = null
    private var ttsReady = false

    private var lastAlertSwitchToken = -1L
    private var lastObservedSwitchToken = -1L

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        createNotificationChannel()
        tts = TextToSpeech(this) { status ->
            if (status == TextToSpeech.SUCCESS) {
                tts?.language = Locale.SIMPLIFIED_CHINESE
                ttsReady = true
            }
        }
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_STOP) {
            stopSelf()
            return START_NOT_STICKY
        }

        val notif = buildNotification("银龄慧眼正在本地离线守护短视频")
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val fgType = ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION or ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE
            startForeground(NOTIF_ID, notif, fgType)
        } else {
            startForeground(NOTIF_ID, notif)
        }

        val resCode = intent?.getIntExtra(EXTRA_RESULT_CODE, Activity.RESULT_CANCELED) ?: Activity.RESULT_CANCELED
        @Suppress("DEPRECATION")
        val resData = intent?.getParcelableExtra<Intent>(EXTRA_RESULT_DATA)
        if (resCode == Activity.RESULT_OK && resData != null) {
            setupProjection(resCode, resData)
        }

        showFloatingCapsule()
        _running.value = true
        startMonitorLoop()
        return START_STICKY
    }

    private fun setupProjection(resultCode: Int, data: Intent) {
        releaseProjection()
        val mgr = getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
        val proj = mgr.getMediaProjection(resultCode, data) ?: return
        mediaProjection = proj

        val dm = DisplayMetrics()
        @Suppress("DEPRECATION")
        (getSystemService(Context.WINDOW_SERVICE) as WindowManager).defaultDisplay.getRealMetrics(dm)
        // 降采样到 540px 宽即可兼顾双视角高清裁切与 PP-OCR，极省内存与电耗
        val scale = (540f / max(1, dm.widthPixels)).coerceAtMost(1.0f)
        val capW = max(320, (dm.widthPixels * scale).toInt() and 0xFFFE)
        val capH = max(480, (dm.heightPixels * scale).toInt() and 0xFFFE)

        val reader = ImageReader.newInstance(capW, capH, PixelFormat.RGBA_8888, 2)
        imageReader = reader
        virtualDisplay = proj.createVirtualDisplay(
            "SilverEyeGuardDisplay",
            capW, capH, dm.densityDpi,
            DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
            reader.surface, null, null,
        )
    }

    @SuppressLint("MissingPermission")
    private fun captureAudioSnippet(durationSec: Float, useMicFallback: Boolean): FloatArray? {
        val sr = 16000
        val targetSamples = (durationSec * sr).toInt()
        val minBuf = AudioRecord.getMinBufferSize(sr, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
        val bufBytes = max(minBuf * 2, sr * 2)

        // 1. 优先尝试 Android 10+ AudioPlaybackCapture 内录系统播放声音
        val proj = mediaProjection
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q && proj != null) {
            val captured = runCatching {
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
                val rec = AudioRecord.Builder()
                    .setAudioFormat(fmt)
                    .setBufferSizeInBytes(bufBytes)
                    .setAudioPlaybackCaptureConfig(cfg)
                    .build()
                readSamplesFromRecord(rec, targetSamples)
            }.getOrNull()

            if (captured != null && peakAmplitude(captured) > 0.002f) {
                return captured
            }
        }

        // 2. 若目标 App 禁止内录且开启了麦克风兜底，则短暂拾音 2.2 秒
        if (useMicFallback) {
            return runCatching {
                val rec = AudioRecord(
                    MediaRecorder.AudioSource.MIC,
                    sr,
                    AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT,
                    bufBytes,
                )
                readSamplesFromRecord(rec, (minOf(durationSec, 2.5f) * sr).toInt())
            }.getOrNull()
        }
        return null
    }

    private fun readSamplesFromRecord(rec: AudioRecord, targetSamples: Int): FloatArray? {
        if (rec.state != AudioRecord.STATE_INITIALIZED) {
            rec.release()
            return null
        }
        val out = FloatArray(targetSamples)
        val chunk = ShortArray(1600)
        var offset = 0
        try {
            rec.startRecording()
            val deadline = System.currentTimeMillis() + (targetSamples / 16L) + 800L
            while (offset < targetSamples && System.currentTimeMillis() < deadline) {
                val n = rec.read(chunk, 0, minOf(chunk.size, targetSamples - offset))
                if (n <= 0) break
                for (i in 0 until n) out[offset + i] = chunk[i] / 32768f
                offset += n
            }
        } finally {
            runCatching { rec.stop() }
            runCatching { rec.release() }
        }
        return if (offset >= 12800) out.copyOf(offset) else null
    }

    private fun peakAmplitude(arr: FloatArray): Float {
        var mx = 0f
        for (v in arr) {
            val a = abs(v)
            if (a > mx) mx = a
        }
        return mx
    }

    private fun acquireLatestScreenBitmap(): Bitmap? {
        val img = imageReader?.acquireLatestImage() ?: return null
        return try {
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
    }

    private fun startMonitorLoop() {
        monitorJob?.cancel()
        val app = application as SilverEyeApplication
        monitorJob = scope.launch {
            while (isActive) {
                val settings = app.settingsRepo.state.value
                val tier = settings.effectiveTier
                val a11y = SilverEyeAccessibilityService.snapshot.value

                // 感知到无障碍切视频 -> 立刻清空旧结论恢复静默守护状态
                if (a11y.videoSwitchToken != lastObservedSwitchToken) {
                    lastObservedSwitchToken = a11y.videoSwitchToken
                    updateCapsuleUi(VerdictLevel.LOW, "已切换视频 · 监测中", "离线检测当前画面与声音…")
                }

                // 若配置为每条视频只主动提示一次且已对当前视频给出高危提示，则降低轮询
                if (settings.alertOncePerVideo && lastAlertSwitchToken == a11y.videoSwitchToken && a11y.videoSwitchToken > 0) {
                    delay(900L)
                    continue
                }

                val bmp = acquireLatestScreenBitmap()
                if (bmp != null) {
                    val audioPcm = captureAudioSnippet(
                        durationSec = minOf(3.0f, tier.asrMaxSeconds),
                        useMicFallback = settings.preferMicFallbackWhenCaptureMuted,
                    )
                    val report = app.coordinator.analyzeLiveSnapshot(
                        frame = bmp,
                        pcm16k = audioPcm,
                        a11yText = a11y.extractedScreenText,
                        sourceLabel = "跨应用守护 · ${a11y.foregroundAppLabel}",
                    )
                    bmp.recycle()
                    _latestLiveReport.value = report

                    val isDev = settings.appMode == AppMode.DEVELOPER
                    val sub = if (isDev) {
                        val pv = report.verdict.visionProbGated?.let { "${(it * 100).toInt()}%" } ?: "--"
                        val pa = report.verdict.audioProbGated?.let { "${(it * 100).toInt()}%" } ?: "--"
                        "画 $pv · 音 $pa · ${report.telemetry.totalMs}ms (${tier.displayName})"
                    } else {
                        report.verdict.elderAdvice.take(36)
                    }

                    updateCapsuleUi(report.verdict.level, report.verdict.headline, sub)
                    if (report.verdict.level == VerdictLevel.HIGH) {
                        lastAlertSwitchToken = a11y.videoSwitchToken
                        if (settings.ttsAutoReadHighRisk && ttsReady) {
                            withContext(Dispatchers.Main) {
                                tts?.speak(report.verdict.headline, TextToSpeech.QUEUE_FLUSH, null, "se_alert")
                            }
                        }
                    }
                }
                val intervalMs = (1000f / tier.sampleFps).toLong().coerceAtLeast(500L) + tier.cooldownMs
                delay(intervalMs)
            }
        }
    }

    @SuppressLint("ClickableViewAccessibility")
    private fun showFloatingCapsule() {
        if (overlayRoot != null) return
        val wm = getSystemService(Context.WINDOW_SERVICE) as WindowManager
        windowManager = wm

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(12), dp(8), dp(14), dp(8))
            background = GradientDrawable().apply {
                setColor(Color.parseColor("#FCFBF8"))
                cornerRadius = dp(24).toFloat()
                setStroke(dp(1), Color.parseColor("#CFC8B8"))
            }
            elevation = dp(6).toFloat()
        }

        val dot = TextView(this).apply {
            text = "●"
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f)
            setTextColor(Color.parseColor("#4C7A61"))
            setPadding(0, 0, dp(8), 0)
        }
        val textCol = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        val tvTitle = TextView(this).apply {
            text = "银龄慧眼守护中"
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
            setTextColor(Color.parseColor("#141413"))
            paint.isFakeBoldText = true
            maxLines = 1
        }
        val tvSub = TextView(this).apply {
            text = "离线实时检测画面与声音"
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f)
            setTextColor(Color.parseColor("#534F47"))
            maxLines = 1
        }
        textCol.addView(tvTitle)
        textCol.addView(tvSub)
        root.addView(dot)
        root.addView(textCol)

        val params = WindowManager.LayoutParams(
            WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE,
            PixelFormat.TRANSLUCENT,
        ).apply {
            gravity = Gravity.TOP or Gravity.START
            x = dp(16)
            y = dp(110)
        }

        var downX = 0f
        var downY = 0f
        var startX = 0
        var startY = 0
        var moved = false
        root.setOnTouchListener { _, ev ->
            when (ev.action) {
                MotionEvent.ACTION_DOWN -> {
                    downX = ev.rawX; downY = ev.rawY
                    startX = params.x; startY = params.y
                    moved = false
                    true
                }
                MotionEvent.ACTION_MOVE -> {
                    val dx = (ev.rawX - downX).toInt()
                    val dy = (ev.rawY - downY).toInt()
                    if (abs(dx) > 6 || abs(dy) > 6) moved = true
                    params.x = startX + dx
                    params.y = startY + dy
                    runCatching { wm.updateViewLayout(root, params) }
                    true
                }
                MotionEvent.ACTION_UP -> {
                    if (!moved) {
                        val open = Intent(this, MainActivity::class.java).apply {
                            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_SINGLE_TOP)
                        }
                        startActivity(open)
                    }
                    true
                }
                else -> false
            }
        }

        runCatching { wm.addView(root, params) }
        overlayRoot = root
        badgeDot = dot
        titleText = tvTitle
        subText = tvSub
        overlayParams = params
    }

    private fun updateCapsuleUi(level: VerdictLevel, title: String, sub: String) {
        scope.launch(Dispatchers.Main) {
            val bg = overlayRoot?.background as? GradientDrawable
            val (dotCol, bgCol, strokeCol) = when (level) {
                VerdictLevel.HIGH -> Triple("#B84A39", "#FDF4F2", "#B84A39")
                VerdictLevel.MEDIUM -> Triple("#D97757", "#FDF7F0", "#D97757")
                VerdictLevel.LOW -> Triple("#4C7A61", "#FCFBF8", "#CFC8B8")
                VerdictLevel.INSUFFICIENT -> Triple("#847E73", "#F4F1EA", "#CFC8B8")
            }
            bg?.setColor(Color.parseColor(bgCol))
            bg?.setStroke(dp(if (level == VerdictLevel.HIGH) 2 else 1), Color.parseColor(strokeCol))
            badgeDot?.setTextColor(Color.parseColor(dotCol))
            titleText?.text = title.take(22)
            subText?.text = sub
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
            .setContentTitle("银龄慧眼 · 离线守护已开启")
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
        runCatching { mediaProjection?.stop() }
        virtualDisplay = null; imageReader = null; mediaProjection = null
    }

    override fun onDestroy() {
        super.onDestroy()
        _running.value = false
        monitorJob?.cancel()
        scope.cancel()
        releaseProjection()
        overlayRoot?.let { runCatching { windowManager?.removeView(it) } }
        overlayRoot = null
        runCatching { tts?.stop(); tts?.shutdown() }
    }
}
