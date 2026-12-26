package com.silvereye.app.service

import android.accessibilityservice.AccessibilityService
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Rect
import android.os.Build
import android.util.DisplayMetrics
import android.view.WindowManager
import android.view.accessibility.AccessibilityEvent
import android.view.accessibility.AccessibilityNodeInfo
import com.silvereye.app.model.MediaElementBox
import com.silvereye.app.model.ScreenTextBox
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/**
 * 银龄慧眼无障碍守护服务：
 * 1. 感知前台短视频 App（抖音/快手/B站/小红书/微信视频号等）与滑屏切视频事件 -> 触发切换信号，自动清除上一条旧检测结果；
 * 2. 离线提取当前屏幕可见节点文字（视频标题、作者名、商品挂车卡片、字幕），与 PP-OCR / Paraformer ASR 互补增强！
 */
class SilverEyeAccessibilityService : AccessibilityService() {

    data class A11yContextSnapshot(
        val connected: Boolean = false,
        val foregroundPackage: String = "",
        val foregroundAppLabel: String = "未监测到前台应用",
        val windowClassName: String = "",
        val isNonMediaUiPage: Boolean = false,
        val nonMediaReason: String = "",
        val videoSwitchToken: Long = 0L,
        val lastSwitchReason: String = "",
        val extractedScreenText: String = "",
        val primaryMediaBoundsNorm: FloatArray? = null,
        val mediaElements: List<MediaElementBox> = emptyList(),
        val textBoxes: List<ScreenTextBox> = emptyList(),
        val updatedAtMs: Long = 0L,
    )

    companion object {
        private val SHORT_VIDEO_PACKAGES = mapOf(
            "com.ss.android.ugc.aweme" to "抖音",
            "com.ss.android.ugc.aweme.lite" to "抖音极速版",
            "com.smile.gifmaker" to "快手",
            "com.kuaishou.nebula" to "快手极速版",
            "tv.danmaku.bili" to "哔哩哔哩",
            "com.xingin.xhs" to "小红书",
            "com.tencent.mm" to "微信 / 视频号",
            "com.silvereye.app" to "静鉴",
        )

        private val UI_NOISE_EXACT = setOf(
            "首页", "朋友", "消息", "商城", "推荐", "关注", "同城", "直播", "发现", "动态",
            "点赞", "评论", "收藏", "转发", "分享", "搜索", "返回", "关闭", "展开", "收起",
            "拍同款", "听原声", "点击关注", "立即关注", "点击搜索", "更多", "我的", "精选",
        )
        private val UI_NOISE_SUBSTRINGS = listOf(
            "，按钮", ", 按钮", "按钮", "点击进入", "作者主页", "拍同款", "点赞数", "评论数",
            "收藏数", "转发数", "分享给", "未选中", "已选中", "播放进度", "拖动进度", "悬浮窗",
            "银龄慧眼", "静鉴", "正在直播", "进入直播间", "双指缩放", "长按倍速",
        )
        private val COUNT_ONLY_REGEX = Regex("^[0-9.,:+\\-万亿千百wWkKmM\\s赞评转藏分享关注]+$")

        private fun isUsefulContentText(raw: String): Boolean {
            val s = raw.trim()
            if (s.length < 6) return false
            if (s in UI_NOISE_EXACT) return false
            if (COUNT_ONLY_REGEX.matches(s)) return false
            if (UI_NOISE_SUBSTRINGS.any { s.contains(it) }) return false
            // 至少包含 4 个汉字，过滤纯图标/英文控件 ID
            var zhCount = 0
            for (ch in s) {
                if (ch in '\u4E00'..'\u9FFF') zhCount++
            }
            return zhCount >= 4
        }

        private val MEDIA_CLASS_HINTS = listOf(
            "ImageView", "DraweeView", "PhotoView", "SurfaceView", "TextureView",
            "VideoView", "PlayerView", "StyledPlayerView", "SimpleExoPlayerView",
            "Image", "Cover", "Thumb", "Media", "Banner", "Picture",
        )
        private val FULLSCREEN_FEED_PACKAGES = setOf(
            "com.ss.android.ugc.aweme",
            "com.ss.android.ugc.aweme.lite",
            "com.smile.gifmaker",
            "com.kuaishou.nebula",
        )

        /** 明确属于非媒体纯 UI 的系统/工具包名（精确匹配） */
        private val NON_MEDIA_EXACT_PACKAGES = setOf(
            "com.android.settings",
            "com.miui.securitycenter",
            "com.oplus.settings",
            "com.coloros.settings",
            "com.vivo.settings",
            "com.huawei.systemmanager",
            "com.hihonor.systemmanager",
            "com.android.phone",
            "com.android.dialer",
            "com.android.incallui",
            "com.android.contacts",
            "com.android.mms",
            "com.android.messaging",
            "com.google.android.dialer",
            "com.google.android.contacts",
            "com.google.android.apps.messaging",
            "com.android.permissioncontroller",
            "com.google.android.permissioncontroller",
            "com.android.packageinstaller",
            "com.google.android.packageinstaller",
        )

        /** 桌面（Launcher）、拨号短信、输入法等纯 UI 包名特征关键字 */
        private val LAUNCHER_PKG_HINTS = listOf(
            "launcher", ".home", "trebuchet", "miui.home", "flyme.launcher",
        )
        private val TELECOM_PKG_HINTS = listOf(
            "dialer", "incallui", "contacts", ".mms", "messaging", "telecom",
        )
        private val IME_PKG_HINTS = listOf(
            "inputmethod", ".ime", "sogou.input", "baidu.input", "iflytek.input",
            "tencent.wetype", "gboard", "swiftkey", "touchpal",
        )

        /** 微信内允许视觉检测的媒体消费页面类名特征（视频号、朋友圈大图/视频、聊天大图/视频、公众号图文等） */
        private val WECHAT_MEDIA_CLASS_HINTS = listOf(
            "Finder", "SnsBrowse", "SnsOnlineVideo", "SnsSight", "SnsTimeLine",
            "ImageGallery", "VideoPlayer", "SightPlayer", "MediaPreview",
            "WebViewUI", "MPWebView", "AppBrandUI", "Gallery", "Photo",
        )

        /** 微信内明确屏蔽的非媒体纯 UI 页面类名特征（聊天主列表/通讯录/发现/钱包/设置/搜索） */
        private val WECHAT_NON_MEDIA_CLASS_HINTS = listOf(
            "LauncherUI", "Wallet", "Mall", "Remittance", "Settings",
            "ContactInfo", "FTSMainUI", "Search", "AddressUI", "ChattingUI",
        )

        private val _snapshot = MutableStateFlow(A11yContextSnapshot())
        val snapshot: StateFlow<A11yContextSnapshot> = _snapshot.asStateFlow()

        /** 高频实时 DOM 媒体坐标流（~30Hz，仅承载位置与 stableKey，驱动开发者红框 0 延迟跟随滑屏）。 */
        private val _liveBoxesFlow = MutableStateFlow<Pair<Long, List<MediaElementBox>>>(Pair(0L, emptyList()))
        val liveBoxesFlow: StateFlow<Pair<Long, List<MediaElementBox>>> = _liveBoxesFlow.asStateFlow()

        @Volatile
        var isServiceRunning: Boolean = false
            private set
    }

    private var lastInteractionTriggerMs = 0L
    private var lastContentSwitchMs = 0L
    private var lastWindowClass = ""
    private var currentActivityClass = ""
    private var defaultLauncherPackage: String? = null
    private var lastTextHash = 0
    private var lastContentCharSet: Set<Char> = emptySet()

    override fun onServiceConnected() {
        super.onServiceConnected()
        isServiceRunning = true
        defaultLauncherPackage = resolveDefaultLauncherPackage()
        _snapshot.value = _snapshot.value.copy(connected = true)
    }

    private fun resolveDefaultLauncherPackage(): String? {
        return runCatching {
            val intent = Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_HOME)
            val ri = packageManager.resolveActivity(intent, PackageManager.MATCH_DEFAULT_ONLY)
            val pkg = ri?.activityInfo?.packageName
            if (pkg.isNullOrBlank() || pkg == "android") null else pkg
        }.getOrNull()
    }

    /**
     * 判定当前前台页面是否为非媒体纯 UI 页面（桌面/系统设置/电话短信/输入法/微信聊天主列表等）：
     * 返回 Pair(isNonMedia, reasonLabel)。
     */
    private fun evaluateNonMediaPage(
        pkg: String,
        activityCls: String,
        mediaElements: List<MediaElementBox>,
    ): Pair<Boolean, String> {
        val lowerPkg = pkg.lowercase()
        // 1. 系统桌面（Launcher）
        if (pkg == defaultLauncherPackage || LAUNCHER_PKG_HINTS.any { lowerPkg.contains(it) }) {
            return Pair(true, "系统桌面")
        }
        // 2. 系统设置 / 权限管理 / 安装器
        if (pkg in NON_MEDIA_EXACT_PACKAGES || lowerPkg.endsWith(".settings") || lowerPkg.contains(".settings.")) {
            val label = when {
                lowerPkg.contains("setting") -> "系统设置"
                lowerPkg.contains("permission") || lowerPkg.contains("installer") -> "系统弹窗"
                else -> "系统工具"
            }
            return Pair(true, label)
        }
        // 3. 电话 / 通讯录 / 短信
        if (TELECOM_PKG_HINTS.any { lowerPkg.contains(it) }) {
            return Pair(true, "电话/短信")
        }
        // 4. 输入法
        if (IME_PKG_HINTS.any { lowerPkg.contains(it) }) {
            return Pair(true, "输入法界面")
        }
        // 5. 微信精细分流：屏蔽聊天主列表/通讯录/发现页/普通文字聊天窗，放行视频号、朋友圈大图与点开的全屏图/视频
        if (pkg == "com.tencent.mm") {
            val hasBigVideoPlayer = mediaElements.any { el ->
                val isVid = el.classHint.contains("Surface", true) ||
                    el.classHint.contains("Texture", true) ||
                    el.classHint.contains("Video", true) ||
                    el.classHint.contains("Player", true)
                isVid && el.areaRatio >= 0.22f
            }
            val hasFullscreenMediaViewer = mediaElements.size == 1 && mediaElements[0].areaRatio >= 0.42f
            val isExplicitMediaActivity = activityCls.isNotEmpty() &&
                WECHAT_MEDIA_CLASS_HINTS.any { activityCls.contains(it, ignoreCase = true) }

            if (isExplicitMediaActivity || hasBigVideoPlayer || hasFullscreenMediaViewer) {
                return Pair(false, "")
            }
            val isExplicitUiActivity = activityCls.isEmpty() ||
                WECHAT_NON_MEDIA_CLASS_HINTS.any { activityCls.contains(it, ignoreCase = true) }
            if (isExplicitUiActivity) {
                return Pair(true, "微信聊天/列表")
            }
        }
        return Pair(false, "")
    }

    override fun onAccessibilityEvent(event: AccessibilityEvent?) {
        if (event == null) return
        val pkg = event.packageName?.toString() ?: return
        // 忽略系统状态栏与银龄慧眼自身悬浮窗点击，避免展开/收起面板时误清当前视频防抖
        if (pkg == "com.android.systemui" || pkg == "com.silvereye.app") return

        val appLabel = SHORT_VIDEO_PACKAGES[pkg] ?: pkg.substringAfterLast('.')
        val now = System.currentTimeMillis()
        val prev = _snapshot.value
        var switchToken = prev.videoSwitchToken
        var switchReason = prev.lastSwitchReason
        var triggeredSwitch = false

        // 维护真实 Activity 级窗口类名（过滤 FrameLayout/Dialog 等临时控件类名干扰微信页面分流）
        if (pkg != prev.foregroundPackage) {
            currentActivityClass = ""
        }
        if (event.eventType == AccessibilityEvent.TYPE_WINDOW_STATE_CHANGED) {
            val evCls = event.className?.toString() ?: ""
            if (evCls.isNotEmpty()) {
                val isActivityLike = evCls.startsWith(pkg) ||
                    evCls.contains("Activity", ignoreCase = true) ||
                    evCls.endsWith("UI") ||
                    evCls.contains("Launcher", ignoreCase = true) ||
                    evCls.contains("Finder", ignoreCase = true)
                if (isActivityLike) {
                    currentActivityClass = evCls
                }
            }
        }

        // 1. 先高频提取当前屏幕全部可见媒体元素坐标（深度放宽至 28 层，支持双列瀑布流/九宫格最多 8 块）
        val texts = LinkedHashSet<String>()
        val rawCandidates = mutableListOf<MediaElementBox>()
        val textBoxes = mutableListOf<ScreenTextBox>()
        val (sw, sh) = resolveRealScreenSize()
        val screenArea = sw.toLong() * sh.toLong()
        val root = rootInActiveWindow
        if (root != null) {
            collectVisibleTextAndMedia(root, texts, 0, sw, sh, screenArea, rawCandidates, textBoxes)
            runCatching { root.recycle() }
        }
        val mediaElements = deduplicateAndRankElements(rawCandidates, maxElements = 8)

        // 1.5 非媒体纯 UI 页面判定（桌面/系统设置/电话短信/输入法/微信聊天列表等）
        val (isNonMediaPage, nonMediaReason) = evaluateNonMediaPage(pkg, currentActivityClass, mediaElements)
        if (isNonMediaPage) {
            // 立刻清空 30Hz DOM 红框流，杜绝任何视觉框残留在非媒体 UI 上
            _liveBoxesFlow.value = Pair(now, emptyList())
            if (!prev.isNonMediaUiPage || pkg != prev.foregroundPackage) {
                switchToken += 1L
                switchReason = "进入${nonMediaReason}"
                lastInteractionTriggerMs = now
            }
            if (!prev.isNonMediaUiPage || pkg != prev.foregroundPackage || nonMediaReason != prev.nonMediaReason) {
                _snapshot.value = A11yContextSnapshot(
                    connected = true,
                    foregroundPackage = pkg,
                    foregroundAppLabel = appLabel,
                    windowClassName = currentActivityClass,
                    isNonMediaUiPage = true,
                    nonMediaReason = nonMediaReason,
                    videoSwitchToken = switchToken,
                    lastSwitchReason = switchReason,
                    extractedScreenText = "",
                    primaryMediaBoundsNorm = null,
                    mediaElements = emptyList(),
                    updatedAtMs = now,
                )
            }
            return
        }

        // 从非媒体屏蔽页切回有效媒体页时立即触发重置信号
        if (prev.isNonMediaUiPage) {
            triggeredSwitch = true
            switchReason = "切入媒体页"
            lastInteractionTriggerMs = now
        }

        // 立刻推送最新 DOM 几何坐标给高频红框追踪器（不等 AI 推理周期，手指划动框立刻跟着走！）
        _liveBoxesFlow.value = Pair(now, mediaElements)

        val normMediaBounds = mediaElements.firstOrNull()?.let {
            floatArrayOf(it.normLeft, it.normTop, it.normRight, it.normBottom)
        }
        val merged = texts.joinToString(" ").take(260)

        // 判断是否为全屏沉浸式单视频页（只有全屏视频流滑动或切页/点击才清整页防抖；列表滚动保留已检红框实时平移！）
        val isFullscreenVideoPage = (pkg in FULLSCREEN_FEED_PACKAGES && mediaElements.size <= 1) ||
            (mediaElements.size == 1 && mediaElements[0].areaRatio >= 0.65f)

        // 2. 精准区分“切页/切全屏视频/点击”与“列表微滑”
        when (event.eventType) {
            AccessibilityEvent.TYPE_VIEW_CLICKED -> {
                if ((now - lastInteractionTriggerMs) > 300L) {
                    lastInteractionTriggerMs = now
                    triggeredSwitch = true
                    switchReason = "点击切换"
                }
            }
            AccessibilityEvent.TYPE_VIEW_SCROLLED -> {
                if (isFullscreenVideoPage && (now - lastInteractionTriggerMs) > 380L) {
                    lastInteractionTriggerMs = now
                    triggeredSwitch = true
                    switchReason = "切全屏视频"
                }
            }
            AccessibilityEvent.TYPE_WINDOW_STATE_CHANGED -> {
                val cls = event.className?.toString() ?: ""
                if (pkg != prev.foregroundPackage || (cls.isNotEmpty() && cls != lastWindowClass)) {
                    lastWindowClass = cls
                    lastInteractionTriggerMs = now
                    triggeredSwitch = true
                    switchReason = "页面切换"
                }
            }
        }

        // 3. 仅在全屏视频页或正文发生巨变（Jaccard < 0.30）时触发内容切换重置，避免信息流微滚误清空红框
        if (!triggeredSwitch && isFullscreenVideoPage && merged.length >= 10 && (now - lastContentSwitchMs) > 700L) {
            val curSet = extractZhCharSet(merged)
            if (curSet.size >= 6 && lastContentCharSet.size >= 6) {
                val overlap = curSet.intersect(lastContentCharSet).size.toFloat()
                val union = curSet.union(lastContentCharSet).size.coerceAtLeast(1).toFloat()
                if (overlap / union < 0.30f) {
                    lastContentSwitchMs = now
                    triggeredSwitch = true
                    switchReason = "信息变更"
                }
            }
            if (curSet.size >= 6) lastContentCharSet = curSet
        } else if (merged.length >= 10) {
            val curSet = extractZhCharSet(merged)
            if (curSet.size >= 6) lastContentCharSet = curSet
        }

        if (triggeredSwitch) {
            switchToken += 1L
        }

        val h = merged.hashCode()
        if (triggeredSwitch || h != lastTextHash || pkg != prev.foregroundPackage || prev.isNonMediaUiPage) {
            lastTextHash = h
            _snapshot.value = A11yContextSnapshot(
                connected = true,
                foregroundPackage = pkg,
                foregroundAppLabel = appLabel,
                windowClassName = currentActivityClass,
                isNonMediaUiPage = false,
                nonMediaReason = "",
                videoSwitchToken = switchToken,
                lastSwitchReason = switchReason,
                extractedScreenText = merged,
                primaryMediaBoundsNorm = normMediaBounds,
                mediaElements = mediaElements,
                textBoxes = textBoxes.take(24),
                updatedAtMs = now,
            )
        }
    }

    private fun extractZhCharSet(s: String): Set<Char> {
        val out = HashSet<Char>()
        for (ch in s) {
            if (ch in '\u4E00'..'\u9FFF') out.add(ch)
        }
        return out
    }

    private fun resolveRealScreenSize(): Pair<Int, Int> {
        val wm = getSystemService(Context.WINDOW_SERVICE) as? WindowManager
        if (wm != null) {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                val b = wm.maximumWindowMetrics.bounds
                if (b.width() > 0 && b.height() > 0) return Pair(b.width(), b.height())
            } else {
                val dm = DisplayMetrics()
                @Suppress("DEPRECATION")
                wm.defaultDisplay.getRealMetrics(dm)
                if (dm.widthPixels > 0 && dm.heightPixels > 0) return Pair(dm.widthPixels, dm.heightPixels)
            }
        }
        val dm = resources.displayMetrics
        return Pair(dm.widthPixels.coerceAtLeast(720), dm.heightPixels.coerceAtLeast(1280))
    }

    private fun collectVisibleTextAndMedia(
        node: AccessibilityNodeInfo?,
        out: MutableSet<String>,
        depth: Int,
        sw: Int,
        sh: Int,
        screenArea: Long,
        mediaOut: MutableList<MediaElementBox>,
        textBoxesOut: MutableList<ScreenTextBox>,
    ) {
        if (node == null || depth > 28) return
        val cls = node.className?.toString() ?: ""

        // 同步收集屏幕内所有可见图片/视频主体控件（放宽深度至 28 层 + 支持非标准纯视觉叶子 View）
        val isNamedMedia = MEDIA_CLASS_HINTS.any { cls.contains(it, ignoreCase = true) }
        val isVisualLeaf = node.childCount == 0 && node.text.isNullOrBlank() &&
            !cls.endsWith("TextView") && !cls.endsWith("Button") && !cls.endsWith("EditText")
        if (node.isVisibleToUser && (isNamedMedia || isVisualLeaf)) {
            val r = Rect()
            node.getBoundsInScreen(r)
            val cl = r.left.coerceIn(0, sw)
            val ct = r.top.coerceIn(0, sh)
            val cr = r.right.coerceIn(0, sw)
            val cb = r.bottom.coerceIn(0, sh)
            val rw = cr - cl
            val rh = cb - ct
            val aspect = max(rw, rh).toFloat() / max(1, min(rw, rh)).toFloat()
            if (rw >= 120 && rh >= 120 && aspect <= 3.8f) {
                val area = rw.toLong() * rh.toLong()
                val areaRatio = area.toFloat() / screenArea.toFloat()
                val isVideoSurf = cls.contains("Surface", true) || cls.contains("Texture", true) || cls.contains("Video", true) || cls.contains("Player", true)
                if (areaRatio >= 0.025f && (areaRatio <= 0.94f || isVideoSurf)) {
                    val nl = cl.toFloat() / sw
                    val nt = ct.toFloat() / sh
                    val nr = cr.toFloat() / sw
                    val nb = cb.toFloat() / sh
                    val cx = 0.5f * (nl + nr)
                    val cy = 0.5f * (nt + nb)
                    val dist = hypot((cx - 0.5f).toDouble(), (cy - 0.46f).toDouble()).toFloat()
                    val centerWeight = (1.0f - 0.55f * dist).coerceIn(0.45f, 1.0f)
                    val shortCls = cls.substringAfterLast('.')
                    val resId = node.viewIdResourceName?.substringAfterLast('/') ?: ""
                    val descHash = (node.contentDescription?.toString()?.take(24) ?: "").hashCode()
                    val stableKey = "${shortCls}_${resId}_${descHash}_${(rw * 100 / sw)}x${(rh * 100 / sh)}"
                    mediaOut.add(MediaElementBox(nl, nt, nr, nb, areaRatio, centerWeight, shortCls, stableKey))
                }
            }
        }

        // 跳过明确的系统按钮与 Tab 导航控件，避免把 App 按钮文字喂给风控模型；同时记录可见文字屏幕坐标供原屏荧光笔圈画
        if (out.size < 16 && node.isVisibleToUser) {
            val isNavTab = cls.endsWith("ImageButton") || cls.endsWith("Tab")
            if (!isNavTab) {
                val t = node.text?.toString()?.trim()
                if (!t.isNullOrEmpty() && isUsefulContentText(t)) {
                    out.add(t)
                    if (textBoxesOut.size < 28) {
                        val tr = Rect()
                        node.getBoundsInScreen(tr)
                        val tl = tr.left.coerceIn(0, sw)
                        val tt = tr.top.coerceIn(0, sh)
                        val trR = tr.right.coerceIn(0, sw)
                        val tb = tr.bottom.coerceIn(0, sh)
                        if (trR - tl >= 24 && tb - tt >= 14) {
                            textBoxesOut.add(
                                ScreenTextBox(
                                    text = t,
                                    normLeft = tl.toFloat() / sw,
                                    normTop = tt.toFloat() / sh,
                                    normRight = trR.toFloat() / sw,
                                    normBottom = tb.toFloat() / sh,
                                    source = "a11y",
                                ),
                            )
                        }
                    }
                }
                val isButton = cls.endsWith("Button")
                if (!isButton) {
                    val desc = node.contentDescription?.toString()?.trim()
                    if (!desc.isNullOrEmpty() && desc.length >= 10 && isUsefulContentText(desc) && out.size < 16) {
                        out.add(desc)
                    }
                }
            }
        }
        for (i in 0 until node.childCount) {
            val child = node.getChild(i)
            if (child != null) {
                collectVisibleTextAndMedia(child, out, depth + 1, sw, sh, screenArea, mediaOut, textBoxesOut)
                runCatching { child.recycle() }
            }
        }
    }

    /**
     * 对无障碍提取出的重叠/嵌套媒体框做 NMS 去重（优先保留内层紧致框），
     * 并按显著度（面积 × 中心权重）选出页面 Top-K 核心视觉元素。
     */
    private fun deduplicateAndRankElements(candidates: List<MediaElementBox>, maxElements: Int): List<MediaElementBox> {
        if (candidates.size <= 1) return candidates
        // 先按面积从小到大去重：如果小框被大框高度包含（>85%），保留更精准的内层框，避免外层容器重复计算
        val deduped = mutableListOf<MediaElementBox>()
        val sortedByAsc = candidates.sortedBy { it.areaRatio }
        for (c in sortedByAsc) {
            var dup = false
            for (kept in deduped) {
                val iou = boxIoU(c, kept)
                val containKeptInC = boxIntersectionArea(c, kept) / max(1e-6f, kept.areaRatio)
                val containCInKept = boxIntersectionArea(c, kept) / max(1e-6f, c.areaRatio)
                if (iou > 0.68f || containKeptInC > 0.85f || containCInKept > 0.85f) {
                    dup = true
                    break
                }
            }
            if (!dup) deduped.add(c)
        }
        return deduped
            .sortedByDescending { it.areaRatio * it.centerWeight }
            .take(maxElements)
    }

    private fun boxIntersectionArea(a: MediaElementBox, b: MediaElementBox): Float {
        val ix = (min(a.normRight, b.normRight) - max(a.normLeft, b.normLeft)).coerceAtLeast(0f)
        val iy = (min(a.normBottom, b.normBottom) - max(a.normTop, b.normTop)).coerceAtLeast(0f)
        return ix * iy
    }

    private fun boxIoU(a: MediaElementBox, b: MediaElementBox): Float {
        val inter = boxIntersectionArea(a, b)
        if (inter <= 0f) return 0f
        val union = a.areaRatio + b.areaRatio - inter
        return if (union > 1e-6f) inter / union else 0f
    }

    override fun onInterrupt() {
        isServiceRunning = false
        _snapshot.value = _snapshot.value.copy(connected = false)
    }

    override fun onDestroy() {
        super.onDestroy()
        isServiceRunning = false
        _snapshot.value = _snapshot.value.copy(connected = false)
    }
}
