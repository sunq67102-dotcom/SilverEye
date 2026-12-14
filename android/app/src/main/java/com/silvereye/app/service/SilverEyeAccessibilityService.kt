package com.silvereye.app.service

import android.accessibilityservice.AccessibilityService
import android.view.accessibility.AccessibilityEvent
import android.view.accessibility.AccessibilityNodeInfo
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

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
        val videoSwitchToken: Long = 0L,
        val lastSwitchReason: String = "",
        val extractedScreenText: String = "",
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
            "com.silvereye.app" to "银龄慧眼",
        )

        private val UI_NOISE_EXACT = setOf(
            "首页", "朋友", "消息", "商城", "推荐", "关注", "同城", "直播", "发现", "动态",
            "点赞", "评论", "收藏", "转发", "分享", "搜索", "返回", "关闭", "展开", "收起",
            "拍同款", "听原声", "点击关注", "立即关注", "点击搜索", "更多", "我的", "精选",
        )
        private val UI_NOISE_SUBSTRINGS = listOf(
            "，按钮", ", 按钮", "按钮", "点击进入", "作者主页", "拍同款", "点赞数", "评论数",
            "收藏数", "转发数", "分享给", "未选中", "已选中", "播放进度", "拖动进度", "悬浮窗",
            "银龄慧眼", "正在直播", "进入直播间", "双指缩放", "长按倍速",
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

        private val _snapshot = MutableStateFlow(A11yContextSnapshot())
        val snapshot: StateFlow<A11yContextSnapshot> = _snapshot.asStateFlow()

        @Volatile
        var isServiceRunning: Boolean = false
            private set
    }

    private var lastInteractionTriggerMs = 0L
    private var lastContentSwitchMs = 0L
    private var lastWindowClass = ""
    private var lastTextHash = 0
    private var lastContentCharSet: Set<Char> = emptySet()

    override fun onServiceConnected() {
        super.onServiceConnected()
        isServiceRunning = true
        _snapshot.value = _snapshot.value.copy(connected = true)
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

        // 1. 显式用户交互与切页信号：点击、滑动、切换窗口/Activity -> 立即清空防抖重新采样！
        when (event.eventType) {
            AccessibilityEvent.TYPE_VIEW_CLICKED -> {
                if ((now - lastInteractionTriggerMs) > 300L) {
                    lastInteractionTriggerMs = now
                    triggeredSwitch = true
                    switchReason = "点击交互"
                }
            }
            AccessibilityEvent.TYPE_VIEW_SCROLLED -> {
                if ((now - lastInteractionTriggerMs) > 350L) {
                    lastInteractionTriggerMs = now
                    triggeredSwitch = true
                    switchReason = "滑屏切换"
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

        // 2. 轻量抓取当前窗口的实质标题/商品/描述文字（已过滤 App 导航/按钮噪音）
        val texts = LinkedHashSet<String>()
        val root = rootInActiveWindow
        if (root != null) {
            collectVisibleText(root, texts, 0)
            runCatching { root.recycle() }
        }
        val merged = texts.joinToString(" ").take(260)

        // 3. 隐式信息变更信号：屏幕有效正文文字发生实质变化（汉字集合 Jaccard < 0.45）-> 同步清空防抖！
        if (!triggeredSwitch && merged.length >= 10 && (now - lastContentSwitchMs) > 700L) {
            val curSet = extractZhCharSet(merged)
            if (curSet.size >= 6 && lastContentCharSet.size >= 6) {
                val overlap = curSet.intersect(lastContentCharSet).size.toFloat()
                val union = curSet.union(lastContentCharSet).size.coerceAtLeast(1).toFloat()
                if (overlap / union < 0.45f) {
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
        if (triggeredSwitch || h != lastTextHash || pkg != prev.foregroundPackage) {
            lastTextHash = h
            _snapshot.value = A11yContextSnapshot(
                connected = true,
                foregroundPackage = pkg,
                foregroundAppLabel = appLabel,
                videoSwitchToken = switchToken,
                lastSwitchReason = switchReason,
                extractedScreenText = merged,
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

    private fun collectVisibleText(node: AccessibilityNodeInfo?, out: MutableSet<String>, depth: Int) {
        if (node == null || depth > 10 || out.size >= 10) return
        val cls = node.className?.toString() ?: ""
        // 跳过明确的系统按钮与 Tab 导航控件，避免把 App 按钮文字喂给风控模型
        val isButton = cls.endsWith("Button") || cls.endsWith("ImageButton") || cls.endsWith("Tab")
        if (!isButton) {
            val t = node.text?.toString()?.trim()
            if (!t.isNullOrEmpty() && isUsefulContentText(t)) {
                out.add(t)
            }
            val desc = node.contentDescription?.toString()?.trim()
            if (!desc.isNullOrEmpty() && desc.length >= 10 && isUsefulContentText(desc) && out.size < 10) {
                out.add(desc)
            }
        }
        for (i in 0 until node.childCount) {
            if (out.size >= 10) break
            val child = node.getChild(i)
            if (child != null) {
                collectVisibleText(child, out, depth + 1)
                runCatching { child.recycle() }
            }
        }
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
