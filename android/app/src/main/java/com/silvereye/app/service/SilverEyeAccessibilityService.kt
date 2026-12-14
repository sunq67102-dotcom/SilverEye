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

        private val _snapshot = MutableStateFlow(A11yContextSnapshot())
        val snapshot: StateFlow<A11yContextSnapshot> = _snapshot.asStateFlow()

        @Volatile
        var isServiceRunning: Boolean = false
            private set
    }

    private var lastScrollTriggerMs = 0L
    private var lastTextHash = 0

    override fun onServiceConnected() {
        super.onServiceConnected()
        isServiceRunning = true
        _snapshot.value = _snapshot.value.copy(connected = true)
    }

    override fun onAccessibilityEvent(event: AccessibilityEvent?) {
        if (event == null) return
        val pkg = event.packageName?.toString() ?: return
        if (pkg == "com.android.systemui") return

        val appLabel = SHORT_VIDEO_PACKAGES[pkg] ?: pkg.substringAfterLast('.')
        val now = System.currentTimeMillis()
        var switchToken = _snapshot.value.videoSwitchToken

        // 检测滑屏翻页或窗口切换 -> 认为用户已划到下一条视频，递增 token 通知悬浮窗清除旧结果
        val isSwitchEvent = when (event.eventType) {
            AccessibilityEvent.TYPE_VIEW_SCROLLED -> (now - lastScrollTriggerMs) > 900L
            AccessibilityEvent.TYPE_WINDOW_STATE_CHANGED -> pkg != _snapshot.value.foregroundPackage
            else -> false
        }
        if (isSwitchEvent) {
            lastScrollTriggerMs = now
            switchToken += 1L
        }

        // 轻量抓取当前窗口的标题/商品/描述文字（限制最多 18 条去重文本，严控 CPU 开销）
        val texts = LinkedHashSet<String>()
        val root = rootInActiveWindow
        if (root != null) {
            collectVisibleText(root, texts, 0)
            runCatching { root.recycle() }
        }
        val merged = texts.joinToString(" ").take(260)
        val h = merged.hashCode()
        if (isSwitchEvent || h != lastTextHash || pkg != _snapshot.value.foregroundPackage) {
            lastTextHash = h
            _snapshot.value = A11yContextSnapshot(
                connected = true,
                foregroundPackage = pkg,
                foregroundAppLabel = appLabel,
                videoSwitchToken = switchToken,
                extractedScreenText = merged,
                updatedAtMs = now,
            )
        }
    }

    private fun collectVisibleText(node: AccessibilityNodeInfo?, out: MutableSet<String>, depth: Int) {
        if (node == null || depth > 10 || out.size >= 18) return
        val t = node.text?.toString()?.trim()
        if (!t.isNullOrEmpty() && t.length >= 4 && !t.all { it.isDigit() || it == ':' || it == '.' }) {
            out.add(t)
        }
        val desc = node.contentDescription?.toString()?.trim()
        if (!desc.isNullOrEmpty() && desc.length >= 6 && out.size < 18) {
            out.add(desc)
        }
        for (i in 0 until node.childCount) {
            if (out.size >= 18) break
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
