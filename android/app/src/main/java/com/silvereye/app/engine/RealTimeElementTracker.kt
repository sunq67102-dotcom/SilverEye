package com.silvereye.app.engine

import com.silvereye.app.model.MediaElementBox
import com.silvereye.app.model.PageElementScore
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * 高频几何跟踪器 + 低频异步概率缓存器（Tracking-Detection Decoupling）：
 * 1. 位置层（高频 30-60Hz，零 AI 推理）：优先订阅无障碍 DOM 坐标流（路线 A）实时更新已标红元素的最新位置，
 *    并辅以极速 1D 垂直滚动位移平移补强，手指一划红框立刻丝滑粘着图片一起滚走；
 * 2. 概率层（低频异步 + dHash 内容指纹缓存）：每个独立图块算过一次概率即按 64-bit dHash 缓存，
 *    列表滚动期间无需重复推理同一张静态图，大幅降低算力并彻底告别红框闪烁；
 * 3. 显示过滤：对外严格只输出 AI 概率 >= 50% 的所有可疑/高危元素，低于 50% 完全隐藏零打扰。
 */
class RealTimeElementTracker(
    private val alertMinProb: Float = 0.50f,
    private val cacheTtlMs: Long = 8000L,
    private val maxCacheEntries: Int = 40,
) {
    data class CachedScore(
        val dHash: Long,
        val prob: Float,
        val logit: Float,
        val availWeight: Float,
        val updatedAtMs: Long,
        val patchRiskMap: FloatArray? = null,
    )

    private val lock = Any()
    private val activeElements = mutableListOf<PageElementScore>()
    private val scoreCache = ArrayDeque<CachedScore>()
    private var lastVisualProfile: FloatArray? = null

    fun resetAll() {
        synchronized(lock) {
            activeElements.clear()
            lastVisualProfile = null
        }
    }

    /** 按 64-bit dHash 查找短期缓存（汉明距离 <= 8 视为同一张未变静态图，0ms 复用历史概率）。 */
    fun lookupCachedScore(dHash: Long): CachedScore? {
        if (dHash == 0L) return null
        val now = System.currentTimeMillis()
        synchronized(lock) {
            var best: CachedScore? = null
            var bestDist = 9
            val it = scoreCache.iterator()
            while (it.hasNext()) {
                val c = it.next()
                if (now - c.updatedAtMs > cacheTtlMs) {
                    it.remove()
                    continue
                }
                val dist = VisionQuality.hammingDistance(c.dHash, dHash)
                if (dist < bestDist) {
                    bestDist = dist
                    best = c
                }
            }
            return best
        }
    }

    /** 低频异步视觉推理完成后，原子回填所有元素的最新坐标、概率与 dHash 缓存。 */
    fun onInferenceCompleted(scored: List<PageElementScore>): List<PageElementScore> {
        val now = System.currentTimeMillis()
        synchronized(lock) {
            activeElements.clear()
            activeElements.addAll(scored)
            for (el in scored) {
                if (el.dHash != 0L) {
                    scoreCache.removeAll { VisionQuality.hammingDistance(it.dHash, el.dHash) <= 4 }
                    scoreCache.addLast(CachedScore(el.dHash, el.prob, el.logit, el.availWeight, now, el.patchRiskMap))
                    while (scoreCache.size > maxCacheEntries) scoreCache.removeFirst()
                }
            }
            return filterAlertsLocked()
        }
    }

    /**
     * 路线 A（核心优先）：无障碍高频 DOM 坐标流到来时（~30Hz），
     * 立即把当前已评分的元素匹配到最新的屏幕控件坐标，零等待 AI 推理即刻驱动红框丝滑跟随！
     */
    fun onDomBoxesUpdated(domBoxes: List<MediaElementBox>): List<PageElementScore> {
        synchronized(lock) {
            if (activeElements.isEmpty()) return emptyList()
            if (domBoxes.isEmpty()) return filterAlertsLocked()

            val usedDom = BooleanArray(domBoxes.size)
            val updated = mutableListOf<PageElementScore>()

            for (old in activeElements) {
                val oldW = old.normRight - old.normLeft
                val oldH = old.normBottom - old.normTop
                val oldCx = 0.5f * (old.normLeft + old.normRight)
                val oldCy = 0.5f * (old.normTop + old.normBottom)

                var bestIdx = -1
                var bestCost = Float.MAX_VALUE

                for (j in domBoxes.indices) {
                    if (usedDom[j]) continue
                    val d = domBoxes[j]
                    val dw = abs((d.normRight - d.normLeft) - oldW)
                    val dh = abs((d.normBottom - d.normTop) - oldH)
                    val dCx = abs(0.5f * (d.normLeft + d.normRight) - oldCx)
                    val dCy = abs(0.5f * (d.normTop + d.normBottom) - oldCy)

                    // 同列滚动或微小位移：宽/高尺寸基本一致、水平偏差小、垂直允许较快滑屏位移
                    val keyBonus = if (old.stableKey.isNotEmpty() && old.stableKey == d.stableKey) -0.18f else 0f
                    if (dw <= 0.14f && dh <= 0.16f && dCx <= 0.12f && dCy <= 0.42f) {
                        val cost = dCx * 2.0f + dCy + dw * 1.5f + dh * 1.5f + keyBonus
                        if (cost < bestCost) {
                            bestCost = cost
                            bestIdx = j
                        }
                    }
                }

                if (bestIdx >= 0) {
                    usedDom[bestIdx] = true
                    val d = domBoxes[bestIdx]
                    // 保留旧框内左右去白边相对偏移比例，同时实时同步垂直/水平新位置
                    updated.add(
                        old.copy(
                            normLeft = d.normLeft,
                            normTop = d.normTop,
                            normRight = d.normRight,
                            normBottom = d.normBottom,
                            areaRatio = d.areaRatio,
                            stableKey = d.stableKey.ifEmpty { old.stableKey },
                        ),
                    )
                }
            }

            // 若至少成功追踪到一部分元素，则用追踪后的实时坐标替换（已滚出屏幕的旧框自动消失）
            if (updated.isNotEmpty()) {
                activeElements.clear()
                activeElements.addAll(updated)
            }
            return filterAlertsLocked()
        }
    }

    /**
     * 轻量视觉滚动平移补强（每 ~40ms 调用，耗时 < 0.4ms）：
     * 当某些自绘 App 滑动时无障碍未发坐标，用 1D 垂直轮廓互相关直接实时平移红框跟手滚动！
     */
    fun onVisualFrameProfile(curProfile: FloatArray): List<PageElementScore>? {
        synchronized(lock) {
            val prev = lastVisualProfile
            lastVisualProfile = curProfile
            if (prev == null || activeElements.isEmpty()) return null
            val dy = VisionQuality.estimateVerticalScrollDelta(prev, curProfile)
            if (abs(dy) < 0.008f) return null

            val shifted = mutableListOf<PageElementScore>()
            for (el in activeElements) {
                val nt = el.normTop + dy
                val nb = el.normBottom + dy
                // 完全滚出屏幕上下边界则自动移除
                if (nb <= 0.05f || nt >= 0.96f) continue
                val ct = nt.coerceIn(0.02f, 0.95f)
                val cb = nb.coerceIn(ct + 0.04f, 0.98f)
                shifted.add(
                    el.copy(
                        normTop = ct,
                        normBottom = cb,
                        areaRatio = ((el.normRight - el.normLeft) * (cb - ct)).coerceIn(0.01f, 1f),
                    ),
                )
            }
            activeElements.clear()
            activeElements.addAll(shifted)
            return filterAlertsLocked()
        }
    }

    fun getAlertBoxes(): List<PageElementScore> = synchronized(lock) { filterAlertsLocked() }

    private fun filterAlertsLocked(): List<PageElementScore> {
        return activeElements
            .filter { it.prob >= alertMinProb }
            .sortedByDescending { it.prob }
            .mapIndexed { idx, el -> el.copy(index = idx + 1) }
    }
}
