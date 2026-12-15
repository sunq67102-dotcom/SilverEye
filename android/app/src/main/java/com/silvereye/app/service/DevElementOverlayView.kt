package com.silvereye.app.service

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Typeface
import android.os.Build
import android.util.DisplayMetrics
import android.view.View
import android.view.WindowManager
import com.silvereye.app.model.PageElementScore
import kotlin.math.max
import kotlin.math.min

/**
 * 开发者模式全屏透明穿透红框标注层（100% 触摸穿透，不影响滑屏与点击）：
 * 在屏幕真实物理坐标系下，直接为无障碍拆解出的每一个页面视觉元素画出彩色边框与独立 AI 概率角标：
 *  - 高风险（>= thHigh） : 朱红粗框 + 瞄准角标 + 淡红遮罩
 *  - 观察区（>= thWatch）: 琥珀橙框 + 橙色角标
 *  - 低风险（< thWatch） : 墨绿细框 + 绿色角标
 */
class DevElementOverlayView(context: Context) : View(context) {

    private var boxes: List<PageElementScore> = emptyList()
    private var thHigh: Float = 0.80f
    private var thWatch: Float = 0.60f

    private val density = context.resources.displayMetrics.density
    private val winLoc = IntArray(2)
    private val drawRect = RectF()
    private val tagRect = RectF()

    private val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
    }
    private val cornerPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
    }
    private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val tagBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 11f * density
        typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
    }

    fun updateBoxes(elements: List<PageElementScore>, highThreshold: Float = 0.80f, watchThreshold: Float = 0.50f) {
        // 严格只保留 AI 概率 >= 50% 的所有可疑/高危元素，< 50% 绝不画框保持画面清爽！
        boxes = elements.filter { it.prob >= 0.50f }
        thHigh = max(0.75f, highThreshold)
        thWatch = watchThreshold.coerceAtMost(0.50f)
        invalidate()
    }

    fun clearBoxes() {
        if (boxes.isNotEmpty()) {
            boxes = emptyList()
            invalidate()
        }
    }

    private fun resolveRealScreenSize(): Pair<Float, Float> {
        val wm = context.getSystemService(Context.WINDOW_SERVICE) as? WindowManager
        if (wm != null) {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                val b = wm.maximumWindowMetrics.bounds
                if (b.width() > 0 && b.height() > 0) return Pair(b.width().toFloat(), b.height().toFloat())
            } else {
                val dm = DisplayMetrics()
                @Suppress("DEPRECATION")
                wm.defaultDisplay.getRealMetrics(dm)
                if (dm.widthPixels > 0 && dm.heightPixels > 0) return Pair(dm.widthPixels.toFloat(), dm.heightPixels.toFloat())
            }
        }
        return Pair(width.toFloat().coerceAtLeast(1f), height.toFloat().coerceAtLeast(1f))
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        if (boxes.isEmpty()) return

        getLocationOnScreen(winLoc)
        val offX = winLoc[0].toFloat()
        val offY = winLoc[1].toFloat()
        val (realW, realH) = resolveRealScreenSize()
        val radius = 8f * density
        val tagPadH = 6f * density
        val tagPadV = 3.5f * density
        val fm = textPaint.fontMetrics
        val tagH = (fm.descent - fm.ascent) + tagPadV * 2f

        for (el in boxes) {
            if (el.prob < 0.50f) continue
            val l = (el.normLeft * realW - offX).coerceIn(2f * density, width - 4f * density)
            val t = (el.normTop * realH - offY).coerceIn(2f * density, height - 4f * density)
            val r = (el.normRight * realW - offX).coerceIn(l + 20f * density, width - 2f * density)
            val b = (el.normBottom * realH - offY).coerceIn(t + 20f * density, height - 2f * density)
            drawRect.set(l, t, r, b)

            val isHigh = el.prob >= thHigh
            val pct = (el.prob * 100f).toInt()
            val areaPct = (el.areaRatio * 100f).toInt()

            val mainColor = if (isHigh) Color.parseColor("#E05A47") else Color.parseColor("#E69156")

            // 1. 极淡内填（一眼高亮所有 >= 50% 元素但不遮挡画面）
            fillPaint.color = mainColor
            fillPaint.alpha = if (isHigh) 28 else 18
            canvas.drawRoundRect(drawRect, radius, radius, fillPaint)

            // 2. 主边框
            strokePaint.color = mainColor
            strokePaint.alpha = if (isHigh) 248 else 230
            strokePaint.strokeWidth = if (isHigh) 2.8f * density else 2.2f * density
            canvas.drawRoundRect(drawRect, radius, radius, strokePaint)

            // 3. 高危目标四角加粗 L 形瞄准角标
            if (isHigh) {
                val cornerLen = min(22f * density, min(drawRect.width(), drawRect.height()) * 0.22f)
                cornerPaint.color = mainColor
                cornerPaint.strokeWidth = 4.2f * density
                canvas.drawLine(l, t + cornerLen, l, t, cornerPaint)
                canvas.drawLine(l, t, l + cornerLen, t, cornerPaint)
                canvas.drawLine(r - cornerLen, t, r, t, cornerPaint)
                canvas.drawLine(r, t, r, t + cornerLen, cornerPaint)
                canvas.drawLine(l, b - cornerLen, l, b, cornerPaint)
                canvas.drawLine(l, b, l + cornerLen, b, cornerPaint)
                canvas.drawLine(r - cornerLen, b, r, b, cornerPaint)
                canvas.drawLine(r, b, r, b - cornerLen, cornerPaint)
            }

            // 4. 角标标签（尽量画在框外上方，防止被下一帧录屏裁进图片主体）
            val statusWord = if (isHigh) "AI高危" else "疑似AI"
            val labelText = "#${el.index} $statusWord ${pct}% · ${areaPct}%屏"
            val textW = textPaint.measureText(labelText)
            val tagW = textW + tagPadH * 2f
            val tagL = min(max(l, 4f * density), width - tagW - 4f * density)
            val aboveTop = t - tagH - 3f * density
            val tagT = if (aboveTop >= 36f * density) aboveTop else (t + 4f * density)
            tagRect.set(tagL, tagT, tagL + tagW, tagT + tagH)

            tagBgPaint.color = mainColor
            tagBgPaint.alpha = if (isHigh) 235 else 210
            canvas.drawRoundRect(tagRect, 5f * density, 5f * density, tagBgPaint)
            canvas.drawText(labelText, tagL + tagPadH, tagT + tagPadV - fm.ascent, textPaint)
        }
    }
}
