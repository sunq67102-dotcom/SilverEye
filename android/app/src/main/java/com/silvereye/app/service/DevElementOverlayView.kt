package com.silvereye.app.service

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.DashPathEffect
import android.graphics.Paint
import android.graphics.Path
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
 * 开发者模式现代克制「白灰蓝 / 警示红」全屏穿透瞄准框层（100% 触摸穿透，不影响滑屏与点击）：
 * - 高危目标（>= thHigh）：精致警示红细边 + 圆弧四角瞄准框 + 红白高对比胶囊角标；
 * - 观察目标（>= 50% 且 < thHigh）：清透科技蓝细虚线边 + 冰蓝四角瞄准线 + 深蓝灰清透角标。
 */
class DevElementOverlayView(context: Context) : View(context) {

    private var boxes: List<PageElementScore> = emptyList()
    private var thHigh: Float = 0.80f
    private var thWatch: Float = 0.50f

    private val density = context.resources.displayMetrics.density
    private val winLoc = IntArray(2)
    private val drawRect = RectF()
    private val tagRect = RectF()
    private val cornerPath = Path()

    private val highStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1.4f * density
        color = Color.parseColor("#CCEE1D48")
    }
    private val watchStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1.25f * density
        color = Color.parseColor("#B8007AFF")
        pathEffect = DashPathEffect(floatArrayOf(7f * density, 5f * density), 0f)
    }
    private val cornerPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
    }
    private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val tagBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val tagBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 0.9f * density
    }
    private val dotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 10.5f * density
        typeface = Typeface.create(Typeface.SANS_SERIF, Typeface.BOLD)
    }

    fun updateBoxes(elements: List<PageElementScore>, highThreshold: Float = 0.80f, watchThreshold: Float = 0.50f) {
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
        val radius = 14f * density
        val tagPadH = 8f * density
        val tagPadV = 4f * density
        val dotR = 3f * density
        val dotGap = 5.5f * density
        val fm = textPaint.fontMetrics
        val tagH = (fm.descent - fm.ascent) + tagPadV * 2f

        for (el in boxes) {
            if (el.prob < 0.50f) continue
            val l = (el.normLeft * realW - offX).coerceIn(3f * density, width - 6f * density)
            val t = (el.normTop * realH - offY).coerceIn(3f * density, height - 6f * density)
            val r = (el.normRight * realW - offX).coerceIn(l + 28f * density, width - 3f * density)
            val b = (el.normBottom * realH - offY).coerceIn(t + 28f * density, height - 3f * density)
            drawRect.set(l, t, r, b)

            val isHigh = el.prob >= thHigh
            val pct = (el.prob * 100f).toInt()
            val accentColor = if (isHigh) Color.parseColor("#E11D48") else Color.parseColor("#007AFF")

            // 1. 极淡通透内填（保持画面干净锐利，不遮挡观察）
            fillPaint.color = accentColor
            fillPaint.alpha = if (isHigh) 18 else 12
            canvas.drawRoundRect(drawRect, radius, radius, fillPaint)

            // 2. 克制细边框（高危实线红框，观察区清透蓝细虚线）
            canvas.drawRoundRect(drawRect, radius, radius, if (isHigh) highStrokePaint else watchStrokePaint)

            // 3. 四角现代弧形瞄准角标
            val arm = min(18f * density, min(drawRect.width(), drawRect.height()) * 0.22f)
            val cr = min(radius, arm * 0.72f)
            cornerPaint.color = accentColor
            cornerPaint.alpha = if (isHigh) 248 else 225
            cornerPaint.strokeWidth = if (isHigh) 2.8f * density else 2.2f * density

            drawCornerBracket(canvas, l, t, l + arm, t, l, t + arm, cr, 180f, 90f)
            drawCornerBracket(canvas, r, t, r - arm, t, r, t + arm, cr, 270f, 90f)
            drawCornerBracket(canvas, r, b, r - arm, b, r, b - arm, cr, 0f, 90f)
            drawCornerBracket(canvas, l, b, l + arm, b, l, b - arm, cr, 90f, 90f)

            // 4. 现代胶囊角标（深蓝灰磨砂底 + 状态圆点 + 简明概率）
            val labelText = if (isHigh) "AI 高危 $pct%" else "疑似 AI $pct%"
            val textW = textPaint.measureText(labelText)
            val tagW = tagPadH * 2f + dotR * 2f + dotGap + textW
            val tagL = min(max(l, 6f * density), width - tagW - 6f * density)
            val aboveTop = t - tagH - 6f * density
            val tagT = if (aboveTop >= 38f * density) aboveTop else (t + 6f * density)
            tagRect.set(tagL, tagT, tagL + tagW, tagT + tagH)

            tagBgPaint.color = if (isHigh) Color.parseColor("#E8E11D48") else Color.parseColor("#E30F172A")
            tagBorderPaint.color = if (isHigh) Color.parseColor("#66FFFFFF") else Color.parseColor("#88369BFF")
            val tagRadius = tagH / 2f
            canvas.drawRoundRect(tagRect, tagRadius, tagRadius, tagBgPaint)
            canvas.drawRoundRect(tagRect, tagRadius, tagRadius, tagBorderPaint)

            dotPaint.color = if (isHigh) Color.WHITE else Color.parseColor("#369BFF")
            val dotCx = tagL + tagPadH + dotR
            val dotCy = tagT + tagH / 2f
            canvas.drawCircle(dotCx, dotCy, dotR, dotPaint)

            textPaint.color = Color.WHITE
            canvas.drawText(
                labelText,
                dotCx + dotR + dotGap,
                tagT + tagPadV - fm.ascent,
                textPaint,
            )
        }
    }

    private fun drawCornerBracket(
        canvas: Canvas,
        cx: Float,
        cy: Float,
        hx: Float,
        hy: Float,
        vx: Float,
        vy: Float,
        r: Float,
        startAngle: Float,
        sweepAngle: Float,
    ) {
        cornerPath.reset()
        val dirX = if (hx > cx) 1f else -1f
        val dirY = if (vy > cy) 1f else -1f
        cornerPath.moveTo(hx, hy)
        cornerPath.lineTo(cx + dirX * r, cy)
        val arcL = if (dirX > 0) cx else cx - 2f * r
        val arcT = if (dirY > 0) cy else cy - 2f * r
        cornerPath.arcTo(arcL, arcT, arcL + 2f * r, arcT + 2f * r, startAngle, sweepAngle, false)
        cornerPath.lineTo(vx, vy)
        canvas.drawPath(cornerPath, cornerPaint)
    }
}
