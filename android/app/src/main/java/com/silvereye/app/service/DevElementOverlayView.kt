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
 * 静鉴（SilentLens）全屏透明触摸穿透视觉高亮层（100% 不拦截点击与滑屏）：
 * - 静鉴普通模式（isJournalMode = true）：轻手帐荧光笔高亮风！仅在画面分支异常时温和照亮可疑图片/区域，
 *   绘制柔和荧光双层发光边 + 轻暖色微高光衬底 + 手帐便签贴纸角标（仅配音异常时绝不画框）；
 * - 研发模式（isJournalMode = false）：精准瞄准框 + 完整角标披露（AI 率 + 融合权重 w）。
 */
class DevElementOverlayView(context: Context) : View(context) {

    private var boxes: List<PageElementScore> = emptyList()
    private var thHigh: Float = 0.78f
    private var thWatch: Float = 0.48f
    private var isJournalMode: Boolean = false

    private val density = context.resources.displayMetrics.density
    private val winLoc = IntArray(2)
    private val drawRect = RectF()
    private val tagRect = RectF()
    private val cornerPath = Path()

    private val highStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1.5f * density
        color = Color.parseColor("#CCEE1D48")
    }
    private val watchStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1.25f * density
        color = Color.parseColor("#B8007AFF")
        pathEffect = DashPathEffect(floatArrayOf(7f * density, 5f * density), 0f)
    }
    // 手帐模式双层柔光荧光笔描边
    private val journalOuterGlowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
        strokeWidth = 6.5f * density
    }
    private val journalCoreStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
        strokeWidth = 2.2f * density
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
        strokeWidth = 1.0f * density
    }
    private val dotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 10.5f * density
        typeface = Typeface.create(Typeface.SANS_SERIF, Typeface.BOLD)
    }

    fun updateBoxes(
        elements: List<PageElementScore>,
        highThreshold: Float = 0.78f,
        watchThreshold: Float = 0.48f,
        journalMode: Boolean = false,
    ) {
        isJournalMode = journalMode
        thHigh = max(0.72f, highThreshold)
        thWatch = watchThreshold.coerceIn(0.45f, 0.55f)
        boxes = elements.filter { it.prob >= thWatch }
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
        val radius = if (isJournalMode) 18f * density else 14f * density
        val tagPadH = 9f * density
        val tagPadV = 4.5f * density
        val dotR = 3f * density
        val dotGap = 5.5f * density
        val fm = textPaint.fontMetrics
        val tagH = (fm.descent - fm.ascent) + tagPadV * 2f

        for (el in boxes) {
            if (el.prob < thWatch) continue
            val l = (el.normLeft * realW - offX).coerceIn(4f * density, width - 8f * density)
            val t = (el.normTop * realH - offY).coerceIn(4f * density, height - 8f * density)
            val r = (el.normRight * realW - offX).coerceIn(l + 32f * density, width - 4f * density)
            val b = (el.normBottom * realH - offY).coerceIn(t + 32f * density, height - 4f * density)
            drawRect.set(l, t, r, b)

            val isHigh = el.prob >= thHigh
            val pct = (el.prob * 100f).toInt().coerceIn(0, 99)

            if (isJournalMode) {
                // 普通「静鉴」手帐模式：暖荧光柔光高亮 + 纸感便签贴纸
                val glowColor = if (isHigh) Color.parseColor("#66FB7185") else Color.parseColor("#70FDE047")
                val coreColor = if (isHigh) Color.parseColor("#E6E11D48") else Color.parseColor("#E6D97706")

                fillPaint.color = if (isHigh) Color.parseColor("#FFF1F2") else Color.parseColor("#FEFCE8")
                fillPaint.alpha = if (isHigh) 28 else 22
                canvas.drawRoundRect(drawRect, radius, radius, fillPaint)

                journalOuterGlowPaint.color = glowColor
                canvas.drawRoundRect(drawRect, radius, radius, journalOuterGlowPaint)

                journalCoreStrokePaint.color = coreColor
                canvas.drawRoundRect(drawRect, radius, radius, journalCoreStrokePaint)

                // 手帐风暖白便签角标
                val labelText = if (isHigh) "✦ 此处疑似 AI 画面 $pct%" else "✦ 画面存疑 $pct% · 请核实"
                val textW = textPaint.measureText(labelText)
                val tagW = tagPadH * 2f + textW
                val tagL = min(max(l, 8f * density), width - tagW - 8f * density)
                val aboveTop = t - tagH - 7f * density
                val tagT = if (aboveTop >= 42f * density) aboveTop else (t + 8f * density)
                tagRect.set(tagL, tagT, tagL + tagW, tagT + tagH)

                tagBgPaint.color = if (isHigh) Color.parseColor("#F5FFF1F4") else Color.parseColor("#F5FEFCE8")
                tagBorderPaint.color = coreColor
                val tagRadius = 10f * density
                canvas.drawRoundRect(tagRect, tagRadius, tagRadius, tagBgPaint)
                canvas.drawRoundRect(tagRect, tagRadius, tagRadius, tagBorderPaint)

                textPaint.color = if (isHigh) Color.parseColor("#BE123C") else Color.parseColor("#92400E")
                canvas.drawText(
                    labelText,
                    tagL + tagPadH,
                    tagT + tagPadV - fm.ascent,
                    textPaint,
                )
            } else {
                // 研发模式：精准瞄准框 + AI 率与元素融合权重 w 披露
                val accentColor = if (isHigh) Color.parseColor("#E11D48") else Color.parseColor("#007AFF")

                fillPaint.color = accentColor
                fillPaint.alpha = if (isHigh) 18 else 12
                canvas.drawRoundRect(drawRect, radius, radius, fillPaint)
                canvas.drawRoundRect(drawRect, radius, radius, if (isHigh) highStrokePaint else watchStrokePaint)

                val arm = min(18f * density, min(drawRect.width(), drawRect.height()) * 0.22f)
                val cr = min(radius, arm * 0.72f)
                cornerPaint.color = accentColor
                cornerPaint.alpha = if (isHigh) 248 else 225
                cornerPaint.strokeWidth = if (isHigh) 2.8f * density else 2.2f * density

                drawCornerBracket(canvas, l, t, l + arm, t, l, t + arm, cr, 180f, 90f)
                drawCornerBracket(canvas, r, t, r - arm, t, r, t + arm, cr, 270f, 90f)
                drawCornerBracket(canvas, r, b, r - arm, b, r, b - arm, cr, 0f, 90f)
                drawCornerBracket(canvas, l, b, l + arm, b, l, b - arm, cr, 90f, 90f)

                val wStr = "%.2f".format(el.weight)
                val labelText = if (isHigh) "AI $pct% · w=$wStr" else "观察 $pct% · w=$wStr"
                val textW = textPaint.measureText(labelText)
                val tagW = tagPadH * 2f + dotR * 2f + dotGap + textW
                val tagL = min(max(l, 6f * density), width - tagW - 6f * density)
                val aboveTop = t - tagH - 6f * density
                val tagT = if (aboveTop >= 38f * density) aboveTop else (t + 6f * density)
                tagRect.set(tagL, tagT, tagL + tagW, tagT + tagH)

                tagBgPaint.color = if (isHigh) Color.parseColor("#EBE11D48") else Color.parseColor("#E60F172A")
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
