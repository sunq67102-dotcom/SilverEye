package com.silvereye.app.service

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.DashPathEffect
import android.graphics.Paint
import android.graphics.Path
import android.graphics.Rect
import android.graphics.RectF
import android.graphics.Typeface
import android.os.Build
import android.util.DisplayMetrics
import android.view.View
import android.view.WindowManager
import com.silvereye.app.model.PageElementScore
import com.silvereye.app.model.ScreenKeywordHighlight
import kotlin.math.max
import kotlin.math.min

/**
 * 静鉴（SilentLens）全屏透明触摸穿透视觉高亮层（100% 不拦截点击与滑屏）：
 * - 直接在原手机屏幕上圈画【疑似 AI 图片/视频区域】与【高危风险关键词手帐荧光笔】；
 * - 静鉴普通模式（isJournalMode = true）：手帐荧光笔涂抹底色 + 波浪荧光下划线 + 暖荧光柔光图片框 + 便签贴纸；
 * - 研发模式（isJournalMode = false）：精准瞄准框 + 完整角标披露（AI 率 + 融合权重 w）+ 关键词坐标框。
 */
class DevElementOverlayView(context: Context) : View(context) {

    private var boxes: List<PageElementScore> = emptyList()
    private var keywordHighlights: List<ScreenKeywordHighlight> = emptyList()
    private var thHigh: Float = 0.78f
    private var thWatch: Float = 0.48f
    private var isJournalMode: Boolean = false

    private val density = context.resources.displayMetrics.density
    private val winLoc = IntArray(2)
    private val drawRect = RectF()
    private val hotspotRect = RectF()
    private val tagRect = RectF()
    private val cornerPath = Path()
    private val wavePath = Path()
    private val heatmapSrcRect = Rect(0, 0, 16, 16)
    private val heatmapBitmap: Bitmap = Bitmap.createBitmap(16, 16, Bitmap.Config.ARGB_8888)
    private val heatmapPixels = IntArray(256)
    private val heatmapPaint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
    private val hotspotRingPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 2.0f * density
        strokeCap = Paint.Cap.ROUND
        pathEffect = DashPathEffect(floatArrayOf(6f * density, 4f * density), 0f)
    }

    private val kwFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val kwStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
        strokeWidth = 2.0f * density
    }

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
        keywords: List<ScreenKeywordHighlight> = keywordHighlights,
    ) {
        isJournalMode = journalMode
        thHigh = max(0.72f, highThreshold)
        thWatch = watchThreshold.coerceIn(0.45f, 0.85f)
        boxes = elements.filter { it.prob >= thWatch }
        keywordHighlights = keywords
        invalidate()
    }

    fun clearBoxes() {
        if (boxes.isNotEmpty() || keywordHighlights.isNotEmpty()) {
            boxes = emptyList()
            keywordHighlights = emptyList()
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
        if (boxes.isEmpty() && keywordHighlights.isEmpty()) return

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

        // 1. 先在原屏幕文字上方绘制手帐荧光笔圈词（半透明荧光底带 + 波浪荧光下划线 + 首枚手帐风险便签）
        if (keywordHighlights.isNotEmpty()) {
            var drewHeaderSticker = false
            for (kw in keywordHighlights) {
                val padX = 4f * density
                val padY = 2.5f * density
                val l = (kw.normLeft * realW - offX - padX).coerceIn(4f * density, width - 24f * density)
                val t = (kw.normTop * realH - offY - padY).coerceIn(32f * density, height - 18f * density)
                val r = (kw.normRight * realW - offX + padX).coerceIn(l + 26f * density, width - 4f * density)
                val b = (kw.normBottom * realH - offY + padY).coerceIn(t + 16f * density, height - 4f * density)
                drawRect.set(l, t, r, b)

                // 半透明手帐荧光笔涂抹底色（绝不遮挡底下文字，一眼高亮！）
                kwFillPaint.color = if (kw.isHighRisk) Color.parseColor("#66FB7185") else Color.parseColor("#75FDE047")
                canvas.drawRoundRect(drawRect, 7f * density, 7f * density, kwFillPaint)

                // 手帐柔光圆角圈框 + 底部荧光波浪划重点
                kwStrokePaint.color = if (kw.isHighRisk) Color.parseColor("#D9E11D48") else Color.parseColor("#D9D97706")
                kwStrokePaint.strokeWidth = 1.6f * density
                canvas.drawRoundRect(drawRect, 7f * density, 7f * density, kwStrokePaint)

                wavePath.reset()
                val step = 7f * density
                val amp = 1.8f * density
                val baseY = b + 2.2f * density
                var wx = l + 3f * density
                var up = true
                wavePath.moveTo(wx, baseY)
                while (wx < r - 3f * density) {
                    val nx = min(wx + step, r - 3f * density)
                    val mx = (wx + nx) * 0.5f
                    wavePath.quadTo(mx, if (up) baseY - amp else baseY + amp, nx, baseY)
                    wx = nx
                    up = !up
                }
                kwStrokePaint.strokeWidth = 2.2f * density
                canvas.drawPath(wavePath, kwStrokePaint)

                if (!drewHeaderSticker) {
                    drewHeaderSticker = true
                    val stickerText = "✎ 高危词：${kw.keyword.take(8)}"
                    val tw = textPaint.measureText(stickerText)
                    val sw = tagPadH * 1.8f + tw
                    val sl = min(max(l, 6f * density), width - sw - 6f * density)
                    val st = if (t - tagH - 4f * density >= 38f * density) t - tagH - 4f * density else b + 5f * density
                    tagRect.set(sl, st, sl + sw, st + tagH)
                    tagBgPaint.color = Color.parseColor("#F5FFF1F4")
                    tagBorderPaint.color = Color.parseColor("#E11D48")
                    canvas.drawRoundRect(tagRect, 9f * density, 9f * density, tagBgPaint)
                    canvas.drawRoundRect(tagRect, 9f * density, 9f * density, tagBorderPaint)
                    textPaint.color = Color.parseColor("#BE123C")
                    canvas.drawText(stickerText, sl + tagPadH * 0.9f, st + tagPadV - fm.ascent, textPaint)
                }
            }
        }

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
                fillPaint.alpha = if (isHigh) 24 else 18
                canvas.drawRoundRect(drawRect, radius, radius, fillPaint)

                // v3.5.4：叠加 16×16 局部伪造热力荧光光晕（平滑双线性插值 + 局部热点柔光虚线圈，直指疑似造假部位）
                val hmPeak = drawPatchHeatmapIfAvailable(canvas, drawRect, el.patchRiskMap, journal = true, isHigh = isHigh)

                journalOuterGlowPaint.color = glowColor
                canvas.drawRoundRect(drawRect, radius, radius, journalOuterGlowPaint)

                journalCoreStrokePaint.color = coreColor
                canvas.drawRoundRect(drawRect, radius, radius, journalCoreStrokePaint)

                // 手帐风暖白便签角标
                val labelText = when {
                    isHigh && hmPeak >= 0.60f -> "✦ 局部疑似 AI 伪造 $pct%"
                    isHigh -> "✦ 此处疑似 AI 画面 $pct%"
                    else -> "✦ 画面存疑 $pct% · 请核实"
                }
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
                fillPaint.alpha = if (isHigh) 14 else 10
                canvas.drawRoundRect(drawRect, radius, radius, fillPaint)

                // 研发模式：叠加 16×16 完整蓝-黄-红局部伪造热力云图
                val hmPeak = drawPatchHeatmapIfAvailable(canvas, drawRect, el.patchRiskMap, journal = false, isHigh = isHigh)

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
                val hmStr = if (hmPeak > 0f) " · hm=${(hmPeak * 100f).toInt()}%" else ""
                val labelText = if (isHigh) "AI $pct% · w=$wStr$hmStr" else "观察 $pct% · w=$wStr$hmStr"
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

    /**
     * 端侧 GPU 双线性平滑渲染 16×16 局部伪造热力图（< 0.1ms）：
     * - 静鉴手帐模式：仅柔和点亮最可疑局部热点（暖玫红/琥珀荧光水彩光晕）并圈出局部热点区，绝不糊满整屏；
     * - 研发模式：完整呈现 16×16 空间伪造热力云图（透明→科技蓝→琥珀→深红），直观展示模型空间注意力依据。
     * @return 该热力图的最高局部伪造概率（无有效热力图返回 0f）
     */
    private fun drawPatchHeatmapIfAvailable(
        canvas: Canvas,
        rect: RectF,
        patchMap: FloatArray?,
        journal: Boolean,
        isHigh: Boolean,
    ): Float {
        if (patchMap == null || patchMap.size != 256) return 0f
        var maxVal = 0f
        for (v in patchMap) if (v > maxVal) maxVal = v
        if (maxVal < 0.35f) return maxVal

        var minC = 16
        var maxC = -1
        var minR = 16
        var maxR = -1
        val focusTh = max(0.55f, maxVal * 0.68f)

        for (i in 0 until 256) {
            val v = patchMap[i].coerceIn(0f, 1f)
            val r = i / 16
            val c = i % 16
            if (v >= focusTh) {
                if (c < minC) minC = c
                if (c > maxC) maxC = c
                if (r < minR) minR = r
                if (r > maxR) maxR = r
            }
            heatmapPixels[i] = if (journal) {
                if (v < 0.45f) {
                    Color.TRANSPARENT
                } else {
                    val norm = ((v - 0.45f) / 0.55f).coerceIn(0f, 1f)
                    val alpha = (norm * norm * (if (isHigh) 102f else 78f)).toInt().coerceIn(0, 110)
                    if (isHigh) {
                        Color.argb(alpha, 244, 63, 94) // 手帐荧光玫瑰红
                    } else {
                        Color.argb(alpha, 245, 158, 11) // 手帐荧光琥珀黄
                    }
                }
            } else {
                if (v < 0.32f) {
                    Color.TRANSPARENT
                } else {
                    val norm = ((v - 0.32f) / 0.68f).coerceIn(0f, 1f)
                    val alpha = (norm * 124f).toInt().coerceIn(0, 128)
                    val red: Int
                    val green: Int
                    val blue: Int
                    if (norm < 0.5f) {
                        val t = norm * 2f
                        red = (54 + t * (245 - 54)).toInt()
                        green = (155 + t * (190 - 155)).toInt()
                        blue = (255 * (1f - t)).toInt()
                    } else {
                        val t = (norm - 0.5f) * 2f
                        red = (245 + t * (225 - 245)).toInt()
                        green = (190 * (1f - t)).toInt()
                        blue = (t * 72).toInt()
                    }
                    Color.argb(alpha, red.coerceIn(0, 255), green.coerceIn(0, 255), blue.coerceIn(0, 255))
                }
            }
        }

        heatmapBitmap.setPixels(heatmapPixels, 0, 16, 0, 0, 16, 16)
        canvas.save()
        val clipPath = Path().apply {
            val rCorner = if (journal) 18f * density else 14f * density
            addRoundRect(rect, rCorner, rCorner, Path.Direction.CW)
        }
        canvas.clipPath(clipPath)
        canvas.drawBitmap(heatmapBitmap, heatmapSrcRect, rect, heatmapPaint)

        // 若存在清晰局部热点（覆盖面积 < 75% 全图，确实是局部伪造如换脸/口型），加一圈柔和荧光虚线精准指明部位
        if (maxC >= minC && maxR >= minR) {
            val spanW = (maxC - minC + 1) / 16f
            val spanH = (maxR - minR + 1) / 16f
            if (spanW * spanH in 0.02f..0.72f) {
                val hl = rect.left + rect.width() * (minC / 16f)
                val ht = rect.top + rect.height() * (minR / 16f)
                val hr = rect.left + rect.width() * ((maxC + 1) / 16f)
                val hb = rect.top + rect.height() * ((maxR + 1) / 16f)
                hotspotRect.set(hl, ht, hr, hb)
                hotspotRingPaint.color = if (isHigh) Color.parseColor("#E6E11D48") else Color.parseColor("#E6D97706")
                canvas.drawRoundRect(hotspotRect, 10f * density, 10f * density, hotspotRingPaint)
            }
        }
        canvas.restore()
        return maxVal
    }
}
