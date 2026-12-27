package com.silvereye.app.engine

import android.graphics.Bitmap
import android.util.Base64
import com.google.gson.Gson
import com.google.gson.JsonArray
import com.google.gson.JsonObject
import com.google.gson.JsonParser
import com.silvereye.app.model.AsrResult
import com.silvereye.app.model.AudioResult
import com.silvereye.app.model.AudioWindowDetail
import com.silvereye.app.model.FullDetectionReport
import com.silvereye.app.model.FusionVerdict
import com.silvereye.app.model.MediaElementBox
import com.silvereye.app.model.OcrResult
import com.silvereye.app.model.PageElementScore
import com.silvereye.app.model.PerfTelemetry
import com.silvereye.app.model.ScreenKeywordHighlight
import com.silvereye.app.model.ScreenTextBox
import com.silvereye.app.model.TextResult
import com.silvereye.app.model.VerdictLevel
import com.silvereye.app.model.VisionFrameDetail
import com.silvereye.app.model.VisionQualityMetrics
import com.silvereye.app.model.VisionResult
import java.io.ByteArrayOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.UUID
import java.util.zip.GZIPInputStream
import java.util.zip.GZIPOutputStream
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * 静鉴 · SilentLens Modal Serverless GPU 云端推理客户端：
 * - 零新增第三方网络库，基于原生 HttpURLConnection + GZIP + Gson 实现极轻量高速端云通信；
 * - 切入「云端模式」后，全部 7 大模型（Vision/Temporal-Diff/VAD/Audio/OCR/Whisper-ASR/Text）均在 Modal GPU 运行，
 *   本机零 ONNX 计算、零发热，同时 1:1 返回标准 FullDetectionReport 无缝驱动悬浮胶囊、手帐荧光圈词、16x16/24槽热力图与无级震动。
 */
class CloudInferenceClient {

    companion object {
        /** 默认走专属低延迟 VPS 持久 Keep-Alive 反向代理（紧贴美西 Modal L4 GPU，极致低延迟） */
        const val DEFAULT_ENDPOINT = "http://154.37.218.86:18443"
        const val DIRECT_MODAL_ENDPOINT = "https://sunq67102--silentlens-cloud-v36-silentlenscloudservice-web.us-west.modal.run"
        const val LEGACY_USEAST_ENDPOINT = "https://sunq67102--silentlens-cloud-v36-silentlenscloudservice-web.us-east.modal.run"
        const val DEFAULT_TOKEN = "sl-modal-v36-silentlens-2026"
        private const val HEADER_TOKEN = "X-SilentLens-Token"
    }

    private val gson = Gson()

    data class CloudHealthResult(
        val ok: Boolean,
        val gpuName: String = "",
        val version: String = "",
        val rttMs: Long = 0L,
        val models: List<String> = emptyList(),
        val error: String? = null,
    )

    data class CloudAnalyzeOutcome(
        val report: FullDetectionReport,
        val shotCutScore: Float,
        val rttMs: Long,
    )

    fun normalizeBaseUrl(raw: String): String = raw.trim().trimEnd('/')

    /** 探测并预热 Modal Serverless GPU 容器（冷启动容忍 45s，热容器通常 < 200ms）。 */
    fun pingHealth(endpointUrl: String, token: String): CloudHealthResult {
        val base = normalizeBaseUrl(endpointUrl)
        if (!base.startsWith("http://") && !base.startsWith("https://")) {
            return CloudHealthResult(ok = false, error = "云端地址必须以 https:// 或 http:// 开头")
        }
        val t0 = System.currentTimeMillis()
        return try {
            val conn = (URL("$base/health").openConnection() as HttpURLConnection).apply {
                requestMethod = "GET"
                connectTimeout = 15_000
                readTimeout = 60_000
                setRequestProperty("Accept", "application/json")
                setRequestProperty("Accept-Encoding", "gzip")
                setRequestProperty("Connection", "keep-alive")
                if (token.isNotBlank()) setRequestProperty(HEADER_TOKEN, token.trim())
            }
            val code = conn.responseCode
            val body = readResponseTextKeepAlive(conn, code)
            val rtt = System.currentTimeMillis() - t0
            if (code !in 200..299) {
                return CloudHealthResult(ok = false, rttMs = rtt, error = "HTTP $code: ${body.take(120)}")
            }
            val obj = JsonParser.parseString(body).asJsonObject
            val models = obj.getAsJsonArray("models")?.mapNotNull { runCatching { it.asString }.getOrNull() }.orEmpty()
            CloudHealthResult(
                ok = true,
                gpuName = obj.optString("gpu", "Modal GPU"),
                version = obj.optString("version", "v3.7.1-cloud"),
                rttMs = rtt,
                models = models,
            )
        } catch (e: Throwable) {
            CloudHealthResult(ok = false, rttMs = System.currentTimeMillis() - t0, error = "${e.javaClass.simpleName}: ${e.message}")
        }
    }

    /** 切视频/休眠时通知云端立即清空该 sessionId 的同镜头视频时序队列与滚动字幕。 */
    fun resetSession(endpointUrl: String, token: String, sessionId: String) {
        val base = normalizeBaseUrl(endpointUrl)
        if (!base.startsWith("http://") && !base.startsWith("https://")) return
        runCatching {
            val payload = gson.toJson(mapOf("sessionId" to sessionId)).toByteArray(Charsets.UTF_8)
            val c = (URL("$base/v1/reset").openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                doOutput = true
                connectTimeout = 4_000
                readTimeout = 4_000
                setRequestProperty("Content-Type", "application/json; charset=utf-8")
                setRequestProperty("Connection", "keep-alive")
                if (token.isNotBlank()) setRequestProperty(HEADER_TOKEN, token.trim())
            }
            c.outputStream.use { it.write(payload) }
            val stream = if (c.responseCode in 200..299) c.inputStream else c.errorStream
            stream?.use { it.readBytes() }
        }
    }

    /** 统一全模态云端推理入口（覆盖跨应用实时守护、本地视频、本地图片、本地音频与纯文案）。 */
    fun analyze(
        endpointUrl: String,
        token: String,
        sessionId: String,
        mediaType: String,
        sourceLabel: String,
        frames: List<Pair<Float, Bitmap>> = emptyList(),
        mediaElements: List<MediaElementBox> = emptyList(),
        pcm16k: FloatArray? = null,
        maxAudioSec: Float = 3.5f,
        pcmIsDelta: Boolean = false,
        resetSession: Boolean = false,
        asyncAux: Boolean = (mediaType == "live_guard"),
        audioCaptureRestricted: Boolean = false,
        a11yText: String = "",
        a11yTextBoxes: List<ScreenTextBox> = emptyList(),
        manualText: String = "",
        runOcr: Boolean = true,
        runAsr: Boolean = true,
        pssMb: Float = 0f,
        batteryTempC: Float = 0f,
        keepThumbs: Boolean = false,
        readTimeoutMs: Int = 35_000,
    ): CloudAnalyzeOutcome {
        val base = normalizeBaseUrl(endpointUrl)
        require(base.startsWith("http://") || base.startsWith("https://")) { "无效的云端端点 URL" }

        val tStart = System.currentTimeMillis()
        val framesB64 = ArrayList<String>(frames.size)
        val frameTimes = ArrayList<Float>(frames.size)
        val thumbs = if (keepThumbs) ArrayList<Bitmap?>(frames.size) else null

        // 实时守护走 320px/q66 极速小图（~10-15KB，仍高于 224x224 模型分辨率 1.43x）；离线整文件保留 640px/q78
        val maxSide = if (mediaType == "live_guard") 320 else 640
        val jpegQ = if (mediaType == "live_guard") 66 else 78
        for ((tSec, bmp) in frames) {
            framesB64.add(encodeBitmapJpegBase64(bmp, maxSide = maxSide, quality = jpegQ))
            frameTimes.add(tSec)
            if (thumbs != null) {
                val sc = 180f / max(bmp.width, bmp.height).toFloat().coerceAtLeast(1f)
                thumbs.add(
                    Bitmap.createScaledBitmap(
                        bmp,
                        max(48, (bmp.width * sc).roundToInt()),
                        max(48, (bmp.height * sc).roundToInt()),
                        true,
                    ),
                )
            }
        }

        val pcmB64 = if (pcm16k != null && pcm16k.isNotEmpty()) {
            val maxSamples = (maxAudioSec * 16000f).toInt().coerceAtLeast(if (pcmIsDelta) 1600 else 16000)
            val slice = if (pcm16k.size > maxSamples) {
                if (mediaType == "live_guard") pcm16k.copyOfRange(pcm16k.size - maxSamples, pcm16k.size)
                else pcm16k.copyOfRange(0, maxSamples)
            } else {
                pcm16k
            }
            encodePcm16kGzipBase64(slice)
        } else {
            null
        }

        val reqMap = linkedMapOf<String, Any?>(
            "sessionId" to sessionId,
            "mediaType" to mediaType,
            "sourceLabel" to sourceLabel,
            "framesJpegBase64" to framesB64,
            "frameTimesSec" to frameTimes,
            "mediaElements" to mediaElements.take(8).map {
                mapOf(
                    "normLeft" to it.normLeft,
                    "normTop" to it.normTop,
                    "normRight" to it.normRight,
                    "normBottom" to it.normBottom,
                    "areaRatio" to it.areaRatio,
                    "centerWeight" to it.centerWeight,
                    "classHint" to it.classHint,
                    "stableKey" to it.stableKey,
                )
            },
            "pcm16kBase64" to pcmB64,
            "pcmGzip" to true,
            "pcmIsDelta" to pcmIsDelta,
            "resetSession" to resetSession,
            "asyncAux" to asyncAux,
            "audioCaptureRestricted" to audioCaptureRestricted,
            "a11yText" to a11yText,
            "a11yTextBoxes" to a11yTextBoxes.take(20).map {
                mapOf(
                    "text" to it.text,
                    "normLeft" to it.normLeft,
                    "normTop" to it.normTop,
                    "normRight" to it.normRight,
                    "normBottom" to it.normBottom,
                    "source" to it.source,
                )
            },
            "manualText" to manualText,
            "runOcr" to runOcr,
            "runAsr" to runAsr,
        )
        val payloadBytes = gson.toJson(reqMap).toByteArray(Charsets.UTF_8)

        val conn = (URL("$base/v1/analyze").openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"
            doOutput = true
            connectTimeout = 8_000
            readTimeout = readTimeoutMs
            setRequestProperty("Content-Type", "application/json; charset=utf-8")
            setRequestProperty("Accept", "application/json")
            setRequestProperty("Accept-Encoding", "gzip")
            setRequestProperty("Connection", "keep-alive")
            if (token.isNotBlank()) setRequestProperty(HEADER_TOKEN, token.trim())
        }
        conn.outputStream.use { it.write(payloadBytes) }
        val code = conn.responseCode
        val respBody = readResponseTextKeepAlive(conn, code)
        if (code !in 200..299) {
            error("云端推理失败 HTTP $code: ${respBody.take(180)}")
        }

        val rttMs = System.currentTimeMillis() - tStart
        val root = JsonParser.parseString(respBody).asJsonObject
        val shotCutScore = root.optFloat("shotCutScore", 0f)
        val report = parseReport(root, rttMs, pssMb, batteryTempC, thumbs)
        return CloudAnalyzeOutcome(report = report, shotCutScore = shotCutScore, rttMs = rttMs)
    }

    /** 读取完整响应（自动透明解压 GZIP）并仅关闭响应流、严禁 disconnect()，确保 100% 复用底层 Keep-Alive 长连接池。 */
    private fun readResponseTextKeepAlive(conn: HttpURLConnection, code: Int): String {
        val rawStream = (if (code in 200..299) conn.inputStream else conn.errorStream) ?: return ""
        val isGzip = conn.contentEncoding?.equals("gzip", ignoreCase = true) == true
        val decoded = if (isGzip) GZIPInputStream(rawStream) else rawStream
        return decoded.bufferedReader(Charsets.UTF_8).use { it.readText() }
    }

    private fun encodeBitmapJpegBase64(bitmap: Bitmap, maxSide: Int, quality: Int): String {
        val w = bitmap.width
        val h = bitmap.height
        val scaled = if (max(w, h) > maxSide) {
            val sc = maxSide.toFloat() / max(w, h).toFloat()
            Bitmap.createScaledBitmap(bitmap, max(32, (w * sc).roundToInt()), max(32, (h * sc).roundToInt()), true)
        } else {
            bitmap
        }
        val baos = ByteArrayOutputStream(32 * 1024)
        scaled.compress(Bitmap.CompressFormat.JPEG, quality, baos)
        if (scaled !== bitmap) scaled.recycle()
        return Base64.encodeToString(baos.toByteArray(), Base64.NO_WRAP)
    }

    private fun encodePcm16kGzipBase64(pcm: FloatArray): String {
        val bb = ByteBuffer.allocate(pcm.size * 2).order(ByteOrder.LITTLE_ENDIAN)
        for (v in pcm) {
            val s = (v.coerceIn(-1f, 1f) * 32767f).roundToInt().coerceIn(-32768, 32767).toShort()
            bb.putShort(s)
        }
        val baos = ByteArrayOutputStream(pcm.size)
        GZIPOutputStream(baos).use { gz -> gz.write(bb.array()) }
        return Base64.encodeToString(baos.toByteArray(), Base64.NO_WRAP)
    }

    private fun parseReport(
        root: JsonObject,
        rttMs: Long,
        pssMb: Float,
        batteryTempC: Float,
        thumbs: List<Bitmap?>?,
    ): FullDetectionReport {
        val vis = root.optObj("vision")?.let { parseVision(it, thumbs) }
        val aud = root.optObj("audio")?.let { parseAudio(it) }
        val ocr = root.optObj("ocr")?.let { parseOcr(it) }
        val asr = root.optObj("asr")?.let { parseAsr(it) }
        val txt = root.optObj("text")?.let { parseText(it) }
        val verdict = parseVerdict(root.getAsJsonObject("verdict"))
        val highlights = root.optArr("screenKeywordHighlights")?.mapNotNull { el ->
            val o = el.asJsonObject
            ScreenKeywordHighlight(
                keyword = o.optString("keyword"),
                normLeft = o.optFloat("normLeft"),
                normTop = o.optFloat("normTop"),
                normRight = o.optFloat("normRight"),
                normBottom = o.optFloat("normBottom"),
                isHighRisk = o.optBool("isHighRisk", true),
            )
        }.orEmpty()

        val tel = root.optObj("telemetry")
        val gpuName = tel?.optString("gpuName", "Modal GPU") ?: "Modal GPU"
        val serverTotal = tel?.optLong("totalMs", rttMs) ?: rttMs
        val telemetry = PerfTelemetry(
            totalMs = rttMs,
            decodeMs = max(0L, rttMs - serverTotal), // 端云往返网络传输开销
            visionMs = tel?.optLong("visionMs", 0L) ?: 0L,
            audioMs = tel?.optLong("audioMs", 0L) ?: 0L,
            ocrMs = tel?.optLong("ocrMs", 0L) ?: 0L,
            asrMs = tel?.optLong("asrMs", 0L) ?: 0L,
            textMs = tel?.optLong("textMs", 0L) ?: 0L,
            fusionMs = tel?.optLong("fusionMs", 0L) ?: 0L,
            pssMemoryMb = pssMb,
            batteryTempC = batteryTempC,
            activeTierName = "云端 GPU 极速",
            activeBackendLabel = "Modal $gpuName · 推理 ${serverTotal}ms / 往返 ${rttMs}ms",
            qnnDriverDetected = false,
            modelVersion = tel?.optString("modelVersion", "SilentLens v3.6.1 Cloud ($gpuName)") ?: "SilentLens v3.6.1 Cloud",
        )

        return FullDetectionReport(
            id = root.optString("id", UUID.randomUUID().toString().take(8)),
            timestampMs = root.optLong("timestampMs", System.currentTimeMillis()),
            sourceLabel = root.optString("sourceLabel", "云端极速检测"),
            mediaType = root.optString("mediaType", "live_guard"),
            verdict = verdict,
            vision = vis,
            audio = aud,
            ocr = ocr,
            asr = asr,
            text = txt,
            telemetry = telemetry,
            screenKeywordHighlights = highlights,
        )
    }

    private fun parseVision(o: JsonObject, thumbs: List<Bitmap?>?): VisionResult {
        val frames = o.optArr("frames")?.mapIndexed { idx, el ->
            val fo = el.asJsonObject
            VisionFrameDetail(
                index = fo.optInt("index", idx + 1),
                timeSec = fo.optFloat("timeSec"),
                probSingle = fo.optFloat("probSingle"),
                probFull = fo.optFloat("probFull"),
                probCrop = fo.optFloatOrNull("probCrop"),
                quality = VisionQualityMetrics(0f, 1f, 0.5f, 0.25f, 4f),
                thumbnail = thumbs?.getOrNull(idx),
            )
        }.orEmpty()
        val pageElems = o.optArr("pageElements")?.map { el ->
            val pe = el.asJsonObject
            PageElementScore(
                index = pe.optInt("index", 1),
                normLeft = pe.optFloat("normLeft"),
                normTop = pe.optFloat("normTop"),
                normRight = pe.optFloat("normRight"),
                normBottom = pe.optFloat("normBottom"),
                areaRatio = pe.optFloat("areaRatio", 1f),
                weight = pe.optFloat("weight", 1f),
                prob = pe.optFloat("prob"),
                logit = pe.optFloat("logit"),
                label = pe.optString("label", "画面"),
                stableKey = pe.optString("stableKey"),
                dHash = 0L,
                availWeight = pe.optFloat("availWeight", 1f),
                patchRiskMap = pe.optFloatArray("patchRiskMap"),
            )
        }.orEmpty()
        val topEffs = parseTopPairs(o.optArr("topEffects"))
        return VisionResult(
            available = o.optBool("available", false),
            featV = FloatArray(0),
            logitV = o.optFloat("logitV"),
            probSingle = o.optFloat("probSingle"),
            availWeight = o.optFloat("availWeight", 1f),
            usedDualView = o.optBool("usedDualView", false),
            frames = frames,
            skipReason = o.optStringOrNull("skipReason"),
            pageElements = pageElems,
            effectId = o.optInt("effectId", 0),
            effectName = o.optString("effectName", "无明显后期"),
            effectConf = o.optFloat("effectConf"),
            strengthName = o.optString("strengthName"),
            topEffects = topEffs,
            temporalAvailable = o.optBool("temporalAvailable", false),
            temporalProb = o.optFloatOrNull("temporalProb"),
            temporalLogit = o.optFloatOrNull("temporalLogit"),
            temporalFrameCount = o.optInt("temporalFrameCount", 0),
            temporalFrameAnomalyMap = o.optFloatArray("temporalFrameAnomalyMap"),
        )
    }

    private fun parseAudio(o: JsonObject): AudioResult {
        val wins = o.optArr("windows")?.map { el ->
            val wo = el.asJsonObject
            AudioWindowDetail(
                index = wo.optInt("index", 1),
                probSingle = wo.optFloat("probSingle"),
                frameRiskMap = wo.optFloatArray("frameRiskMap"),
            )
        }.orEmpty()
        return AudioResult(
            available = o.optBool("available", false),
            featA = FloatArray(0),
            logitA = o.optFloat("logitA"),
            probSingle = o.optFloat("probSingle"),
            availWeight = o.optFloat("availWeight", 1f),
            rawDurSec = o.optFloat("rawDurSec"),
            speechDurSec = o.optFloat("speechDurSec"),
            speechRatio = o.optFloat("speechRatio"),
            snrDb = o.optFloat("snrDb"),
            specBandwidthHz = o.optFloat("specBandwidthHz"),
            windows = wins,
            skipReason = o.optStringOrNull("skipReason"),
            effectId = o.optInt("effectId", 0),
            effectName = o.optString("effectName", "无明显后期"),
            effectConf = o.optFloat("effectConf"),
            strengthName = o.optString("strengthName"),
            topEffects = parseTopPairs(o.optArr("topEffects")),
            vadSpeechRatio = o.optFloat("vadSpeechRatio"),
            vadActiveMeanProb = o.optFloat("vadActiveMeanProb"),
            captureRestricted = o.optBool("captureRestricted", false),
            frameRiskMap = o.optFloatArray("frameRiskMap"),
            localPeakProb = o.optFloat("localPeakProb"),
        )
    }

    private fun parseOcr(o: JsonObject): OcrResult {
        val lines = o.optArr("lines")?.mapNotNull { runCatching { it.asString }.getOrNull() }.orEmpty()
        val boxes = o.optArr("textBoxes")?.map { el ->
            val bo = el.asJsonObject
            ScreenTextBox(
                text = bo.optString("text"),
                normLeft = bo.optFloat("normLeft"),
                normTop = bo.optFloat("normTop"),
                normRight = bo.optFloat("normRight"),
                normBottom = bo.optFloat("normBottom"),
                source = bo.optString("source", "ocr_cloud"),
            )
        }.orEmpty()
        return OcrResult(
            ran = o.optBool("ran", false),
            lines = lines,
            mergedText = o.optString("mergedText"),
            boxCount = o.optInt("boxCount", boxes.size),
            elapsedMs = o.optLong("elapsedMs", 0L),
            note = o.optStringOrNull("note"),
            textBoxes = boxes,
        )
    }

    private fun parseAsr(o: JsonObject): AsrResult = AsrResult(
        ran = o.optBool("ran", false),
        transcript = o.optString("transcript"),
        audioDurSec = o.optFloat("audioDurSec"),
        elapsedMs = o.optLong("elapsedMs", 0L),
        note = o.optStringOrNull("note"),
    )

    private fun parseText(o: JsonObject): TextResult {
        val scMap = mutableMapOf<String, Float>()
        o.optObj("sceneProbs")?.entrySet()?.forEach { (k, v) -> scMap[k] = v.asFloat }
        val frMap = mutableMapOf<String, Float>()
        o.optObj("fraudProbs")?.entrySet()?.forEach { (k, v) -> frMap[k] = v.asFloat }
        val clues = o.optArr("matchedClueWords")?.mapNotNull { runCatching { it.asString }.getOrNull() }.orEmpty()
        return TextResult(
            available = o.optBool("available", false),
            featT = FloatArray(0),
            sourceSummary = o.optString("sourceSummary"),
            rawCombinedText = o.optString("rawCombinedText"),
            ocrText = o.optString("ocrText"),
            asrText = o.optString("asrText"),
            a11yText = o.optString("a11yText"),
            charLen = o.optInt("charLen"),
            sceneId = o.optInt("sceneId"),
            sceneName = o.optString("sceneName", "其他"),
            sceneConf = o.optFloat("sceneConf"),
            sceneProbs = scMap,
            aiTextProb = o.optFloatOrNull("aiTextProb"),
            aiTextNote = o.optStringOrNull("aiTextNote"),
            riskProb = o.optFloat("riskProb"),
            riskFlagged = o.optBool("riskFlagged"),
            fraudTypeId = o.optInt("fraudTypeId"),
            fraudTypeName = o.optString("fraudTypeName", "正常安全"),
            fraudTypeConf = o.optFloat("fraudTypeConf"),
            fraudProbs = frMap,
            matchedClueWords = clues,
        )
    }

    private fun parseVerdict(o: JsonObject): FusionVerdict {
        val lv = runCatching { VerdictLevel.valueOf(o.optString("level", "INSUFFICIENT")) }.getOrDefault(VerdictLevel.INSUFFICIENT)
        val tips = o.optArr("verifyTips")?.mapNotNull { runCatching { it.asString }.getOrNull() }.orEmpty()
        return FusionVerdict(
            level = lv,
            headline = o.optString("headline"),
            elderAdvice = o.optString("elderAdvice"),
            verifyTips = tips,
            hasVision = o.optBool("hasVision"),
            hasAudio = o.optBool("hasAudio"),
            visionProbSingle = o.optFloatOrNull("visionProbSingle"),
            audioProbSingle = o.optFloatOrNull("audioProbSingle"),
            visionProbGated = o.optFloatOrNull("visionProbGated"),
            audioProbGated = o.optFloatOrNull("audioProbGated"),
            jointProb = o.optFloatOrNull("jointProb"),
            visionThreshold = o.optFloat("visionThreshold", 0.913f),
            audioThreshold = o.optFloat("audioThreshold", 0.72f),
            visionWatchThreshold = o.optFloat("visionWatchThreshold", 0.76f),
            audioWatchThreshold = o.optFloat("audioWatchThreshold", 0.52f),
            m1SimpleAvg = o.optFloatOrNull("m1SimpleAvg"),
            m1Alert = o.optBool("m1Alert"),
            m2SplitAlert = o.optBool("m2SplitAlert"),
            m3GatedAlert = o.optBool("m3GatedAlert"),
            visionAlert = o.optBool("visionAlert"),
            audioAlert = o.optBool("audioAlert"),
            visionEffectNote = o.optStringOrNull("visionEffectNote"),
            audioEffectNote = o.optStringOrNull("audioEffectNote"),
            textRiskFlagged = o.optBool("textRiskFlagged"),
            textFraudTypeName = o.optStringOrNull("textFraudTypeName"),
            textRiskProb = o.optFloatOrNull("textRiskProb"),
            isV3Isolated = o.optBool("isV3Isolated", true),
            rollingSubtitle = o.optString("rollingSubtitle"),
            visionRawLogit = o.optFloatOrNull("visionRawLogit"),
            audioRawLogit = o.optFloatOrNull("audioRawLogit"),
            visionTemp = o.optFloat("visionTemp", 2.1f),
            audioTemp = o.optFloat("audioTemp", 1.35f),
            temporalProb = o.optFloatOrNull("temporalProb"),
            temporalAlert = o.optBool("temporalAlert"),
            temporalWatch = o.optBool("temporalWatch"),
            temporalFrameCount = o.optInt("temporalFrameCount", 0),
            audioFrameRiskMap = o.optFloatArray("audioFrameRiskMap"),
        )
    }

    private fun parseTopPairs(arr: JsonArray?): List<Pair<String, Float>> {
        if (arr == null) return emptyList()
        return arr.mapNotNull { el ->
            val pair = el.asJsonArray
            if (pair.size() >= 2) pair[0].asString to pair[1].asFloat else null
        }
    }

    private fun JsonObject.optObj(k: String): JsonObject? =
        if (has(k) && !get(k).isJsonNull && get(k).isJsonObject) getAsJsonObject(k) else null

    private fun JsonObject.optArr(k: String): JsonArray? =
        if (has(k) && !get(k).isJsonNull && get(k).isJsonArray) getAsJsonArray(k) else null

    private fun JsonObject.optString(k: String, def: String = ""): String =
        if (has(k) && !get(k).isJsonNull) get(k).asString else def

    private fun JsonObject.optStringOrNull(k: String): String? =
        if (has(k) && !get(k).isJsonNull) get(k).asString else null

    private fun JsonObject.optBool(k: String, def: Boolean = false): Boolean =
        if (has(k) && !get(k).isJsonNull) get(k).asBoolean else def

    private fun JsonObject.optInt(k: String, def: Int = 0): Int =
        if (has(k) && !get(k).isJsonNull) get(k).asInt else def

    private fun JsonObject.optLong(k: String, def: Long = 0L): Long =
        if (has(k) && !get(k).isJsonNull) get(k).asLong else def

    private fun JsonObject.optFloat(k: String, def: Float = 0f): Float =
        if (has(k) && !get(k).isJsonNull) get(k).asFloat else def

    private fun JsonObject.optFloatOrNull(k: String): Float? =
        if (has(k) && !get(k).isJsonNull) get(k).asFloat else null

    private fun JsonObject.optFloatArray(k: String): FloatArray? {
        val arr = optArr(k) ?: return null
        return FloatArray(arr.size()) { i -> arr[i].asFloat }
    }
}
