package com.silvereye.app.engine

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtSession
import android.content.Context
import com.silvereye.app.config.ExecutionBackend
import com.silvereye.app.model.AsrResult
import java.nio.FloatBuffer
import java.nio.IntBuffer
import kotlin.math.min

/**
 * 端侧开源中文语音识别引擎（Paraformer-zh-small INT8 ONNX，78.04 MB）。
 * 100% 复用唯一一份 onnxruntime-android，自动从 ONNX metadata 读取精确 CMVN 参数，
 * 配合 SignalDsp Kaldi 80d FBank + LFR(7,6) 实现离线毫秒级中文口播转写。
 */
class ParaformerAsrEngine(
    private val context: Context,
    private val coreEngine: SilverEyeOrtEngine,
) {
    companion object {
        private const val MODEL_ASSET = "models/asr/paraformer_zh_small_int8.onnx"
        private const val TOKENS_ASSET = "models/asr/tokens.txt"
        private val SPECIAL_TOKENS = setOf("<blank>", "<unk>", "<s>", "</s>", "<pad>")
    }

    private var session: OrtSession? = null
    private var tokens: List<String> = emptyList()
    private var negMean: FloatArray = FloatArray(0)
    private var invStddev: FloatArray = FloatArray(0)
    private var lfrM: Int = 7
    private var lfrN: Int = 6
    private var loadedThreads: Int = -1
    private var loadedBackend: ExecutionBackend? = null

    @Synchronized
    fun ensureLoaded(threads: Int, backend: ExecutionBackend) {
        if (session != null && loadedThreads == threads && loadedBackend == backend) return
        close()
        if (tokens.isEmpty()) {
            tokens = context.assets.open(TOKENS_ASSET).bufferedReader(Charsets.UTF_8)
                .readLines()
                .filter { it.isNotBlank() }
                .map { it.trim().split(Regex("\\s+"))[0] }
        }
        val opts = coreEngine.buildSessionOptions(threads, backend, preferXnnpack = false)
        val sess = coreEngine.env.createSession(coreEngine.copyAssetToFile(MODEL_ASSET).absolutePath, opts)
        opts.close()

        val meta = sess.metadata.customMetadata
        lfrM = meta["lfr_window_size"]?.toIntOrNull() ?: 7
        lfrN = meta["lfr_window_shift"]?.toIntOrNull() ?: 6
        negMean = meta["neg_mean"]?.split(",")?.mapNotNull { it.trim().toFloatOrNull() }?.toFloatArray() ?: FloatArray(0)
        invStddev = meta["inv_stddev"]?.split(",")?.mapNotNull { it.trim().toFloatOrNull() }?.toFloatArray() ?: FloatArray(0)

        session = sess
        loadedThreads = threads
        loadedBackend = backend
    }

    /**
     * 对已过 VAD 裁剪的 16kHz 单声道人声 PCM 执行离线中文口播转写（自动截断至 maxSeconds 控制端侧耗时）。
     */
    fun transcribe(pcm16k: FloatArray, maxSeconds: Float = 5.0f): AsrResult {
        val t0 = System.currentTimeMillis()
        val sess = session ?: return AsrResult(false, "", 0f, 0, "ASR 引擎未初始化")
        val maxSamples = (maxSeconds * SignalDsp.TARGET_SR).toInt().coerceAtLeast(SignalDsp.TARGET_SR)
        val clipped = if (pcm16k.size > maxSamples) pcm16k.copyOf(maxSamples) else pcm16k
        val durSec = clipped.size.toFloat() / SignalDsp.TARGET_SR
        if (durSec < 0.6f) {
            return AsrResult(false, "", durSec, System.currentTimeMillis() - t0, "人声不足 0.6s，跳过 ASR 转写")
        }

        val (lfrFlat, tLfr) = SignalDsp.extractParaformerLfrFeatures(clipped, negMean, invStddev, lfrM, lfrN)
        if (tLfr <= 0) {
            return AsrResult(false, "", durSec, System.currentTimeMillis() - t0, "声学帧数不足")
        }

        val featDim = (SignalDsp.N_MELS * lfrM).toLong()
        val speechTensor = OnnxTensor.createTensor(coreEngine.env, FloatBuffer.wrap(lfrFlat), longArrayOf(1L, tLfr.toLong(), featDim))
        val lenTensor = OnnxTensor.createTensor(coreEngine.env, IntBuffer.wrap(intArrayOf(tLfr)), longArrayOf(1L))

        val transcript = speechTensor.use { tSpeech ->
            lenTensor.use { tLen ->
                sess.run(mapOf("speech" to tSpeech, "speech_lengths" to tLen)).use { res ->
                    @Suppress("UNCHECKED_CAST")
                    val logits = (res[0].value as Array<Array<FloatArray>>)[0]
                    val tokenNumArr = res[1].value as IntArray
                    val nTok = min(logits.size, tokenNumArr.firstOrNull() ?: logits.size)
                    decodeTokens(logits, nTok)
                }
            }
        }

        return AsrResult(
            ran = true,
            transcript = transcript,
            audioDurSec = durSec,
            elapsedMs = System.currentTimeMillis() - t0,
        )
    }

    private fun decodeTokens(logits: Array<FloatArray>, nTok: Int): String {
        val sb = StringBuilder()
        for (i in 0 until nTok) {
            val row = logits[i]
            var bestIdx = 0
            var bestVal = row[0]
            for (k in 1 until row.size) {
                if (row[k] > bestVal) {
                    bestVal = row[k]
                    bestIdx = k
                }
            }
            if (bestIdx in tokens.indices) {
                val tok = tokens[bestIdx]
                if (tok !in SPECIAL_TOKENS) {
                    if (tok.endsWith("@@")) {
                        sb.append(tok.dropLast(2))
                    } else {
                        sb.append(tok)
                    }
                }
            }
        }
        return sb.toString().trim()
    }

    @Synchronized
    fun close() {
        runCatching { session?.close() }
        session = null
    }
}
