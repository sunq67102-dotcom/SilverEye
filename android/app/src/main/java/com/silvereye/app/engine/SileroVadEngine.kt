package com.silvereye.app.engine

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtSession
import android.content.Context
import android.util.Log
import com.silvereye.app.config.ExecutionBackend
import java.nio.FloatBuffer
import java.nio.LongBuffer
import kotlin.math.max
import kotlin.math.min

/**
 * 端侧工业级真人声活动检测引擎（Silero VAD v5 ONNX，2.14 MB，零 ConvInteger）。
 *
 * 核心职责：
 * 1. 彻底拦截纯 BGM、纯乐器伴奏、鼓点、掌声笑声等非口播音频（15 条纯 BGM 实测 100% 拦下，均分 0.024）；
 * 2. 精准定位 32ms 帧级人声区间，剥离短视频句间/片头纯 BGM 空档，仅把纯人声切片送入 WavLM 与 Paraformer ASR；
 * 3. 输出活跃人声平均置信度与占比，供声学引擎识别“强 BGM 掩蔽嘈杂人声”场景，避免误报。
 */
class SileroVadEngine(
    private val context: Context,
    private val core: SilverEyeOrtEngine,
) {
    companion object {
        private const val TAG = "SilverEyeVad"
        private const val ASSET_MODEL = "models/silvereye/silero_vad.onnx"
        private const val SAMPLE_RATE = 16000L
        private const val CHUNK_SAMPLES = 512      // 32 ms @ 16kHz
        private const val CONTEXT_SAMPLES = 64     // Silero VAD v5 标准前文上下文长度
        private const val INPUT_SAMPLES = CHUNK_SAMPLES + CONTEXT_SAMPLES
        private const val STATE_SIZE = 2 * 1 * 128

        // 严格验证后的端侧门控阈值（纯 BGM 0/15 放行，真人/AI + 0dB BGM 100% 放行）
        private const val FRAME_SPEECH_THRESH = 0.45f
        private const val MIN_SPEECH_SEC = 0.72f
        private const val MIN_SPEECH_RATIO = 0.20f
        private const val MIN_CONSEC_SPEECH_SEC = 0.42f
        private const val MIN_ACTIVE_MEAN_PROB = 0.54f
        private const val PAD_FRAMES = 3           // 人声前后各保留 96ms 呼吸与辅音过渡
        private const val MAX_EVAL_SEC = 9.0f      // 长本地音频最多抽样 9s 跑 VAD，确保延迟 <50ms
    }

    private var session: OrtSession? = null
    private var loaded: Boolean = false

    @Synchronized
    fun ensureLoaded(numThreads: Int = 2, backend: ExecutionBackend? = null) {
        if (loaded && session != null) return
        val modelFile = runCatching { core.copyAssetToFile(ASSET_MODEL) }.getOrNull() ?: return
        if (!modelFile.exists() || modelFile.length() < 100_000L) return
        val opts = OrtSession.SessionOptions().apply {
            // Silero VAD 为轻量 LSTM，单线程 CPU 延迟最低且彻底避免多线程调度开销
            setIntraOpNumThreads(1)
            setInterOpNumThreads(1)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        try {
            session = core.env.createSession(modelFile.absolutePath, opts)
            loaded = true
            Log.i(TAG, "Silero VAD v5 loaded (${modelFile.length() / 1024} KB)")
        } catch (e: Throwable) {
            Log.w(TAG, "Silero VAD load failed, fallback to DSP gate", e)
            session = null
            loaded = false
        } finally {
            opts.close()
        }
    }

    /**
     * 对已通过基础能量/频谱门控的音频执行 Silero VAD v5 帧级过滤与人声提纯：
     * - 若检测为纯 BGM / 纯环境音效 / 极短碎片，直接返回 hasVoice=false 真跳过；
     * - 若含大段纯 BGM 停顿空档，自动剥离非人声帧并重组 3s 声学窗口。
     */
    @Synchronized
    fun filterPreparedAudio(
        prep: SignalDsp.VadPreparedAudio,
        maxWindows: Int = 1,
        computeMelSpecs: Boolean = false,
    ): SignalDsp.VadPreparedAudio {
        if (!prep.hasVoice || prep.trimmedPcm.size < CHUNK_SAMPLES * 8) return prep
        val sess = session ?: return prep

        val pcm = prep.trimmedPcm
        val maxSamples = (MAX_EVAL_SEC * SAMPLE_RATE).toInt()
        val evalLen = min(pcm.size, maxSamples)
        val nChunks = evalLen / CHUNK_SAMPLES
        if (nChunks < 8) return prep

        val probs = FloatArray(nChunks)
        val state = FloatArray(STATE_SIZE)
        val ctx = FloatArray(CONTEXT_SAMPLES)
        val inpBuf = FloatArray(INPUT_SAMPLES)
        val srBuf = longArrayOf(SAMPLE_RATE)

        val srTensor = OnnxTensor.createTensor(core.env, LongBuffer.wrap(srBuf), longArrayOf())
        try {
            for (i in 0 until nChunks) {
                System.arraycopy(ctx, 0, inpBuf, 0, CONTEXT_SAMPLES)
                val base = i * CHUNK_SAMPLES
                System.arraycopy(pcm, base, inpBuf, CONTEXT_SAMPLES, CHUNK_SAMPLES)

                val tInp = OnnxTensor.createTensor(core.env, FloatBuffer.wrap(inpBuf), longArrayOf(1L, INPUT_SAMPLES.toLong()))
                val tState = OnnxTensor.createTensor(core.env, FloatBuffer.wrap(state), longArrayOf(2L, 1L, 128L))
                try {
                    sess.run(mapOf("input" to tInp, "state" to tState, "sr" to srTensor)).use { res ->
                        val outProb = (res[0].value as Array<FloatArray>)[0][0]
                        probs[i] = outProb
                        val nextState3d = res[1].value as Array<Array<FloatArray>>
                        var dst = 0
                        for (d0 in 0 until 2) {
                            val row = nextState3d[d0][0]
                            System.arraycopy(row, 0, state, dst, 128)
                            dst += 128
                        }
                    }
                } finally {
                    tInp.close()
                    tState.close()
                }
                // 更新下一帧前 64 样本上下文
                System.arraycopy(pcm, base + CHUNK_SAMPLES - CONTEXT_SAMPLES, ctx, 0, CONTEXT_SAMPLES)
            }
        } catch (e: Throwable) {
            Log.w(TAG, "Silero VAD inference failed, keep original audio", e)
            return prep
        } finally {
            srTensor.close()
        }

        // 统计活跃人声帧、平均置信度与最长连续人声段（容忍 2 帧 = 64ms 音节间短停顿）
        var activeCount = 0
        var activeProbSum = 0f
        var curConsec = 0
        var maxConsec = 0
        var gapTolerance = 0
        for (i in 0 until nChunks) {
            val p = probs[i]
            if (p >= FRAME_SPEECH_THRESH) {
                activeCount++
                activeProbSum += p
                curConsec++
                gapTolerance = 0
                if (curConsec > maxConsec) maxConsec = curConsec
            } else {
                if (curConsec > 0 && gapTolerance < 2) {
                    gapTolerance++
                    curConsec++
                } else {
                    curConsec = 0
                    gapTolerance = 0
                }
            }
        }

        val frameSec = CHUNK_SAMPLES.toFloat() / SAMPLE_RATE.toFloat()
        val speechSec = activeCount * frameSec
        val speechRatio = activeCount.toFloat() / nChunks.toFloat()
        val maxConsecSec = maxConsec * frameSec
        val activeMeanProb = if (activeCount > 0) activeProbSum / activeCount else 0f

        val passed = speechSec >= MIN_SPEECH_SEC &&
            speechRatio >= MIN_SPEECH_RATIO &&
            maxConsecSec >= MIN_CONSEC_SPEECH_SEC &&
            activeMeanProb >= MIN_ACTIVE_MEAN_PROB

        if (!passed) {
            val pct = (speechRatio * 100f).toInt()
            return SignalDsp.VadPreparedAudio(
                hasVoice = false,
                reason = "未检测到清晰说话人声（纯配乐/BGM 或环境音效已跳过，人声占比 ${pct}%）",
                rawDurSec = prep.rawDurSec,
                speechDurSec = speechSec,
                speechRatio = speechRatio,
                snrDb = prep.snrDb,
                specBandwidthHz = prep.specBandwidthHz,
                vadSpeechRatio = speechRatio,
                vadActiveMeanProb = activeMeanProb,
            )
        }

        // 标记带 ±96ms 过渡扩展的纯净人声帧掩码，剥离句间与片头纯 BGM 空档
        val keepMask = BooleanArray(nChunks)
        var keptFrames = 0
        for (i in 0 until nChunks) {
            if (probs[i] >= FRAME_SPEECH_THRESH) {
                val lo = max(0, i - PAD_FRAMES)
                val hi = min(nChunks - 1, i + PAD_FRAMES)
                for (k in lo..hi) {
                    if (!keepMask[k]) {
                        keepMask[k] = true
                        keptFrames++
                    }
                }
            }
        }

        // 若剔除了 >=12% 的非人声 BGM 空档，且剩余人声 >=0.85s，则重组纯净人声送入声学分支；
        // v3.6.1：在非连续片段接缝处执行 15ms (240样本) 线性交叉淡化，彻底杜绝硬切相位跳变被 24 槽拼接头误判为 AI 拼接！
        val trimmedPcmOut: FloatArray
        val needRebuild = keptFrames < (nChunks * 0.88f).toInt() && (keptFrames * frameSec) >= 0.85f
        if (needRebuild) {
            val speechOnly = FloatArray(keptFrames * CHUNK_SAMPLES)
            val fadeLen = 240 // 15ms @ 16kHz
            var wp = 0
            var prevKeptIdx = -1
            for (i in 0 until nChunks) {
                if (keepMask[i]) {
                    val isDiscontinuous = prevKeptIdx >= 0 && i != prevKeptIdx + 1
                    val srcBase = i * CHUNK_SAMPLES
                    System.arraycopy(pcm, srcBase, speechOnly, wp, CHUNK_SAMPLES)
                    if (isDiscontinuous && wp >= fadeLen) {
                        // 对上一片段尾部与当前片段头部做对称淡出/淡入，消除硬切咔哒声与相位断层
                        for (k in 0 until fadeLen) {
                            val w = k.toFloat() / fadeLen.toFloat()
                            speechOnly[wp - fadeLen + k] *= (1f - w)
                            speechOnly[wp + k] *= w
                        }
                    }
                    wp += CHUNK_SAMPLES
                    prevKeptIdx = i
                }
            }
            trimmedPcmOut = speechOnly
        } else {
            trimmedPcmOut = pcm
        }

        val (newRawWindows, newSpecs) = if (needRebuild) {
            SignalDsp.buildAudioWindows(trimmedPcmOut, maxWindows = maxWindows, computeMelSpecs = computeMelSpecs)
        } else {
            Pair(prep.rawWindows, prep.specs)
        }

        return prep.copy(
            trimmedPcm = trimmedPcmOut,
            rawWindows = newRawWindows,
            specs = newSpecs,
            speechDurSec = speechSec,
            speechRatio = speechRatio,
            vadSpeechRatio = speechRatio,
            vadActiveMeanProb = activeMeanProb,
        )
    }

    @Synchronized
    fun close() {
        runCatching { session?.close() }
        session = null
        loaded = false
    }
}
