package com.silvereye.app.engine

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.ln
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * 纯 Kotlin 高性能端侧声学 DSP 信号处理库：
 * 1. SilverEye 声学鉴伪前端：VAD 人声筛查（<0.8s 真跳过）、RMS -20dBFS 归一、5 维质量向量 q_a、
 *    80 维 Slaney Log-Mel + Savitzky-Golay Delta + Delta2（[3, 80, 300]，与 librosa/GpuAudioFeatureExtractor 严格对齐）；
 * 2. Paraformer-zh-small 开源 ASR 前端：Kaldi 80 维 Hamming FBank + LFR(m=7, n=6 -> 560d) + CMVN。
 */
object SignalDsp {
    const val TARGET_SR = 16000
    const val N_FFT = 512
    const val HOP_LEN = 160
    const val WIN_LEN = 400
    const val N_MELS = 80
    const val AUDIO_FRAMES = 300

    // Savitzky-Golay 9 点一阶/二阶差分核（与 scipy.signal.savgol_coeffs(9, 2, deriv=1/2) 对齐）
    private val D1_KERNEL = floatArrayOf(-4f / 60f, -3f / 60f, -2f / 60f, -1f / 60f, 0f, 1f / 60f, 2f / 60f, 3f / 60f, 4f / 60f)
    private val D2_KERNEL = floatArrayOf(
        28f / 462f, 7f / 462f, -8f / 462f, -17f / 462f, -20f / 462f, -17f / 462f, -8f / 462f, 7f / 462f, 28f / 462f
    )

    private val hannWindow: FloatArray by lazy {
        FloatArray(WIN_LEN) { i -> (0.5 - 0.5 * cos(2.0 * PI * i / WIN_LEN)).toFloat() }
    }

    private val hammingWindow: FloatArray by lazy {
        FloatArray(WIN_LEN) { i -> (0.54 - 0.46 * cos(2.0 * PI * i / (WIN_LEN - 1))).toFloat() }
    }

    // 与 librosa.filters.mel(sr=16000, n_fft=512, n_mels=80, fmin=20, fmax=7600, norm='slaney') 对齐
    private val librosaMelFb: Array<FloatArray> by lazy {
        buildMelFilterbank(sr = TARGET_SR, nFft = N_FFT, nMels = N_MELS, fMin = 20.0, fMax = 7600.0, slaneyNorm = true, htk = false)
    }

    // Kaldi / Paraformer 80 维 FBank 滤波器组（HTK mel, 无 Slaney 面积归一，fmin=20, fmax=8000）
    private val kaldiMelFb: Array<FloatArray> by lazy {
        buildMelFilterbank(sr = TARGET_SR, nFft = N_FFT, nMels = N_MELS, fMin = 20.0, fMax = 8000.0, slaneyNorm = false, htk = true)
    }

    private fun hzToMel(hz: Double, htk: Boolean): Double {
        if (htk) return 2595.0 * log10(1.0 + hz / 700.0)
        val fMin = 0.0
        val fSp = 200.0 / 3.0
        val minLogHz = 1000.0
        val minLogMel = (minLogHz - fMin) / fSp
        val logStep = ln(6.4) / 27.0
        return if (hz >= minLogHz) minLogMel + ln(hz / minLogHz) / logStep else (hz - fMin) / fSp
    }

    private fun melToHz(mel: Double, htk: Boolean): Double {
        if (htk) return 700.0 * (10.0.pow(mel / 2595.0) - 1.0)
        val fMin = 0.0
        val fSp = 200.0 / 3.0
        val minLogHz = 1000.0
        val minLogMel = (minLogHz - fMin) / fSp
        val logStep = ln(6.4) / 27.0
        return if (mel >= minLogMel) minLogHz * kotlin.math.exp(logStep * (mel - minLogMel)) else fMin + fSp * mel
    }

    private fun buildMelFilterbank(
        sr: Int,
        nFft: Int,
        nMels: Int,
        fMin: Double,
        fMax: Double,
        slaneyNorm: Boolean,
        htk: Boolean,
    ): Array<FloatArray> {
        val nFreqs = nFft / 2 + 1
        val fftFreqs = DoubleArray(nFreqs) { it.toDouble() * sr / nFft }
        val minMel = hzToMel(fMin, htk)
        val maxMel = hzToMel(fMax, htk)
        val melPts = DoubleArray(nMels + 2) { i -> minMel + (maxMel - minMel) * i / (nMels + 1) }
        val hzPts = DoubleArray(nMels + 2) { melToHz(melPts[it], htk) }

        return Array(nMels) { m ->
            val fLeft = hzPts[m]
            val fCenter = hzPts[m + 1]
            val fRight = hzPts[m + 2]
            val enorm = if (slaneyNorm) 2.0 / (fRight - fLeft) else 1.0
            FloatArray(nFreqs) { k ->
                val f = fftFreqs[k]
                val w = when {
                    f >= fLeft && f <= fCenter -> (f - fLeft) / max(1e-9, fCenter - fLeft)
                    f > fCenter && f <= fRight -> (fRight - f) / max(1e-9, fRight - fCenter)
                    else -> 0.0
                }
                (w * enorm).toFloat()
            }
        }
    }

    /** 原地 Radix-2 FFT（长度须为 2 的幂，如 512）。 */
    fun fftRadix2(re: FloatArray, im: FloatArray) {
        val n = re.size
        var j = 0
        for (i in 1 until n) {
            var bit = n shr 1
            while (j and bit != 0) {
                j = j xor bit
                bit = bit shr 1
            }
            j = j xor bit
            if (i < j) {
                val tr = re[i]; re[i] = re[j]; re[j] = tr
                val ti = im[i]; im[i] = im[j]; im[j] = ti
            }
        }
        var len = 2
        while (len <= n) {
            val ang = -2.0 * PI / len
            val wlenRe = cos(ang).toFloat()
            val wlenIm = sin(ang).toFloat()
            var i = 0
            while (i < n) {
                var wRe = 1.0f
                var wIm = 0.0f
                val half = len shr 1
                for (k in 0 until half) {
                    val uRe = re[i + k]
                    val uIm = im[i + k]
                    val vRe = re[i + k + half] * wRe - im[i + k + half] * wIm
                    val vIm = re[i + k + half] * wIm + im[i + k + half] * wRe
                    re[i + k] = uRe + vRe
                    im[i + k] = uIm + vIm
                    re[i + k + half] = uRe - vRe
                    im[i + k + half] = uIm - vIm
                    val nxtRe = wRe * wlenRe - wIm * wlenIm
                    wIm = wRe * wlenIm + wIm * wlenRe
                    wRe = nxtRe
                }
                i += len
            }
            len = len shl 1
        }
    }

    /** 线性插值重采样至 16kHz 单声道。 */
    fun resampleTo16k(pcm: FloatArray, srcSr: Int): FloatArray {
        if (srcSr == TARGET_SR || pcm.isEmpty()) return pcm
        val ratio = TARGET_SR.toDouble() / srcSr.toDouble()
        val outLen = max(1, (pcm.size * ratio).toInt())
        val out = FloatArray(outLen)
        val invRatio = 1.0 / ratio
        for (i in 0 until outLen) {
            val pos = i * invRatio
            val idx = pos.toInt()
            val frac = (pos - idx).toFloat()
            val a = pcm[min(idx, pcm.lastIndex)]
            val b = pcm[min(idx + 1, pcm.lastIndex)]
            out[i] = a + (b - a) * frac
        }
        return out
    }

    data class VadPreparedAudio(
        val hasVoice: Boolean,
        val reason: String? = null,
        val trimmedPcm: FloatArray = FloatArray(0),
        val qVec: FloatArray = FloatArray(5),
        val specs: List<FloatArray> = emptyList(), // 每个为 [3 * 80 * 300]
        val rawDurSec: Float = 0f,
        val speechDurSec: Float = 0f,
        val speechRatio: Float = 0f,
        val snrDb: Float = 0f,
        val specBandwidthHz: Float = 0f,
    )

    private fun percentile(arr: FloatArray, p: Float): Float {
        if (arr.isEmpty()) return 0f
        val sorted = arr.sortedArray()
        val pos = ((sorted.size - 1) * (p / 100f)).coerceIn(0f, (sorted.size - 1).toFloat())
        val lo = pos.toInt()
        val hi = min(sorted.lastIndex, lo + 1)
        val frac = pos - lo
        return sorted[lo] + (sorted[hi] - sorted[lo]) * frac
    }

    private fun computeFrameRms(wav: FloatArray, frameLen: Int = WIN_LEN, hopLen: Int = HOP_LEN): FloatArray {
        if (wav.size < frameLen) return FloatArray(0)
        val nFrames = (wav.size - frameLen) / hopLen + 1
        val out = FloatArray(nFrames)
        for (f in 0 until nFrames) {
            val st = f * hopLen
            var s = 0.0
            for (k in 0 until frameLen) {
                val v = wav[st + k].toDouble()
                s += v * v
            }
            out[f] = sqrt(s / frameLen).toFloat()
        }
        return out
    }

    /**
     * 完整复现 Python _extract_audio_windows_and_quality：
     * VAD 去静音 + <0.8s 真跳过 + RMS -20dBFS 归一 + 5 维 q_a + 最多 maxWindows 段 [3, 80, 300]。
     */
    fun prepareAudioForSilverEye(rawPcm16k: FloatArray, maxWindows: Int = 4): VadPreparedAudio {
        val rawDur = rawPcm16k.size.toFloat() / TARGET_SR
        var peakAbs = 0f
        for (v in rawPcm16k) {
            val a = abs(v)
            if (a > peakAbs) peakAbs = a
        }
        if (rawPcm16k.size < (0.8f * TARGET_SR).toInt() || peakAbs < 1e-4f) {
            return VadPreparedAudio(hasVoice = false, reason = "静音或音频过短（<0.8秒），声学分支真跳过", rawDurSec = rawDur)
        }

        val rmsFrames = computeFrameRms(rawPcm16k)
        if (rmsFrames.size < 10) {
            return VadPreparedAudio(hasVoice = false, reason = "无有效音频帧", rawDurSec = rawDur)
        }
        val nFloor = percentile(rmsFrames, 15f) + 1e-7f
        val sLevel = percentile(rmsFrames, 85f) + 1e-7f
        val thresh = max(max(nFloor * 2.3f, sLevel * 0.12f), 1e-4f)

        var firstAct = -1
        var lastAct = -1
        for (i in rmsFrames.indices) {
            if (rmsFrames[i] >= thresh) {
                if (firstAct == -1) firstAct = i
                lastAct = i
            }
        }
        if (firstAct == -1) {
            return VadPreparedAudio(hasVoice = false, reason = "未检测到有效人声能量", rawDurSec = rawDur)
        }

        val stS = max(0, firstAct * HOP_LEN - (0.05f * TARGET_SR).toInt())
        val edS = min(rawPcm16k.size, (lastAct + 1) * HOP_LEN + WIN_LEN + (0.05f * TARGET_SR).toInt())
        val trimmed = rawPcm16k.copyOfRange(stS, edS)

        val rmsT = computeFrameRms(trimmed)
        if (rmsT.isEmpty()) {
            return VadPreparedAudio(hasVoice = false, reason = "人声片段过短", rawDurSec = rawDur)
        }
        val nfT = percentile(rmsT, 15f) + 1e-7f
        val slT = percentile(rmsT, 85f) + 1e-7f
        val snrDb = (20.0 * log10((slT / nfT).toDouble())).toFloat().coerceIn(-5f, 50f)
        val actThT = max(max(nfT * 2.2f, slT * 0.12f), 1e-4f)
        var actCount = 0
        for (v in rmsT) if (v >= actThT) actCount++
        val speechRatio = actCount.toFloat() / rmsT.size
        val durSec = trimmed.size.toFloat() / TARGET_SR
        val speechDurSec = durSec * speechRatio

        if (speechDurSec < 0.8f) {
            return VadPreparedAudio(
                hasVoice = false,
                reason = "有效人声仅 ${"%.2f".format(speechDurSec)}s（<0.8s），声学与 ASR 真跳过",
                rawDurSec = rawDur,
                speechDurSec = speechDurSec,
            )
        }

        // RMS 响度归一至 -20 dBFS (0.1)
        var sqSum = 0.0
        for (v in trimmed) sqSum += v.toDouble() * v.toDouble()
        val curRms = sqrt(sqSum / trimmed.size).toFloat() + 1e-8f
        val gain = 0.1f / curRms
        var maxV = 0f
        for (i in trimmed.indices) {
            trimmed[i] *= gain
            val a = abs(trimmed[i])
            if (a > maxV) maxV = a
        }
        if (maxV > 0.98f) {
            val sc = 0.98f / maxV
            for (i in trimmed.indices) trimmed[i] *= sc
        }

        // 估算谱带宽与过零率（前 8 秒，轻量快速）
        val statLen = min(trimmed.size, TARGET_SR * 8)
        var zc = 0
        for (i in 1 until statLen) {
            if ((trimmed[i] >= 0f && trimmed[i - 1] < 0f) || (trimmed[i] < 0f && trimmed[i - 1] >= 0f)) zc++
        }
        val zcr = zc.toFloat() / max(1, statLen)
        val specBw = estimateSpectralBandwidth(trimmed, statLen)

        val qVec = floatArrayOf(
            (min(6f, max(0f, speechDurSec)) / 6f).coerceIn(0f, 2f),
            speechRatio.coerceIn(0f, 2f),
            ((snrDb + 5f) / 55f).coerceIn(0f, 2f),
            (min(8000f, max(0f, specBw)) / 8000f).coerceIn(0f, 2f),
            (min(0.5f, max(0f, zcr)) / 0.5f).coerceIn(0f, 2f),
        )

        // 均匀切出最多 maxWindows 个 3 秒片段提取 [3, 80, 300]
        val winSamples = 3 * TARGET_SR
        val chunks = mutableListOf<FloatArray>()
        if (trimmed.size <= winSamples) {
            val padded = FloatArray(winSamples) { trimmed[it % trimmed.size] }
            chunks.add(padded)
        } else {
            val nWin = min(maxWindows, max(1, ceil(trimmed.size.toDouble() / winSamples).toInt()))
            for (wIdx in 0 until nWin) {
                val st = if (nWin == 1) 0 else ((trimmed.size - winSamples).toLong() * wIdx / (nWin - 1)).toInt()
                chunks.add(trimmed.copyOfRange(st, st + winSamples))
            }
        }

        val specs = chunks.map { extractLogMelDelta3Ch(it) }
        return VadPreparedAudio(
            hasVoice = true,
            trimmedPcm = trimmed,
            qVec = qVec,
            specs = specs,
            rawDurSec = rawDur,
            speechDurSec = speechDurSec,
            speechRatio = speechRatio,
            snrDb = snrDb,
            specBandwidthHz = specBw,
        )
    }

    private fun estimateSpectralBandwidth(wav: FloatArray, len: Int): Float {
        val hop = 512
        val nFrames = max(1, (len - N_FFT) / hop)
        val re = FloatArray(N_FFT)
        val im = FloatArray(N_FFT)
        val nBins = N_FFT / 2 + 1
        var bwAcc = 0.0
        var validFrames = 0
        val step = max(1, nFrames / 40) // 采样最多 40 帧即可高精度估计
        var f = 0
        while (f < nFrames) {
            val st = f * hop
            for (i in 0 until N_FFT) {
                val w = 0.5f - 0.5f * cos(2.0 * PI * i / N_FFT).toFloat()
                re[i] = wav[st + i] * w
                im[i] = 0f
            }
            fftRadix2(re, im)
            var magSum = 0.0
            var centNum = 0.0
            val mags = DoubleArray(nBins)
            for (k in 0 until nBins) {
                val m = sqrt((re[k] * re[k] + im[k] * im[k]).toDouble())
                mags[k] = m
                val freq = k.toDouble() * TARGET_SR / N_FFT
                magSum += m
                centNum += m * freq
            }
            if (magSum > 1e-8) {
                val cent = centNum / magSum
                var varSum = 0.0
                for (k in 0 until nBins) {
                    val df = k.toDouble() * TARGET_SR / N_FFT - cent
                    varSum += mags[k] * df * df
                }
                bwAcc += sqrt(varSum / magSum)
                validFrames++
            }
            f += step
        }
        return if (validFrames > 0) (bwAcc / validFrames).toFloat() else 2000f
    }

    /**
     * 提取 SilverEye Audio 分支 3 通道特征 [3, 80, 300]（Log-Mel + Delta + Delta2）。
     * 与 PyTorch GpuAudioFeatureExtractor / librosa 数学对齐。
     */
    fun extractLogMelDelta3Ch(wav3s: FloatArray): FloatArray {
        val nFreqs = N_FFT / 2 + 1
        val pad = N_FFT / 2
        val tFrames = wav3s.size / HOP_LEN + 1
        val logMel = Array(N_MELS) { FloatArray(tFrames) }
        val re = FloatArray(N_FFT)
        val im = FloatArray(N_FFT)
        val power = FloatArray(nFreqs)
        val winOffset = (N_FFT - WIN_LEN) / 2
        var maxMel = 1e-10f

        for (t in 0 until tFrames) {
            val center = t * HOP_LEN
            val start = center - pad
            re.fill(0f)
            im.fill(0f)
            for (k in 0 until WIN_LEN) {
                val idx = start + winOffset + k
                val sample = if (idx in wav3s.indices) wav3s[idx] else 0f
                re[winOffset + k] = sample * hannWindow[k]
            }
            fftRadix2(re, im)
            for (k in 0 until nFreqs) {
                power[k] = re[k] * re[k] + im[k] * im[k]
            }
            for (m in 0 until N_MELS) {
                val fb = librosaMelFb[m]
                var acc = 0f
                for (k in 0 until nFreqs) acc += fb[k] * power[k]
                val v = acc + 1e-9f
                logMel[m][t] = v
                if (v > maxMel) maxMel = v
            }
        }

        // power_to_db(ref=max, top_db=80.0) + 逐样本标准化
        val logRef = log10(maxMel.toDouble())
        var sum = 0.0
        val total = (N_MELS * tFrames).toDouble()
        for (m in 0 until N_MELS) {
            for (t in 0 until tFrames) {
                val db = (10.0 * (log10(max(1e-10, logMel[m][t].toDouble())) - logRef)).toFloat().coerceAtLeast(-80f)
                logMel[m][t] = db
                sum += db
            }
        }
        val mean = (sum / total).toFloat()
        var sqSum = 0.0
        for (m in 0 until N_MELS) {
            for (t in 0 until tFrames) {
                val d = logMel[m][t] - mean
                sqSum += d * d
            }
        }
        val std = sqrt(sqSum / total).toFloat() + 1e-6f
        for (m in 0 until N_MELS) {
            for (t in 0 until tFrames) {
                logMel[m][t] = (logMel[m][t] - mean) / std
            }
        }

        // 9 点 Savitzky-Golay 一阶/二阶差分 + 裁剪/补齐至 AUDIO_FRAMES=300
        val plane = N_MELS * AUDIO_FRAMES
        val out = FloatArray(3 * plane)
        for (m in 0 until N_MELS) {
            val src = logMel[m]
            val rowOff = m * AUDIO_FRAMES
            for (t in 0 until AUDIO_FRAMES) {
                val tc = min(t, tFrames - 1)
                var d1 = 0f
                var d2 = 0f
                for (k in -4..4) {
                    val idx = (tc + k).coerceIn(0, tFrames - 1)
                    val v = src[idx]
                    d1 += v * D1_KERNEL[k + 4]
                    d2 += v * D2_KERNEL[k + 4]
                }
                out[rowOff + t] = src[tc]
                out[plane + rowOff + t] = d1
                out[2 * plane + rowOff + t] = d2
            }
        }
        return out
    }

    /**
     * 为 Paraformer-zh-small INT8 提取 Kaldi 80 维 FBank + LFR(m=7, n=6 -> 560d) + CMVN。
     * 返回 Pair(flattened [T_lfr * 560], T_lfr)。
     */
    fun extractParaformerLfrFeatures(
        pcm16k: FloatArray,
        negMean: FloatArray,
        invStddev: FloatArray,
        lfrM: Int = 7,
        lfrN: Int = 6,
    ): Pair<FloatArray, Int> {
        if (pcm16k.size < WIN_LEN) return Pair(FloatArray(0), 0)
        // Kaldi FBank 输入通常按 16-bit PCM 幅值刻度（* 32768.0）
        val nFrames = (pcm16k.size - WIN_LEN) / HOP_LEN + 1
        val nFreqs = N_FFT / 2 + 1
        val fbank = Array(nFrames) { FloatArray(N_MELS) }
        val re = FloatArray(N_FFT)
        val im = FloatArray(N_FFT)
        val power = FloatArray(nFreqs)

        for (t in 0 until nFrames) {
            val st = t * HOP_LEN
            // 去直流 + 预加重 0.97 + Hamming 窗
            var dc = 0f
            for (k in 0 until WIN_LEN) dc += pcm16k[st + k]
            dc /= WIN_LEN

            re.fill(0f)
            im.fill(0f)
            var prev = (pcm16k[st] - dc) * 32768f
            re[0] = (prev - 0.97f * prev) * hammingWindow[0]
            for (k in 1 until WIN_LEN) {
                val cur = (pcm16k[st + k] - dc) * 32768f
                re[k] = (cur - 0.97f * prev) * hammingWindow[k]
                prev = cur
            }
            fftRadix2(re, im)
            for (k in 0 until nFreqs) {
                power[k] = re[k] * re[k] + im[k] * im[k]
            }
            val row = fbank[t]
            for (m in 0 until N_MELS) {
                val fb = kaldiMelFb[m]
                var acc = 0f
                for (k in 0 until nFreqs) acc += fb[k] * power[k]
                row[m] = ln(max(1.1920929e-7f, acc))
            }
        }

        // LFR (Low Frame Rate): 左侧重复首帧 (m-1)/2 次，步长 n=6，每步拼 m=7 帧 -> 560 维
        val leftPad = (lfrM - 1) / 2
        val totalFrames = nFrames + leftPad
        val tLfr = ceil(nFrames.toDouble() / lfrN).toInt()
        val featDim = N_MELS * lfrM // 560
        val out = FloatArray(tLfr * featDim)

        for (i in 0 until tLfr) {
            val baseOut = i * featDim
            val startIdx = i * lfrN
            for (j in 0 until lfrM) {
                val paddedIdx = startIdx + j
                val srcIdx = (paddedIdx - leftPad).coerceIn(0, nFrames - 1)
                val srcRow = fbank[srcIdx]
                val dstOff = baseOut + j * N_MELS
                for (m in 0 until N_MELS) {
                    val d = j * N_MELS + m
                    val rawVal = srcRow[m]
                    out[dstOff + m] = if (d < negMean.size && d < invStddev.size) {
                        (rawVal + negMean[d]) * invStddev[d]
                    } else {
                        rawVal
                    }
                }
            }
        }
        return Pair(out, tLfr)
    }
}
