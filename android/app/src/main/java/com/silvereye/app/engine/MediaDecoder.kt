package com.silvereye.app.engine

import android.content.Context
import android.graphics.Bitmap
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMetadataRetriever
import android.net.Uri
import java.nio.ByteOrder
import kotlin.math.max
import kotlin.math.min

/**
 * Android 零外部库媒体解码器：
 * - 视频抽帧：MediaMetadataRetriever 按时间均匀抽取最多 maxFrames 帧；
 * - 音轨解码：MediaExtractor + MediaCodec 将 MP4/MOV/MKV/MP3/M4A/WAV 直接解码并重采样至 16kHz 单声道 PCM。
 */
object MediaDecoder {

    data class ExtractedFrame(
        val timeSec: Float,
        val bitmap: Bitmap,
    )

    data class DecodedAudio(
        val pcm16k: FloatArray,
        val durationSec: Float,
    )

    fun extractVideoFrames(context: Context, uri: Uri, maxFrames: Int = 6): Pair<List<ExtractedFrame>, Float> {
        val frames = mutableListOf<ExtractedFrame>()
        val retriever = MediaMetadataRetriever()
        var durSec = 0f
        try {
            retriever.setDataSource(context, uri)
            val durMs = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLongOrNull() ?: 0L
            durSec = durMs / 1000f
            val n = max(1, maxFrames)
            if (durMs > 500L) {
                val startUs = (durMs * 1000L * 0.06).toLong()
                val endUs = (durMs * 1000L * 0.94).toLong()
                for (i in 0 until n) {
                    val tUs = if (n == 1) (startUs + endUs) / 2L else startUs + (endUs - startUs) * i / (n - 1)
                    val bmp = retriever.getFrameAtTime(tUs, MediaMetadataRetriever.OPTION_CLOSEST_SYNC)
                    if (bmp != null) {
                        val rgb = if (bmp.config != Bitmap.Config.ARGB_8888) {
                            bmp.copy(Bitmap.Config.ARGB_8888, false).also { bmp.recycle() }
                        } else {
                            bmp
                        }
                        frames.add(ExtractedFrame(tUs / 1_000_000f, rgb))
                    }
                }
            } else {
                retriever.getFrameAtTime(0L)?.let { bmp ->
                    val rgb = if (bmp.config != Bitmap.Config.ARGB_8888) {
                        bmp.copy(Bitmap.Config.ARGB_8888, false).also { bmp.recycle() }
                    } else {
                        bmp
                    }
                    frames.add(ExtractedFrame(0f, rgb))
                }
            }
        } catch (_: Exception) {
        } finally {
            runCatching { retriever.release() }
        }
        return Pair(frames, durSec)
    }

    /**
     * 解码任意音频或视频文件音轨为 16kHz 单声道 Float PCM（最多读取 maxSec 秒，避免超长视频内存暴涨）。
     */
    fun decodeAudioTo16kPcm(context: Context, uri: Uri, maxSec: Float = 25f): DecodedAudio? {
        val extractor = MediaExtractor()
        var codec: MediaCodec? = null
        try {
            extractor.setDataSource(context, uri, null)
            var audioTrack = -1
            var format: MediaFormat? = null
            for (i in 0 until extractor.trackCount) {
                val fmt = extractor.getTrackFormat(i)
                val mime = fmt.getString(MediaFormat.KEY_MIME) ?: ""
                if (mime.startsWith("audio/")) {
                    audioTrack = i
                    format = fmt
                    break
                }
            }
            if (audioTrack < 0 || format == null) return null

            extractor.selectTrack(audioTrack)
            val mime = format.getString(MediaFormat.KEY_MIME) ?: return null
            var sampleRate = format.getInteger(MediaFormat.KEY_SAMPLE_RATE)
            var channelCount = format.getInteger(MediaFormat.KEY_CHANNEL_COUNT)

            codec = MediaCodec.createDecoderByType(mime)
            codec.configure(format, null, null, 0)
            codec.start()

            val maxOutSamples = (maxSec * sampleRate).toInt()
            val monoList = FloatArrayList(min(maxOutSamples, sampleRate * 12))
            val info = MediaCodec.BufferInfo()
            var inputDone = false
            var outputDone = false
            val timeoutUs = 15_000L

            while (!outputDone) {
                if (!inputDone) {
                    val inIdx = codec.dequeueInputBuffer(timeoutUs)
                    if (inIdx >= 0) {
                        val buf = codec.getInputBuffer(inIdx)
                        if (buf != null) {
                            val sz = extractor.readSampleData(buf, 0)
                            if (sz < 0) {
                                codec.queueInputBuffer(inIdx, 0, 0, 0L, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                                inputDone = true
                            } else {
                                codec.queueInputBuffer(inIdx, 0, sz, extractor.sampleTime, 0)
                                extractor.advance()
                            }
                        }
                    }
                }

                val outIdx = codec.dequeueOutputBuffer(info, timeoutUs)
                when {
                    outIdx >= 0 -> {
                        val outBuf = codec.getOutputBuffer(outIdx)
                        if (outBuf != null && info.size > 0) {
                            outBuf.position(info.offset)
                            outBuf.limit(info.offset + info.size)
                            val shortBuf = outBuf.slice().order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
                            val nShorts = shortBuf.remaining()
                            val frames = nShorts / max(1, channelCount)
                            for (f in 0 until frames) {
                                var acc = 0f
                                for (c in 0 until channelCount) {
                                    acc += shortBuf.get().toFloat() / 32768f
                                }
                                monoList.add(acc / max(1, channelCount))
                                if (monoList.size >= maxOutSamples) {
                                    outputDone = true
                                    break
                                }
                            }
                        }
                        codec.releaseOutputBuffer(outIdx, false)
                        if ((info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) {
                            outputDone = true
                        }
                    }
                    outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                        val newFmt = codec.outputFormat
                        if (newFmt.containsKey(MediaFormat.KEY_SAMPLE_RATE)) {
                            sampleRate = newFmt.getInteger(MediaFormat.KEY_SAMPLE_RATE)
                        }
                        if (newFmt.containsKey(MediaFormat.KEY_CHANNEL_COUNT)) {
                            channelCount = newFmt.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
                        }
                    }
                }
            }

            val rawMono = monoList.toFloatArray()
            if (rawMono.isEmpty()) return null
            val pcm16k = SignalDsp.resampleTo16k(rawMono, sampleRate)
            return DecodedAudio(pcm16k = pcm16k, durationSec = pcm16k.size.toFloat() / SignalDsp.TARGET_SR)
        } catch (_: Exception) {
            return null
        } finally {
            runCatching { codec?.stop(); codec?.release() }
            runCatching { extractor.release() }
        }
    }

    private class FloatArrayList(initialCap: Int = 16000) {
        private var data = FloatArray(max(1024, initialCap))
        var size: Int = 0
            private set

        fun add(v: Float) {
            if (size == data.size) {
                data = data.copyOf(data.size * 2)
            }
            data[size++] = v
        }

        fun toFloatArray(): FloatArray = data.copyOf(size)
    }
}
