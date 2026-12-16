package com.silvereye.app.engine

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.Color
import android.os.Build
import android.util.Log
import com.silvereye.app.SilverEyeApplication
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import java.io.File
import java.nio.FloatBuffer
import java.nio.IntBuffer
import java.nio.LongBuffer
import kotlin.math.sin
import kotlin.system.measureNanoTime

/**
 * 端侧真机分阶段毫秒微基准测试工具（通过 ADB 广播或开发者模式触发）：
 * 精准测量每个子模型与预处理在当前芯片（如骁龙 8 Elite / SM8975）不同执行后端（CPU / XNNPACK / NNAPI / QNN）
 * 与不同量化版本下的真实毫秒耗时，彻底杜绝拍脑袋调优。
 */
object DeviceBenchmarkRunner {
    private const val TAG = "SilverEyeBench"

    fun runFullBenchmark(context: Context): String {
        val sb = StringBuilder()
        fun log(msg: String) {
            Log.i(TAG, msg)
            sb.appendLine(msg)
        }

        val app = context.applicationContext as SilverEyeApplication
        val env = app.coordinator.ortEngine.env
        val core = app.coordinator.ortEngine
        val soc = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) Build.SOC_MODEL else Build.HARDWARE
        log("=== SilverEye SM8975/Device Micro-Benchmark ===")
        log("Device=${Build.MODEL}, SoC=$soc, Cores=${Runtime.getRuntime().availableProcessors()}")

        // 1. 构造真实尺寸的测试图像 (540x1200) 和测试音频 (3.0s 16kHz 语音谐波)
        val testBmp = Bitmap.createBitmap(540, 1200, Bitmap.Config.ARGB_8888).apply {
            val px = IntArray(540 * 1200)
            for (y in 0 until 1200) {
                for (x in 0 until 540) {
                    val v = ((x * 3 + y * 5) and 0xFF)
                    px[y * 540 + x] = Color.rgb(v, (v * 2) and 0xFF, (255 - v))
                }
            }
            setPixels(px, 0, 540, 0, 0, 540, 1200)
        }
        val pcm3s = FloatArray(16000 * 3) { i ->
            (0.25 * sin(2.0 * Math.PI * 220.0 * i / 16000.0) +
                0.15 * sin(2.0 * Math.PI * 880.0 * i / 16000.0)).toFloat()
        }

        // 2. 纯 Kotlin 预处理基准（优化后）
        VisionQuality.prepareVisionInput(testBmp, 224) // warmup
        val tPrepVis = avgMs(6) { VisionQuality.prepareVisionInput(testBmp, 224) }
        val tSig = avgMs(6) { VisionQuality.computeFrameSignature(testBmp) }
        val tAudioDsp = avgMs(5) {
            SignalDsp.prepareAudioForSilverEye(pcm3s, maxWindows = 1, computeMelSpecs = !core.isAudioWaveformV3)
        }
        val tLfr = avgMs(5) { SignalDsp.extractParaformerLfrFeatures(pcm3s, FloatArray(560), FloatArray(560) { 1f }) }
        log("PREPROC_OPT: VisionPrepare(q_v+CHW)=${fmt(tPrepVis)}ms | frameSig=${fmt(tSig)}ms | AudioDSP(3s)=${fmt(tAudioDsp)}ms | ParaformerFBank(3s)=${fmt(tLfr)}ms")

        // 2.5 端到端快通道全链路真实闭环测试（经由真实 FullPipelineCoordinator.analyzeLiveSnapshot）
        kotlinx.coroutines.runBlocking {
            app.coordinator.warmupModels()
            // warmup 2 frames
            repeat(2) {
                app.coordinator.analyzeLiveSnapshot(testBmp, pcm3s, "测试直播间标题", "bench")
            }
            var sumTotal = 0.0
            var sumV = 0.0
            var sumA = 0.0
            var sumTF = 0.0
            val runs = 8
            repeat(runs) {
                val r = app.coordinator.analyzeLiveSnapshot(testBmp, pcm3s, "测试直播间标题", "bench")
                sumTotal += r.telemetry.totalMs
                sumV += r.telemetry.visionMs
                sumA += r.telemetry.audioMs
                sumTF += (r.telemetry.textMs + r.telemetry.fusionMs)
            }
            // 再单独测一次完整 OCR + 完整 ASR（慢通道独立实测）
            val tOcrFull = avgMs(3) { app.coordinator.ocrEngine.recognizeBitmap(testBmp, maxBoxes = 4) }
            val tAsrFull = avgMs(3) { app.coordinator.asrEngine.transcribe(pcm3s, maxSeconds = 3.0f) }
            log("E2E_FAST_PATH (avg $runs): total=${fmt(sumTotal / runs)}ms [V=${fmt(sumV / runs)}ms, A=${fmt(sumA / runs)}ms, T+F=${fmt(sumTF / runs)}ms] | backend=${app.coordinator.ortEngine.activeBackendDesc}")
            log("AUX_ASYNC_PATH: PP-OCRv4(448px)=${fmt(tOcrFull)}ms | Paraformer-ASR(3s全含FBank)=${fmt(tAsrFull)}ms")
        }

        // 3. 构造标准张量（同时兼容 v2 与 v3 签名）
        val imgData = VisionQuality.bitmapToChwTensor(testBmp, 224)
        val qvData = floatArrayOf(0.5f, 0.3f, 0.5f, 0.2f, 0.8f)
        val specData = FloatArray(3 * 80 * 300) { 0.1f }
        val qaData = floatArrayOf(0.5f, 0.8f, 0.5f, 0.3f, 0.2f)
        val wavData = FloatArray(48000) { i -> pcm3s[i % pcm3s.size] }
        val idsDataV2 = LongArray(192) { 1L }
        val srcDataV2 = longArrayOf(2L)
        val idsDataV3 = LongArray(256) { if (it < 32) 101L else 0L }
        val maskDataV3 = LongArray(256) { if (it < 32) 1L else 0L }
        val ocrDet576 = FloatArray(3 * 576 * 256) { 0.1f }
        val ocrDet448 = FloatArray(3 * 448 * 224) { 0.1f }
        val ocrRecData = FloatArray(3 * 48 * 256) { 0.1f }
        val asrLfrData = FloatArray(50 * 560) { 0.1f }
        val asrLenData = intArrayOf(50)

        val vInt8 = core.copyAssetToFile("models/silvereye/vision_branch.onnx")
        val aInt8 = core.copyAssetToFile("models/silvereye/audio_branch.onnx")
        val tInt8 = core.copyAssetToFile("models/silvereye/text_branch.onnx")
        val fInt8 = runCatching { core.copyAssetToFile("models/silvereye/fusion_gate.onnx") }.getOrNull()
        val ocrDet = core.copyAssetToFile("models/ocr/ch_PP-OCRv4_det_infer.onnx")
        val ocrRec = core.copyAssetToFile("models/ocr/ch_PP-OCRv4_rec_infer.onnx")
        val asrInt8 = core.copyAssetToFile("models/asr/paraformer_zh_small_int8.onnx")

        val benchDir = File(context.filesDir, "bench_models")
        val vFp16 = File(benchDir, "vision_fp16.onnx")
        val aFp16 = File(benchDir, "audio_fp16.onnx")

        val backends = listOf(
            "CPU-2T" to { opts: OrtSession.SessionOptions ->
                opts.setIntraOpNumThreads(2)
            },
            "CPU-4T" to { opts: OrtSession.SessionOptions ->
                opts.setIntraOpNumThreads(4)
            },
            "XNN-2T" to { opts: OrtSession.SessionOptions ->
                opts.setIntraOpNumThreads(1)
                opts.addXnnpack(mapOf("intra_op_num_threads" to "2"))
            },
            "XNN-4T" to { opts: OrtSession.SessionOptions ->
                opts.setIntraOpNumThreads(1)
                opts.addXnnpack(mapOf("intra_op_num_threads" to "4"))
            },
            "NNAPI" to { opts: OrtSession.SessionOptions ->
                opts.setIntraOpNumThreads(4)
                opts.addNnapi()
            },
            "QNN-HTP" to { opts: OrtSession.SessionOptions ->
                opts.setIntraOpNumThreads(4)
                opts.addQnn(mapOf("backend_path" to "/vendor/lib64/libQnnHtp.so", "htp_performance_mode" to "burst"))
            },
        )

        fun benchModel(
            label: String,
            file: File,
            iters: Int,
            makeFeeds: () -> Map<String, OnnxTensor>,
        ) {
            if (!file.exists()) {
                log("SKIP $label (file missing: ${file.name})")
                return
            }
            val results = mutableListOf<String>()
            for ((bName, cfg) in backends) {
                val resStr = try {
                    val opts = OrtSession.SessionOptions()
                    opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                    cfg(opts)
                    val sess = env.createSession(file.absolutePath, opts)
                    opts.close()
                    val feeds = makeFeeds()
                    try {
                        // warmup 2 runs
                        repeat(2) { sess.run(feeds).close() }
                        val ms = avgMs(iters) { sess.run(feeds).close() }
                        "$bName=${fmt(ms)}ms"
                    } finally {
                        feeds.values.forEach { it.close() }
                        sess.close()
                    }
                } catch (e: Throwable) {
                    "$bName=ERR(${e.message?.take(36)})"
                }
                results.add(resStr)
            }
            log("MODEL [$label]: " + results.joinToString(" | "))
        }

        benchModel("vision_INT8_dyn", vInt8, 6) {
            if (core.isVisionV3) {
                mapOf("img" to OnnxTensor.createTensor(env, FloatBuffer.wrap(imgData), longArrayOf(1, 3, 224, 224)))
            } else {
                mapOf(
                    "img" to OnnxTensor.createTensor(env, FloatBuffer.wrap(imgData), longArrayOf(1, 3, 224, 224)),
                    "q_v" to OnnxTensor.createTensor(env, FloatBuffer.wrap(qvData), longArrayOf(1, 5)),
                )
            }
        }
        benchModel("vision_FP16w", vFp16, 6) {
            if (core.isVisionV3) {
                mapOf("img" to OnnxTensor.createTensor(env, FloatBuffer.wrap(imgData), longArrayOf(1, 3, 224, 224)))
            } else {
                mapOf(
                    "img" to OnnxTensor.createTensor(env, FloatBuffer.wrap(imgData), longArrayOf(1, 3, 224, 224)),
                    "q_v" to OnnxTensor.createTensor(env, FloatBuffer.wrap(qvData), longArrayOf(1, 5)),
                )
            }
        }
        benchModel("audio_INT8_dyn", aInt8, 6) {
            if (core.isAudioWaveformV3) {
                mapOf("wav" to OnnxTensor.createTensor(env, FloatBuffer.wrap(wavData), longArrayOf(1, 48000)))
            } else {
                mapOf(
                    "spec" to OnnxTensor.createTensor(env, FloatBuffer.wrap(specData), longArrayOf(1, 3, 80, 300)),
                    "q_a" to OnnxTensor.createTensor(env, FloatBuffer.wrap(qaData), longArrayOf(1, 5)),
                )
            }
        }
        benchModel("audio_FP16w", aFp16, 6) {
            if (core.isAudioWaveformV3) {
                mapOf("wav" to OnnxTensor.createTensor(env, FloatBuffer.wrap(wavData), longArrayOf(1, 48000)))
            } else {
                mapOf(
                    "spec" to OnnxTensor.createTensor(env, FloatBuffer.wrap(specData), longArrayOf(1, 3, 80, 300)),
                    "q_a" to OnnxTensor.createTensor(env, FloatBuffer.wrap(qaData), longArrayOf(1, 5)),
                )
            }
        }
        benchModel("text_INT8", tInt8, 6) {
            if (core.isTextV3) {
                mapOf(
                    "input_ids" to OnnxTensor.createTensor(env, LongBuffer.wrap(idsDataV3), longArrayOf(1, 256)),
                    "attention_mask" to OnnxTensor.createTensor(env, LongBuffer.wrap(maskDataV3), longArrayOf(1, 256)),
                )
            } else {
                mapOf(
                    "input_ids" to OnnxTensor.createTensor(env, LongBuffer.wrap(idsDataV2), longArrayOf(1, 192)),
                    "source_type" to OnnxTensor.createTensor(env, LongBuffer.wrap(srcDataV2), longArrayOf(1)),
                )
            }
        }
        if (fInt8 != null && !core.isV3Isolated) {
            benchModel("fusion", fInt8, 6) {
                mapOf(
                    "f_v" to OnnxTensor.createTensor(env, FloatBuffer.wrap(FloatArray(192)), longArrayOf(1, 192)),
                    "f_a" to OnnxTensor.createTensor(env, FloatBuffer.wrap(FloatArray(192)), longArrayOf(1, 192)),
                    "f_t" to OnnxTensor.createTensor(env, FloatBuffer.wrap(FloatArray(192)), longArrayOf(1, 192)),
                    "logit_v" to OnnxTensor.createTensor(env, FloatBuffer.wrap(floatArrayOf(0f)), longArrayOf(1)),
                    "logit_a" to OnnxTensor.createTensor(env, FloatBuffer.wrap(floatArrayOf(0f)), longArrayOf(1)),
                    "avail_v" to OnnxTensor.createTensor(env, FloatBuffer.wrap(floatArrayOf(1f)), longArrayOf(1)),
                    "avail_a" to OnnxTensor.createTensor(env, FloatBuffer.wrap(floatArrayOf(1f)), longArrayOf(1)),
                    "has_v" to OnnxTensor.createTensor(env, FloatBuffer.wrap(floatArrayOf(1f)), longArrayOf(1)),
                    "has_a" to OnnxTensor.createTensor(env, FloatBuffer.wrap(floatArrayOf(1f)), longArrayOf(1)),
                )
            }
        } else {
            log("MODEL [fusion]: SKIPPED (v3 双轨物理硬隔离，已彻底移除 fusion_gate.onnx)")
        }
        benchModel("ocr_det_576x256", ocrDet, 4) {
            mapOf("x" to OnnxTensor.createTensor(env, FloatBuffer.wrap(ocrDet576), longArrayOf(1, 3, 576, 256)))
        }
        benchModel("ocr_det_448x224", ocrDet, 4) {
            mapOf("x" to OnnxTensor.createTensor(env, FloatBuffer.wrap(ocrDet448), longArrayOf(1, 3, 448, 224)))
        }
        benchModel("ocr_rec_48x256", ocrRec, 6) {
            mapOf("x" to OnnxTensor.createTensor(env, FloatBuffer.wrap(ocrRecData), longArrayOf(1, 3, 48, 256)))
        }
        benchModel("paraformer_3s", asrInt8, 3) {
            mapOf(
                "speech" to OnnxTensor.createTensor(env, FloatBuffer.wrap(asrLfrData), longArrayOf(1, 50, 560)),
                "speech_lengths" to OnnxTensor.createTensor(env, IntBuffer.wrap(asrLenData), longArrayOf(1)),
            )
        }

        // 4. 通用候选骨架真机测速：自动扫描 files/bench_models/*.onnx（支持任意 v3.1 视觉/声学原型与正式模型）
        if (benchDir.exists() && benchDir.isDirectory) {
            val extraFiles = benchDir.listFiles { f ->
                f.isFile && f.name.endsWith(".onnx") && f.name != "vision_fp16.onnx" && f.name != "audio_fp16.onnx"
            }?.sortedBy { it.name }.orEmpty()
            for (ef in extraFiles) {
                val mb = ef.length() / (1024.0 * 1024.0)
                val inputNames = runCatching {
                    val o = OrtSession.SessionOptions()
                    o.setIntraOpNumThreads(1)
                    val s = env.createSession(ef.absolutePath, o)
                    val names = s.inputNames.toSet()
                    s.close(); o.close()
                    names
                }.getOrDefault(emptySet())
                when {
                    "img" in inputNames -> benchModel("${ef.nameWithoutExtension}(${fmt(mb)}MB)", ef, 5) {
                        mapOf("img" to OnnxTensor.createTensor(env, FloatBuffer.wrap(imgData), longArrayOf(1, 3, 224, 224)))
                    }
                    "wav" in inputNames -> benchModel("${ef.nameWithoutExtension}(${fmt(mb)}MB)", ef, 5) {
                        mapOf("wav" to OnnxTensor.createTensor(env, FloatBuffer.wrap(wavData), longArrayOf(1, 48000)))
                    }
                    else -> log("SKIP EXTRA ${ef.name} (unknown inputs: $inputNames)")
                }
            }
        }

        testBmp.recycle()
        val outStr = sb.toString()
        File(context.filesDir, "bench_result.txt").writeText(outStr)
        log("=== Benchmark Done -> files/bench_result.txt ===")
        return outStr
    }

    private fun avgMs(iters: Int, block: () -> Unit): Double {
        var totalNs = 0L
        repeat(iters) {
            totalNs += measureNanoTime(block)
        }
        return totalNs / 1_000_000.0 / iters
    }

    private fun fmt(v: Double): String = "%.1f".format(v)
}

class BenchmarkReceiver : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent?) {
        val pending = goAsync()
        CoroutineScope(Dispatchers.Default).launch {
            try {
                DeviceBenchmarkRunner.runFullBenchmark(context)
            } catch (e: Throwable) {
                Log.e("SilverEyeBench", "Benchmark crashed", e)
            } finally {
                pending.finish()
            }
        }
    }
}
