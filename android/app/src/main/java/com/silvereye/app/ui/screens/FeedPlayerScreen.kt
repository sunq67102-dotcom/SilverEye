package com.silvereye.app.ui.screens

import android.net.Uri
import android.view.ViewGroup
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.pager.VerticalPager
import androidx.compose.foundation.pager.rememberPagerState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Add
import androidx.compose.material.icons.rounded.VideoLibrary
import androidx.compose.material.icons.rounded.VolumeUp
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.media3.common.MediaItem
import androidx.media3.common.Player
import androidx.media3.exoplayer.ExoPlayer
import androidx.media3.ui.PlayerView
import com.silvereye.app.config.SettingsState
import com.silvereye.app.engine.FullPipelineCoordinator
import com.silvereye.app.model.FullDetectionReport
import com.silvereye.app.model.VerdictLevel
import com.silvereye.app.ui.components.EditorialCard
import com.silvereye.app.ui.theme.SilverEyeColors

/**
 * 类抖音上下滑动本机短视频连续播放检测台（严格对齐文档第 07 节）：
 * - 支持一键导入手机里的多条测试短视频，上下滑切换连播；
 * - 切视频即刻清除旧结果，后台自动运行全链路（Vision + PP-OCRv4 + Audio + Paraformer ASR + Text + Fusion）；
 * - 普通用户模式：视频上方仅展示大字适老提示条（每条视频只提醒一次 + 一键语音播报）；
 * - 开发者模式：同步叠加实时性能档位、6 阶段耗时拆解、PSS 内存、电池温度与 M2/M3 音画概率 HUD！
 */
@Composable
fun FeedPlayerScreen(
    videos: List<Uri>,
    settings: SettingsState,
    isDeveloperMode: Boolean,
    coordinator: FullPipelineCoordinator,
    onAddVideos: () -> Unit,
    onSpeak: (String) -> Unit,
) {
    if (videos.isEmpty()) {
        Box(
            modifier = Modifier.fillMaxSize().padding(24.dp),
            contentAlignment = Alignment.Center,
        ) {
            EditorialCard {
                Column(
                    horizontalAlignment = Alignment.CenterHorizontally,
                    verticalArrangement = Arrangement.spacedBy(12.dp),
                    modifier = Modifier.fillMaxWidth().padding(vertical = 12.dp),
                ) {
                    Icon(Icons.Rounded.VideoLibrary, contentDescription = null, tint = SilverEyeColors.Terracotta, modifier = Modifier.size(48.dp))
                    Text("本机短视频连播实测台", style = MaterialTheme.typography.titleLarge)
                    Text(
                        "从手机相册一次选入多条短视频，像刷抖音一样上下滑动连播；每切到一条新视频自动清除旧结果，并在本地离线运行画面、人声、OCR、ASR 全链路鉴伪。",
                        style = MaterialTheme.typography.bodyMedium,
                    )
                    Button(
                        onClick = onAddVideos,
                        shape = RoundedCornerShape(12.dp),
                        colors = ButtonDefaults.buttonColors(containerColor = SilverEyeColors.InkPrimary, contentColor = Color.White),
                    ) {
                        Icon(Icons.Rounded.Add, contentDescription = null)
                        Spacer(Modifier.size(6.dp))
                        Text("从相册导入多条短视频", fontSize = 15.sp, fontWeight = FontWeight.SemiBold)
                    }
                }
            }
        }
        return
    }

    val context = LocalContext.current
    val pagerState = rememberPagerState(pageCount = { videos.size })
    val reportsByIndex = remember { mutableStateMapOf<Int, FullDetectionReport>() }
    var analyzingIndex by remember { mutableStateOf<Int?>(null) }

    val exoPlayer = remember {
        ExoPlayer.Builder(context).build().apply {
            repeatMode = Player.REPEAT_MODE_ONE
            playWhenReady = true
        }
    }

    DisposableEffect(Unit) {
        onDispose { exoPlayer.release() }
    }

    // 切换页面 -> 立刻切播新视频 + 若未分析过则启动全链路分析（切走旧页面结果不残留）
    LaunchedEffect(pagerState.currentPage, videos) {
        val page = pagerState.currentPage
        val uri = videos.getOrNull(page) ?: return@LaunchedEffect
        exoPlayer.setMediaItem(MediaItem.fromUri(uri))
        exoPlayer.prepare()
        exoPlayer.playWhenReady = true

        if (!reportsByIndex.containsKey(page)) {
            analyzingIndex = page
            val rep = runCatching {
                coordinator.analyzeVideoUri(uri, sourceLabel = "连播视频 #${page + 1}")
            }.getOrNull()
            if (rep != null) {
                reportsByIndex[page] = rep
                if (settings.ttsAutoReadHighRisk && rep.verdict.level == VerdictLevel.HIGH && pagerState.currentPage == page) {
                    onSpeak(rep.verdict.headline)
                }
            }
            if (analyzingIndex == page) analyzingIndex = null
        }
    }

    Box(modifier = Modifier.fillMaxSize().background(Color.Black)) {
        VerticalPager(state = pagerState, modifier = Modifier.fillMaxSize()) { page ->
            val isCurrent = pagerState.currentPage == page
            val report = reportsByIndex[page]
            Box(modifier = Modifier.fillMaxSize()) {
                if (isCurrent) {
                    AndroidView(
                        factory = { ctx ->
                            PlayerView(ctx).apply {
                                player = exoPlayer
                                useController = true
                                layoutParams = ViewGroup.LayoutParams(
                                    ViewGroup.LayoutParams.MATCH_PARENT,
                                    ViewGroup.LayoutParams.MATCH_PARENT,
                                )
                            }
                        },
                        modifier = Modifier.fillMaxSize(),
                    )
                }

                // 顶部适老风险提示横幅（每条视频独立，切换自动清空）
                Column(
                    modifier = Modifier
                        .align(Alignment.TopCenter)
                        .fillMaxWidth()
                        .padding(horizontal = 14.dp, vertical = 14.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Surface(
                            color = Color.Black.copy(alpha = 0.58f),
                            shape = RoundedCornerShape(999.dp),
                        ) {
                            Text(
                                text = "视频 ${page + 1} / ${videos.size} · ${settings.effectiveTier.displayName}",
                                color = Color.White,
                                fontSize = 12.sp,
                                fontFamily = FontFamily.Monospace,
                                modifier = Modifier.padding(horizontal = 10.dp, vertical = 5.dp),
                            )
                        }
                        Surface(
                            color = SilverEyeColors.Terracotta,
                            shape = RoundedCornerShape(999.dp),
                            modifier = Modifier.clickable { onAddVideos() },
                        ) {
                            Text(
                                text = "+ 换/添视频",
                                color = Color.White,
                                fontSize = 12.sp,
                                fontWeight = FontWeight.SemiBold,
                                modifier = Modifier.padding(horizontal = 10.dp, vertical = 5.dp),
                            )
                        }
                    }

                    if (analyzingIndex == page && report == null) {
                        Surface(
                            color = SilverEyeColors.SurfaceIvory.copy(alpha = 0.94f),
                            shape = RoundedCornerShape(14.dp),
                            border = BorderStroke(1.dp, SilverEyeColors.BorderStrong),
                        ) {
                            Row(
                                modifier = Modifier.fillMaxWidth().padding(12.dp),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(10.dp),
                            ) {
                                CircularProgressIndicator(modifier = Modifier.size(20.dp), strokeWidth = 2.dp, color = SilverEyeColors.Terracotta)
                                Text("正在离线全链路检测（画面 + 人声 + OCR + ASR）…", fontSize = 13.sp, color = SilverEyeColors.InkPrimary)
                            }
                        }
                    } else if (report != null) {
                        val v = report.verdict
                        val (bg, accent) = when (v.level) {
                            VerdictLevel.HIGH -> Pair(SilverEyeColors.CrimsonSoft.copy(alpha = 0.96f), SilverEyeColors.Crimson)
                            VerdictLevel.MEDIUM -> Pair(SilverEyeColors.TerracottaSoft.copy(alpha = 0.96f), SilverEyeColors.TerracottaDeep)
                            VerdictLevel.LOW -> Pair(SilverEyeColors.SageSoft.copy(alpha = 0.94f), SilverEyeColors.Sage)
                            VerdictLevel.INSUFFICIENT -> Pair(SilverEyeColors.SurfaceIvory.copy(alpha = 0.94f), SilverEyeColors.InkSecondary)
                        }
                        Surface(
                            color = bg,
                            shape = RoundedCornerShape(14.dp),
                            border = BorderStroke(1.5.dp, accent.copy(alpha = 0.65f)),
                        ) {
                            Column(modifier = Modifier.fillMaxWidth().padding(12.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
                                    Text(v.headline, fontSize = 15.sp, fontWeight = FontWeight.Bold, color = SilverEyeColors.InkPrimary, modifier = Modifier.weight(1f))
                                    Icon(
                                        Icons.Rounded.VolumeUp,
                                        contentDescription = "播报",
                                        tint = accent,
                                        modifier = Modifier.size(22.dp).clickable { onSpeak("${v.headline}。${v.elderAdvice}") },
                                    )
                                }
                                Text(v.elderAdvice, fontSize = 13.sp, color = SilverEyeColors.InkPrimary, maxLines = 2)
                                if (isDeveloperMode) {
                                    val t = report.telemetry
                                    val pv = v.visionProbGated?.let { "${(it * 100).toInt()}%" } ?: "--"
                                    val pa = v.audioProbGated?.let { "${(it * 100).toInt()}%" } ?: "--"
                                    Text(
                                        "DEV | 画 $pv · 音 $pa · 场景 ${report.text?.sceneName ?: "--"} | 总 ${t.totalMs}ms (V:${t.visionMs} O:${t.ocrMs} A:${t.audioMs} ASR:${t.asrMs}) | PSS ${t.pssMemoryMb.toInt()}MB ${t.batteryTempC}°C",
                                        fontSize = 10.sp,
                                        fontFamily = FontFamily.Monospace,
                                        color = SilverEyeColors.InkSecondary,
                                    )
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
