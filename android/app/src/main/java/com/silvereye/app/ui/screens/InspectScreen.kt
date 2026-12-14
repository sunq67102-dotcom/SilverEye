package com.silvereye.app.ui.screens

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Audiotrack
import androidx.compose.material.icons.rounded.Image
import androidx.compose.material.icons.rounded.Movie
import androidx.compose.material.icons.rounded.TextFields
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.silvereye.app.model.FullDetectionReport
import com.silvereye.app.ui.components.DetectionReportCard
import com.silvereye.app.ui.components.EditorialCard
import com.silvereye.app.ui.theme.SilverEyeColors

@Composable
fun InspectScreen(
    isDeveloperMode: Boolean,
    isAnalyzing: Boolean,
    statusMessage: String,
    report: FullDetectionReport?,
    onPickVideo: (String) -> Unit,
    onPickImage: (String) -> Unit,
    onPickAudio: (String) -> Unit,
    onAnalyzeTextOnly: (String) -> Unit,
    onSpeak: (String) -> Unit,
) {
    var manualText by remember { mutableStateOf("") }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 16.dp, vertical = 12.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp),
    ) {
        Text("本地文件全链路精检台", style = MaterialTheme.typography.titleLarge)

        EditorialCard {
            Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Text("选择本地媒体（离线执行 Vision + PP-OCRv4 + Audio + Paraformer ASR）", fontSize = 14.sp, fontWeight = FontWeight.SemiBold)

                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    Button(
                        onClick = { onPickVideo(manualText) },
                        enabled = !isAnalyzing,
                        modifier = Modifier.weight(1f).height(50.dp),
                        shape = RoundedCornerShape(12.dp),
                        colors = ButtonDefaults.buttonColors(containerColor = SilverEyeColors.InkPrimary, contentColor = Color.White),
                    ) {
                        Icon(Icons.Rounded.Movie, contentDescription = null, modifier = Modifier.size(18.dp))
                        Spacer(Modifier.size(6.dp))
                        Text("选短视频", fontWeight = FontWeight.SemiBold)
                    }
                    Button(
                        onClick = { onPickImage(manualText) },
                        enabled = !isAnalyzing,
                        modifier = Modifier.weight(1f).height(50.dp),
                        shape = RoundedCornerShape(12.dp),
                        colors = ButtonDefaults.buttonColors(containerColor = SilverEyeColors.Terracotta, contentColor = Color.White),
                    ) {
                        Icon(Icons.Rounded.Image, contentDescription = null, modifier = Modifier.size(18.dp))
                        Spacer(Modifier.size(6.dp))
                        Text("选图片/截图", fontWeight = FontWeight.SemiBold)
                    }
                }

                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    OutlinedButton(
                        onClick = { onPickAudio(manualText) },
                        enabled = !isAnalyzing,
                        modifier = Modifier.weight(1f).height(46.dp),
                        shape = RoundedCornerShape(12.dp),
                        border = BorderStroke(1.dp, SilverEyeColors.BorderStrong),
                    ) {
                        Icon(Icons.Rounded.Audiotrack, contentDescription = null, tint = SilverEyeColors.InkPrimary, modifier = Modifier.size(18.dp))
                        Spacer(Modifier.size(6.dp))
                        Text("选音频文件", color = SilverEyeColors.InkPrimary)
                    }
                    OutlinedButton(
                        onClick = { if (manualText.isNotBlank()) onAnalyzeTextOnly(manualText) },
                        enabled = !isAnalyzing && manualText.isNotBlank(),
                        modifier = Modifier.weight(1f).height(46.dp),
                        shape = RoundedCornerShape(12.dp),
                        border = BorderStroke(1.dp, SilverEyeColors.BorderStrong),
                    ) {
                        Icon(Icons.Rounded.TextFields, contentDescription = null, tint = SilverEyeColors.InkPrimary, modifier = Modifier.size(18.dp))
                        Spacer(Modifier.size(6.dp))
                        Text("仅查话术风险", color = SilverEyeColors.InkPrimary)
                    }
                }

                OutlinedTextField(
                    value = manualText,
                    onValueChange = { manualText = it },
                    modifier = Modifier.fillMaxWidth(),
                    minLines = 2,
                    maxLines = 4,
                    label = { Text("补充视频标题或粘贴可疑话术（可选，物理隔离不影响音画分）") },
                    placeholder = { Text("例如：老中医秘方三天降血糖根治高血压，限时免费领…") },
                )
            }
        }

        if (isAnalyzing) {
            EditorialCard(bgColor = SilverEyeColors.TerracottaSoft, borderColor = SilverEyeColors.Terracotta) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(12.dp),
                ) {
                    CircularProgressIndicator(modifier = Modifier.size(22.dp), strokeWidth = 2.5.dp, color = SilverEyeColors.TerracottaDeep)
                    Text(statusMessage.ifBlank { "正在本地 ONNX 引擎全链路分析中…" }, fontSize = 14.sp, fontWeight = FontWeight.Medium)
                }
            }
        }

        if (report != null) {
            DetectionReportCard(
                report = report,
                isDeveloperMode = isDeveloperMode,
                onSpeakAdvice = onSpeak,
            )
        }

        Spacer(Modifier.height(16.dp))
    }
}
