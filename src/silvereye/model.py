"""
银龄慧眼统一基础模型架构（SilverEye-Base）。
严格对齐方案设计：
  - 三类模态（图像/声音/文本）、四路输入（帧/人声/OCR/ASR）、独立输出（画面合成、声音合成、风险线索、场景分类）
  - 视觉编码器：MobileNetV3-Small + NPR-Lite 局部高频残差支路（全标准卷积，ONNX/QNN 零回退）
  - 声学编码器：LiteSpecResNet（轻量 SE 残差空频卷积，~1.2M 参数，端侧高速且抗中文配乐干扰）
  - 文本编码器：轻量中文字符/子词共享 Transformer 编码器（支持独立载入预训练权重或轻量端侧词表，显式标记 OCR/ASR 来源）
  - 质量门控 + 可选 192d / 3L / 4H 共享融合主干（内置任务注意力掩码，严格隔离文本语义与音画鉴伪分数）
  - 缺失模态真跳过（运行时不触发无输入分支的计算），核心总参数严格控制在 8–16M 端侧预算内。
"""
from typing import Dict, Optional

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class NPRLiteBranch(nn.Module):
    """
    轻量局部像素关系（Neighborhood Pixel Relationship）高频残差支路。
    用标准 2D 卷积与平均池化差值提取生成模型的高频纹理痕迹，完全兼容 ONNX / 高通 QNN。
    """

    def __init__(self, out_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1, groups=24, bias=False),
            nn.Conv2d(48, 48, kernel_size=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.Conv2d(48, out_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_dim),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 局部邻域残差：原图减去 2x2 下采样再双线性还原的低频基底
        low = F.interpolate(F.avg_pool2d(x, kernel_size=2, stride=2), size=x.shape[-2:], mode="bilinear", align_corners=False)
        residual = x - low
        return self.net(residual).flatten(1)


class VisionEncoder(nn.Module):
    """视觉鉴伪编码器（MobileNetV3 + 高频残差支路 + 质量门控 + 独立视觉鉴伪头）。"""

    def __init__(
        self,
        backbone_name: str = "mobilenetv3_small_100",
        pretrained: bool = False,
        embed_dim: int = 192,
        qual_dim: int = 5,
    ):
        super().__init__()
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0)
        # 兼容 MobileNetV3 等 conv_head 输出维度与 num_features 不同的 timm 骨干
        with torch.no_grad():
            bb_dim = int(self.backbone(torch.zeros(1, 3, 224, 224)).shape[-1])
        self.npr = NPRLiteBranch(out_dim=64)

        self.proj = nn.Sequential(
            nn.Linear(bb_dim + 64, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        # 质量门控网络：结合画面质量特征 q_v 与视觉语义，估计特征可用性权重
        self.quality_gate = nn.Sequential(
            nn.Linear(qual_dim + embed_dim, 64),
            nn.GELU(),
            nn.Linear(64, embed_dim),
            nn.Sigmoid(),
        )
        self.quality_scalar = nn.Sequential(
            nn.Linear(qual_dim, 16),
            nn.GELU(),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )
        self.head = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(embed_dim, 1),
        )

    def forward(self, x: torch.Tensor, q_v: torch.Tensor) -> Dict[str, torch.Tensor]:
        f_bb = self.backbone(x)
        f_npr = self.npr(x)
        feat = self.proj(torch.cat([f_bb, f_npr], dim=-1))
        gate_vec = self.quality_gate(torch.cat([feat, q_v], dim=-1))
        gated_feat = feat * (0.5 + 0.5 * gate_vec)  # 保留残差基底，避免梯度消失
        avail_w = self.quality_scalar(q_v)          # [B, 1] 画面可用性权重
        logit_v = self.head(gated_feat).squeeze(-1)
        return {
            "feat": gated_feat,
            "raw_feat": feat,
            "avail_weight": avail_w.squeeze(-1),
            "logit": logit_v,
        }


class SEResBlock2D(nn.Module):
    """端侧友好的 Squeeze-and-Excitation 2D 残差块（无图注意力自定义算子，ONNX/QNN 100% 兼容）。"""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_ch, max(8, out_ch // 4), 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(8, out_ch // 4), out_ch, 1),
            nn.Sigmoid(),
        )
        self.shortcut = (
            nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False), nn.BatchNorm2d(out_ch))
            if stride != 1 or in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = out * self.se(out)
        return F.relu(out + self.shortcut(x), inplace=True)


class AudioEncoder(nn.Module):
    """声学鉴伪编码器（LiteSpecResNet + 统计池化 + 人声质量门控 + 独立声学鉴伪头）。"""

    def __init__(self, embed_dim: int = 192, qual_dim: int = 5):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=(2, 2), padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.layer1 = SEResBlock2D(32, 64, stride=2)
        self.layer2 = SEResBlock2D(64, 128, stride=2)
        self.layer3 = SEResBlock2D(128, 192, stride=2)
        self.layer4 = SEResBlock2D(192, 256, stride=2)

        # 同时汇聚均值与标准差（声学鉴伪对异常方差极敏感）
        self.proj = nn.Sequential(
            nn.Linear(256 * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        self.quality_gate = nn.Sequential(
            nn.Linear(qual_dim + embed_dim, 64),
            nn.GELU(),
            nn.Linear(64, embed_dim),
            nn.Sigmoid(),
        )
        self.quality_scalar = nn.Sequential(
            nn.Linear(qual_dim, 16),
            nn.GELU(),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )
        self.head = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(embed_dim, 1),
        )

    def forward(self, x: torch.Tensor, q_a: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.stem(x)
        h = self.layer1(h)
        h = self.layer2(h)
        h = self.layer3(h)
        h = self.layer4(h)
        mean_p = h.mean(dim=(2, 3))
        std_p = torch.sqrt(h.var(dim=(2, 3), unbiased=False) + 1e-6)
        feat = self.proj(torch.cat([mean_p, std_p], dim=-1))
        gate_vec = self.quality_gate(torch.cat([feat, q_a], dim=-1))
        gated_feat = feat * (0.5 + 0.5 * gate_vec)
        avail_w = self.quality_scalar(q_a)
        logit_a = self.head(gated_feat).squeeze(-1)
        return {
            "feat": gated_feat,
            "raw_feat": feat,
            "avail_weight": avail_w.squeeze(-1),
            "logit": logit_a,
        }


class StandardTransformerBlock(nn.Module):
    """
    端侧 100% 友好的标准多头自注意力块（纯 Linear + MatMul + Softmax + LayerNorm）。
    彻底规避 PyTorch 私有融合算子 _transformer_encoder_layer_fwd，确保 ONNX / Android QNN 零算子回退。
    """

    def __init__(self, d_model: int = 192, n_heads: int = 4, ffn_mult: int = 2, dropout: float = 0.15):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * ffn_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ffn_mult, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        attn_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, L, D = x.shape
        qkv = self.qkv(x).reshape(B, L, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if attn_bias is not None:
            scores = scores + attn_bias
        attn = self.drop(F.softmax(scores, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, L, D)
        x = self.norm1(x + self.drop(self.proj(out)))
        x = self.norm2(x + self.ffn(x))
        return x


class LiteTextSceneEncoder(nn.Module):
    """
    端侧轻量共享文本与场景编码器（~2.4M 参数，标准 2 层 192d Transformer，ONNX/QNN 全兼容）。
    显式保留文字来源标记（0=OCR屏幕文字, 1=ASR口播转写, 2=融合），独立输出 AI文本、诈骗/误导风险与 5 类场景。
    """

    def __init__(self, vocab_size: int = 8192, embed_dim: int = 192, num_scenes: int = 5, max_len: int = 256):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, embed_dim)
        self.src_emb = nn.Embedding(3, embed_dim)  # 0=OCR, 1=ASR, 2=Mixed
        self.blocks = nn.ModuleList([StandardTransformerBlock(embed_dim, n_heads=4, ffn_mult=3, dropout=0.15) for _ in range(2)])
        self.norm = nn.LayerNorm(embed_dim)

        # 三项独立任务头（绝不混用标签）
        self.ai_text_head = nn.Sequential(nn.Dropout(0.2), nn.Linear(embed_dim, 1))
        self.risk_head = nn.Sequential(nn.Dropout(0.2), nn.Linear(embed_dim, 1))
        self.scene_head = nn.Sequential(nn.Dropout(0.2), nn.Linear(embed_dim, num_scenes))

    def forward(self, input_ids: torch.Tensor, source_type: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        B, L = input_ids.shape
        pos = torch.arange(L, device=input_ids.device).unsqueeze(0).expand(B, L)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)
        if source_type is not None:
            x = x + self.src_emb(source_type).unsqueeze(1)
        pad_mask = (input_ids == 0).float()  # [B, L], 1 表示 padding
        attn_bias = pad_mask.unsqueeze(1).unsqueeze(2) * (-1e4)  # [B, 1, 1, L]
        h = x
        for blk in self.blocks:
            h = blk(h, attn_bias=attn_bias)
        valid = (1.0 - pad_mask).unsqueeze(-1)
        has_any = (valid.sum(dim=1) > 0).float()  # 空文本时严格归零，防 LayerNorm.bias 注入伪特征
        pooled = self.norm((h * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)) * has_any
        return {
            "feat": pooled,
            "logit_ai_text": self.ai_text_head(pooled).squeeze(-1),
            "logit_risk": self.risk_head(pooled).squeeze(-1),
            "logit_scene": self.scene_head(pooled),
        }


class QualityGatedAVFusion(nn.Module):
    """
    音画协同与任务隔离融合模块（SilverEye-Fusion，192 维 / 3 层 / 4 头轻量主干 + 残差门控）。
    核心约束：
      1. 保留独立分路证据：输出修正后的画面分数 p_v 与声音分数 p_a，不强行压成单一黑盒均值；
      2. 缺失模态安全：某一路缺失时仅依赖可用分支，绝不把缺失输入判为真人；
      3. 任务隔离：通过固定加性注意力偏置阻止文本语义 token 流向音画鉴伪 token。
    """

    def __init__(self, embed_dim: int = 192, n_layers: int = 3, n_heads: int = 4):
        super().__init__()
        self.mod_emb = nn.Embedding(3, embed_dim)  # 0=vision, 1=audio, 2=text
        self.blocks = nn.ModuleList([StandardTransformerBlock(embed_dim, n_heads=n_heads, ffn_mult=2, dropout=0.15) for _ in range(n_layers)])

        # 任务隔离注意力偏置：3x3，token 0(vision) 和 token 1(audio) 不可 attend 到 token 2(text)
        iso_bias = torch.tensor(
            [
                [0.0, 0.0, -1e4],
                [0.0, 0.0, -1e4],
                [-1e4, -1e4, 0.0],
            ],
            dtype=torch.float32,
        ).unsqueeze(0).unsqueeze(0)  # [1, 1, 3, 3]
        self.register_buffer("iso_bias", iso_bias, persistent=False)

        # 残差修正头：以分路单路 logit 为基准，仅学习受质量门控调节的细微修正量
        self.delta_v_head = nn.Linear(embed_dim + 2, 1)
        self.delta_a_head = nn.Linear(embed_dim + 2, 1)
        # 协同整片风险融合头（用于与 M1 简单平均、M2 分路阈值作对照）
        self.joint_head = nn.Sequential(
            nn.Linear(embed_dim * 2 + 4, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(
        self,
        f_v: torch.Tensor,
        f_a: torch.Tensor,
        f_t: torch.Tensor,
        logit_v: torch.Tensor,
        logit_a: torch.Tensor,
        avail_v: torch.Tensor,
        avail_a: torch.Tensor,
        has_v: torch.Tensor,
        has_a: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        B = f_v.shape[0]
        device = f_v.device
        idx = torch.arange(3, device=device).unsqueeze(0).expand(B, 3)
        tokens = torch.stack([f_v * has_v.unsqueeze(-1), f_a * has_a.unsqueeze(-1), f_t], dim=1) + self.mod_emb(idx)

        # 严格执行任务掩码 + 单样本级缺失模态 key 掩码（禁止可用模态 attend 到缺失模态空 token）
        # miss_key_bias: [B, 1, 1, 3]，仅屏蔽缺失模态的跨模态关注，保留对角线 self-attend 防全 -1e4
        miss_v = (1.0 - has_v).view(B, 1, 1) * (-1e4)  # [B, 1, 1]
        miss_a = (1.0 - has_a).view(B, 1, 1) * (-1e4)
        dyn_bias = self.iso_bias.expand(B, 1, 3, 3).clone()
        # token 1 (audio) 不可 attend 到缺失的 token 0 (vision)；token 0 (vision) 不可 attend 到缺失的 token 1 (audio)
        dyn_bias[:, :, 1, 0] = dyn_bias[:, :, 1, 0] + miss_v.squeeze(-1)
        dyn_bias[:, :, 0, 1] = dyn_bias[:, :, 0, 1] + miss_a.squeeze(-1)

        fused = tokens
        for blk in self.blocks:
            fused = blk(fused, attn_bias=dyn_bias)
        hv, ha = fused[:, 0, :], fused[:, 1, :]

        # 仅在双路均可用时施加极受控的协同修正，单路缺失时退化回单路原始分数（防掩盖）
        both_avail = (has_v * has_a).unsqueeze(-1)
        meta_va = torch.stack([avail_v, avail_a], dim=-1)
        delta_v = self.delta_v_head(torch.cat([hv, meta_va], dim=-1)).squeeze(-1) * both_avail.squeeze(-1) * 0.5
        delta_a = self.delta_a_head(torch.cat([ha, meta_va], dim=-1)).squeeze(-1) * both_avail.squeeze(-1) * 0.5

        refined_logit_v = logit_v + delta_v
        refined_logit_a = logit_a + delta_a

        # 分路协同整片分数（既保留质量特征，也保留单路极值证据）
        joint_in = torch.cat(
            [
                hv * has_v.unsqueeze(-1),
                ha * has_a.unsqueeze(-1),
                torch.stack([refined_logit_v * has_v, refined_logit_a * has_a, avail_v * has_v, avail_a * has_a], dim=-1),
            ],
            dim=-1,
        )
        joint_logit = self.joint_head(joint_in).squeeze(-1)

        return {
            "refined_logit_v": refined_logit_v,
            "refined_logit_a": refined_logit_a,
            "joint_logit": joint_logit,
        }


class SilverEyeBase(nn.Module):
    """银龄慧眼统一基础模型总装（支持按需跳过缺失模态，支持分模块独立前向与全联合前向）。"""

    def __init__(
        self,
        vision_backbone: str = "mobilenetv3_small_100",
        vision_pretrained: bool = False,
        embed_dim: int = 192,
        vocab_size: int = 8192,
        num_scenes: int = 5,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.vision = VisionEncoder(backbone_name=vision_backbone, pretrained=vision_pretrained, embed_dim=embed_dim)
        self.audio = AudioEncoder(embed_dim=embed_dim)
        self.text = LiteTextSceneEncoder(vocab_size=vocab_size, embed_dim=embed_dim, num_scenes=num_scenes)
        self.fusion = QualityGatedAVFusion(embed_dim=embed_dim, n_layers=3, n_heads=4)

    def parameter_summary(self) -> Dict[str, float]:
        def count_m(m: nn.Module) -> float:
            return round(sum(p.numel() for p in m.parameters()) / 1e6, 3)

        total = count_m(self)
        return {
            "vision_M": count_m(self.vision),
            "audio_M": count_m(self.audio),
            "text_M": count_m(self.text),
            "fusion_M": count_m(self.fusion),
            "total_M": total,
            "est_int8_mb": round(total * 1.05, 2),
        }

    def forward_vision(self, img: torch.Tensor, q_v: torch.Tensor) -> Dict[str, torch.Tensor]:
        return self.vision(img, q_v)

    def forward_audio(self, spec: torch.Tensor, q_a: torch.Tensor) -> Dict[str, torch.Tensor]:
        return self.audio(spec, q_a)

    def forward_text(self, input_ids: torch.Tensor, source_type: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        return self.text(input_ids, source_type)

    def forward_multimodal(
        self,
        img: Optional[torch.Tensor],
        q_v: Optional[torch.Tensor],
        spec: Optional[torch.Tensor],
        q_a: Optional[torch.Tensor],
        input_ids: Optional[torch.Tensor] = None,
        source_type: Optional[torch.Tensor] = None,
        has_v: Optional[torch.Tensor] = None,
        has_a: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        多模态联合前向：
        某模态整批缺失（传入 None）时真跳过对应编码器，节省推理与训练算力。
        """
        ref = img if img is not None else (spec if spec is not None else input_ids)
        assert ref is not None, "At least one modality must be provided."
        B = ref.shape[0]
        device = ref.device

        if img is not None and q_v is not None:
            v_out = self.vision(img, q_v)
            f_v, logit_v, avail_v = v_out["feat"], v_out["logit"], v_out["avail_weight"]
            hv_mask = has_v if has_v is not None else torch.ones(B, device=device)
        else:
            f_v = torch.zeros(B, self.embed_dim, device=device)
            logit_v = torch.zeros(B, device=device)
            avail_v = torch.zeros(B, device=device)
            hv_mask = torch.zeros(B, device=device)

        if spec is not None and q_a is not None:
            a_out = self.audio(spec, q_a)
            f_a, logit_a, avail_a = a_out["feat"], a_out["logit"], a_out["avail_weight"]
            ha_mask = has_a if has_a is not None else torch.ones(B, device=device)
        else:
            f_a = torch.zeros(B, self.embed_dim, device=device)
            logit_a = torch.zeros(B, device=device)
            avail_a = torch.zeros(B, device=device)
            ha_mask = torch.zeros(B, device=device)

        if input_ids is not None:
            t_out = self.text(input_ids, source_type)
            f_t = t_out["feat"]
        else:
            t_out = {}
            f_t = torch.zeros(B, self.embed_dim, device=device)

        # 隔离文本梯度流入音画融合层（双保险：注意力掩码 + detach）
        fus = self.fusion(f_v, f_a, f_t.detach(), logit_v, logit_a, avail_v, avail_a, hv_mask, ha_mask)

        res = {
            "logit_v_single": logit_v,
            "logit_a_single": logit_a,
            "avail_v": avail_v,
            "avail_a": avail_a,
            "logit_v": fus["refined_logit_v"],
            "logit_a": fus["refined_logit_a"],
            "logit_joint": fus["joint_logit"],
            "feat_v": f_v,
            "feat_a": f_a,
            "feat_t": f_t,
        }
        res.update({k: v for k, v in t_out.items() if k != "feat"})
        return res
