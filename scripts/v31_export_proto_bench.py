#!/usr/bin/env python3
"""导出 v3.1 三档候选视觉/声学骨架的 Android 兼容 ONNX 原型（零 ConvInteger）供 SM8975 真机测速。

验证目标：
1. 视觉候选：
   - v31_vis_convnext_tiny_fp16.onnx   (ConvNeXt-Tiny 28M + NPR, FP16权重)
   - v31_vis_dinov2_small_fp16.onnx    (DINOv2-Small 22M + NPR, FP16权重)
   - v31_vis_dinov2_small_mm8.onnx     (DINOv2-Small 22M + NPR, 仅 MatMul/Gemm INT8，零 ConvInteger)
   - v31_vis_convnext_small_fp16.onnx  (ConvNeXt-Small 50M + NPR, FP16权重)
2. 声学候选（剪枝预训练 WavLM + SpecAux）：
   - v31_aud_wavlm2l_mm8.onnx          (WavLM 2层 + SpecAux, 仅 MatMul/Gemm INT8，零 ConvInteger)
   - v31_aud_wavlm4l_mm8.onnx          (WavLM 4层 + SpecAux, 仅 MatMul/Gemm INT8，零 ConvInteger)
   - v31_aud_wavlm6l_mm8.onnx          (WavLM 6层 + SpecAux, 仅 MatMul/Gemm INT8，零 ConvInteger)
   - v31_aud_wavlm4l_fp16.onnx         (WavLM 4层 + SpecAux, FP16权重)
3. 导出门禁：自动扫描每个 ONNX 计算图，若出现任何 ConvInteger 算子直接抛错拦截！
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import WavLMConfig, WavLMModel

warnings.filterwarnings("ignore")

ROOT = Path(r"D:\SilverEye-Workspace")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from silvereye.model import NPRLiteBranch
from v3_train_cloud_all import AUDIO_EFFECTS, AUDIO_STRENGTH_TO_ID, SpecAuxBranch, VISION_EFFECTS, VISION_STRENGTH_TO_ID


class VisionProtoWrapper(nn.Module):
    def __init__(self, backbone_name: str, img_size: int = 224):
        super().__init__()
        kwargs = {"pretrained": False, "num_classes": 0}
        if "vit" in backbone_name or "dinov2" in backbone_name:
            kwargs["img_size"] = img_size
        self.backbone = timm.create_model(backbone_name, **kwargs)
        with torch.no_grad():
            bb_dim = int(self.backbone(torch.zeros(1, 3, img_size, img_size)).shape[-1])
        self.npr = NPRLiteBranch(out_dim=96)
        self.proj = nn.Sequential(nn.Linear(bb_dim + 96, 256), nn.LayerNorm(256), nn.GELU())
        self.source_head = nn.Linear(256, 1)
        self.effect_head = nn.Linear(256, len(VISION_EFFECTS))
        self.strength_head = nn.Linear(256, len(VISION_STRENGTH_TO_ID))

    def forward(self, img: torch.Tensor):
        f_bb = self.backbone(img)
        f_npr = self.npr(img)
        feat = self.proj(torch.cat([f_bb, f_npr], dim=-1))
        return feat, self.source_head(feat).squeeze(-1), self.effect_head(feat), self.strength_head(feat)


class WavLMPrunedProtoWrapper(nn.Module):
    def __init__(self, num_layers: int = 4):
        super().__init__()
        cfg = WavLMConfig(
            num_hidden_layers=num_layers,
            hidden_size=768,
            num_attention_heads=12,
            intermediate_size=3072,
            layerdrop=0.0,
            output_hidden_states=True,
        )
        self.ssl = WavLMModel(cfg)
        self.layer_weights = nn.Parameter(torch.zeros(num_layers + 1))
        self.aux = SpecAuxBranch(out_dim=128)
        self.proj = nn.Sequential(nn.Linear(768 * 2 + 256, 256), nn.LayerNorm(256), nn.GELU())
        self.source_head = nn.Linear(256, 1)
        self.effect_head = nn.Linear(256, len(AUDIO_EFFECTS))
        self.strength_head = nn.Linear(256, len(AUDIO_STRENGTH_TO_ID))

    def forward(self, wav: torch.Tensor):
        f_aux = self.aux(wav)
        out = self.ssl(wav, output_hidden_states=True)
        hs = torch.stack(out.hidden_states, dim=0)
        w = F.softmax(self.layer_weights[: hs.size(0)], dim=0).view(-1, 1, 1, 1)
        seq = (hs * w).sum(dim=0)
        m = seq.mean(dim=1)
        s = torch.sqrt(seq.var(dim=1, unbiased=False) + 1e-6)
        feat = self.proj(torch.cat([m, s, f_aux], dim=-1))
        return feat, self.source_head(feat).squeeze(-1), self.effect_head(feat), self.strength_head(feat)


def assert_no_conv_integer(onnx_path: Path) -> None:
    model = onnx.load(str(onnx_path), load_external_data=False)
    bad = [n.name for n in model.graph.node if n.op_type == "ConvInteger"]
    if bad:
        raise RuntimeError(f"Android 门禁拦截: {onnx_path.name} 包含不支持的 ConvInteger 节点 ({len(bad)} 个)")


def convert_to_fp16_weights(fp32_path: Path, fp16_path: Path) -> None:
    """将 ONNX 权重与算子转换为 FP16（保留输入输出为 FP32，兼容 Android ORT/NNAPI/XNNPACK）。"""
    from onnxruntime.transformers.float16 import convert_float_to_float16

    m = onnx.load(str(fp32_path))
    m16 = convert_float_to_float16(m, keep_io_types=True, disable_shape_infer=True)
    onnx.save(m16, str(fp16_path))
    assert_no_conv_integer(fp16_path)


def quantize_matmul_only(fp32_path: Path, mm8_path: Path) -> None:
    """仅对 MatMul/Gemm 做动态 INT8 量化，彻底避免产生 ConvInteger 节点。"""
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(mm8_path),
        op_types_to_quantize=["MatMul", "Gemm"],
        weight_type=QuantType.QUInt8,
    )
    assert_no_conv_integer(mm8_path)


def verify_ort_cpu(onnx_path: Path, feed: dict) -> float:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    sess.run(None, feed)
    return onnx_path.stat().st_size / (1024 * 1024)


def main() -> None:
    out_dir = ROOT / ".tmp/v31_proto_bench"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.onnx*"):
        old.unlink()

    dummy_img = torch.randn(1, 3, 224, 224)
    dummy_wav = torch.randn(1, 48000)

    vis_specs = [
        ("v31_vis_convnext_tiny", "convnext_tiny.fb_in22k_ft_in1k", True, False),
        ("v31_vis_dinov2_small", "vit_small_patch14_reg4_dinov2.lvd142m", True, True),
        ("v31_vis_convnext_small", "convnext_small.fb_in22k_ft_in1k", True, False),
    ]
    for tag, bb, do_fp16, do_mm8 in vis_specs:
        m = VisionProtoWrapper(bb, img_size=224).eval()
        n_m = sum(p.numel() for p in m.parameters()) / 1e6
        fp32_p = out_dir / f"{tag}_fp32.onnx"
        torch.onnx.export(
            m,
            (dummy_img,),
            str(fp32_p),
            input_names=["img"],
            output_names=["feat_v", "logit_source", "logit_effect", "logit_strength"],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
        assert_no_conv_integer(fp32_p)
        mb32 = verify_ort_cpu(fp32_p, {"img": dummy_img.numpy()})
        print(f"[VIS] {tag:24s} ({n_m:5.2f}M) FP32={mb32:6.2f} MB", flush=True)
        if do_fp16:
            p16 = out_dir / f"{tag}_fp16.onnx"
            convert_to_fp16_weights(fp32_p, p16)
            mb16 = verify_ort_cpu(p16, {"img": dummy_img.numpy()})
            print(f"      -> {p16.name:36s} {mb16:6.2f} MB (OK, 0 ConvInteger)", flush=True)
        if do_mm8:
            pm8 = out_dir / f"{tag}_mm8.onnx"
            quantize_matmul_only(fp32_p, pm8)
            mb8 = verify_ort_cpu(pm8, {"img": dummy_img.numpy()})
            print(f"      -> {pm8.name:36s} {mb8:6.2f} MB (OK, 0 ConvInteger)", flush=True)
        fp32_p.unlink()  # 真机测速包只留紧凑 FP16/MM8 版

    for n_layers in (2, 4, 6):
        tag = f"v31_aud_wavlm{n_layers}l"
        m = WavLMPrunedProtoWrapper(num_layers=n_layers).eval()
        n_m = sum(p.numel() for p in m.parameters()) / 1e6
        fp32_p = out_dir / f"{tag}_fp32.onnx"
        torch.onnx.export(
            m,
            (dummy_wav,),
            str(fp32_p),
            input_names=["wav"],
            output_names=["feat_a", "logit_source", "logit_effect", "logit_strength"],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
        assert_no_conv_integer(fp32_p)
        mb32 = verify_ort_cpu(fp32_p, {"wav": dummy_wav.numpy()})
        print(f"[AUD] {tag:24s} ({n_m:5.2f}M) FP32={mb32:6.2f} MB", flush=True)
        pm8 = out_dir / f"{tag}_mm8.onnx"
        quantize_matmul_only(fp32_p, pm8)
        mb8 = verify_ort_cpu(pm8, {"wav": dummy_wav.numpy()})
        print(f"      -> {pm8.name:36s} {mb8:6.2f} MB (OK, 0 ConvInteger)", flush=True)
        if n_layers == 4:
            p16 = out_dir / f"{tag}_fp16.onnx"
            convert_to_fp16_weights(fp32_p, p16)
            mb16 = verify_ort_cpu(p16, {"wav": dummy_wav.numpy()})
            print(f"      -> {p16.name:36s} {mb16:6.2f} MB (OK, 0 ConvInteger)", flush=True)
        fp32_p.unlink()

    print("\nALL PROTO BENCH MODELS READY ->", out_dir)


if __name__ == "__main__":
    main()
