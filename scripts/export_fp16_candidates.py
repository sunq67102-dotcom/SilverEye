"""将 SilverEye v2.1 FP32 视觉/声学分支转换为标准 FP16（保持 FP32 I/O）并校验数值误差。"""
import os
from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper, TensorProto, helper
import onnxruntime as ort


def convert_weights_and_graph_fp16(src_path: Path, dst_path: Path) -> None:
    try:
        from onnxconverter_common import float16
        model = onnx.load(str(src_path))
        fp16_model = float16.convert_float_to_float16(
            model,
            keep_io_types=True,
            disable_shape_infer=False,
            op_block_list=["LayerNormalization", "Resize", "Softmax", "ReduceMean", "Pow", "Sqrt"],
        )
        onnx.save(fp16_model, str(dst_path))
        print(f"[onnxconverter_common] saved {dst_path} ({dst_path.stat().st_size / 1e6:.2f} MB)")
        return
    except ImportError:
        pass

    # 若未安装 onnxconverter_common，则使用纯 onnx 实现安全 FP16 权重量化（存储减半，加载后反量化为 FP32，或保留 FP16 权重 Cast）
    model = onnx.load(str(src_path))
    graph = model.graph
    cast_nodes = []
    converted = 0
    for init in graph.initializer:
        if init.data_type == TensorProto.FLOAT and len(init.dims) >= 2:
            arr = numpy_helper.to_array(init)
            if arr.size >= 256:
                orig_name = init.name
                fp16_name = orig_name + "__fp16"
                arr16 = np.clip(arr, -65000.0, 65000.0).astype(np.float16)
                init.CopyFrom(numpy_helper.from_array(arr16, name=fp16_name))
                cast_nodes.append(
                    helper.make_node("Cast", inputs=[fp16_name], outputs=[orig_name], to=TensorProto.FLOAT, name=f"cast_{converted}")
                )
                converted += 1
    # 将 Cast 节点放到图最前面（ORT 图优化会将其折叠或由 XNNPACK 直接执行 FP16 权重推理）
    new_nodes = cast_nodes + list(graph.node)
    del graph.node[:]
    graph.node.extend(new_nodes)
    onnx.save(model, str(dst_path))
    print(f"[pure-onnx fp16-weights] saved {dst_path} ({dst_path.stat().st_size / 1e6:.2f} MB, {converted} tensors)")


def verify_pair(fp32_path: Path, cand_path: Path, feeds: dict) -> None:
    s0 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    s1 = ort.InferenceSession(str(cand_path), providers=["CPUExecutionProvider"])
    o0 = s0.run(None, feeds)
    o1 = s1.run(None, feeds)
    diffs = [float(np.max(np.abs(a - b))) for a, b in zip(o0, o1)]
    print(f"  verify {cand_path.name}: max_abs_diff={diffs}")


def main():
    root = Path(r"D:\SilverEye-Workspace")
    src_dir = root / "checkpoints" / "onnx_export"
    out_dir = root / "checkpoints" / "onnx_export_fp16"
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)

    v_src = src_dir / "vision_branch.onnx"
    v_dst = out_dir / "vision_branch.onnx"
    convert_weights_and_graph_fp16(v_src, v_dst)
    verify_pair(
        v_src,
        v_dst,
        {
            "img": rng.standard_normal((1, 3, 224, 224)).astype(np.float32),
            "q_v": rng.uniform(0.1, 0.9, (1, 5)).astype(np.float32),
        },
    )

    a_src = src_dir / "audio_branch.onnx"
    a_dst = out_dir / "audio_branch.onnx"
    convert_weights_and_graph_fp16(a_src, a_dst)
    verify_pair(
        a_src,
        a_dst,
        {
            "spec": rng.standard_normal((1, 3, 80, 300)).astype(np.float32),
            "q_a": rng.uniform(0.1, 0.9, (1, 5)).astype(np.float32),
        },
    )


if __name__ == "__main__":
    main()
