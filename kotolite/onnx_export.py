"""
Mixed-precision ONNX exporter for KotoLite:
- Quantizes KotoContextNet + TextEncoder + Flow + DurationPredictor to INT8 (dynamic QUInt8)
- Excludes the high-frequency-sensitive waveform decoder (/dec/) from INT8 quantization
  to prevent high-F0 voice cracking (especially on energetic/anime voices)
- Compresses remaining /dec/ FP32 weights to FP16 storage with on-the-fly FP16->FP32 Cast
  for universal mobile CPU/NPU compatibility (~82MB single-file ONNX)
"""
import re
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization import QuantType, quantize_dynamic

# HiFi-GAN last-2 high-sample-rate stages (22kHz / 44.1kHz) + output conv
HIGH_SR_DEC_PATTERN = re.compile(r"/dec/(ups\.(3|4)|resblocks\.(9|10|11|12|13|14)|conv_post)")


def compress_fp32_weights_to_fp16(
    in_path: str | Path,
    out_path: str | Path,
    min_numel: int = 256,
) -> tuple[int, float]:
    """Convert remaining FP32 initializers (>= min_numel) to FP16 storage with Cast(to=FLOAT)."""
    model = onnx.load(str(in_path))
    graph = model.graph

    converted = 0
    saved_bytes = 0
    cast_nodes = []
    name_remap: dict[str, str] = {}

    for init in list(graph.initializer):
        if init.data_type != TensorProto.FLOAT:
            continue
        arr = numpy_helper.to_array(init)
        if arr.size < min_numel:
            continue

        fp16_name = f"{init.name}_fp16"
        fp16_init = numpy_helper.from_array(arr.astype(np.float16), name=fp16_name)
        graph.initializer.remove(init)
        graph.initializer.append(fp16_init)

        cast_out = f"{init.name}_cast_fp32"
        cast_nodes.append(
            helper.make_node(
                "Cast",
                inputs=[fp16_name],
                outputs=[cast_out],
                to=TensorProto.FLOAT,
                name=f"KotoCastFP16_{converted}",
            )
        )
        name_remap[init.name] = cast_out
        converted += 1
        saved_bytes += arr.size * 2

    for node in graph.node:
        for i, inp in enumerate(node.input):
            if inp in name_remap:
                node.input[i] = name_remap[inp]

    for cn in reversed(cast_nodes):
        graph.node.insert(0, cn)

    onnx.save(model, str(out_path))
    return converted, saved_bytes / (1024 * 1024)


def quantize_mixed_int8_fp16dec(
    fp32_onnx_path: str | Path,
    out_onnx_path: str | Path,
    exclude_substring: str = "/dec/",
    dec_precision: str = "tiered",
) -> dict[str, float | int | str]:
    """
    Apply KotoLite's frequency-aware mixed-precision quantization:
    - dec_precision="fp16": All `/dec/` nodes stay in FP16 storage (~84 MB, safest for studio monitoring).
    - dec_precision="tiered": Front-3 low-SR `/dec/` stages are quantized to INT8; only the
      last-2 high-SR stages (ups.3/4, resblocks.9..14, conv_post) stay in FP16 (~73 MB, ~1.55x faster).
    """
    fp32_onnx_path = Path(fp32_onnx_path)
    out_onnx_path = Path(out_onnx_path)
    tmp_mixed = out_onnx_path.with_suffix(".tmp_mixed.onnx")

    proto = onnx.load(str(fp32_onnx_path))
    if dec_precision == "tiered":
        dec_nodes = [n.name for n in proto.graph.node if HIGH_SR_DEC_PATTERN.search(n.name)]
    elif dec_precision == "fp16":
        dec_nodes = [n.name for n in proto.graph.node if exclude_substring in n.name]
    else:
        raise ValueError(f"Unsupported dec_precision={dec_precision!r}; expected 'tiered' or 'fp16'.")

    if not dec_nodes:
        raise RuntimeError(
            f"No decoder nodes matched in {fp32_onnx_path} for dec_precision={dec_precision!r}. "
            "Refusing to quantize /dec/ to INT8 silently; check ONNX node naming."
        )

    quantize_dynamic(
        str(fp32_onnx_path),
        str(tmp_mixed),
        weight_type=QuantType.QUInt8,
        nodes_to_exclude=dec_nodes,
    )
    n_fp16, saved_mb = compress_fp32_weights_to_fp16(tmp_mixed, out_onnx_path)
    tmp_mixed.unlink(missing_ok=True)

    return {
        "dec_precision": dec_precision,
        "fp32_size_mb": round(fp32_onnx_path.stat().st_size / (1024 * 1024), 1),
        "final_size_mb": round(out_onnx_path.stat().st_size / (1024 * 1024), 1),
        "excluded_dec_nodes": len(dec_nodes),
        "fp16_converted_tensors": n_fp16,
        "fp16_saved_mb": round(saved_mb, 1),
    }
