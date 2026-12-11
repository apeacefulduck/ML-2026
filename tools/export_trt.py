"""Export PyTorch checkpoints (.pt) to ONNX and TensorRT FP16 engines (.engine).

Supports LaneCNN today and provides a clean model-builder registry for
upcoming models such as SignCNN.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn

from ml.lane.model import LaneCNN
from runtime.jetson.trt_engine import TRTEngine


class OnnxAdaptiveAvgPool2d(nn.Module):
    """ONNX-exportable replacement for nn.AdaptiveAvgPool2d (non-factor sizes)."""

    def __init__(self, output_size: Tuple[int, int] | int) -> None:
        super().__init__()
        if isinstance(output_size, int):
            self.output_size = (output_size, output_size)
        else:
            self.output_size = (int(output_size[0]), int(output_size[1]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ih, iw = int(x.shape[-2]), int(x.shape[-1])
        oh, ow = self.output_size
        rows = []
        for i in range(oh):
            h0 = (i * ih) // oh
            h1 = math.ceil(((i + 1) * ih) / oh)
            cols = []
            for j in range(ow):
                w0 = (j * iw) // ow
                w1 = math.ceil(((j + 1) * iw) / ow)
                cols.append(x[:, :, h0:h1, w0:w1].mean(dim=(-2, -1), keepdim=True))
            rows.append(torch.cat(cols, dim=-1))
        return torch.cat(rows, dim=-2)


def replace_adaptive_avg_pool2d(module: nn.Module) -> nn.Module:
    """Recursively replace nn.AdaptiveAvgPool2d with OnnxAdaptiveAvgPool2d."""
    for name, child in list(module.named_children()):
        if isinstance(child, nn.AdaptiveAvgPool2d):
            setattr(module, name, OnnxAdaptiveAvgPool2d(child.output_size))
        else:
            replace_adaptive_avg_pool2d(child)
    return module


def file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_lane_model(ckpt_path: Path) -> Tuple[nn.Module, Dict[str, Any]]:
    """Load LaneCNN checkpoint on CPU and extract its runtime metadata."""
    if pathlib.os.name != "nt":
        pathlib.WindowsPath = pathlib.PosixPath  # type: ignore[misc]

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt_args = ckpt.get("args", {})
    img_width = int(ckpt_args.get("img_width", 224))
    img_height = int(ckpt_args.get("img_height", 128))
    crop_top_frac = float(ckpt_args.get("crop_top_frac", 0.15))

    state_dict = ckpt["model_state"]
    head_weight = state_dict.get("regressor.4.weight")
    has_validity_head = bool(ckpt_args.get("predict_validity", False)) or (
        head_weight is not None and head_weight.shape[0] == 3
    )

    model = LaneCNN(dropout=0.2, predict_validity=has_validity_head)
    model.load_state_dict(state_dict)
    model.eval()

    meta: Dict[str, Any] = {
        "model_type": "lane",
        "img_width": img_width,
        "img_height": img_height,
        "crop_top_frac": crop_top_frac,
        "has_validity_head": has_validity_head,
        "input_shape": [1, 3, img_height, img_width],
    }
    return model, meta


MODEL_BUILDERS: Dict[str, Callable[[Path], Tuple[nn.Module, Dict[str, Any]]]] = {
    "lane": build_lane_model,
    # Future models (e.g., "sign": build_sign_model) register here.
}


def export_to_onnx(
    model: nn.Module,
    input_shape: Tuple[int, ...],
    onnx_path: Path,
    opset: int = 17,
) -> None:
    """Export an eval-mode PyTorch model to ONNX."""
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    replace_adaptive_avg_pool2d(model)
    dummy = torch.zeros(input_shape, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["output"],
        opset_version=opset,
        do_constant_folding=True,
        dynamo=False,
    )


def build_trt_engine(
    onnx_path: Path,
    engine_path: Path,
    fp16: bool = True,
    trtexec_bin: str = "/usr/bin/trtexec",
) -> None:
    """Build a TensorRT engine from ONNX using trtexec."""
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        trtexec_bin,
        f"--onnx={onnx_path}",
        f"--saveEngine={engine_path}",
    ]
    if fp16:
        cmd.append("--fp16")
    subprocess.run(cmd, check=True)


def verify_and_benchmark(
    model: nn.Module,
    engine_path: Path,
    input_shape: Tuple[int, ...],
    bench_runs: int = 200,
) -> Tuple[float, float]:
    """Verify TensorRT output accuracy against PyTorch and measure avg single-frame ms."""
    rng = np.random.default_rng(42)
    x_np = rng.random(input_shape, dtype=np.float32)
    with torch.no_grad():
        y_pt = model(torch.from_numpy(x_np)).numpy()

    trt_engine = TRTEngine(engine_path, warmup_runs=20)
    try:
        y_trt = trt_engine.infer(x_np)
        max_diff = float(np.abs(y_pt - y_trt).max())

        t0 = time.perf_counter()
        for _ in range(bench_runs):
            _ = trt_engine.infer(x_np)
        avg_ms = (time.perf_counter() - t0) / bench_runs * 1000.0
    finally:
        trt_engine.close()

    return max_diff, avg_ms


def main() -> None:
    parser = argparse.ArgumentParser(description="Export .pt checkpoint to .onnx and TensorRT .engine.")
    parser.add_argument("--ckpt", type=Path, required=True, help="Source PyTorch checkpoint (.pt).")
    parser.add_argument(
        "--model-type",
        choices=sorted(MODEL_BUILDERS.keys()),
        default="lane",
        help="Model architecture key.",
    )
    parser.add_argument("--onnx", type=Path, default=None, help="Output ONNX path (default: <ckpt_stem>.onnx).")
    parser.add_argument("--engine", type=Path, default=None, help="Output engine path (default: <ckpt_stem>.engine).")
    parser.add_argument("--fp32", action="store_true", help="Disable FP16 and build FP32 engine.")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version.")
    parser.add_argument("--trtexec", type=str, default="/usr/bin/trtexec", help="Path to trtexec binary.")
    parser.add_argument("--bench-runs", type=int, default=200, help="Number of benchmark iterations.")
    args = parser.parse_args()

    if not args.ckpt.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.ckpt}")

    onnx_path = args.onnx or args.ckpt.with_suffix(".onnx")
    engine_path = args.engine or args.ckpt.with_suffix(".engine")
    meta_path = Path(f"{engine_path}.json")

    model, meta = MODEL_BUILDERS[args.model_type](args.ckpt)
    input_shape = tuple(int(d) for d in meta["input_shape"])

    print(f"[1/4] Exporting ONNX -> {onnx_path} (input={input_shape}, opset={args.opset})")
    export_to_onnx(model, input_shape, onnx_path, opset=args.opset)

    fp16 = not args.fp32
    print(f"[2/4] Building TensorRT engine ({'FP16' if fp16 else 'FP32'}) -> {engine_path}")
    build_trt_engine(onnx_path, engine_path, fp16=fp16, trtexec_bin=args.trtexec)

    print(f"[3/4] Verifying & benchmarking ({args.bench_runs} runs)...")
    max_diff, avg_ms = verify_and_benchmark(model, engine_path, input_shape, bench_runs=args.bench_runs)

    meta["precision"] = "fp16" if fp16 else "fp32"
    meta["source_ckpt"] = str(args.ckpt)
    meta["source_sha256"] = file_sha256(args.ckpt)
    meta["onnx_path"] = str(onnx_path)
    meta["engine_path"] = str(engine_path)
    meta["max_abs_diff_vs_pytorch"] = round(max_diff, 6)
    meta["bench_avg_ms"] = round(avg_ms, 4)

    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[4/4] Done! Metadata -> {meta_path}")
    print(f"      max_abs_diff={max_diff:.6f} | single-frame GPU latency={avg_ms:.3f} ms")


if __name__ == "__main__":
    sys.exit(main())
