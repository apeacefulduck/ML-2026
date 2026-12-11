"""Reusable TensorRT 10.x GPU inference runner using cuda.bindings.runtime.

Designed for Jetson Orin (and any TensorRT 10+ target) with zero PyTorch CUDA
runtime dependency, suitable for LaneCNN, SignCNN, and future vision models.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import tensorrt as trt
from cuda.bindings import runtime as cudart


def _check_cuda(result: Any, action: str) -> Any:
    """Validate cuda.bindings.runtime return tuple and raise on non-success."""
    if isinstance(result, tuple):
        err = result[0]
        rest = result[1:] if len(result) > 2 else (result[1] if len(result) == 2 else None)
    else:
        err = result
        rest = None
    if err != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(f"CUDA error during {action}: {err}")
    return rest


class TRTEngine:
    """Thread-safe-per-instance TensorRT 10.x synchronous/stream execution wrapper."""

    def __init__(self, engine_path: Path, warmup_runs: int = 5) -> None:
        self.engine_path = Path(engine_path)
        if not self.engine_path.exists():
            raise FileNotFoundError(f"TensorRT engine not found: {self.engine_path}")

        self._logger = trt.Logger(trt.Logger.WARNING)
        self._runtime = trt.Runtime(self._logger)
        with self.engine_path.open("rb") as f:
            engine_bytes = f.read()

        self._engine = self._runtime.deserialize_cuda_engine(engine_bytes)
        if self._engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {self.engine_path}")

        self._context = self._engine.create_execution_context()
        if self._context is None:
            raise RuntimeError(f"Failed to create TensorRT execution context: {self.engine_path}")

        self._stream = _check_cuda(cudart.cudaStreamCreate(), "cudaStreamCreate")

        self.input_names: List[str] = []
        self.output_names: List[str] = []
        self.tensor_specs: Dict[str, Tuple[Tuple[int, ...], np.dtype]] = {}
        self._device_ptrs: Dict[str, int] = {}
        self._host_outputs: Dict[str, np.ndarray] = {}

        for idx in range(self._engine.num_io_tensors):
            name = self._engine.get_tensor_name(idx)
            mode = self._engine.get_tensor_mode(name)
            shape = tuple(int(d) for d in self._engine.get_tensor_shape(name))
            if any(d < 0 for d in shape):
                raise ValueError(
                    f"Dynamic tensor shape {shape} for '{name}' is not supported without explicit profile."
                )
            np_dtype = np.dtype(trt.nptype(self._engine.get_tensor_dtype(name)))
            nbytes = int(np.prod(shape)) * np_dtype.itemsize

            dev_ptr = _check_cuda(cudart.cudaMalloc(nbytes), f"cudaMalloc({name}, {nbytes}B)")
            self._device_ptrs[name] = int(dev_ptr)
            self._context.set_tensor_address(name, int(dev_ptr))
            self.tensor_specs[name] = (shape, np_dtype)

            if mode == trt.TensorIOMode.INPUT:
                self.input_names.append(name)
            else:
                self.output_names.append(name)
                self._host_outputs[name] = np.empty(shape, dtype=np_dtype)

        if not self.input_names or not self.output_names:
            raise RuntimeError(
                f"Invalid TensorRT engine IO tensors (inputs={self.input_names}, outputs={self.output_names})"
            )

        self._closed = False
        if warmup_runs > 0:
            dummy_inputs = {
                name: np.zeros(self.tensor_specs[name][0], dtype=self.tensor_specs[name][1])
                for name in self.input_names
            }
            for _ in range(warmup_runs):
                self.infer_dict(dummy_inputs)

    @property
    def primary_input_shape(self) -> Tuple[int, ...]:
        """Return expected shape of the first input tensor."""
        return self.tensor_specs[self.input_names[0]][0]

    @property
    def primary_output_shape(self) -> Tuple[int, ...]:
        """Return expected shape of the first output tensor."""
        return self.tensor_specs[self.output_names[0]][0]

    def infer_dict(self, inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Run inference on named input arrays and return a dict of output arrays."""
        if self._closed:
            raise RuntimeError("TRTEngine has been closed.")

        for name in self.input_names:
            if name not in inputs:
                raise KeyError(f"Missing input tensor '{name}' for TensorRT engine.")
            expected_shape, expected_dtype = self.tensor_specs[name]
            arr = np.ascontiguousarray(inputs[name], dtype=expected_dtype)
            if arr.shape != expected_shape:
                raise ValueError(f"Input '{name}' shape {arr.shape} != expected {expected_shape}")
            _check_cuda(
                cudart.cudaMemcpyAsync(
                    self._device_ptrs[name],
                    arr.ctypes.data,
                    arr.nbytes,
                    cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
                    self._stream,
                ),
                f"cudaMemcpyAsync H2D ({name})",
            )

        ok = self._context.execute_async_v3(self._stream)
        if not ok:
            raise RuntimeError("TensorRT execute_async_v3 failed.")

        for name in self.output_names:
            out_arr = self._host_outputs[name]
            _check_cuda(
                cudart.cudaMemcpyAsync(
                    out_arr.ctypes.data,
                    self._device_ptrs[name],
                    out_arr.nbytes,
                    cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost,
                    self._stream,
                ),
                f"cudaMemcpyAsync D2H ({name})",
            )

        _check_cuda(cudart.cudaStreamSynchronize(self._stream), "cudaStreamSynchronize")
        return {name: self._host_outputs[name].copy() for name in self.output_names}

    def infer(self, x: np.ndarray) -> np.ndarray:
        """Run single-input, single-output inference and return output numpy array."""
        if len(self.input_names) != 1 or len(self.output_names) != 1:
            raise RuntimeError(
                f"infer() requires 1 input and 1 output; use infer_dict() instead "
                f"(inputs={self.input_names}, outputs={self.output_names})."
            )
        out = self.infer_dict({self.input_names[0]: x})
        return out[self.output_names[0]]

    def close(self) -> None:
        """Release allocated CUDA device buffers and stream."""
        if getattr(self, "_closed", True):
            return
        self._closed = True
        for ptr in self._device_ptrs.values():
            try:
                cudart.cudaFree(ptr)
            except Exception:
                pass
        self._device_ptrs.clear()
        if getattr(self, "_stream", None) is not None:
            try:
                cudart.cudaStreamDestroy(self._stream)
            except Exception:
                pass
            self._stream = None

    def __del__(self) -> None:
        self.close()
