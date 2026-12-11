"""Jetson Orin Nano CUDA benchmark: LaneCNN alone vs LaneCNN+SignCNN (sync and async observer)."""

from __future__ import annotations

import argparse
import json
import pathlib
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from ml.lane.model import LaneCNN
from ml.signs.decode import decode_predictions
from ml.signs.model import SignCNN
from ml.signs.preprocess import preprocess_bgr_to_tensor
from ml.signs.runtime_observer import CrosswalkObserver, StopSignObserver


def pct(vals: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(vals, dtype=np.float64), q)) if vals else 0.0


def load_lane_cuda_fp32(ckpt_path: Path, device: torch.device):
    if pathlib.os.name != "nt":
        pathlib.WindowsPath = pathlib.PosixPath  # type: ignore[misc]
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ca = ckpt.get("args", {})
    img_w = int(ca.get("img_width", 224))
    img_h = int(ca.get("img_height", 128))
    crop_top_frac = float(ca.get("crop_top_frac", 0.15))
    sd = ckpt["model_state"]
    hw = sd.get("regressor.4.weight")
    has_val = bool(ca.get("predict_validity", False)) or (hw is not None and hw.shape[0] == 3)
    model = LaneCNN(dropout=0.0, predict_validity=has_val)
    model.load_state_dict(sd)
    model = model.to(device=device, dtype=torch.float32)
    model.eval()
    return model, img_w, img_h, crop_top_frac, has_val


def load_sign_cuda_fp32(ckpt_path: Path, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = SignCNN(
        num_classes=int(ckpt.get("num_classes", 1)),
        base_channels=int(ckpt.get("base_channels", 24)),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device=device, dtype=torch.float32)
    model.eval()
    return model, int(ckpt["input_w"]), int(ckpt["input_h"]), float(ckpt.get("conf_thresh", 0.5)), float(ckpt.get("nms_iou", 0.45))


def preprocess_lane(bgr: np.ndarray, img_w: int, img_h: int, crop_top_frac: float) -> torch.Tensor:
    h = bgr.shape[0]
    ct = int(round(h * crop_top_frac))
    cropped = bgr[ct:, :] if ct > 0 else bgr
    rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (img_w, img_h), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(resized).permute(2, 0, 1).float().unsqueeze(0).div_(255.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lane-ckpt", type=Path, required=True)
    parser.add_argument("--sign-ckpt", type=Path, required=True)
    parser.add_argument("--crosswalk-ckpt", type=Path, default=None)
    parser.add_argument("--frames", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--sample-image", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required on Jetson. No silent CPU fallback.")
    device = torch.device("cuda:0")

    if args.sample_image and args.sample_image.exists():
        base_frame = cv2.imread(str(args.sample_image))
        if base_frame.shape[:2] != (720, 1280):
            base_frame = cv2.resize(base_frame, (1280, 720))
        frame_source = str(args.sample_image)
    else:
        rng = np.random.default_rng(42)
        base_frame = rng.integers(0, 255, size=(720, 1280, 3), dtype=np.uint8)
        frame_source = "synthetic_1280x720"

    lane_model, lw, lh, lcrop, lval = load_lane_cuda_fp32(args.lane_ckpt, device)
    sign_model, sw, sh, sthr, snms = load_sign_cuda_fp32(args.sign_ckpt, device)

    lane_param_dev = str(next(lane_model.parameters()).device)
    sign_param_dev = str(next(sign_model.parameters()).device)
    assert lane_param_dev.startswith("cuda") and sign_param_dev.startswith("cuda")

    # Warmup both models on cuda:0
    with torch.inference_mode():
        lx = preprocess_lane(base_frame, lw, lh, lcrop).to(device=device, dtype=torch.float32)
        sx_t, _ = preprocess_bgr_to_tensor(base_frame, sw, sh)
        sx = sx_t.unsqueeze(0).to(device=device, dtype=torch.float32)
        lane_inp_dev = str(lx.device)
        sign_inp_dev = str(sx.device)
        for _ in range(args.warmup):
            _ = lane_model(lx)
            _ = sign_model(sx)
        torch.cuda.synchronize(device)

    # Scenario A: LaneCNN alone on cuda:0
    torch.cuda.reset_peak_memory_stats(device)
    lane_only_gpu_ms = []
    lane_only_total_ms = []
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    t_a0 = time.perf_counter()
    with torch.inference_mode():
        for _ in range(args.frames):
            t0 = time.perf_counter()
            inp = preprocess_lane(base_frame, lw, lh, lcrop).to(device=device, dtype=torch.float32)
            ev0.record()
            out = lane_model(inp)
            ev1.record()
            torch.cuda.synchronize(device)
            _ = out[0].cpu().numpy()
            lane_only_gpu_ms.append(float(ev0.elapsed_time(ev1)))
            lane_only_total_ms.append((time.perf_counter() - t0) * 1000.0)
    t_a_elapsed = time.perf_counter() - t_a0
    mem_a_alloc_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    mem_a_res_mb = torch.cuda.max_memory_reserved(device) / (1024 * 1024)

    # Scenario B: LaneCNN + SignCNN synchronous on cuda:0
    torch.cuda.reset_peak_memory_stats(device)
    dual_lane_gpu_ms = []
    dual_sign_gpu_ms = []
    dual_total_ms = []
    t_b0 = time.perf_counter()
    with torch.inference_mode():
        for _ in range(args.frames):
            t0 = time.perf_counter()
            linp = preprocess_lane(base_frame, lw, lh, lcrop).to(device=device, dtype=torch.float32)
            ev0.record()
            lout = lane_model(linp)
            ev1.record()
            torch.cuda.synchronize(device)
            _ = lout[0].cpu().numpy()
            dual_lane_gpu_ms.append(float(ev0.elapsed_time(ev1)))

            sinp_t, _ = preprocess_bgr_to_tensor(base_frame, sw, sh)
            sinp = sinp_t.unsqueeze(0).to(device=device, dtype=torch.float32)
            ev0.record()
            sout = sign_model(sinp)
            ev1.record()
            torch.cuda.synchronize(device)
            _ = decode_predictions(sout, stride=8, input_w=sw, input_h=sh, conf_thresh=sthr, nms_iou=snms)
            dual_sign_gpu_ms.append(float(ev0.elapsed_time(ev1)))
            dual_total_ms.append((time.perf_counter() - t0) * 1000.0)
    t_b_elapsed = time.perf_counter() - t_b0
    mem_b_alloc_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    mem_b_res_mb = torch.cuda.max_memory_reserved(device) / (1024 * 1024)

    # Scenario C: LaneCNN main loop + async StopSignObserver (latest-frame slot, 30 FPS camera pacing)
    del sign_model
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    observer = StopSignObserver(args.sign_ckpt, enabled=True, device_str="cuda:0")
    async_lane_total_ms = []
    async_lane_gpu_ms = []
    t_c0 = time.perf_counter()
    with torch.inference_mode():
        for fid in range(args.frames):
            t0 = time.perf_counter()
            now_m = time.monotonic()
            observer.submit(fid, now_m, base_frame)
            linp = preprocess_lane(base_frame, lw, lh, lcrop).to(device=device, dtype=torch.float32)
            ev0.record()
            lout = lane_model(linp)
            ev1.record()
            torch.cuda.synchronize(device)
            _ = lout[0].cpu().numpy()
            async_lane_gpu_ms.append(float(ev0.elapsed_time(ev1)))
            async_lane_total_ms.append((time.perf_counter() - t0) * 1000.0)
    t_c_elapsed = time.perf_counter() - t_c0
    snap = observer.get_snapshot(args.frames - 1, time.monotonic())
    mem_c_alloc_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    mem_c_res_mb = torch.cuda.max_memory_reserved(device) / (1024 * 1024)
    observer.close()

    report = {
        "device_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "frame_source": frame_source,
        "frames": args.frames,
        "warmup": args.warmup,
        "verification": {
            "lane_ckpt": str(args.lane_ckpt),
            "lane_param_device": lane_param_dev,
            "lane_input_device": lane_inp_dev,
            "sign_ckpt": str(args.sign_ckpt),
            "sign_param_device": sign_param_dev,
            "sign_input_device": sign_inp_dev,
            "dtype": "fp32",
        },
        "lane_only_cuda": {
            "control_fps": round(args.frames / max(t_a_elapsed, 1e-6), 2),
            "gpu_ms_mean": round(float(np.mean(lane_only_gpu_ms)), 3),
            "gpu_ms_p50": round(pct(lane_only_gpu_ms, 50), 3),
            "gpu_ms_p95": round(pct(lane_only_gpu_ms, 95), 3),
            "loop_ms_p50": round(pct(lane_only_total_ms, 50), 3),
            "loop_ms_p95": round(pct(lane_only_total_ms, 95), 3),
            "peak_alloc_mb": round(mem_a_alloc_mb, 2),
            "peak_reserved_mb": round(mem_a_res_mb, 2),
        },
        "dual_sync_cuda": {
            "control_fps": round(args.frames / max(t_b_elapsed, 1e-6), 2),
            "lane_gpu_ms_p50": round(pct(dual_lane_gpu_ms, 50), 3),
            "lane_gpu_ms_p95": round(pct(dual_lane_gpu_ms, 95), 3),
            "sign_gpu_ms_p50": round(pct(dual_sign_gpu_ms, 50), 3),
            "sign_gpu_ms_p95": round(pct(dual_sign_gpu_ms, 95), 3),
            "loop_ms_p50": round(pct(dual_total_ms, 50), 3),
            "loop_ms_p95": round(pct(dual_total_ms, 95), 3),
            "peak_alloc_mb": round(mem_b_alloc_mb, 2),
            "peak_reserved_mb": round(mem_b_res_mb, 2),
        },
        "dual_async_observer_cuda": {
            "control_fps": round(args.frames / max(t_c_elapsed, 1e-6), 2),
            "lane_gpu_ms_p50": round(pct(async_lane_gpu_ms, 50), 3),
            "lane_gpu_ms_p95": round(pct(async_lane_gpu_ms, 95), 3),
            "loop_ms_p50": round(pct(async_lane_total_ms, 50), 3),
            "loop_ms_p95": round(pct(async_lane_total_ms, 95), 3),
            "sign_processed_frames": snap["processed_frames"],
            "sign_dropped_frames": snap["dropped_frames"],
            "sign_last_gpu_ms": snap["gpu_ms"],
            "sign_last_total_ms": snap["total_ms"],
            "peak_alloc_mb": round(mem_c_alloc_mb, 2),
            "peak_reserved_mb": round(mem_c_res_mb, 2),
        },
    }

    if args.crosswalk_ckpt is not None:
        cw_model, cw_w, cw_h, cw_thr, cw_nms = load_sign_cuda_fp32(args.crosswalk_ckpt, device)
        cw_param_dev = str(next(cw_model.parameters()).device)
        assert cw_param_dev.startswith("cuda")
        with torch.inference_mode():
            cwx_t, _ = preprocess_bgr_to_tensor(base_frame, cw_w, cw_h)
            cwx = cwx_t.unsqueeze(0).to(device=device, dtype=torch.float32)
            cw_inp_dev = str(cwx.device)
            for _ in range(args.warmup):
                _ = cw_model(cwx)
            torch.cuda.synchronize(device)

        # Reload sign_model for triple sync benchmark
        sign_model_t, sw, sh, sthr, snms = load_sign_cuda_fp32(args.sign_ckpt, device)
        torch.cuda.reset_peak_memory_stats(device)
        t_lane_gpu_ms, t_sign_gpu_ms, t_sign_total_ms = [], [], []
        t_cw_gpu_ms, t_cw_total_ms, t_loop_ms = [], [], []
        t_d0 = time.perf_counter()
        with torch.inference_mode():
            for _ in range(args.frames):
                t0 = time.perf_counter()
                linp = preprocess_lane(base_frame, lw, lh, lcrop).to(device=device, dtype=torch.float32)
                ev0.record()
                lout = lane_model(linp)
                ev1.record()
                torch.cuda.synchronize(device)
                _ = lout[0].cpu().numpy()
                t_lane_gpu_ms.append(float(ev0.elapsed_time(ev1)))

                ts0 = time.perf_counter()
                sinp_t, _ = preprocess_bgr_to_tensor(base_frame, sw, sh)
                sinp = sinp_t.unsqueeze(0).to(device=device, dtype=torch.float32)
                ev0.record()
                sout = sign_model_t(sinp)
                ev1.record()
                torch.cuda.synchronize(device)
                _ = decode_predictions(sout, stride=8, input_w=sw, input_h=sh, conf_thresh=sthr, nms_iou=snms)
                t_sign_gpu_ms.append(float(ev0.elapsed_time(ev1)))
                t_sign_total_ms.append((time.perf_counter() - ts0) * 1000.0)

                tc0 = time.perf_counter()
                cwinp_t, _ = preprocess_bgr_to_tensor(base_frame, cw_w, cw_h)
                cwinp = cwinp_t.unsqueeze(0).to(device=device, dtype=torch.float32)
                ev0.record()
                cwout = cw_model(cwinp)
                ev1.record()
                torch.cuda.synchronize(device)
                _ = decode_predictions(cwout, stride=8, input_w=cw_w, input_h=cw_h, conf_thresh=cw_thr, nms_iou=cw_nms)
                t_cw_gpu_ms.append(float(ev0.elapsed_time(ev1)))
                t_cw_total_ms.append((time.perf_counter() - tc0) * 1000.0)
                t_loop_ms.append((time.perf_counter() - t0) * 1000.0)
        t_d_elapsed = time.perf_counter() - t_d0
        mem_d_alloc_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        mem_d_res_mb = torch.cuda.max_memory_reserved(device) / (1024 * 1024)

        del sign_model_t, cw_model
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

        stop_obs = StopSignObserver(args.sign_ckpt, enabled=True, device_str="cuda:0")
        cw_obs = CrosswalkObserver(args.crosswalk_ckpt, enabled=True, device_str="cuda:0")
        ta_lane_gpu_ms, ta_lane_total_ms = [], []
        t_e0 = time.perf_counter()
        with torch.inference_mode():
            for fid in range(args.frames):
                t0 = time.perf_counter()
                now_m = time.monotonic()
                stop_obs.submit(fid, now_m, base_frame)
                cw_obs.submit(fid, now_m, base_frame)
                linp = preprocess_lane(base_frame, lw, lh, lcrop).to(device=device, dtype=torch.float32)
                ev0.record()
                lout = lane_model(linp)
                ev1.record()
                torch.cuda.synchronize(device)
                _ = lout[0].cpu().numpy()
                ta_lane_gpu_ms.append(float(ev0.elapsed_time(ev1)))
                ta_lane_total_ms.append((time.perf_counter() - t0) * 1000.0)
        t_e_elapsed = time.perf_counter() - t_e0
        stop_snap = stop_obs.get_snapshot(args.frames - 1, time.monotonic())
        cw_snap = cw_obs.get_snapshot(args.frames - 1, time.monotonic())
        mem_e_alloc_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        mem_e_res_mb = torch.cuda.max_memory_reserved(device) / (1024 * 1024)
        stop_obs.close()
        cw_obs.close()

        report["verification"]["crosswalk_ckpt"] = str(args.crosswalk_ckpt)
        report["verification"]["crosswalk_param_device"] = cw_param_dev
        report["verification"]["crosswalk_input_device"] = cw_inp_dev
        report["triple_sync_cuda"] = {
            "control_fps": round(args.frames / max(t_d_elapsed, 1e-6), 2),
            "lane_gpu_ms_p50": round(pct(t_lane_gpu_ms, 50), 3),
            "lane_gpu_ms_p95": round(pct(t_lane_gpu_ms, 95), 3),
            "sign_gpu_ms_p50": round(pct(t_sign_gpu_ms, 50), 3),
            "sign_gpu_ms_p95": round(pct(t_sign_gpu_ms, 95), 3),
            "sign_total_ms_p50": round(pct(t_sign_total_ms, 50), 3),
            "sign_total_ms_p95": round(pct(t_sign_total_ms, 95), 3),
            "crosswalk_gpu_ms_p50": round(pct(t_cw_gpu_ms, 50), 3),
            "crosswalk_gpu_ms_p95": round(pct(t_cw_gpu_ms, 95), 3),
            "crosswalk_total_ms_p50": round(pct(t_cw_total_ms, 50), 3),
            "crosswalk_total_ms_p95": round(pct(t_cw_total_ms, 95), 3),
            "loop_ms_p50": round(pct(t_loop_ms, 50), 3),
            "loop_ms_p95": round(pct(t_loop_ms, 95), 3),
            "peak_alloc_mb": round(mem_d_alloc_mb, 2),
            "peak_reserved_mb": round(mem_d_res_mb, 2),
        }
        report["triple_async_observer_cuda"] = {
            "control_fps": round(args.frames / max(t_e_elapsed, 1e-6), 2),
            "lane_gpu_ms_p50": round(pct(ta_lane_gpu_ms, 50), 3),
            "lane_gpu_ms_p95": round(pct(ta_lane_gpu_ms, 95), 3),
            "loop_ms_p50": round(pct(ta_lane_total_ms, 50), 3),
            "loop_ms_p95": round(pct(ta_lane_total_ms, 95), 3),
            "sign_processed_frames": stop_snap["processed_frames"],
            "sign_dropped_frames": stop_snap["dropped_frames"],
            "sign_last_gpu_ms": stop_snap["gpu_ms"],
            "sign_last_total_ms": stop_snap["total_ms"],
            "crosswalk_processed_frames": cw_snap["processed_frames"],
            "crosswalk_dropped_frames": cw_snap["dropped_frames"],
            "crosswalk_last_gpu_ms": cw_snap["gpu_ms"],
            "crosswalk_last_total_ms": cw_snap["total_ms"],
            "peak_alloc_mb": round(mem_e_alloc_mb, 2),
            "peak_reserved_mb": round(mem_e_res_mb, 2),
        }

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
