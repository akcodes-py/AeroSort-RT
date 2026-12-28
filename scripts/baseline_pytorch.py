import json
import struct
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
BIN_PATH = ROOT / "assets" / "frames_4cam.bin"
PT_PATH = ROOT / "models" / "yolov8n.pt"
OUT_JSON = ROOT / "results" / "baseline_pytorch.json"


def load_frames_bin(path: Path):
    with open(path, "rb") as f:
        magic, num_cams, num_frames, width, height, channels = struct.unpack("<6I", f.read(24))
        assert magic == 0x57535434, f"Bad magic: {hex(magic)}"
        total = num_cams * num_frames
        frame_bytes = width * height * channels
        raw = np.frombuffer(f.read(total * frame_bytes), dtype=np.uint8)
        frames = raw.reshape((num_cams, num_frames, height, width, channels))
    return frames, num_cams, num_frames, width, height, channels


def letterbox_cpu(img_bgr: np.ndarray, size: int = 640) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    top = (size - nh) // 2
    left = (size - nw) // 2
    canvas[top : top + nh, left : left + nw] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    chw = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
    return chw


def run_benchmark(model_nn, frames_flat: np.ndarray, device: str, batch_size: int, warmup: int = 8):
    n = len(frames_flat)
    pre_ms, infer_ms, post_ms, total_ms = [], [], [], []
    torch_dev = torch.device(device)

    with torch.no_grad():
        for i in range(0, n, batch_size):
            batch_imgs = frames_flat[i : i + batch_size]
            if len(batch_imgs) < batch_size:
                break

            t0 = time.perf_counter()
            pre_list = [letterbox_cpu(img) for img in batch_imgs]
            inp_np = np.stack(pre_list, axis=0)
            inp_t = torch.from_numpy(inp_np).to(torch_dev)
            if device == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()

            preds = model_nn(inp_t)[0]
            if device == "cuda":
                torch.cuda.synchronize()
            t2 = time.perf_counter()

            # Simple CPU postprocess timing (copy + conf filter)
            preds_cpu = preds.detach().cpu().numpy()
            _ = (preds_cpu[:, 4:, :].max(axis=1) >= 0.45).sum()
            t3 = time.perf_counter()

            if i // batch_size >= warmup:
                pre_ms.append((t1 - t0) * 1000.0)
                infer_ms.append((t2 - t1) * 1000.0)
                post_ms.append((t3 - t2) * 1000.0)
                total_ms.append((t3 - t0) * 1000.0)

    total_arr = np.array(total_ms)
    mean_batch_ms = float(total_arr.mean())
    fps = (batch_size * 1000.0) / mean_batch_ms
    return {
        "device": device,
        "batch_size": batch_size,
        "measured_batches": len(total_ms),
        "fps": round(fps, 2),
        "latency_ms": {
            "mean": round(mean_batch_ms, 3),
            "p50": round(float(np.percentile(total_arr, 50)), 3),
            "p95": round(float(np.percentile(total_arr, 95)), 3),
            "p99": round(float(np.percentile(total_arr, 99)), 3),
        },
        "stage_mean_ms": {
            "preprocess_cpu": round(float(np.mean(pre_ms)), 3),
            "inference": round(float(np.mean(infer_ms)), 3),
            "postprocess_cpu": round(float(np.mean(post_ms)), 3),
        },
    }


def main() -> None:
    frames, num_cams, num_frames, w, h, c = load_frames_bin(BIN_PATH)
    # Interleave cameras: frame t across cams 0..3 -> 480 frames
    frames_flat = frames.transpose(1, 0, 2, 3, 4).reshape(-1, h, w, c)

    yolo_cpu = YOLO(str(PT_PATH))
    nn_cpu = yolo_cpu.model.eval().to("cpu")
    # Limit CPU benchmark to 40 frames (still representative, avoids multi-minute stall)
    res_cpu = run_benchmark(nn_cpu, frames_flat[:40], "cpu", batch_size=1, warmup=4)

    res_gpu_b1 = None
    res_gpu_b4 = None
    if torch.cuda.is_available():
        yolo_gpu = YOLO(str(PT_PATH))
        nn_gpu = yolo_gpu.model.eval().to("cuda")
        res_gpu_b1 = run_benchmark(nn_gpu, frames_flat, "cuda", batch_size=1, warmup=16)
        res_gpu_b4 = run_benchmark(nn_gpu, frames_flat, "cuda", batch_size=4, warmup=8)

    out = {
        "dataset": {
            "num_cams": num_cams,
            "num_frames_per_cam": num_frames,
            "total_frames": int(num_cams * num_frames),
            "resolution": f"{w}x{h}",
        },
        "pytorch_cpu_fp32_b1": res_cpu,
        "pytorch_gpu_fp32_b1": res_gpu_b1,
        "pytorch_gpu_fp32_b4": res_gpu_b4,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
