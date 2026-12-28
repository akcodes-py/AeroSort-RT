# AeroSort-RT

A real-time **C++17 + CUDA + TensorRT 10.16** multi-camera waste sorting pipeline engineered for Material Recovery Facility (MRF) conveyor automation on a **4 GB NVIDIA GeForce GTX 1650** (Native Windows 11).

- **240.14 FPS** (`4.06 ms` single-stream GPU p50, `4.94 ms` p99, `16.45 ms` 4-cam host step p50, **100.0% SLA** $\le 15\text{ ms}$) with **4 concurrent camera streams + CUDA Graphs** (**10.40x** over PyTorch GPU FP32 b1, **26.51x** over PyTorch CPU FP32 b1).
- **300.04 FPS** (`13.05 ms` GPU p50, `13.07 ms` 4-cam host step p50) at **Batch-4 FP16 + CUDA Graphs** (**12.99x** over PyTorch GPU b1, **33.12x** over PyTorch CPU b1).
- **Zero OpenCV C++ dependencies**, zero dynamic `cudaMalloc`/`cudaFree` inside the inference loop, and **966.45 MiB** peak VRAM (< 2.5 GB ceiling).

---

## 1080p 4-Camera Demo

https://github.com/user-attachments/assets/2388abb1-f91b-4383-bfbb-5257c5fc89f6

Local copy: [`results/demo_4cam_sorting.mp4`](results/demo_4cam_sorting.mp4)

---

## MRF Problem Statement & SLA

On a **$2.0\text{ m/s}$** industrial conveyor belt, pneumatic air-jet diverters have a **$3\text{ cm}$** physical blast tolerance window:

$$
L_{\text{SLA}} = \frac{0.03\text{ m}}{2.0\text{ m/s}} = 15.0\text{ ms}
$$

PyTorch CPU (`110.38 ms`) and PyTorch GPU (`43.30 ms`) miss every single air-jet window. This system fuses GPU letterbox preprocessing, TensorRT 10.16 FP16 inference (`enqueueV3`), GPU anchor decoding, and shared-memory bitmask NMS inside **CUDA Graphs** to achieve **`4.94 ms` p99** single-stream GPU latency (`b=1`) and **`13.07 ms` p50** 4-camera batch wall-clock latency (`b=4`).

---

## System Architecture

```mermaid
flowchart LR
    A[4x Camera Frames 1280x720 BGR uint8] --> B[PinnedBuffer cudaMallocHost]
    B -->|cudaMemcpyAsync H2D| C[preprocess_v2_fused RGB CHW 640x640]
    C --> D[TensorRT 10.16 FP16 enqueueV3]
    D --> E[decode_yolov8_kernel + atomicAdd]
    E --> F[gpu_nms_kernel Shared-Mem Bitmask]
    F -->|~1 KB D2H| G[DiverterSimulator IoU Tracker + Air-Jet SLA]
```

---

## Measured Benchmarks (GTX 1650, `sm_75`, 480 Frames @ `1280x720`)

| Pipeline / Mode | Precision | Batch | FPS | Per-Job Mean (ms) | Per-Job p50 (ms) | Per-Job p99 (ms) | 4-Cam Host Step p50 (ms) | SLA <= 15 ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch CPU | FP32 | 1 | `9.06` | `110.38` | `108.24` | `145.97` | — | 0% |
| PyTorch GPU | FP32 | 1 | `23.10` | `43.30` | `41.03` | `65.26` | — | 0% |
| PyTorch GPU | FP32 | 4 | `47.54` | `84.14` | `80.68` | `111.21` | `80.68` | 0% |
| C++ TRT `sync_pageable` (v1) | FP16 | 1 | `208.51` | `4.79` | `4.65` | `6.59` | `18.69` | `100.0%` |
| C++ TRT `sync_pinned` (v2) | FP32 | 1 | `151.36` | `6.60` | `6.54` | `7.74` | `26.20` | `100.0%` |
| C++ TRT `sync_pinned` (v2) | FP16 | 1 | `211.58` | `4.72` | `4.48` | `8.11` | `18.09` | `100.0%` |
| C++ TRT `async_streams` | FP16 | 1 | `222.92` | `4.40` | `4.30` | `5.33` | `17.47` | `100.0%` |
| **C++ TRT `cuda_graph` (Low-Jitter Stream)** | **FP16** | **1** | **`240.14`** | **`4.08`** | **`4.06`** | **`4.94`** | **`16.45`** | **`100.0%`** |
| **C++ TRT `cuda_graph` (Peak 4-Cam Batch)** | **FP16** | **4** | **`300.04`** | **`13.31`** | **`13.05`** | **`15.65`** | **`13.07`** | **`86.8%`** |

> **Measurement Note:** For `b=1` (`async_streams`/`cuda_graph`), `Per-Job` latency is single-stream GPU execution time (`cudaEventElapsedTime`, `4.06 ms` p50), whereas `4-Cam Host Step` (`16.45 ms` p50) is full wall-clock time to finish all 4 cameras on one 14-SM GPU. For `b=4` (`cuda_graph`), all 4 cameras execute in one fused batch (`13.07 ms` host step p50, `300.04 FPS`), finishing all 4 simultaneous frames faster than `b=1` (`13.07 ms` vs `16.45 ms`) with `86.8%` of batches under `15 ms` (`p99 = 15.65 ms`).

![Throughput Comparison](results/chart_fps_comparison.png)
![Latency Breakdown](results/chart_latency_breakdown.png)

---

## Nsight Compute: Preprocessing Kernel v1 vs. v2

| NCU Metric (`--set full`) | `preprocess_v1_naive_kernel` | `preprocess_v2_fused_kernel` | Improvement |
|---|---|---|---|
| Duration | `79.81 us` (`79,808 ns`) | **`43.65 us`** (`43,648 ns`) | **1.83x faster** |
| L1/TEX Hit Rate | `38.83 %` | **`64.29 %`** | **+25.46 pp** |
| L2 Hit Rate | `47.79 %` | **`64.01 %`** | **+16.22 pp** |
| Achieved Occupancy | `81.11 %` | **`83.78 %`** | **+2.67 pp** |

![Kernel v1 vs v2](results/chart_v1_vs_v2_kernel.png)

- **GPU Postprocessing (`ncu`):** `decode_yolov8_kernel` (`21.54 us`, `90.86%` DRAM) + `gpu_nms_kernel` (`15.14 us`, `0.30%` DRAM in shared memory) reduces D2H transfer from `2.82 MB/frame` to **`~1 KB/frame`** (`0.271 MB` across 264 calls in `nsys`).
- **CUDA Graphs (`nsys`):** Eliminates Windows WDDM submission overhead, dropping `cudaLaunchKernel` calls from `8,619` (`sync_pageable`) to `1,339` (warmup only) + `128` `cudaGraphLaunch` calls.

---

## Hardware Disclosure & Cloud Scaling Notes

- **Local GPU:** `NVIDIA GeForce GTX 1650` (Turing `sm_75`, TU117, 14 SMs, 896 CUDA cores, `192.03 GB/s` GDDR6, `4095.75 MiB` VRAM, **no Tensor Cores**).
- **Cloud / Edge Scaling:** The exact same TensorRT 10.16 + CUDA Graph codebase scales directly to **Tesla T4 / L4** or **Jetson Orin**, unlocking hardware Tensor Cores (FP16 + INT8 calibration) to support 55+ MRF waste streams.

---

## 1-Command Reproduction (Windows 11 + PowerShell)

```powershell
# 1. Build all C++/CUDA targets (auto-loads VS 2022 vcvars64 + Ninja + CUDA 12.8 + TensorRT 10.16)
.\scripts\build.ps1

# 2. Export ONNX/TensorRT engines, generate 4-camera dataset, and run PyTorch baseline
python scripts/export_model.py
python scripts/generate_belt.py
python scripts/baseline_pytorch.py

# 3. Run unit tests
.\build\test_preprocess.exe
.\build\test_postprocess.exe

# 4. Run all C++ benchmarks, Nsight Systems/Compute captures, charts, and 1080p demo MP4
.\scripts\run_all_benchmarks.ps1
```
