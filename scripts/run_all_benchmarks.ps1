$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent $PSScriptRoot
Set-Location $RootDir

$env:PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin;C:\TensorRT-10.16.1.11\bin;C:\TensorRT-10.16.1.11\lib;C:\Program Files\NVIDIA Corporation\Nsight Systems 2024.6.2\target-windows-x64;$env:PATH"

$exe = Join-Path $RootDir "build\AeroSort-RT.exe"
$nsys = "C:\Program Files\NVIDIA Corporation\Nsight Systems 2024.6.2\target-windows-x64\nsys.exe"
$ncu = "C:\Program Files\NVIDIA Corporation\Nsight Compute 2025.1.1\ncu.bat"

New-Item -ItemType Directory -Force -Path results, profiles | Out-Null

Write-Host "=== 1. Running C++ Benchmarks ==="
& $exe --mode sync_pageable --engine models/yolov8n_b1_fp16.engine --batch 1 --frames 120 --out results/cpp_sync_pageable.json
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $exe --mode sync_pinned --engine models/yolov8n_b1_fp16.engine --batch 1 --frames 120 --out results/cpp_sync_pinned.json
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $exe --mode sync_pinned --engine models/yolov8n_b1_fp32.engine --batch 1 --frames 120 --out results/cpp_sync_pinned_fp32.json
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $exe --mode async_streams --engine models/yolov8n_b1_fp16.engine --batch 1 --frames 120 --out results/cpp_async_streams.json
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $exe --mode cuda_graph --engine models/yolov8n_b1_fp16.engine --batch 1 --frames 120 --out results/cpp_cuda_graph.json --diverter-log results/diverter_log.json
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $exe --mode cuda_graph --engine models/yolov8n_b4_fp16.engine --batch 4 --frames 120 --out results/cpp_cuda_graph_b4.json
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== 2. Capturing Nsight Systems (nsys) ==="
& $nsys profile --trace=cuda,nvtx --stats=true --force-overwrite=true -o profiles/sync_pageable $exe --mode sync_pageable --engine models/yolov8n_b1_fp16.engine --batch 1 --frames 32 --out results/tmp_nsys_sync.json | Out-File -Encoding utf8 profiles/nsys_sync_pageable.txt
& $nsys profile --trace=cuda,nvtx --stats=true --force-overwrite=true -o profiles/async_streams $exe --mode async_streams --engine models/yolov8n_b1_fp16.engine --batch 1 --frames 32 --out results/tmp_nsys_async.json | Out-File -Encoding utf8 profiles/nsys_async_streams.txt
& $nsys profile --trace=cuda,nvtx --stats=true --force-overwrite=true -o profiles/cuda_graph $exe --mode cuda_graph --engine models/yolov8n_b1_fp16.engine --batch 1 --frames 32 --out results/tmp_nsys_graph.json | Out-File -Encoding utf8 profiles/nsys_cuda_graph.txt

Write-Host "=== 3. Capturing Nsight Compute (ncu) ==="
& $ncu --set full --kernel-name regex:preprocess_v1 --launch-count 4 --csv --log-file profiles/ncu_v1.csv $exe --mode sync_pageable --engine models/yolov8n_b1_fp16.engine --batch 1 --frames 16 --out results/tmp_ncu_v1.json
& $ncu --set full --kernel-name regex:preprocess_v2 --launch-count 4 --csv --log-file profiles/ncu_v2.csv $exe --mode sync_pinned --engine models/yolov8n_b1_fp16.engine --batch 1 --frames 16 --out results/tmp_ncu_v2.json
& $ncu --set full --kernel-name regex:decode_yolov8 --launch-count 4 --csv --log-file profiles/ncu_decode.csv $exe --mode sync_pinned --engine models/yolov8n_b1_fp16.engine --batch 1 --frames 16 --out results/tmp_ncu_dec.json
& $ncu --set full --kernel-name regex:gpu_nms --launch-count 4 --csv --log-file profiles/ncu_nms.csv $exe --mode sync_pinned --engine models/yolov8n_b1_fp16.engine --batch 1 --frames 16 --out results/tmp_ncu_nms.json

Write-Host "=== 4. Aggregating Results & Rendering Demo ==="
python scripts/render_demo.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "All benchmarks, profiles, charts, and demo video complete."
