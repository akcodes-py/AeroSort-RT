import csv
import json
import shutil
import struct
import subprocess
from collections import defaultdict, deque
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
PROFILES = ROOT / "profiles"
BIN_PATH = ROOT / "assets" / "frames_4cam.bin"

CLASS_COLORS = {
    "PET_PLASTIC": (255, 180, 40),
    "GLASS": (255, 220, 0),
    "PP5_CUP": (210, 100, 255),
    "CARDBOARD": (60, 185, 255),
    "METAL": (210, 215, 220),
    "E_WASTE": (80, 80, 255),
}

QUAD_BORDERS = [
    (255, 190, 50),   # CAM 0
    (50, 220, 140),   # CAM 1
    (255, 130, 210),  # CAM 2
    (80, 180, 255),   # CAM 3
]

BELT_NAMES = ["BELT A", "BELT B", "BELT C", "BELT D"]


def parse_ncu_csv(csv_path: Path) -> dict:
    if not csv_path.exists():
        return {}
    metrics = {}
    with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
        lines = [ln for ln in f if not ln.startswith("==PROF==") and ln.strip()]
    reader = csv.DictReader(lines)
    for row in reader:
        kname = row.get("Kernel Name", "unknown")
        mname = row.get("Metric Name", "")
        mval = row.get("Metric Value", "").replace(",", "")
        munit = row.get("Metric Unit", "")
        if not mname or not mval:
            continue
        try:
            val = float(mval)
        except ValueError:
            continue
        metrics.setdefault(kname, {})[mname] = {"value": val, "unit": munit}
    return metrics


def summarize_ncu(metrics_by_kernel: dict) -> dict:
    out = {}
    wanted = [
        "Duration",
        "DRAM Throughput",
        "Achieved Occupancy",
        "Theoretical Occupancy",
        "Registers Per Thread",
        "Compute (SM) Throughput",
        "L1/TEX Hit Rate",
        "L2 Hit Rate",
    ]
    for kname, mdict in metrics_by_kernel.items():
        short = kname.split("(")[0].strip()
        summary = {}
        for k, v in mdict.items():
            for w in wanted:
                if w.lower() in k.lower():
                    summary[k] = v
        out[short] = summary
    return out


def aggregate_benchmarks():
    py_base = json.loads((RESULTS / "baseline_pytorch.json").read_text())
    cpp_files = {
        "cpp_sync_pageable_fp16_b1": RESULTS / "cpp_sync_pageable.json",
        "cpp_sync_pinned_fp16_b1": RESULTS / "cpp_sync_pinned.json",
        "cpp_sync_pinned_fp32_b1": RESULTS / "cpp_sync_pinned_fp32.json",
        "cpp_async_streams_fp16_b1": RESULTS / "cpp_async_streams.json",
        "cpp_cuda_graph_fp16_b1": RESULTS / "cpp_cuda_graph.json",
        "cpp_cuda_graph_fp16_b4": RESULTS / "cpp_cuda_graph_b4.json",
    }
    cpp_runs = {}
    for k, p in cpp_files.items():
        if p.exists():
            cpp_runs[k] = json.loads(p.read_text())

    bench = {"pytorch": py_base, "cpp_tensorrt": cpp_runs}
    (RESULTS / "benchmarks.json").write_text(json.dumps(bench, indent=2))

    ncu_v1 = summarize_ncu(parse_ncu_csv(PROFILES / "ncu_v1.csv"))
    ncu_v2 = summarize_ncu(parse_ncu_csv(PROFILES / "ncu_v2.csv"))
    ncu_dec = summarize_ncu(parse_ncu_csv(PROFILES / "ncu_decode.csv"))
    ncu_nms = summarize_ncu(parse_ncu_csv(PROFILES / "ncu_nms.csv"))
    ncu_post = {**ncu_dec, **ncu_nms}
    ncu_comp = {"v1_naive": ncu_v1, "v2_fused": ncu_v2, "postprocess": ncu_post}
    (RESULTS / "ncu_comparison.json").write_text(json.dumps(ncu_comp, indent=2))
    return bench, ncu_comp


def render_charts(bench: dict, ncu_comp: dict) -> None:
    plt.style.use("dark_background")

    labels, fps_vals = [], []
    py = bench["pytorch"]
    if py.get("pytorch_cpu_fp32_b1"):
        labels.append("PyTorch CPU\n(FP32 b1)")
        fps_vals.append(py["pytorch_cpu_fp32_b1"]["fps"])
    if py.get("pytorch_gpu_fp32_b1"):
        labels.append("PyTorch GPU\n(FP32 b1)")
        fps_vals.append(py["pytorch_gpu_fp32_b1"]["fps"])
    if py.get("pytorch_gpu_fp32_b4"):
        labels.append("PyTorch GPU\n(FP32 b4)")
        fps_vals.append(py["pytorch_gpu_fp32_b4"]["fps"])

    order = [
        ("cpp_sync_pageable_fp16_b1", "C++ Sync\nPageable v1"),
        ("cpp_sync_pinned_fp32_b1", "C++ Pinned\nFP32 b1"),
        ("cpp_sync_pinned_fp16_b1", "C++ Pinned\nFP16 v2"),
        ("cpp_async_streams_fp16_b1", "C++ 4-Stream\nAsync FP16"),
        ("cpp_cuda_graph_fp16_b1", "C++ CUDA\nGraph b1"),
        ("cpp_cuda_graph_fp16_b4", "C++ CUDA\nGraph b4"),
    ]
    for key, lbl in order:
        if key in bench["cpp_tensorrt"]:
            labels.append(lbl)
            fps_vals.append(bench["cpp_tensorrt"][key]["fps"])

    fig, ax = plt.subplots(figsize=(11, 5.5))
    colors = ["#6c757d"] * (len(labels) - len(order)) + ["#00b4d8", "#48cae4", "#00f5d4", "#38b000", "#ffd166", "#ff9f1c"]
    bars = ax.bar(labels, fps_vals, color=colors[: len(labels)])
    ax.set_ylabel("Throughput (FPS)")
    ax.set_title("GTX 1650 AeroSort-RT Throughput Progression (4-Camera Conveyor)")
    for b, v in zip(bars, fps_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + max(fps_vals) * 0.02, f"{v:.1f}", ha="center", fontsize=9, fontweight="bold")
    fig.tight_layout()
    fig.savefig(RESULTS / "chart_fps_comparison.png", dpi=150)
    plt.close(fig)

    lat_labels, p50s, p95s, p99s = [], [], [], []
    for key, lbl in order:
        if key in bench["cpp_tensorrt"]:
            lat = bench["cpp_tensorrt"][key]["latency_ms"]
            lat_labels.append(lbl)
            p50s.append(lat["p50"])
            p95s.append(lat["p95"])
            p99s.append(lat["p99"])

    x = np.arange(len(lat_labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - w, p50s, w, label="p50 (ms)", color="#00f5d4")
    ax.bar(x, p95s, w, label="p95 (ms)", color="#ffd166")
    ax.bar(x + w, p99s, w, label="p99 (ms)", color="#ef476f")
    ax.axhline(15.0, color="#ff4d6d", linestyle="--", linewidth=1.5, label="15 ms SLA (3 cm drift @ 2 m/s)")
    ax.set_xticks(x)
    ax.set_xticklabels(lat_labels)
    ax.set_ylabel("Latency (ms)")
    ax.set_title("End-to-End GPU Stream Latency Percentiles vs 15 ms Air-Jet SLA")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "chart_latency_breakdown.png", dpi=150)
    plt.close(fig)

    def pick_metric(ncu_dict, substr):
        for _, m in ncu_dict.items():
            for mk, mv in m.items():
                if substr.lower() in mk.lower():
                    val = mv["value"]
                    if substr.lower() == "duration" and mv.get("unit") == "ns":
                        val /= 1000.0
                    return val
        return 0.0

    v1_dur = pick_metric(ncu_comp["v1_naive"], "Duration")
    v2_dur = pick_metric(ncu_comp["v2_fused"], "Duration")
    v1_occ = pick_metric(ncu_comp["v1_naive"], "Achieved Occupancy")
    v2_occ = pick_metric(ncu_comp["v2_fused"], "Achieved Occupancy")
    v1_dram = pick_metric(ncu_comp["v1_naive"], "DRAM Throughput")
    v2_dram = pick_metric(ncu_comp["v2_fused"], "DRAM Throughput")

    fig, axes = plt.subplots(1, 3, figsize=(11, 4))
    pairs = [
        ("Kernel Duration (us, lower better)", [v1_dur, v2_dur], ["#ef476f", "#06d6a0"]),
        ("Achieved Occupancy (%)", [v1_occ, v2_occ], ["#ef476f", "#06d6a0"]),
        ("DRAM Throughput (%)", [v1_dram, v2_dram], ["#ef476f", "#06d6a0"]),
    ]
    for ax, (title, vals, cols) in zip(axes, pairs):
        bs = ax.bar(["v1 Naive", "v2 Fused"], vals, color=cols)
        ax.set_title(title, fontsize=10)
        for b, v in zip(bs, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + max(vals + [1]) * 0.03, f"{v:.2f}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULTS / "chart_v1_vs_v2_kernel.png", dpi=150)
    plt.close(fig)


def open_video_writer(out_path: Path, width: int, height: int, fps: float = 30.0):
    ffmpeg_exe = shutil.which("ffmpeg")
    if ffmpeg_exe:
        cmd = [
            ffmpeg_exe, "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-s", f"{width}x{height}",
            "-pix_fmt", "bgr24",
            "-r", f"{fps:.1f}",
            "-i", "-",
            "-c:v", "libx264",
            "-crf", "18",
            "-preset", "medium",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(out_path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return ("ffmpeg", proc)

    for codec in ("avc1", "mp4v"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        w = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
        if w.isOpened():
            return ("cv2", w)
    raise RuntimeError("No video encoder available.")


def render_demo_video(bench: dict) -> None:
    tracks_path = RESULTS / "tracks_render.json"
    div_path = RESULTS / "diverter_log.json"
    if not tracks_path.exists() or not div_path.exists() or not BIN_PATH.exists():
        return

    tracks_data = json.loads(tracks_path.read_text())
    div = json.loads(div_path.read_text())

    by_cam_frame = defaultdict(list)
    for tr in tracks_data.get("tracks", []):
        by_cam_frame[(tr["cam"], tr["frame"])].append(tr)

    fired_map = {(fr["cam"], fr["frame"]): fr.get("diverter_fired", False) for fr in div.get("frames", [])}

    with open(BIN_PATH, "rb") as f:
        magic, num_cams, num_frames, width, height, channels = struct.unpack("<6I", f.read(24))
        raw = np.frombuffer(f.read(), dtype=np.uint8).reshape((num_cams, num_frames, height, width, channels))

    out_w, out_h = 1920, 1080
    tile_w, tile_h = 954, 494
    div_px = 6
    hud_h = 80
    # #0F172A -> RGB(15, 23, 42) -> BGR(42, 23, 15)
    bg_bgr = (42, 23, 15)

    out_mp4 = RESULTS / "demo_4cam_sorting.mp4"
    mode, writer = open_video_writer(out_mp4, out_w, out_h, fps=30.0)

    graph_run = bench["cpp_tensorrt"].get("cpp_cuda_graph_fp16_b1", {})
    fps_val = graph_run.get("fps", 0.0)
    p50_gpu = graph_run.get("latency_ms", {}).get("p50", 0.0)
    p50_wall = graph_run.get("timestep_wall_ms", {}).get("p50", p50_gpu)

    diverter_x = int(div.get("diverter_x_px", 1050))
    trails = defaultdict(lambda: deque(maxlen=6))

    tile_positions = [
        (3, 0),
        (3 + tile_w + div_px, 0),
        (3, tile_h + div_px),
        (3 + tile_w + div_px, tile_h + div_px),
    ]

    for t in range(num_frames):
        canvas = np.full((out_h, out_w, 3), bg_bgr, dtype=np.uint8)

        for cam in range(min(4, num_cams)):
            img = raw[cam, t].copy()
            tracks = by_cam_frame.get((cam, t), [])
            fired = fired_map.get((cam, t), False)

            # Diverter line + glowing flash on air-jet trigger
            if fired:
                overlay = img.copy()
                cv2.rectangle(overlay, (diverter_x - 28, 0), (diverter_x + 28, height), (0, 255, 110), -1)
                cv2.addWeighted(overlay, 0.28, img, 0.72, 0, img)
                cv2.line(img, (diverter_x, 0), (diverter_x, height - 1), (0, 255, 120), 6)
                cv2.rectangle(img, (diverter_x - 235, 58), (diverter_x - 16, 102), (0, 140, 60), -1)
                cv2.putText(img, "AIR-JET TRIGGER", (diverter_x - 224, 88),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
            else:
                cv2.line(img, (diverter_x, 0), (diverter_x, height - 1), (0, 140, 255), 2)

            for tr in tracks:
                x1, y1, x2, y2 = int(tr["x1"]), int(tr["y1"]), int(tr["x2"]), int(tr["y2"])
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                tid = tr["track_id"]
                cls_name = tr["class"]
                conf = tr["conf"]
                col = CLASS_COLORS.get(cls_name, (255, 255, 255))

                trails[(cam, tid)].append((cx, cy))
                pts = list(trails[(cam, tid)])
                for k in range(1, len(pts)):
                    thickness = max(1, k // 2 + 1)
                    cv2.line(img, pts[k - 1], pts[k], col, thickness, cv2.LINE_AA)

                box_thick = 2 if tr.get("predicted") else 3
                cv2.rectangle(img, (x1, y1), (x2, y2), col, box_thick)

                label = f"#{tid} | {cls_name} | {conf:.2f}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
                ly = max(th + 10, y1 - 6)
                cv2.rectangle(img, (x1, ly - th - 8), (x1 + tw + 12, ly + 4), (20, 24, 32), -1)
                cv2.rectangle(img, (x1, ly - th - 8), (x1 + tw + 12, ly + 4), col, 1)
                cv2.putText(img, label, (x1 + 6, ly - 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.58, col, 2, cv2.LINE_AA)

            # High-contrast dark pill header
            pill_text = f"CAM {cam} | {BELT_NAMES[cam]} | FRAME {t + 1:03d}/{num_frames:03d} | TRACKED: {len(tracks)}"
            (pw, ph), _ = cv2.getTextSize(pill_text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
            cv2.rectangle(img, (14, 12), (28 + pw + 10, 48), (18, 22, 30), -1)
            cv2.rectangle(img, (14, 12), (28 + pw + 10, 48), QUAD_BORDERS[cam], 2)
            cv2.putText(img, pill_text, (24, 37),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (245, 248, 255), 2, cv2.LINE_AA)

            tile = cv2.resize(img, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
            tx, ty = tile_positions[cam]
            canvas[ty : ty + tile_h, tx : tx + tile_w] = tile
            cv2.rectangle(canvas, (tx, ty), (tx + tile_w - 1, ty + tile_h - 1), QUAD_BORDERS[cam], 2)

        # 80px bottom telemetry HUD bar
        hud_y0 = out_h - hud_h
        cv2.rectangle(canvas, (0, hud_y0), (out_w, out_h), (24, 16, 12), -1)
        cv2.line(canvas, (0, hud_y0), (out_w, hud_y0), (90, 70, 50), 2)

        line1 = (
            f"GTX 1650 (sm_75) | TensorRT 10.16 FP16 + CUDA Graph (b1) | "
            f"4-Cam Throughput: {fps_val:.1f} FPS | "
            f"GPU Stream p50: {p50_gpu:.2f} ms | 4-Cam Host Step p50: {p50_wall:.2f} ms"
        )
        line2 = (
            f"Belt: 2.0 m/s @ 60 FPS | Diverter Line: x={diverter_x} px | "
            f"Air-Jet Triggers: {div.get('total_triggers', 0)} | "
            f"SLA <=15.0 ms Pass Rate: {div.get('sla_pass_rate_pct', 0.0):.1f}%"
        )
        cv2.putText(canvas, line1, (28, hud_y0 + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 245, 212), 2, cv2.LINE_AA)
        cv2.putText(canvas, line2, (28, hud_y0 + 64), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (220, 228, 240), 1, cv2.LINE_AA)

        if mode == "ffmpeg":
            writer.stdin.write(canvas.tobytes())
        else:
            writer.write(canvas)

    if mode == "ffmpeg":
        writer.stdin.close()
        ret = writer.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg failed ({ret})")
    else:
        writer.release()

    print(f"[DEMO] Wrote 1080p HD ({mode}) -> {out_mp4}")


def main() -> None:
    bench, ncu_comp = aggregate_benchmarks()
    render_charts(bench, ncu_comp)
    render_demo_video(bench)


if __name__ == "__main__":
    main()
