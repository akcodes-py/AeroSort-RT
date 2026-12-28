#include "cuda_utils.h"
#include "diverter_sim.h"
#include "frame_io.h"
#include "postprocess.cuh"
#include "preprocess.cuh"
#include "trt_engine.h"
#include <nvtx3/nvToolsExt.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

struct CliConfig {
    std::string mode = "cuda_graph";
    std::string engine = "models/yolov8n_b1_fp16.engine";
    std::string frames_path = "assets/frames_4cam.bin";
    std::string out_json = "results/run.json";
    std::string diverter_json;
    int frames_per_cam = 120;
    int batch_size = 1;
    float conf_thresh = 0.35f;
    float iou_thresh = 0.45f;
};

static CliConfig parse_args(int argc, char** argv) {
    CliConfig cfg;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", a.c_str());
                std::exit(1);
            }
            return argv[++i];
        };
        if (a == "--mode") cfg.mode = next();
        else if (a == "--engine") cfg.engine = next();
        else if (a == "--frames-path") cfg.frames_path = next();
        else if (a == "--out") cfg.out_json = next();
        else if (a == "--diverter-log") cfg.diverter_json = next();
        else if (a == "--frames") cfg.frames_per_cam = std::stoi(next());
        else if (a == "--batch") cfg.batch_size = std::stoi(next());
        else if (a == "--conf") cfg.conf_thresh = std::stof(next());
        else if (a == "--iou") cfg.iou_thresh = std::stof(next());
    }
    return cfg;
}

static double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    double idx = (p / 100.0) * static_cast<double>(v.size() - 1);
    size_t lo = static_cast<size_t>(idx);
    size_t hi = std::min(lo + 1, v.size() - 1);
    double frac = idx - static_cast<double>(lo);
    return v[lo] * (1.0 - frac) + v[hi] * frac;
}

struct StreamSlot {
    cudaStream_t stream = nullptr;
    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_stop = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;

    PinnedBuffer<uint8_t> h_src;
    PinnedBuffer<Detection> h_kept;
    PinnedBuffer<int> h_kept_counts;

    DeviceBuffer<uint8_t> d_src;
    DeviceBuffer<float> d_in;
    DeviceBuffer<float> d_preds;
    DeviceBuffer<Detection> d_cands;
    DeviceBuffer<int> d_cand_counts;
    DeviceBuffer<Detection> d_kept;
    DeviceBuffer<int> d_kept_counts;

    void init(size_t src_bytes, int batch_size) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreate(&ev_start));
        CUDA_CHECK(cudaEventCreate(&ev_stop));
        h_src.allocate(src_bytes);
        h_kept.allocate(batch_size * kMaxDetections);
        h_kept_counts.allocate(batch_size);

        d_src.allocate(src_bytes);
        d_in.allocate(batch_size * 3 * 640 * 640);
        d_preds.allocate(batch_size * (4 + kNumCocoClasses) * kNumAnchors);
        d_cands.allocate(batch_size * kMaxCandidates);
        d_cand_counts.allocate(batch_size);
        d_kept.allocate(batch_size * kMaxDetections);
        d_kept_counts.allocate(batch_size);
    }

    void destroy() {
        if (graph_exec) cudaGraphExecDestroy(graph_exec);
        if (graph) cudaGraphDestroy(graph);
        if (ev_start) cudaEventDestroy(ev_start);
        if (ev_stop) cudaEventDestroy(ev_stop);
        if (stream) cudaStreamDestroy(stream);
    }
};

int main(int argc, char** argv) {
    CliConfig cfg = parse_args(argc, argv);
    FrameDataset ds = load_frames_bin(cfg.frames_path);

    const int num_cams = static_cast<int>(ds.header.num_cams);
    const int n_frames = std::min(cfg.frames_per_cam, static_cast<int>(ds.header.num_frames));
    const size_t frame_bytes = ds.frame_bytes();
    const auto params = make_letterbox_params(ds.header.width, ds.header.height, 640, 640);

    const bool is_sync_pageable = (cfg.mode == "sync_pageable");
    const bool is_sync_pinned = (cfg.mode == "sync_pinned");
    const bool is_async = (cfg.mode == "async_streams");
    const bool is_graph = (cfg.mode == "cuda_graph");

    if (!is_sync_pageable && !is_sync_pinned && !is_async && !is_graph) {
        std::fprintf(stderr, "Unknown mode: %s\n", cfg.mode.c_str());
        return 1;
    }

    const int num_slots = (is_async || is_graph) && (cfg.batch_size == 1) ? num_cams : 1;
    TrtEngine engine;
    if (!engine.load(cfg.engine, num_slots)) {
        return 1;
    }

    std::vector<StreamSlot> slots(num_slots);
    for (int s = 0; s < num_slots; ++s) {
        slots[s].init(frame_bytes * cfg.batch_size, cfg.batch_size);
    }

    // Pageable buffer for sync_pageable mode
    std::vector<uint8_t> pageable_src(frame_bytes * cfg.batch_size);

    // Warmup (excluded from timed metrics)
    {
        nvtxRangePushA("warmup");
        int warmup_iters = 4;
        for (int w = 0; w < warmup_iters; ++w) {
            for (int s = 0; s < num_slots; ++s) {
                auto& sl = slots[s];
                std::memcpy(sl.h_src.get(), ds.frame_ptr(s % num_cams, 0), frame_bytes);
                cudaStream_t st = (is_sync_pageable || is_sync_pinned) ? nullptr : sl.stream;
                CUDA_CHECK(cudaMemcpyAsync(sl.d_src.get(), sl.h_src.get(), frame_bytes * cfg.batch_size, cudaMemcpyHostToDevice, st));
                launch_preprocess_v2_fused(sl.d_src.get(), sl.d_in.get(), cfg.batch_size, params, st);
                engine.enqueue(s, sl.d_in.get(), sl.d_preds.get(), st);
                launch_postprocess_decode_and_nms(
                    sl.d_preds.get(), sl.d_cands.get(), sl.d_cand_counts.get(),
                    sl.d_kept.get(), sl.d_kept_counts.get(), cfg.batch_size, params,
                    cfg.conf_thresh, cfg.iou_thresh, st);
                CUDA_CHECK(cudaMemcpyAsync(sl.h_kept.get(), sl.d_kept.get(), cfg.batch_size * kMaxDetections * sizeof(Detection), cudaMemcpyDeviceToHost, st));
                CUDA_CHECK(cudaMemcpyAsync(sl.h_kept_counts.get(), sl.d_kept_counts.get(), cfg.batch_size * sizeof(int), cudaMemcpyDeviceToHost, st));
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        nvtxRangePop();
    }

    // Capture CUDA Graphs if requested
    if (is_graph) {
        nvtxRangePushA("cuda_graph_capture");
        for (int s = 0; s < num_slots; ++s) {
            auto& sl = slots[s];
            CUDA_CHECK(cudaStreamBeginCapture(sl.stream, cudaStreamCaptureModeGlobal));
            CUDA_CHECK(cudaMemcpyAsync(sl.d_src.get(), sl.h_src.get(), frame_bytes * cfg.batch_size, cudaMemcpyHostToDevice, sl.stream));
            launch_preprocess_v2_fused(sl.d_src.get(), sl.d_in.get(), cfg.batch_size, params, sl.stream);
            engine.enqueue(s, sl.d_in.get(), sl.d_preds.get(), sl.stream);
            launch_postprocess_decode_and_nms(
                sl.d_preds.get(), sl.d_cands.get(), sl.d_cand_counts.get(),
                sl.d_kept.get(), sl.d_kept_counts.get(), cfg.batch_size, params,
                cfg.conf_thresh, cfg.iou_thresh, sl.stream);
            CUDA_CHECK(cudaMemcpyAsync(sl.h_kept.get(), sl.d_kept.get(), cfg.batch_size * kMaxDetections * sizeof(Detection), cudaMemcpyDeviceToHost, sl.stream));
            CUDA_CHECK(cudaMemcpyAsync(sl.h_kept_counts.get(), sl.d_kept_counts.get(), cfg.batch_size * sizeof(int), cudaMemcpyDeviceToHost, sl.stream));
            CUDA_CHECK(cudaStreamEndCapture(sl.stream, &sl.graph));
            CUDA_CHECK(cudaGraphInstantiate(&sl.graph_exec, sl.graph, nullptr, nullptr, 0));
        }
        nvtxRangePop();
    }

    DiverterSimulator diverter(num_cams, 1050.0f);
    std::vector<double> step_latencies_ms;
    std::vector<double> timestep_wall_latencies_ms;
    step_latencies_ms.reserve(n_frames * num_cams);
    timestep_wall_latencies_ms.reserve(n_frames);

    auto t_wall_start = std::chrono::high_resolution_clock::now();

    for (int t = 0; t < n_frames; ++t) {
        nvtxRangePushA("timestep");
        auto t_step0 = std::chrono::high_resolution_clock::now();
        if (cfg.batch_size == 4) {
            // Batch-4 processes all 4 cameras together in 1 slot
            auto& sl = slots[0];
            auto t0 = std::chrono::high_resolution_clock::now();
            for (int c = 0; c < num_cams; ++c) {
                std::memcpy(sl.h_src.get() + c * frame_bytes, ds.frame_ptr(c, t), frame_bytes);
            }
            if (is_graph) {
                CUDA_CHECK(cudaGraphLaunch(sl.graph_exec, sl.stream));
                CUDA_CHECK(cudaStreamSynchronize(sl.stream));
            } else {
                cudaStream_t st = is_sync_pinned ? nullptr : sl.stream;
                CUDA_CHECK(cudaMemcpyAsync(sl.d_src.get(), sl.h_src.get(), frame_bytes * 4, cudaMemcpyHostToDevice, st));
                launch_preprocess_v2_fused(sl.d_src.get(), sl.d_in.get(), 4, params, st);
                engine.enqueue(0, sl.d_in.get(), sl.d_preds.get(), st);
                launch_postprocess_decode_and_nms(
                    sl.d_preds.get(), sl.d_cands.get(), sl.d_cand_counts.get(),
                    sl.d_kept.get(), sl.d_kept_counts.get(), 4, params,
                    cfg.conf_thresh, cfg.iou_thresh, st);
                CUDA_CHECK(cudaMemcpyAsync(sl.h_kept.get(), sl.d_kept.get(), 4 * kMaxDetections * sizeof(Detection), cudaMemcpyDeviceToHost, st));
                CUDA_CHECK(cudaMemcpyAsync(sl.h_kept_counts.get(), sl.d_kept_counts.get(), 4 * sizeof(int), cudaMemcpyDeviceToHost, st));
                CUDA_CHECK(cudaStreamSynchronize(st));
            }
            auto t1 = std::chrono::high_resolution_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            step_latencies_ms.push_back(ms);
            for (int c = 0; c < num_cams; ++c) {
                diverter.update(c, t, sl.h_kept.get() + c * kMaxDetections, sl.h_kept_counts.get()[c], static_cast<float>(ms));
            }
        } else if (is_sync_pageable || is_sync_pinned) {
            auto& sl = slots[0];
            for (int c = 0; c < num_cams; ++c) {
                auto t0 = std::chrono::high_resolution_clock::now();
                if (is_sync_pageable) {
                    std::memcpy(pageable_src.data(), ds.frame_ptr(c, t), frame_bytes);
                    CUDA_CHECK(cudaMemcpy(sl.d_src.get(), pageable_src.data(), frame_bytes, cudaMemcpyHostToDevice));
                    launch_preprocess_v1_naive(sl.d_src.get(), sl.d_in.get(), 1, params, nullptr);
                    engine.enqueue(0, sl.d_in.get(), sl.d_preds.get(), nullptr);
                    launch_postprocess_decode_and_nms(
                        sl.d_preds.get(), sl.d_cands.get(), sl.d_cand_counts.get(),
                        sl.d_kept.get(), sl.d_kept_counts.get(), 1, params,
                        cfg.conf_thresh, cfg.iou_thresh, nullptr);
                    CUDA_CHECK(cudaMemcpy(sl.h_kept.get(), sl.d_kept.get(), kMaxDetections * sizeof(Detection), cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(sl.h_kept_counts.get(), sl.d_kept_counts.get(), sizeof(int), cudaMemcpyDeviceToHost));
                } else {
                    std::memcpy(sl.h_src.get(), ds.frame_ptr(c, t), frame_bytes);
                    CUDA_CHECK(cudaMemcpyAsync(sl.d_src.get(), sl.h_src.get(), frame_bytes, cudaMemcpyHostToDevice, nullptr));
                    launch_preprocess_v2_fused(sl.d_src.get(), sl.d_in.get(), 1, params, nullptr);
                    engine.enqueue(0, sl.d_in.get(), sl.d_preds.get(), nullptr);
                    launch_postprocess_decode_and_nms(
                        sl.d_preds.get(), sl.d_cands.get(), sl.d_cand_counts.get(),
                        sl.d_kept.get(), sl.d_kept_counts.get(), 1, params,
                        cfg.conf_thresh, cfg.iou_thresh, nullptr);
                    CUDA_CHECK(cudaMemcpyAsync(sl.h_kept.get(), sl.d_kept.get(), kMaxDetections * sizeof(Detection), cudaMemcpyDeviceToHost, nullptr));
                    CUDA_CHECK(cudaMemcpyAsync(sl.h_kept_counts.get(), sl.d_kept_counts.get(), sizeof(int), cudaMemcpyDeviceToHost, nullptr));
                    CUDA_CHECK(cudaStreamSynchronize(nullptr));
                }
                auto t1 = std::chrono::high_resolution_clock::now();
                double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                step_latencies_ms.push_back(ms);
                diverter.update(c, t, sl.h_kept.get(), sl.h_kept_counts.get()[0], static_cast<float>(ms));
            }
        } else {
            // async_streams or cuda_graph across 4 concurrent camera streams
            auto t0 = std::chrono::high_resolution_clock::now();
            for (int c = 0; c < num_cams; ++c) {
                auto& sl = slots[c];
                std::memcpy(sl.h_src.get(), ds.frame_ptr(c, t), frame_bytes);
                CUDA_CHECK(cudaEventRecord(sl.ev_start, sl.stream));
                if (is_graph) {
                    CUDA_CHECK(cudaGraphLaunch(sl.graph_exec, sl.stream));
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(sl.d_src.get(), sl.h_src.get(), frame_bytes, cudaMemcpyHostToDevice, sl.stream));
                    launch_preprocess_v2_fused(sl.d_src.get(), sl.d_in.get(), 1, params, sl.stream);
                    engine.enqueue(c, sl.d_in.get(), sl.d_preds.get(), sl.stream);
                    launch_postprocess_decode_and_nms(
                        sl.d_preds.get(), sl.d_cands.get(), sl.d_cand_counts.get(),
                        sl.d_kept.get(), sl.d_kept_counts.get(), 1, params,
                        cfg.conf_thresh, cfg.iou_thresh, sl.stream);
                    CUDA_CHECK(cudaMemcpyAsync(sl.h_kept.get(), sl.d_kept.get(), kMaxDetections * sizeof(Detection), cudaMemcpyDeviceToHost, sl.stream));
                    CUDA_CHECK(cudaMemcpyAsync(sl.h_kept_counts.get(), sl.d_kept_counts.get(), sizeof(int), cudaMemcpyDeviceToHost, sl.stream));
                }
                CUDA_CHECK(cudaEventRecord(sl.ev_stop, sl.stream));
            }
            for (int c = 0; c < num_cams; ++c) {
                auto& sl = slots[c];
                CUDA_CHECK(cudaStreamSynchronize(sl.stream));
                float gpu_ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&gpu_ms, sl.ev_start, sl.ev_stop));
                step_latencies_ms.push_back(static_cast<double>(gpu_ms));
                diverter.update(c, t, sl.h_kept.get(), sl.h_kept_counts.get()[0], gpu_ms);
            }
            (void)t0;
        }
        auto t_step1 = std::chrono::high_resolution_clock::now();
        timestep_wall_latencies_ms.push_back(
            std::chrono::duration<double, std::milli>(t_step1 - t_step0).count());
        nvtxRangePop();
    }

    auto t_wall_end = std::chrono::high_resolution_clock::now();
    double wall_ms = std::chrono::duration<double, std::milli>(t_wall_end - t_wall_start).count();
    int total_frames = n_frames * num_cams;
    double fps = (static_cast<double>(total_frames) * 1000.0) / wall_ms;

    size_t free_mem = 0, total_mem = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_mem, &total_mem));
    double vram_used_mib = static_cast<double>(total_mem - free_mem) / (1024.0 * 1024.0);

    double mean_ms = std::accumulate(step_latencies_ms.begin(), step_latencies_ms.end(), 0.0) /
                     std::max<size_t>(1, step_latencies_ms.size());
    double ts_mean_ms = std::accumulate(timestep_wall_latencies_ms.begin(), timestep_wall_latencies_ms.end(), 0.0) /
                        std::max<size_t>(1, timestep_wall_latencies_ms.size());

    std::filesystem::path out_p(cfg.out_json);
    if (out_p.has_parent_path()) {
        std::filesystem::create_directories(out_p.parent_path());
    }
    std::ofstream ofs(cfg.out_json);
    ofs << std::fixed << std::setprecision(3);
    ofs << "{\n"
        << "  \"mode\": \"" << cfg.mode << "\",\n"
        << "  \"engine\": \"" << cfg.engine << "\",\n"
        << "  \"batch_size\": " << cfg.batch_size << ",\n"
        << "  \"total_frames\": " << total_frames << ",\n"
        << "  \"wall_time_ms\": " << wall_ms << ",\n"
        << "  \"fps\": " << fps << ",\n"
        << "  \"latency_ms\": {\n"
        << "    \"mean\": " << mean_ms << ",\n"
        << "    \"p50\": " << percentile(step_latencies_ms, 50.0) << ",\n"
        << "    \"p95\": " << percentile(step_latencies_ms, 95.0) << ",\n"
        << "    \"p99\": " << percentile(step_latencies_ms, 99.0) << "\n"
        << "  },\n"
        << "  \"timestep_wall_ms\": {\n"
        << "    \"mean\": " << ts_mean_ms << ",\n"
        << "    \"p50\": " << percentile(timestep_wall_latencies_ms, 50.0) << ",\n"
        << "    \"p95\": " << percentile(timestep_wall_latencies_ms, 95.0) << ",\n"
        << "    \"p99\": " << percentile(timestep_wall_latencies_ms, 99.0) << "\n"
        << "  },\n"
        << "  \"vram_used_mib\": " << vram_used_mib << ",\n"
        << "  \"diverter_triggers\": " << diverter.total_triggers() << ",\n"
        << "  \"sla_pass_rate_pct\": " << diverter.sla_pass_rate() << "\n"
        << "}\n";

    if (!cfg.diverter_json.empty()) {
        diverter.write_json(cfg.diverter_json);
        diverter.write_tracks_json("results/tracks_render.json");
    }

    std::printf("[%s | b%d] %d frames in %.2f ms -> %.2f FPS (p50=%.2f ms, p95=%.2f ms, p99=%.2f ms, triggers=%d, SLA=%.1f%%)\n",
                cfg.mode.c_str(), cfg.batch_size, total_frames, wall_ms, fps,
                percentile(step_latencies_ms, 50.0),
                percentile(step_latencies_ms, 95.0),
                percentile(step_latencies_ms, 99.0),
                diverter.total_triggers(), diverter.sla_pass_rate());

    for (auto& sl : slots) {
        sl.destroy();
    }
    return 0;
}
