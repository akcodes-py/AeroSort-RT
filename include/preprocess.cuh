#pragma once

#include <cuda_runtime.h>
#include <cstdint>

struct PreprocessParams {
    int src_w;
    int src_h;
    int dst_w;
    int dst_h;
    float scale;
    float inv_scale;
    int pad_x;
    int pad_y;
    int resized_w;
    int resized_h;
};

inline PreprocessParams make_letterbox_params(int src_w, int src_h, int dst_w, int dst_h) {
    PreprocessParams p{};
    p.src_w = src_w;
    p.src_h = src_h;
    p.dst_w = dst_w;
    p.dst_h = dst_h;
    float sx = static_cast<float>(dst_w) / static_cast<float>(src_w);
    float sy = static_cast<float>(dst_h) / static_cast<float>(src_h);
    p.scale = (sx < sy) ? sx : sy;
    p.inv_scale = 1.0f / p.scale;
    p.resized_w = static_cast<int>(src_w * p.scale + 0.5f);
    p.resized_h = static_cast<int>(src_h * p.scale + 0.5f);
    p.pad_x = (dst_w - p.resized_w) / 2;
    p.pad_y = (dst_h - p.resized_h) / 2;
    return p;
}

void launch_preprocess_v1_naive(
    const uint8_t* d_src_bgr,
    float* d_dst_chw,
    int batch_size,
    const PreprocessParams& params,
    cudaStream_t stream = nullptr);

void launch_preprocess_v2_fused(
    const uint8_t* d_src_bgr,
    float* d_dst_chw,
    int batch_size,
    const PreprocessParams& params,
    cudaStream_t stream = nullptr);
