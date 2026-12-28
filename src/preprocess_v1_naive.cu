#include "preprocess.cuh"
#include "cuda_utils.h"
#include <cmath>

__global__ void preprocess_v1_naive_kernel(
    const uint8_t* src_bgr,
    float* dst_chw,
    PreprocessParams p,
    int batch_size) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z;
    int c = z % 3;
    int b = z / 3;

    if (b >= batch_size || x >= p.dst_w || y >= p.dst_h) {
        return;
    }

    int dst_hw = p.dst_w * p.dst_h;
    int dst_idx = b * 3 * dst_hw + c * dst_hw + y * p.dst_w + x;

    if (x < p.pad_x || x >= p.pad_x + p.resized_w ||
        y < p.pad_y || y >= p.pad_y + p.resized_h) {
        dst_chw[dst_idx] = 114.0f / 255.0f;
        return;
    }

    float rx = static_cast<float>(x - p.pad_x);
    float ry = static_cast<float>(y - p.pad_y);
    float src_x = (rx + 0.5f) / p.scale - 0.5f;
    float src_y = (ry + 0.5f) / p.scale - 0.5f;

    src_x = fminf(fmaxf(src_x, 0.0f), static_cast<float>(p.src_w - 1));
    src_y = fminf(fmaxf(src_y, 0.0f), static_cast<float>(p.src_h - 1));

    int x0 = static_cast<int>(floorf(src_x));
    int y0 = static_cast<int>(floorf(src_y));
    int x1 = min(x0 + 1, p.src_w - 1);
    int y1 = min(y0 + 1, p.src_h - 1);

    float wx = src_x - static_cast<float>(x0);
    float wy = src_y - static_cast<float>(y0);

    int src_c = 2 - c;  // BGR -> RGB
    int src_base = b * p.src_w * p.src_h * 3;
    int stride = p.src_w * 3;

    float p00 = static_cast<float>(src_bgr[src_base + y0 * stride + x0 * 3 + src_c]);
    float p01 = static_cast<float>(src_bgr[src_base + y0 * stride + x1 * 3 + src_c]);
    float p10 = static_cast<float>(src_bgr[src_base + y1 * stride + x0 * 3 + src_c]);
    float p11 = static_cast<float>(src_bgr[src_base + y1 * stride + x1 * 3 + src_c]);

    float top = (1.0f - wx) * p00 + wx * p01;
    float bot = (1.0f - wx) * p10 + wx * p11;
    float val = (1.0f - wy) * top + wy * bot;

    dst_chw[dst_idx] = val / 255.0f;
}

void launch_preprocess_v1_naive(
    const uint8_t* d_src_bgr,
    float* d_dst_chw,
    int batch_size,
    const PreprocessParams& params,
    cudaStream_t stream) {
    dim3 block(16, 16, 1);
    dim3 grid(
        (params.dst_w + block.x - 1) / block.x,
        (params.dst_h + block.y - 1) / block.y,
        batch_size * 3);
    preprocess_v1_naive_kernel<<<grid, block, 0, stream>>>(d_src_bgr, d_dst_chw, params, batch_size);
    CUDA_CHECK(cudaGetLastError());
}
