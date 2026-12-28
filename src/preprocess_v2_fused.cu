#include "preprocess.cuh"
#include "cuda_utils.h"
#include <cmath>

__global__ void preprocess_v2_fused_kernel(
    const uint8_t* __restrict__ src_bgr,
    float* __restrict__ dst_chw,
    PreprocessParams p,
    int batch_size) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int b = blockIdx.z;

    if (b >= batch_size || x >= p.dst_w || y >= p.dst_h) {
        return;
    }

    const int dst_hw = p.dst_w * p.dst_h;
    const int out_offset = y * p.dst_w + x;
    float* dst_b = dst_chw + b * 3 * dst_hw;

    constexpr float kInv255 = 1.0f / 255.0f;
    constexpr float kPadNorm = 114.0f * kInv255;

    if (x < p.pad_x || x >= p.pad_x + p.resized_w ||
        y < p.pad_y || y >= p.pad_y + p.resized_h) {
        dst_b[out_offset] = kPadNorm;
        dst_b[dst_hw + out_offset] = kPadNorm;
        dst_b[2 * dst_hw + out_offset] = kPadNorm;
        return;
    }

    const float rx = static_cast<float>(x - p.pad_x);
    const float ry = static_cast<float>(y - p.pad_y);
    float src_x = (rx + 0.5f) * p.inv_scale - 0.5f;
    float src_y = (ry + 0.5f) * p.inv_scale - 0.5f;

    src_x = fminf(fmaxf(src_x, 0.0f), static_cast<float>(p.src_w - 1));
    src_y = fminf(fmaxf(src_y, 0.0f), static_cast<float>(p.src_h - 1));

    const int x0 = static_cast<int>(floorf(src_x));
    const int y0 = static_cast<int>(floorf(src_y));
    const int x1 = min(x0 + 1, p.src_w - 1);
    const int y1 = min(y0 + 1, p.src_h - 1);

    const float wx = src_x - static_cast<float>(x0);
    const float wy = src_y - static_cast<float>(y0);
    const float w00 = (1.0f - wx) * (1.0f - wy);
    const float w01 = wx * (1.0f - wy);
    const float w10 = (1.0f - wx) * wy;
    const float w11 = wx * wy;

    const int stride = p.src_w * 3;
    const uint8_t* src_b = src_bgr + b * p.src_h * stride;

    const int i00 = y0 * stride + x0 * 3;
    const int i01 = y0 * stride + x1 * 3;
    const int i10 = y1 * stride + x0 * 3;
    const int i11 = y1 * stride + x1 * 3;

    // Load BGR via read-only cache (__ldg) and emit coalesced planar RGB CHW
    const float b00 = __ldg(&src_b[i00 + 0]), g00 = __ldg(&src_b[i00 + 1]), r00 = __ldg(&src_b[i00 + 2]);
    const float b01 = __ldg(&src_b[i01 + 0]), g01 = __ldg(&src_b[i01 + 1]), r01 = __ldg(&src_b[i01 + 2]);
    const float b10 = __ldg(&src_b[i10 + 0]), g10 = __ldg(&src_b[i10 + 1]), r10 = __ldg(&src_b[i10 + 2]);
    const float b11 = __ldg(&src_b[i11 + 0]), g11 = __ldg(&src_b[i11 + 1]), r11 = __ldg(&src_b[i11 + 2]);

    const float r = (w00 * r00 + w01 * r01 + w10 * r10 + w11 * r11) * kInv255;
    const float g = (w00 * g00 + w01 * g01 + w10 * g10 + w11 * g11) * kInv255;
    const float b_val = (w00 * b00 + w01 * b01 + w10 * b10 + w11 * b11) * kInv255;

    dst_b[out_offset] = r;
    dst_b[dst_hw + out_offset] = g;
    dst_b[2 * dst_hw + out_offset] = b_val;
}

void launch_preprocess_v2_fused(
    const uint8_t* d_src_bgr,
    float* d_dst_chw,
    int batch_size,
    const PreprocessParams& params,
    cudaStream_t stream) {
    dim3 block(32, 8, 1);
    dim3 grid(
        (params.dst_w + block.x - 1) / block.x,
        (params.dst_h + block.y - 1) / block.y,
        batch_size);
    preprocess_v2_fused_kernel<<<grid, block, 0, stream>>>(d_src_bgr, d_dst_chw, params, batch_size);
    CUDA_CHECK(cudaGetLastError());
}
