#include "cuda_utils.h"
#include "frame_io.h"
#include "preprocess.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

static void preprocess_cpu_ref(
    const uint8_t* src_bgr,
    float* dst_chw,
    const PreprocessParams& p) {
    const int dst_hw = p.dst_w * p.dst_h;
    const float inv255 = 1.0f / 255.0f;
    const float pad_val = 114.0f * inv255;
    const int stride = p.src_w * 3;

    for (int y = 0; y < p.dst_h; ++y) {
        for (int x = 0; x < p.dst_w; ++x) {
            const int out_idx = y * p.dst_w + x;
            if (x < p.pad_x || x >= p.pad_x + p.resized_w ||
                y < p.pad_y || y >= p.pad_y + p.resized_h) {
                dst_chw[0 * dst_hw + out_idx] = pad_val;
                dst_chw[1 * dst_hw + out_idx] = pad_val;
                dst_chw[2 * dst_hw + out_idx] = pad_val;
                continue;
            }
            float src_x = (static_cast<float>(x - p.pad_x) + 0.5f) / p.scale - 0.5f;
            float src_y = (static_cast<float>(y - p.pad_y) + 0.5f) / p.scale - 0.5f;
            src_x = std::min(std::max(src_x, 0.0f), static_cast<float>(p.src_w - 1));
            src_y = std::min(std::max(src_y, 0.0f), static_cast<float>(p.src_h - 1));

            int x0 = static_cast<int>(std::floor(src_x));
            int y0 = static_cast<int>(std::floor(src_y));
            int x1 = std::min(x0 + 1, p.src_w - 1);
            int y1 = std::min(y0 + 1, p.src_h - 1);

            float wx = src_x - static_cast<float>(x0);
            float wy = src_y - static_cast<float>(y0);

            for (int c = 0; c < 3; ++c) {
                int src_c = 2 - c;
                float p00 = static_cast<float>(src_bgr[y0 * stride + x0 * 3 + src_c]);
                float p01 = static_cast<float>(src_bgr[y0 * stride + x1 * 3 + src_c]);
                float p10 = static_cast<float>(src_bgr[y1 * stride + x0 * 3 + src_c]);
                float p11 = static_cast<float>(src_bgr[y1 * stride + x1 * 3 + src_c]);
                float top = (1.0f - wx) * p00 + wx * p01;
                float bot = (1.0f - wx) * p10 + wx * p11;
                dst_chw[c * dst_hw + out_idx] = ((1.0f - wy) * top + wy * bot) * inv255;
            }
        }
    }
}

int main() {
    auto ds = load_frames_bin("assets/frames_4cam.bin");
    auto params = make_letterbox_params(ds.header.width, ds.header.height, 640, 640);

    const int batch = 4;
    const size_t src_bytes_one = ds.frame_bytes();
    const size_t dst_elems_one = 3 * 640 * 640;

    std::vector<uint8_t> h_src(batch * src_bytes_one);
    for (int b = 0; b < batch; ++b) {
        const uint8_t* ptr = ds.frame_ptr(b, 15);
        std::copy(ptr, ptr + src_bytes_one, h_src.data() + b * src_bytes_one);
    }

    std::vector<float> h_ref(batch * dst_elems_one);
    for (int b = 0; b < batch; ++b) {
        preprocess_cpu_ref(h_src.data() + b * src_bytes_one, h_ref.data() + b * dst_elems_one, params);
    }

    DeviceBuffer<uint8_t> d_src(h_src.size());
    DeviceBuffer<float> d_dst_v1(h_ref.size());
    DeviceBuffer<float> d_dst_v2(h_ref.size());
    CUDA_CHECK(cudaMemcpy(d_src.get(), h_src.data(), h_src.size(), cudaMemcpyHostToDevice));

    launch_preprocess_v1_naive(d_src.get(), d_dst_v1.get(), batch, params);
    launch_preprocess_v2_fused(d_src.get(), d_dst_v2.get(), batch, params);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_v1(h_ref.size()), h_v2(h_ref.size());
    CUDA_CHECK(cudaMemcpy(h_v1.data(), d_dst_v1.get(), h_v1.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_v2.data(), d_dst_v2.get(), h_v2.size() * sizeof(float), cudaMemcpyDeviceToHost));

    float max_err_v1 = 0.0f, max_err_v2 = 0.0f;
    for (size_t i = 0; i < h_ref.size(); ++i) {
        max_err_v1 = std::max(max_err_v1, std::fabs(h_v1[i] - h_ref[i]));
        max_err_v2 = std::max(max_err_v2, std::fabs(h_v2[i] - h_ref[i]));
    }

    std::printf("test_preprocess: max_abs_err_v1=%.6f, max_abs_err_v2=%.6f\n", max_err_v1, max_err_v2);
    if (max_err_v1 >= 1e-3f || max_err_v2 >= 1e-3f) {
        std::fprintf(stderr, "FAIL: error exceeded 1e-3\n");
        return 1;
    }
    std::printf("PASS: test_preprocess\n");
    return 0;
}
