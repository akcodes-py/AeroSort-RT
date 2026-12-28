#include "cuda_utils.h"
#include "postprocess.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static int map_coco_cpu(int c) {
    switch (c) {
        case 39: return WASTE_PET_PLASTIC;
        case 40: return WASTE_GLASS;
        case 41: return WASTE_PP5_CUP;
        case 73: return WASTE_CARDBOARD;
        case 76:
        case 42:
        case 43:
        case 44: return WASTE_METAL;
        case 67: return WASTE_E_WASTE;
        default: return -1;
    }
}

static float iou_cpu(const Detection& a, const Detection& b) {
    float ix1 = std::max(a.x1, b.x1);
    float iy1 = std::max(a.y1, b.y1);
    float ix2 = std::min(a.x2, b.x2);
    float iy2 = std::min(a.y2, b.y2);
    float iw = std::max(0.0f, ix2 - ix1);
    float ih = std::max(0.0f, iy2 - iy1);
    float inter = iw * ih;
    float area_a = std::max(0.0f, a.x2 - a.x1) * std::max(0.0f, a.y2 - a.y1);
    float area_b = std::max(0.0f, b.x2 - b.x1) * std::max(0.0f, b.y2 - b.y1);
    float uni = area_a + area_b - inter;
    return (uni > 1e-6f) ? (inter / uni) : 0.0f;
}

static std::vector<Detection> postprocess_cpu_ref(
    const float* preds,
    const PreprocessParams& p,
    float conf_thresh,
    float iou_thresh) {
    std::vector<Detection> cands;
    for (int a = 0; a < kNumAnchors; ++a) {
        float best_score = 0.0f;
        int best_cls = -1;
        for (int c = 0; c < kNumCocoClasses; ++c) {
            float s = preds[(4 + c) * kNumAnchors + a];
            if (s > best_score) {
                best_score = s;
                best_cls = c;
            }
        }
        if (best_score < conf_thresh) continue;
        int wcls = map_coco_cpu(best_cls);
        if (wcls < 0) continue;

        float cx = preds[0 * kNumAnchors + a];
        float cy = preds[1 * kNumAnchors + a];
        float w = preds[2 * kNumAnchors + a];
        float h = preds[3 * kNumAnchors + a];

        Detection d{};
        d.x1 = std::min(std::max((cx - 0.5f * w - p.pad_x) * p.inv_scale, 0.0f), static_cast<float>(p.src_w));
        d.y1 = std::min(std::max((cy - 0.5f * h - p.pad_y) * p.inv_scale, 0.0f), static_cast<float>(p.src_h));
        d.x2 = std::min(std::max((cx + 0.5f * w - p.pad_x) * p.inv_scale, 0.0f), static_cast<float>(p.src_w));
        d.y2 = std::min(std::max((cy + 0.5f * h - p.pad_y) * p.inv_scale, 0.0f), static_cast<float>(p.src_h));
        d.score = best_score;
        d.cls = wcls;
        d.orig_idx = a;
        cands.push_back(d);
    }

    std::sort(cands.begin(), cands.end(), [](const Detection& a, const Detection& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.orig_idx < b.orig_idx;
    });

    std::vector<bool> suppressed(cands.size(), false);
    std::vector<Detection> kept;
    for (size_t i = 0; i < cands.size() && kept.size() < kMaxDetections; ++i) {
        if (suppressed[i]) continue;
        kept.push_back(cands[i]);
        for (size_t j = i + 1; j < cands.size(); ++j) {
            if (!suppressed[j] && cands[j].cls == cands[i].cls && iou_cpu(cands[i], cands[j]) > iou_thresh) {
                suppressed[j] = true;
            }
        }
    }
    return kept;
}

int main() {
    const int batch = 2;
    const size_t pred_elems = (4 + kNumCocoClasses) * kNumAnchors;
    std::vector<float> h_preds(batch * pred_elems, 0.01f);

    std::mt19937 rng(42);
    const int coco_ids[6] = {39, 40, 41, 73, 76, 67};
    for (int b = 0; b < batch; ++b) {
        float* pb = h_preds.data() + b * pred_elems;
        for (int k = 0; k < 25; ++k) {
            int anchor = (k * 317 + b * 17) % kNumAnchors;
            float cx = 120.0f + (k % 5) * 90.0f + (k / 5) * 3.0f;
            float cy = 220.0f + (k % 3) * 70.0f + (k / 5) * 2.0f;
            float w = 80.0f;
            float h = 90.0f;
            pb[0 * kNumAnchors + anchor] = cx;
            pb[1 * kNumAnchors + anchor] = cy;
            pb[2 * kNumAnchors + anchor] = w;
            pb[3 * kNumAnchors + anchor] = h;
            int cls = coco_ids[k % 6];
            pb[(4 + cls) * kNumAnchors + anchor] = 0.50f + 0.015f * k;
        }
    }

    auto params = make_letterbox_params(1280, 720, 640, 640);
    DeviceBuffer<float> d_preds(h_preds.size());
    DeviceBuffer<Detection> d_cands(batch * kMaxCandidates);
    DeviceBuffer<int> d_cand_counts(batch);
    DeviceBuffer<Detection> d_kept(batch * kMaxDetections);
    DeviceBuffer<int> d_kept_counts(batch);

    CUDA_CHECK(cudaMemcpy(d_preds.get(), h_preds.data(), h_preds.size() * sizeof(float), cudaMemcpyHostToDevice));
    launch_postprocess_decode_and_nms(
        d_preds.get(), d_cands.get(), d_cand_counts.get(),
        d_kept.get(), d_kept_counts.get(), batch, params, 0.45f, 0.45f);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int> h_kept_counts(batch);
    std::vector<Detection> h_kept(batch * kMaxDetections);
    CUDA_CHECK(cudaMemcpy(h_kept_counts.data(), d_kept_counts.get(), batch * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_kept.data(), d_kept.get(), h_kept.size() * sizeof(Detection), cudaMemcpyDeviceToHost));

    for (int b = 0; b < batch; ++b) {
        auto ref = postprocess_cpu_ref(h_preds.data() + b * pred_elems, params, 0.45f, 0.45f);
        if (static_cast<int>(ref.size()) != h_kept_counts[b]) {
            std::fprintf(stderr, "FAIL batch %d: count mismatch GPU=%d vs CPU=%zu\n",
                         b, h_kept_counts[b], ref.size());
            return 1;
        }
        for (size_t i = 0; i < ref.size(); ++i) {
            float iou = iou_cpu(ref[i], h_kept[b * kMaxDetections + i]);
            if (iou <= 0.999f || ref[i].cls != h_kept[b * kMaxDetections + i].cls) {
                std::fprintf(stderr, "FAIL batch %d idx %zu: iou=%.6f\n", b, i, iou);
                return 1;
            }
        }
    }

    std::printf("PASS: test_postprocess (batch=%d, kept=[%d, %d])\n",
                batch, h_kept_counts[0], h_kept_counts[1]);
    return 0;
}
