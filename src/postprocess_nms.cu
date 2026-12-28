#include "postprocess.cuh"
#include "cuda_utils.h"
#include <cmath>

__device__ __forceinline__ int map_coco_to_waste(int coco_cls) {
    switch (coco_cls) {
        case 39: return WASTE_PET_PLASTIC;  // bottle
        case 40: return WASTE_GLASS;        // wine glass
        case 41: return WASTE_PP5_CUP;      // cup
        case 73: return WASTE_CARDBOARD;    // book
        case 76:                            // scissors
        case 42:                            // fork
        case 43:                            // knife
        case 44: return WASTE_METAL;        // spoon
        case 67: return WASTE_E_WASTE;      // cell phone
        default: return -1;
    }
}

__global__ void decode_yolov8_kernel(
    const float* __restrict__ preds,
    Detection* __restrict__ candidates,
    int* __restrict__ cand_counts,
    int batch_size,
    PreprocessParams p,
    float conf_thresh) {
    const int anchor = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (b >= batch_size || anchor >= kNumAnchors) {
        return;
    }

    const float* base = preds + b * (4 + kNumCocoClasses) * kNumAnchors;
    float best_score = 0.0f;
    int best_cls = -1;

    for (int c = 0; c < kNumCocoClasses; ++c) {
        float s = base[(4 + c) * kNumAnchors + anchor];
        if (s > best_score) {
            best_score = s;
            best_cls = c;
        }
    }

    if (best_score < conf_thresh) {
        return;
    }

    int waste_cls = map_coco_to_waste(best_cls);
    if (waste_cls < 0) {
        return;
    }

    const float cx = base[0 * kNumAnchors + anchor];
    const float cy = base[1 * kNumAnchors + anchor];
    const float w = base[2 * kNumAnchors + anchor];
    const float h = base[3 * kNumAnchors + anchor];

    float x1 = (cx - 0.5f * w - static_cast<float>(p.pad_x)) * p.inv_scale;
    float y1 = (cy - 0.5f * h - static_cast<float>(p.pad_y)) * p.inv_scale;
    float x2 = (cx + 0.5f * w - static_cast<float>(p.pad_x)) * p.inv_scale;
    float y2 = (cy + 0.5f * h - static_cast<float>(p.pad_y)) * p.inv_scale;

    x1 = fminf(fmaxf(x1, 0.0f), static_cast<float>(p.src_w));
    y1 = fminf(fmaxf(y1, 0.0f), static_cast<float>(p.src_h));
    x2 = fminf(fmaxf(x2, 0.0f), static_cast<float>(p.src_w));
    y2 = fminf(fmaxf(y2, 0.0f), static_cast<float>(p.src_h));

    int slot = atomicAdd(&cand_counts[b], 1);
    if (slot < kMaxCandidates) {
        Detection det{};
        det.x1 = x1;
        det.y1 = y1;
        det.x2 = x2;
        det.y2 = y2;
        det.score = best_score;
        det.cls = waste_cls;
        det.orig_idx = anchor;
        candidates[b * kMaxCandidates + slot] = det;
    }
}

__device__ __forceinline__ float compute_iou(const Detection& a, const Detection& b) {
    float ix1 = fmaxf(a.x1, b.x1);
    float iy1 = fmaxf(a.y1, b.y1);
    float ix2 = fminf(a.x2, b.x2);
    float iy2 = fminf(a.y2, b.y2);
    float iw = fmaxf(0.0f, ix2 - ix1);
    float ih = fmaxf(0.0f, iy2 - iy1);
    float inter = iw * ih;
    float area_a = fmaxf(0.0f, a.x2 - a.x1) * fmaxf(0.0f, a.y2 - a.y1);
    float area_b = fmaxf(0.0f, b.x2 - b.x1) * fmaxf(0.0f, b.y2 - b.y1);
    float uni = area_a + area_b - inter;
    return (uni > 1e-6f) ? (inter / uni) : 0.0f;
}

__global__ void gpu_nms_kernel(
    const Detection* __restrict__ candidates,
    const int* __restrict__ cand_counts,
    Detection* __restrict__ kept,
    int* __restrict__ kept_counts,
    float iou_thresh) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int n = min(cand_counts[b], kMaxCandidates);

    if (n <= 0) {
        if (tid == 0) {
            kept_counts[b] = 0;
        }
        return;
    }

    __shared__ Detection s_det[kMaxCandidates];
    __shared__ float s_scores[kMaxCandidates];
    __shared__ int s_orig[kMaxCandidates];
    __shared__ uint32_t s_suppressed[kMaxCandidates / 32];

    // Stage scores & indices into shared memory first, then rank-sort without global reads
    const Detection* src = candidates + b * kMaxCandidates;
    for (int i = tid; i < n; i += blockDim.x) {
        Detection di = src[i];
        s_scores[i] = di.score;
        s_orig[i] = di.orig_idx;
    }
    __syncthreads();

    for (int i = tid; i < n; i += blockDim.x) {
        Detection di = src[i];
        int rank = 0;
        for (int j = 0; j < n; ++j) {
            float sj = s_scores[j];
            if (sj > di.score || (sj == di.score && s_orig[j] < di.orig_idx)) {
                rank++;
            }
        }
        s_det[rank] = di;
    }

    for (int w = tid; w < kMaxCandidates / 32; w += blockDim.x) {
        s_suppressed[w] = 0u;
    }
    __syncthreads();

    // Tiled parallel IoU suppression
    for (int i = 0; i < n; ++i) {
        if (s_suppressed[i >> 5] & (1u << (i & 31))) {
            continue;
        }
        const Detection ref = s_det[i];
        for (int j = i + 1 + tid; j < n; j += blockDim.x) {
            if (s_det[j].cls == ref.cls && compute_iou(ref, s_det[j]) > iou_thresh) {
                atomicOr(&s_suppressed[j >> 5], (1u << (j & 31)));
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        int out_n = 0;
        Detection* dst = kept + b * kMaxDetections;
        for (int i = 0; i < n && out_n < kMaxDetections; ++i) {
            if (!(s_suppressed[i >> 5] & (1u << (i & 31)))) {
                dst[out_n++] = s_det[i];
            }
        }
        kept_counts[b] = out_n;
    }
}

void launch_postprocess_decode_and_nms(
    const float* d_preds,
    Detection* d_candidates,
    int* d_cand_counts,
    Detection* d_kept,
    int* d_kept_counts,
    int batch_size,
    const PreprocessParams& params,
    float conf_thresh,
    float iou_thresh,
    cudaStream_t stream) {
    CUDA_CHECK(cudaMemsetAsync(d_cand_counts, 0, batch_size * sizeof(int), stream));

    dim3 dec_block(256, 1, 1);
    dim3 dec_grid((kNumAnchors + dec_block.x - 1) / dec_block.x, batch_size, 1);
    decode_yolov8_kernel<<<dec_grid, dec_block, 0, stream>>>(
        d_preds, d_candidates, d_cand_counts, batch_size, params, conf_thresh);
    CUDA_CHECK(cudaGetLastError());

    dim3 nms_block(256, 1, 1);
    dim3 nms_grid(batch_size, 1, 1);
    gpu_nms_kernel<<<nms_grid, nms_block, 0, stream>>>(
        d_candidates, d_cand_counts, d_kept, d_kept_counts, iou_thresh);
    CUDA_CHECK(cudaGetLastError());
}
