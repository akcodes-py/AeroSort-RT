#pragma once

#include "preprocess.cuh"
#include <cuda_runtime.h>
#include <cstdint>

constexpr int kNumCocoClasses = 80;
constexpr int kNumAnchors = 8400;
constexpr int kMaxCandidates = 1024;
constexpr int kMaxDetections = 64;

enum WasteClass : int {
    WASTE_PET_PLASTIC = 0,
    WASTE_GLASS = 1,
    WASTE_PP5_CUP = 2,
    WASTE_CARDBOARD = 3,
    WASTE_METAL = 4,
    WASTE_E_WASTE = 5,
    WASTE_COUNT = 6
};

inline const char* waste_class_name(int cls) {
    switch (cls) {
        case WASTE_PET_PLASTIC: return "PET_PLASTIC";
        case WASTE_GLASS: return "GLASS";
        case WASTE_PP5_CUP: return "PP5_CUP";
        case WASTE_CARDBOARD: return "CARDBOARD";
        case WASTE_METAL: return "METAL";
        case WASTE_E_WASTE: return "E_WASTE";
        default: return "UNKNOWN";
    }
}

struct alignas(16) Detection {
    float x1;
    float y1;
    float x2;
    float y2;
    float score;
    int cls;
    int orig_idx;
    int pad;
};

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
    cudaStream_t stream = nullptr);
