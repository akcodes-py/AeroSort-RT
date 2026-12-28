#include "trt_engine.h"
#include <cstdio>
#include <fstream>
#include <vector>

void TrtLogger::log(Severity severity, const char* msg) noexcept {
    if (severity <= Severity::kWARNING) {
        std::fprintf(stderr, "[TRT] %s\n", msg);
    }
}

TrtEngine::~TrtEngine() {
    contexts_.clear();
    engine_.reset();
    runtime_.reset();
}

bool TrtEngine::load(const std::string& engine_path, int num_contexts) {
    std::ifstream ifs(engine_path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        std::fprintf(stderr, "Failed to open TensorRT engine: %s\n", engine_path.c_str());
        return false;
    }
    const size_t size = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0, std::ios::beg);
    std::vector<char> blob(size);
    if (!ifs.read(blob.data(), static_cast<std::streamsize>(size))) {
        std::fprintf(stderr, "Failed to read TensorRT engine: %s\n", engine_path.c_str());
        return false;
    }

    runtime_.reset(nvinfer1::createInferRuntime(logger_));
    if (!runtime_) return false;

    engine_.reset(runtime_->deserializeCudaEngine(blob.data(), size));
    if (!engine_) return false;

    const int32_t nb_tensors = engine_->getNbIOTensors();
    for (int32_t i = 0; i < nb_tensors; ++i) {
        const char* name = engine_->getIOTensorName(i);
        auto mode = engine_->getTensorIOMode(name);
        if (mode == nvinfer1::TensorIOMode::kINPUT) {
            input_name_ = name;
        } else if (mode == nvinfer1::TensorIOMode::kOUTPUT) {
            output_name_ = name;
        }
    }

    if (input_name_.empty() || output_name_.empty()) {
        std::fprintf(stderr, "Engine missing input or output tensor.\n");
        return false;
    }

    contexts_.clear();
    for (int i = 0; i < num_contexts; ++i) {
        std::unique_ptr<nvinfer1::IExecutionContext> ctx(engine_->createExecutionContext());
        if (!ctx) return false;
        contexts_.push_back(std::move(ctx));
    }
    return true;
}

bool TrtEngine::enqueue(int ctx_idx, const float* d_input, float* d_output, cudaStream_t stream) {
    auto& ctx = contexts_[ctx_idx];
    if (!ctx->setTensorAddress(input_name_.c_str(), const_cast<float*>(d_input))) {
        return false;
    }
    if (!ctx->setTensorAddress(output_name_.c_str(), d_output)) {
        return false;
    }
    return ctx->enqueueV3(stream);
}
