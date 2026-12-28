#pragma once

#include <NvInfer.h>
#include <cuda_runtime.h>
#include <memory>
#include <string>
#include <vector>

class TrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override;
};

class TrtEngine {
public:
    TrtEngine() = default;
    ~TrtEngine();

    TrtEngine(const TrtEngine&) = delete;
    TrtEngine& operator=(const TrtEngine&) = delete;

    bool load(const std::string& engine_path, int num_contexts = 1);

    const std::string& input_name() const { return input_name_; }
    const std::string& output_name() const { return output_name_; }
    int num_contexts() const { return static_cast<int>(contexts_.size()); }

    bool enqueue(int ctx_idx, const float* d_input, float* d_output, cudaStream_t stream);

private:
    TrtLogger logger_;
    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::vector<std::unique_ptr<nvinfer1::IExecutionContext>> contexts_;
    std::string input_name_;
    std::string output_name_;
};
