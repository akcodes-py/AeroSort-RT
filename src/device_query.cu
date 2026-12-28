#include "cuda_utils.h"
#include <nvtx3/nvToolsExt.h>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>

__global__ void smoke_kernel(float* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = static_cast<float>(idx) * 1.5f;
    }
}

int main() {
    int device_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (device_count <= 0) {
        std::fprintf(stderr, "No CUDA device found.\n");
        return 1;
    }

    int dev = 0;
    CUDA_CHECK(cudaSetDevice(dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));

    int mem_clock_khz = 0;
    int core_clock_khz = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&core_clock_khz, cudaDevAttrClockRate, dev));

    // DDR/GDDR effective transfer rate is 2 * mem_clock_khz * (bus_width / 8)
    double peak_bw_gbs = 2.0 * static_cast<double>(mem_clock_khz) * 1000.0 *
                         (static_cast<double>(prop.memoryBusWidth) / 8.0) / 1.0e9;

    // Turing sm_75 has 64 FP32 CUDA cores per SM and 0 Tensor Cores on TU117 (GTX 1650).
    int cuda_cores = prop.multiProcessorCount * 64;
    double peak_fp32_tflops =
        2.0 * static_cast<double>(cuda_cores) * (static_cast<double>(core_clock_khz) * 1000.0) / 1.0e12;

    nvtxRangePushA("smoke_kernel");
    DeviceBuffer<float> d_out(256);
    smoke_kernel<<<8, 32>>>(d_out.get(), 256);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    nvtxRangePop();

    std::filesystem::create_directories("results");
    std::ofstream ofs("results/gpu_specs.json");
    ofs << std::fixed << std::setprecision(2);
    ofs << "{\n"
        << "  \"name\": \"" << prop.name << "\",\n"
        << "  \"compute_capability\": \"" << prop.major << "." << prop.minor << "\",\n"
        << "  \"sm_count\": " << prop.multiProcessorCount << ",\n"
        << "  \"cuda_cores_per_sm\": 64,\n"
        << "  \"total_cuda_cores\": " << cuda_cores << ",\n"
        << "  \"has_tensor_cores\": false,\n"
        << "  \"total_global_mem_bytes\": " << prop.totalGlobalMem << ",\n"
        << "  \"total_global_mem_mib\": " << (static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0)) << ",\n"
        << "  \"shared_mem_per_block_bytes\": " << prop.sharedMemPerBlock << ",\n"
        << "  \"shared_mem_per_sm_bytes\": " << prop.sharedMemPerMultiprocessor << ",\n"
        << "  \"regs_per_block\": " << prop.regsPerBlock << ",\n"
        << "  \"warp_size\": " << prop.warpSize << ",\n"
        << "  \"max_threads_per_block\": " << prop.maxThreadsPerBlock << ",\n"
        << "  \"max_threads_per_sm\": " << prop.maxThreadsPerMultiProcessor << ",\n"
        << "  \"l2_cache_bytes\": " << prop.l2CacheSize << ",\n"
        << "  \"memory_bus_width_bits\": " << prop.memoryBusWidth << ",\n"
        << "  \"memory_clock_khz\": " << mem_clock_khz << ",\n"
        << "  \"core_clock_khz\": " << core_clock_khz << ",\n"
        << "  \"theoretical_peak_bandwidth_gbs\": " << peak_bw_gbs << ",\n"
        << "  \"theoretical_peak_fp32_tflops\": " << peak_fp32_tflops << "\n"
        << "}\n";
    ofs.close();

    std::printf("Device: %s (sm_%d%d), SMs=%d, VRAM=%.0f MiB, PeakBW=%.2f GB/s\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0), peak_bw_gbs);
    return 0;
}
