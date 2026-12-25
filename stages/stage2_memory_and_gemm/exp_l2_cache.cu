#include "common.cuh"
#include "device_buffer.cuh"
#include "timer.cuh"
#include "flags.cuh"
#include <cstdio>
#include <cuda_runtime_api.h>
#include <vector>

__global__ void add_sum(float* value, float* out, int n) {
    float sum = 0;
    n = n / 4;
    const float4* f4_value = reinterpret_cast<const float4*>(value);
    for (int rep = 0; rep < 50; rep++) {
        for (int i = blockDim.x * blockIdx.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
            float4 v = f4_value[i];
            sum += v.w + v.x + v.y + v.z;
        }
    }
    if (sum == 12345.6f)
        out[blockDim.x * blockIdx.x + threadIdx.x] = sum;
}

int main(int argc, char** argv) {
    FlagParser parser;
    double size_mb = 1.0;
    int grid_size = 128;
    int  block_size = 256;
    parser.add("size", size_mb, "size");
    parser.add("block_size", block_size, "block_size");
    parser.add("grid_size", grid_size, "grid_size");
    parser.parse(argc, argv);
    
    int float_size = size_mb * 1024 * 1024 / sizeof(float);
    std::printf("size_mb: %f float_size: %d\n", size_mb, float_size);
    std::vector<float> raw_data(float_size);
    for(int i = 0; i < float_size; i++) {
        raw_data[i] = i;
    }
    DeviceBuffer<float> value(raw_data);
    DeviceBuffer<float> out(grid_size * block_size);
    // warmup
    add_sum<<<grid_size, block_size>>>(value.data(), out.data(), float_size);
    GpuTimer timer;
    float sum_time = 0;
    timer.start("cal");
    for(int i = 0; i < 100; i++) {
        add_sum<<<grid_size, block_size>>>(value.data(), out.data(), float_size);
        CHECK_CUDA_CALL(cudaGetLastError());
    }
    sum_time += timer.end("cal", false);
    float avg_time = sum_time / 100.0;
    std::printf("avg_time: %f ms\n", avg_time);
    std::printf("bandwidth: %f GB/s\n", (float_size) * sizeof(float) * 50 / (avg_time / 1000) / 1024 / 1024 / 1024);
    
    return 0;
}
