#include "common.cuh"
#include "flags.cuh"
#include "timer.cuh"
#include "device_buffer.cuh"
#include <cmath>
#include <cuda_runtime_api.h>
#include <vector>

__device__ float warp_div(float val, bool cond) {
    float ret = val;
    if (cond) {
        // return val * 2;
        for (int i = 0; i < 500; i++) ret = sinf(ret) * 1.0001f + 0.0001f;
    } else {
        for (int i = 0; i < 500; i++) ret = cosf(ret) * 1.0001f + 0.0001f;
    }
    return ret;
}

__global__ void warp_div_kernel_sync(float* value, float* out, int n) {
    bool cond = (threadIdx.x / 32) % 2;

    for (int i = blockDim.x * blockIdx.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        out[i] = warp_div(value[i], cond);
    }
}



__global__ void warp_div_kernel_async(float* value, float* out, int n) {
    bool cond = threadIdx.x % 2;

    for (int i = blockDim.x * blockIdx.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        out[i] = warp_div(value[i], cond);
    }
}

int main(int argc, char* argv[]) {
    FlagParser parser;
    int mode = 0;
    int n = 10000000;
    int grid_size = 128;
    int block_size = 256;
    parser.add("mode", mode);
    parser.add("n", n);
    parser.add("grid_size", grid_size);
    parser.add("block_size", block_size);
    parser.parse(argc, argv);

    std::vector<float> value(n);
    for (int i = 0; i < n; i++) {
        value[i] = i;
    }

    DeviceBuffer<float> value_buf(value);
    DeviceBuffer<float> out_buf(n);
    GpuTimer timer;
    if (mode == 0) {
        // warmup
        warp_div_kernel_sync<<<grid_size, block_size>>>(value_buf.data(), out_buf.data(), n);
        timer.start("mode_0");
        for (int i = 0; i < 20; i++) {
            warp_div_kernel_sync<<<grid_size, block_size>>>(value_buf.data(), out_buf.data(), n);
            CHECK_CUDA_CALL(cudaGetLastError());
        }
        auto time = timer.end("mode_0", false);
        std::cout << "mode_0 time: " << time / 20 << std::endl;
    } else if (mode == 1) {
        // warmup
        warp_div_kernel_async<<<grid_size, block_size>>>(value_buf.data(), out_buf.data(), n);
        timer.start("mode_1");
        for (int i = 0; i < 20; i++) {
            warp_div_kernel_async<<<grid_size, block_size>>>(value_buf.data(), out_buf.data(), n);
            CHECK_CUDA_CALL(cudaGetLastError());
        }
        auto time = timer.end("mode_1", false);
        std::cout << "mode_1 time: " << time / 20 << std::endl;
    }
}