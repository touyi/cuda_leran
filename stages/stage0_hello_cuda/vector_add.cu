#include "common.cuh"
#include <cmath>
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#include <driver_types.h>
#include <vector>
#include "timer.cuh"
#include "flags.cuh"

__global__ void vector_add_kernel_grid_loop(const float* a, const float* b, float* c, int n) {
    for(int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        c[i] = a[i] + b[i];
    }
}

__global__ void vector_add_kernel(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= n) return;
    c[i] = a[i] + b[i];
}


int main(int argc, char** argv) {
    int N = 100'000'000;
    int block_size = 256;
    int grid_size = 0;
    int iters = 20;
    bool loop = false;

    FlagParser parser;
    parser.add("block_size", block_size, "block size");
    parser.add("grid_size", grid_size, "grid_size");
    parser.add("n", N, "vector size");
    parser.add("iters", iters, "kernel benchmark iterations");
    parser.add("loop", loop, "grid strip loop");
    parser.parse(argc, argv);
    if (grid_size == 0) {
        grid_size = (N + block_size - 1) / block_size;
    }
    std::vector<float> a(N);
    std::vector<float> b(N);
    std::vector<float> c_c(N);
    std::vector<float> g_c(N);

    
    long size = N * sizeof(float);
    std::cout << "Vector add size:" << size  / 1024 / 1024 << " MB" << std::endl;

    float* d_a, *d_b, *d_c;
    CHECK_CUDA_CALL(cudaMalloc(&d_a, size));
    CHECK_CUDA_CALL(cudaMalloc(&d_b, size));
    CHECK_CUDA_CALL(cudaMalloc(&d_c, size));

    CpuTimer cpu_timer;
    for (int i = 0; i < N; i++) {
        a[i] = (float)i / 2;
        b[i] = (float)i;
        c_c[i] = 0.0f;
        g_c[i] = 0.0f;
    }
    // warmup
    CHECK_CUDA_CALL(cudaMemcpy(d_a, a.data(), size, cudaMemcpyHostToDevice));
    CHECK_CUDA_CALL(cudaMemcpy(d_b, b.data(), size, cudaMemcpyHostToDevice));
    if (loop) {
        vector_add_kernel_grid_loop<<<grid_size, block_size>>>(d_a, d_b, d_c, N);
    } else {
        vector_add_kernel<<<grid_size, block_size>>>(d_a, d_b, d_c, N);
    }
    CHECK_CUDA_CALL(cudaGetLastError());
    CHECK_CUDA_CALL(cudaMemcpy(g_c.data(), d_c, size, cudaMemcpyDeviceToHost));
    CHECK_CUDA_CALL(cudaDeviceSynchronize());
    // warmup end

    GpuTimer gpu_timer;

    gpu_timer.start("h2d");
    cpu_timer.start("gpu");
    CHECK_CUDA_CALL(cudaMemcpy(d_a, a.data(), size, cudaMemcpyHostToDevice));
    CHECK_CUDA_CALL(cudaMemcpy(d_b, b.data(), size, cudaMemcpyHostToDevice));
    gpu_timer.end("h2d");
    float cal_sum_ms = 0.0f;
    for (int r = 0; r < iters; ++r) {
        gpu_timer.start("cal");
        if (loop) {
            vector_add_kernel_grid_loop<<<grid_size, block_size>>>(d_a, d_b, d_c, N);
        } else {
            vector_add_kernel<<<grid_size, block_size>>>(d_a, d_b, d_c, N);
        }
        CHECK_CUDA_CALL(cudaGetLastError());
        cal_sum_ms += gpu_timer.end("cal", false);
    }
    float cal_avg_ms = cal_sum_ms / static_cast<float>(iters);
    double bw_gbs = (3.0 * static_cast<double>(size) / 1e9) / (cal_avg_ms / 1e3);
    std::printf("[GpuTimer] cal (avg of %d): %.3f ms (Effective BW: %.1f GB/s)\n",
                iters, cal_avg_ms, bw_gbs);
    gpu_timer.start("d2h");
    CHECK_CUDA_CALL(cudaMemcpy(g_c.data(), d_c, size, cudaMemcpyDeviceToHost));
    gpu_timer.end("d2h");
    cpu_timer.end("gpu");

    // cpu
    cpu_timer.start("cpu");
    for(int i = 0; i < N; i++) {
        c_c[i] = a[i] + b[i];
    }
    cpu_timer.end("cpu");

    // check
    for(int i = 0; i < N; i++) {
        if(std::fabs(c_c[i] - g_c[i]) > 1e-6f) {
            std::cerr << "Vector add error at index " << i << std::endl;
            exit(1);
        }
    }
    return 0;
}