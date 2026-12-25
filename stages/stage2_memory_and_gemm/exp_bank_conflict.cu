#include "common.cuh"
#include "flags.cuh"
#include <cuda_runtime_api.h>
#include <fstream>
#include <string>
#include <vector>
#include "device_buffer.cuh"
#include <cmath>
#include <cstdio>
#include <algorithm>
#include <string>
#include "timer.cuh"


__global__ void bank_conflict_kernel(float* a, float* out, int a_width, int a_height, bool bank) {
    const int TILE = 32;
    __shared__ float s[TILE][TILE + 1];
    int sx = blockIdx.x * blockDim.x;
    int sy = blockIdx.y * blockDim.y;
    for (int l_y = threadIdx.y; l_y < TILE; l_y += blockDim.y) {
        for (int l_x = threadIdx.x; l_x < TILE; l_x += blockDim.x) {
            s[l_y][l_x] = a[(sy + l_y) * a_width + sx + l_x];
        }
    }

    __syncthreads();
    float sum = 0;
    for (int i = 0; i < 200; i++) {
        for (int out_y = threadIdx.y; out_y < TILE; out_y += blockDim.y) {
            for (int out_x = threadIdx.x; out_x < TILE; out_x += blockDim.x) {
                if (bank) sum += s[out_x][out_y];
                else sum += s[out_y][out_x];
            }
        }
    }
    
    if (sum == 12345.0f) {
        out[(sy + threadIdx.y) * a_width + sx + threadIdx.x] = sum;
    }
    

}

int main(int argc, char** argv) {
    const int N = 1024;
    bool bank = true;
    FlagParser parser;
    parser.add("bank", bank);
    parser.parse(argc, argv);

    std::vector<float> a(N * N);
    std::vector<float> out(N * N);

    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            a[i * N + j] = i * j;
        }
    }
    DeviceBuffer<float> a_dev(a);
    DeviceBuffer<float> out_dev(a.size());
    for (int i = 0; i < 3; i++)
        bank_conflict_kernel<<<dim3(N / 32, N / 8), dim3(32, 8)>>>(a_dev.data(), out_dev.data(), N, N, bank);
    CHECK_CUDA_CALL(cudaGetLastError());
    GpuTimer timer;
    timer.start("cal");
    for (int i = 0; i < 20; i++) {
        bank_conflict_kernel<<<dim3(N / 32, N / 8), dim3(32, 8)>>>(a_dev.data(), out_dev.data(), N, N, bank);
    }
    float sum = timer.end("cal", false);
    printf("avg: %f\n", sum / 20.0f);
    out_dev.copy_to_host(out);
    return 0;
}