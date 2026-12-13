#pragma once
#include <iostream>
#include <cuda_runtime.h>

#define CHECK_CUDA_CALL(call) \
    do { \
        auto ret = call; \
        if (ret != cudaSuccess) { \
            std::cerr << "CUDA error: " << cudaGetErrorString(ret) << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
            exit(1); \
        } \
    } while (0)
