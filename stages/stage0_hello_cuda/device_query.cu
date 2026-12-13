#include "common.cuh"

int main() {

    int device_count = 0;
    CHECK_CUDA_CALL(cudaGetDeviceCount(&device_count));

    for(int dev = 0; dev < device_count; dev++){
        cudaDeviceProp prop{};
        CHECK_CUDA_CALL(cudaGetDeviceProperties(&prop, dev));

        double mem_clock_hz = static_cast<double>(prop.memoryClockRate) * 1e3;
        double peak_bw_gbs = (mem_clock_hz * 2.0 * (prop.memoryBusWidth / 8.0)) / 1e9;

        std::cout << "Device " << dev << ": " << prop.name << std::endl;
        std::cout << "  Total memory: " << prop.totalGlobalMem << " bytes" << std::endl;
        std::printf("Device %d: %s\n", dev, prop.name);
        std::printf("  Compute Capability       : %d.%d (sm_%d%d)\n",
                    prop.major, prop.minor, prop.major, prop.minor);
        std::printf("  SM Count                 : %d\n", prop.multiProcessorCount);
        std::printf("  Warp Size                : %d\n", prop.warpSize);
        std::printf("  Max Threads / Block      : %d\n", prop.maxThreadsPerBlock);
        std::printf("  Max Threads / SM         : %d\n", prop.maxThreadsPerMultiProcessor);
        std::printf("  Max Blocks / SM          : %d\n", prop.maxBlocksPerMultiProcessor);
        std::printf("  Global Memory            : %.2f GB\n",
                    prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
        std::printf("  L2 Cache Size            : %.2f MB\n",
                    prop.l2CacheSize / (1024.0 * 1024.0));
        std::printf("  Shared Mem / Block       : %.1f KB\n",
                    prop.sharedMemPerBlock / 1024.0);
        std::printf("  Shared Mem / SM          : %.1f KB\n",
                    prop.sharedMemPerMultiprocessor / 1024.0);
        
        std::printf("  Regs / Block (32-bit)    : %d\n", prop.regsPerBlock);
        std::printf("  Memory Bus Width         : %d-bit\n", prop.memoryBusWidth);
        std::printf("  Peak Memory Bandwidth    : %.1f GB/s\n\n", peak_bw_gbs);
    }


    return 0;
}