#pragma once

#include <chrono>
#include <cstdio>
#include <cstdlib>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif
#include <string>
#include <unordered_map>

// 轻量级 CPU 毫秒计时器（支持按名称多路/嵌套计时）
class CpuTimer {
public:
    void start(const std::string& name) {
        starts_[name] = Clock::now();
    }

    // 结束指定名称的计时：默认打印耗时，并返回毫秒值（若未调用 start 则返回 -1.0）
    double end(const std::string& name, bool print = true) {
        const auto now = Clock::now();
        auto it = starts_.find(name);
        if (it == starts_.end()) {
            std::fprintf(stderr, "[CpuTimer] warning: '%s' was not started.\n", name.c_str());
            return -1.0;
        }

        const double ms = std::chrono::duration<double, std::milli>(now - it->second).count();
        starts_.erase(it);

        if (print) {
            std::printf("[CpuTimer] %s: %.3f ms\n", name.c_str(), ms);
        }
        return ms;
    }

private:
    using Clock = std::chrono::steady_clock;
    std::unordered_map<std::string, Clock::time_point> starts_;
};

#ifdef __CUDACC__
// 轻量级 GPU 毫秒计时器（基于 cudaEvent_t，RAII 自动释放事件，支持即时模式与无阻塞分段模式）
class GpuTimer {
public:
    GpuTimer() = default;
    GpuTimer(const GpuTimer&) = delete;
    GpuTimer& operator=(const GpuTimer&) = delete;

    ~GpuTimer() {
        for (auto& kv : events_) {
            if (kv.second.start) cudaEventDestroy(kv.second.start);
            if (kv.second.stop) cudaEventDestroy(kv.second.stop);
        }
    }

    // 记录开始事件（默认在 stream 0）
    void start(const std::string& name, cudaStream_t stream = 0) {
        auto& pair = get_or_create(name);
        pair.stream = stream;
        pair.stopped = false;
        check(cudaEventRecord(pair.start, stream), "cudaEventRecord(start)");
    }

    // 仅打结束点，不阻塞 CPU（用于连续分段计时，避免中间 sync 干扰总耗时或破坏多流并发）
    void stop(const std::string& name) {
        auto it = events_.find(name);
        if (it == events_.end()) {
            std::fprintf(stderr, "[GpuTimer] warning: '%s' was not started.\n", name.c_str());
            return;
        }
        check(cudaEventRecord(it->second.stop, it->second.stream), "cudaEventRecord(stop)");
        it->second.stopped = true;
    }

    // 读取指定名称的耗时（若尚未同步会自动 cudaEventSynchronize(stop)）
    float elapsed(const std::string& name, bool print = true) {
        auto it = events_.find(name);
        if (it == events_.end() || !it->second.stopped) {
            std::fprintf(stderr, "[GpuTimer] warning: '%s' has no completed stop event.\n",
                         name.c_str());
            return -1.0f;
        }
        check(cudaEventSynchronize(it->second.stop), "cudaEventSynchronize");
        float ms = 0.0f;
        check(cudaEventElapsedTime(&ms, it->second.start, it->second.stop), "cudaEventElapsedTime");
        if (print) {
            std::printf("[GpuTimer] %s: %.3f ms\n", name.c_str(), ms);
        }
        return ms;
    }

    // 即时模式：与 CpuTimer::end 用法一致（打结束点 + 同步 + 打印 + 返回毫秒值）
    float end(const std::string& name, bool print = true) {
        stop(name);
        return elapsed(name, print);
    }

private:
    struct EventPair {
        cudaEvent_t start = nullptr;
        cudaEvent_t stop = nullptr;
        cudaStream_t stream = 0;
        bool stopped = false;
    };

    EventPair& get_or_create(const std::string& name) {
        auto it = events_.find(name);
        if (it != events_.end()) {
            return it->second;
        }
        EventPair pair{};
        check(cudaEventCreate(&pair.start), "cudaEventCreate(start)");
        check(cudaEventCreate(&pair.stop), "cudaEventCreate(stop)");
        auto [inserted, _] = events_.emplace(name, pair);
        return inserted->second;
    }

    static void check(cudaError_t err, const char* op) {
        if (err != cudaSuccess) {
            std::fprintf(stderr, "[GpuTimer ERROR] %s failed: %s\n",
                         op, cudaGetErrorString(err));
            std::exit(EXIT_FAILURE);
        }
    }

    std::unordered_map<std::string, EventPair> events_;
};
#endif // __CUDACC__
