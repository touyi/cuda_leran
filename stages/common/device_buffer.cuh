#pragma once

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <utility>
#include <vector>

// RAII 显存管理模板类：构造分配、析构自动 cudaFree，禁拷贝、支持移动
template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;

    explicit DeviceBuffer(size_t count) {
        allocate(count);
    }

    // 便利构造：直接按 std::vector 大小分配并完成 H2D 拷贝
    explicit DeviceBuffer(const std::vector<T>& host_vec) {
        allocate(host_vec.size());
        if (!host_vec.empty()) {
            copy_from_host(host_vec);
        }
    }

    ~DeviceBuffer() {
        reset();
    }

    // 禁止拷贝（避免显存重复释放）
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    // 支持移动语义
    DeviceBuffer(DeviceBuffer&& other) noexcept
        : data_(std::exchange(other.data_, nullptr)),
          size_(std::exchange(other.size_, 0)) {}

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            data_ = std::exchange(other.data_, nullptr);
            size_ = std::exchange(other.size_, 0);
        }
        return *this;
    }

    void resize(size_t count) {
        if (count == size_) return;
        reset();
        allocate(count);
    }

    void reset() noexcept {
        if (data_ != nullptr) {
            cudaFree(data_);
            data_ = nullptr;
            size_ = 0;
        }
    }

    void zero(cudaStream_t stream = 0) {
        if (size_ == 0) return;
        if (stream == 0) {
            check(cudaMemset(data_, 0, bytes()), "cudaMemset");
        } else {
            check(cudaMemsetAsync(data_, 0, bytes(), stream), "cudaMemsetAsync");
        }
    }

    // 同步拷贝：Host -> Device
    void copy_from_host(const T* src, size_t count = 0) {
        size_t n = (count == 0) ? size_ : count;
        if (n > size_) {
            std::fprintf(stderr, "[DeviceBuffer ERROR] copy_from_host overflow (%zu > %zu)\n", n, size_);
            std::exit(EXIT_FAILURE);
        }
        if (n == 0) return;
        check(cudaMemcpy(data_, src, n * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy(H2D)");
    }

    void copy_from_host(const std::vector<T>& src) {
        if (size_ == 0 && !src.empty()) {
            allocate(src.size());
        }
        copy_from_host(src.data(), src.size());
    }

    // 同步拷贝：Device -> Host
    void copy_to_host(T* dst, size_t count = 0) const {
        size_t n = (count == 0) ? size_ : count;
        if (n > size_) {
            std::fprintf(stderr, "[DeviceBuffer ERROR] copy_to_host overflow (%zu > %zu)\n", n, size_);
            std::exit(EXIT_FAILURE);
        }
        if (n == 0) return;
        check(cudaMemcpy(dst, data_, n * sizeof(T), cudaMemcpyDeviceToHost), "cudaMemcpy(D2H)");
    }

    void copy_to_host(std::vector<T>& dst) const {
        if (dst.size() < size_) {
            dst.resize(size_);
        }
        copy_to_host(dst.data(), size_);
    }

    // 异步拷贝（供 Stage 4 多 Stream + Pinned Memory 使用）
    void copy_from_host_async(const T* src, size_t count, cudaStream_t stream) {
        if (count > size_) {
            std::fprintf(stderr, "[DeviceBuffer ERROR] copy_from_host_async overflow (%zu > %zu)\n", count, size_);
            std::exit(EXIT_FAILURE);
        }
        if (count == 0) return;
        check(cudaMemcpyAsync(data_, src, count * sizeof(T), cudaMemcpyHostToDevice, stream),
              "cudaMemcpyAsync(H2D)");
    }

    void copy_to_host_async(T* dst, size_t count, cudaStream_t stream) const {
        if (count > size_) {
            std::fprintf(stderr, "[DeviceBuffer ERROR] copy_to_host_async overflow (%zu > %zu)\n", count, size_);
            std::exit(EXIT_FAILURE);
        }
        if (count == 0) return;
        check(cudaMemcpyAsync(dst, data_, count * sizeof(T), cudaMemcpyDeviceToHost, stream),
              "cudaMemcpyAsync(D2H)");
    }

    T* data() noexcept { return data_; }
    const T* data() const noexcept { return data_; }
    size_t size() const noexcept { return size_; }
    size_t bytes() const noexcept { return size_ * sizeof(T); }
    bool empty() const noexcept { return size_ == 0; }

private:
    void allocate(size_t count) {
        if (count == 0) return;
        check(cudaMalloc(&data_, count * sizeof(T)), "cudaMalloc");
        size_ = count;
    }

    static void check(cudaError_t err, const char* op) {
        if (err != cudaSuccess) {
            std::fprintf(stderr, "[DeviceBuffer ERROR] %s failed: %s\n",
                         op, cudaGetErrorString(err));
            std::exit(EXIT_FAILURE);
        }
    }

    T* data_ = nullptr;
    size_t size_ = 0;
};
