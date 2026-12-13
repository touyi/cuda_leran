#include "common.cuh"
#include "flags.cuh"
#include <fstream>
#include <string>
#include <vector>
#include "device_buffer.cuh"
#include <cstdio>
#include <algorithm>
#include <string>
#include <numeric>
#include "timer.cuh"

__global__ void dot_product_kernel(const float* db, const float* query, float* scores, int n, int d) {
    for (int i = blockDim.x * blockIdx.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float dot = 0.0f;
        for (int j = 0; j < d; j++) {
            dot += db[i * d + j] * query[j];
        }
        scores[i] = dot;
    }
}

void load_data(const std::string& data_path, int embedding_dim, int db_size, std::vector<float>& query, std::vector<float>& db) {
    std::string db_path = data_path + "/db.bin";
    std::string query_path = data_path + "/query.bin";
    std::ifstream db_f(db_path, std::ios::binary);
    if (!db_f.is_open()) {
        throw std::runtime_error("Failed to open data file: " + db_path);
    }

    std::ifstream query_f(query_path, std::ios::binary);
    if (!query_f.is_open()) {
        throw std::runtime_error("Failed to open data file: " + query_path);
    }

    db.resize(db_size * embedding_dim);
    query.resize(embedding_dim);
    
    db_f.read((char*)&db[0], db.size() * sizeof(float));
    query_f.read((char*)&query[0], query.size() * sizeof(float));
}

std::vector<int> compute_topk(const std::vector<float>& scores, int k) {
    std::vector<int> indices(scores.size());
    std::iota(indices.begin(), indices.end(), 0);
    std::partial_sort(indices.begin(), indices.begin() + k, indices.end(),
                      [&scores](int a, int b) { return scores[a] > scores[b]; });
    indices.resize(k);
    return indices;
}

int main(int argc, char** argv) {
    FlagParser parser;

    std::string data_path = "/home/touyi/cuda_learn/stages/stage1_baseline_and_naive/data";
    int embedding_dim = 128;
    int db_size = 1'000'000;
    int grid_size = 1;
    int block_size = 256;
    bool copy_db = false;
    parser.add("path", data_path, "data path");
    parser.add("dim", embedding_dim, "embedding dimension");
    parser.add("db_size", db_size, "database size");
    parser.add("grid_size", grid_size, "grid size");
    parser.add("block_size", block_size, "block size");
    parser.add("copy_db", copy_db, "copy db to device");

    int k = 10;
    int iters = 20;
    parser.add("k", k, "top-k");
    parser.add("iters", iters, "iters");

    parser.parse(argc, argv);

    std::vector<float> query;
    std::vector<float> db;
    std::vector<float> scores(db_size);
    load_data(data_path, embedding_dim, db_size, query, db);

    // warmup
    {
        DeviceBuffer<float> scores_dev(db_size);
        DeviceBuffer<float> query_dev(query);
        DeviceBuffer<float> db_dev(db);
        dot_product_kernel<<<grid_size, block_size>>>(db_dev.data(), query_dev.data(), scores_dev.data(), db_size, embedding_dim);
        CHECK_CUDA_CALL(cudaDeviceSynchronize());
    }
    // warmup end

    GpuTimer gpu_timer;
    CpuTimer cpu_timer;

    gpu_timer.start("h2d");

    DeviceBuffer<float> scores_dev(db_size);
    DeviceBuffer<float> query_dev(query);
    DeviceBuffer<float> db_dev(db);

    gpu_timer.end("h2d");
    float sum_time = 0.0f;
    for (int i = 0; i < iters; i++) {
        gpu_timer.start("k");
        if (copy_db) {
            db_dev.copy_from_host(db);
        }
        dot_product_kernel<<<grid_size, block_size>>>(db_dev.data(), query_dev.data(), scores_dev.data(), db_size, embedding_dim);
        CHECK_CUDA_CALL(cudaDeviceSynchronize());
        sum_time += gpu_timer.end("k", false);
    }
    float avg_time = sum_time / iters;
    std::printf("cal avg time: %f ms bandwidth: %f GB/s\n", 
        avg_time, 
        (static_cast<double>(static_cast<size_t>(db_size) * embedding_dim + scores.size()) * sizeof(float)) / (avg_time * 1e6));
    
    gpu_timer.start("d2h");
    scores_dev.copy_to_host(scores);
    gpu_timer.end("d2h");

    cpu_timer.start("compute_topk");
    std::vector<int> topk_indices = compute_topk(scores, k);
    cpu_timer.end("compute_topk");

    for (int i = 0; i < k; i++) {
        // # 1  idx=  923082  score=0.391427
        std::printf("# %d  idx=  %d  score= %f\n", i, topk_indices[i], scores[topk_indices[i]]);
    }


    return 0;
}