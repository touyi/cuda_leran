#include "common.cuh"
#include "flags.cuh"
#include <cstddef>
#include <cuda_runtime_api.h>
#include <fstream>
#include <string>
#include <utility>
#include <vector>
#include "device_buffer.cuh"
#include <cmath>
#include <sstream>
#include <cstdio>
#include <algorithm>
#include <string>
#include <numeric>
#include "timer.cuh"


void load_data(const std::string& db_path, const std::string& query_path, 
            int embedding_dim, 
            int db_size,
            int query_size,
            std::vector<float>& db,
            std::vector<float>& query) {
    std::ifstream db_f(db_path, std::ios::binary);
    if (!db_f.is_open()) {
        throw std::runtime_error("Failed to open data file: " + db_path);
    }

    std::ifstream query_f(query_path, std::ios::binary);
    if (!query_f.is_open()) {
        throw std::runtime_error("Failed to open data file: " + query_path);
    }

    db.resize(static_cast<size_t>(db_size) * embedding_dim);
    query.resize(static_cast<size_t>(query_size) * embedding_dim);

    db_f.read(reinterpret_cast<char*>(db.data()), db.size() * sizeof(float));
    query_f.read(reinterpret_cast<char*>(query.data()), query.size() * sizeof(float));
}

void load_ground_truth(const std::string& ground_truth_path, std::vector<std::pair<int, float>>& ground_truth) {
    std::ifstream ground_truth_f(ground_truth_path);
    if (!ground_truth_f.is_open()) {
        throw std::runtime_error("Failed to open data file: " + ground_truth_path);
    }
    std::string line;
    while (std::getline(ground_truth_f, line)) {
        // line -> "123 0.5"
        int index;
        float score;
        std::istringstream(line) >> index >> score;
        ground_truth.push_back({index, score});
    }
}

void transpose_db(const std::vector<float>& db, std::vector<float>& db_transposed, int n, int d) {
    db_transposed.resize(db.size());
    for(int row = 0; row < n; row++) {
        for(int col = 0; col < d; col++) {
            db_transposed[col * n + row] = db[row * d + col];
        }
    }
}

// scores 按 query 行主序排列（query_size x db_size），对每行单独取 Top-K
std::vector<int> compute_topk_batch(const std::vector<float>& scores, int query_size, int db_size, int k) {
    std::vector<int> topk(static_cast<size_t>(query_size) * k);
    std::vector<int> indices(db_size);
    for (int q = 0; q < query_size; ++q) {
        const float* row = scores.data() + static_cast<size_t>(q) * db_size;
        std::iota(indices.begin(), indices.end(), 0);
        std::partial_sort(indices.begin(), indices.begin() + k, indices.end(),
                          [row](int a, int b) { return row[a] > row[b]; });
        std::copy_n(indices.begin(), k, topk.begin() + static_cast<size_t>(q) * k);
    }
    return topk;
}

template<int TILE> __global__ void tiled_gemm(const float* db_transposed, const float* query, float* scores, int db_size, int query_size, int embedding_dim) {
    __shared__ float query_tile[TILE][TILE];
    __shared__ float db_tile[TILE][TILE];
    int out_y = blockIdx.y * TILE + threadIdx.y;
    int out_x = blockIdx.x * TILE + threadIdx.x;
    int num_tiles = embedding_dim / TILE;
    float acc = 0;
    for (int i = 0; i < num_tiles; i++) {

        query_tile[threadIdx.y][threadIdx.x] = out_y >= query_size || i * TILE + threadIdx.x >= embedding_dim ? 0 : query[out_y * embedding_dim + i * TILE + threadIdx.x];
        // query_tile[threadIdx.y][threadIdx.x] = query[out_y * embedding_dim + i * TILE + threadIdx.x];
        int db_row = (i * TILE + threadIdx.y);
        db_tile[threadIdx.y][threadIdx.x] = db_row >= embedding_dim || out_x >= db_size ? 0 : db_transposed[db_row * db_size + out_x];
        // db_tile[threadIdx.y][threadIdx.x] = db_transposed[db_row * db_size + out_x];
        __syncthreads();
        for (int k = 0; k < TILE; k++) {
            acc += query_tile[threadIdx.y][k] * db_tile[k][threadIdx.x];
        }
        __syncthreads();
    }
    if (out_y < query_size && out_x < db_size)
        scores[out_y * db_size + out_x] = acc;
}


int main(int argc, char** argv) {

    std::string db_path = "/home/touyi/cuda_learn/stages/stage1_baseline_and_naive/data/db.bin";
    std::string query_path = "/home/touyi/cuda_learn/stages/stage2_memory_and_gemm/data/queries_64.bin";
    std::string ground_truth_path = "/home/touyi/cuda_learn/stages/stage2_memory_and_gemm/data/gt_batch64_topk.txt";
    size_t db_size = 1000000;
    size_t query_size = 64;
    int embedding_dim = 128;

    std::vector<float> db;
    std::vector<float> query;
    std::vector<std::pair<int, float>> ground_truth;
    load_data(db_path, query_path, embedding_dim, db_size, query_size, db, query);
    load_ground_truth(ground_truth_path, ground_truth);

    std::vector<float> db_transposed;
    transpose_db(db, db_transposed, db_size, embedding_dim);

    DeviceBuffer<float> scores_dev(db_size * query_size);
    DeviceBuffer<float> db_transposed_dev(db_transposed);
    DeviceBuffer<float> query_dev(query);
    scores_dev.zero();

    const int tile = 32;
    GpuTimer timer;

    // warmup
    tiled_gemm<tile><<<dim3((db_size + (tile - 1)) / tile, (query_size + (tile - 1)) / tile), dim3(tile, tile)>>>(
        db_transposed_dev.data(), query_dev.data(), scores_dev.data(), db_size, query_size, embedding_dim);
    CHECK_CUDA_CALL(cudaGetLastError());
    timer.start("cal");
    for (int i = 0; i < 20; i++) {
        tiled_gemm<tile><<<dim3((db_size + (tile - 1)) / tile, (query_size + (tile - 1)) / tile), dim3(tile, tile)>>>(
            db_transposed_dev.data(), query_dev.data(), scores_dev.data(), db_size, query_size, embedding_dim);
        CHECK_CUDA_CALL(cudaGetLastError());
    }
    float avg_time = timer.end("cal", false) / 20;
    std::printf("cal avg: %f\n", avg_time);
    std::vector<float> scores_host;
    scores_dev.copy_to_host(scores_host);

    const int k = 10;
    std::vector<int> topk = compute_topk_batch(
        scores_host, static_cast<int>(query_size), static_cast<int>(db_size), k);

    int match = 0;
    for (size_t i = 0; i < ground_truth.size(); ++i) {
        if (topk[i] == ground_truth[i].first) ++match;
    }
    std::printf("[v3_tiled] Recall@%d = %d/%zu (%.1f%%)\n",
                k, match, ground_truth.size(), 100.0 * match / ground_truth.size());
    for (int i = 0; i < k; ++i) {
        std::printf("  query0 #%2d  idx=%8d  score=%.6f\n",
                    i + 1, topk[i], scores_host[topk[i]]);
    }

    return 0;
} 