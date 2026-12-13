#include "flags.cuh"
#include "timer.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

void load_data(const std::string& data_path, int embedding_dim, int db_size,
               std::vector<float>& query, std::vector<float>& db) {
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

    db.resize(static_cast<size_t>(db_size) * embedding_dim);
    query.resize(embedding_dim);

    db_f.read(reinterpret_cast<char*>(db.data()), db.size() * sizeof(float));
    query_f.read(reinterpret_cast<char*>(query.data()), query.size() * sizeof(float));
}

std::vector<int> compute_topk(const std::vector<float>& scores, int k) {
    std::vector<int> indices(scores.size());
    std::iota(indices.begin(), indices.end(), 0);
    std::partial_sort(indices.begin(), indices.begin() + k, indices.end(),
                      [&scores](int a, int b) { return scores[a] > scores[b]; });
    indices.resize(k);
    return indices;
}

void verify_against_gt(const std::string& data_path, const std::vector<int>& topk,
                       const std::vector<float>& scores, const char* tag) {
    std::ifstream gt_f(data_path + "/gt_topk.txt");
    if (!gt_f.is_open()) return;

    int gt_idx = 0;
    float gt_score = 0.0f;
    int match = 0;
    float max_err = 0.0f;
    for (size_t i = 0; i < topk.size() && (gt_f >> gt_idx >> gt_score); ++i) {
        if (topk[i] == gt_idx) ++match;
        float err = std::fabs(scores[topk[i]] - gt_score);
        if (err > max_err) max_err = err;
    }
    std::printf("[%s] Recall@%zu = %d/%zu (%.1f%%), max_score_err = %.6e\n",
                tag, topk.size(), match, topk.size(),
                100.0 * match / topk.size(), max_err);
}

int main(int argc, char** argv) {
    FlagParser parser;

    std::string data_path = "/home/touyi/cuda_learn/stages/stage1_baseline_and_naive/data";
    int embedding_dim = 128;
    int db_size = 1'000'000;
    int k = 10;
    int iters = 5;
    parser.add("path", data_path, "data path");
    parser.add("dim", embedding_dim, "embedding dimension");
    parser.add("db_size", db_size, "database size");
    parser.add("k", k, "top-k");
    parser.add("iters", iters, "benchmark iterations");
    parser.parse(argc, argv);

    std::vector<float> query;
    std::vector<float> db;
    load_data(data_path, embedding_dim, db_size, query, db);
    std::printf("Loaded db: %d x %d (%.2f MB), K=%d, iters=%d\n\n",
                db_size, embedding_dim,
                db.size() * sizeof(float) / (1024.0 * 1024.0), k, iters);

    CpuTimer timer;
    std::vector<float> scores(db_size, 0.0f);

    // V0-single impl here
    double single_dot_ms = 0.0;
    double single_topk_ms = 0.0;
    std::vector<int> topk_single;
    for (int r = 0; r < iters; ++r) {
        timer.start("single_dot");
        for (int i = 0; i < db_size; ++i) {
            const float* vec = db.data() + static_cast<size_t>(i) * embedding_dim;
            float sum = 0.0f;
            for (int d = 0; d < embedding_dim; ++d) {
                sum += vec[d] * query[d];
            }
            scores[i] = sum;
        }
        single_dot_ms += timer.end("single_dot", false);

        timer.start("single_topk");
        topk_single = compute_topk(scores, k);
        single_topk_ms += timer.end("single_topk", false);
    }
    single_dot_ms /= iters;
    single_topk_ms /= iters;
    double single_total_ms = single_dot_ms + single_topk_ms;
    std::printf("[V0-single] dot: %.3f ms | topk: %.3f ms | total: %.3f ms\n",
                single_dot_ms, single_topk_ms, single_total_ms);
    verify_against_gt(data_path, topk_single, scores, "V0-single");

    // V0-omp impl here
    double omp_dot_ms = 0.0;
    double omp_topk_ms = 0.0;
    std::vector<int> topk_omp;
    std::printf("\nOpenMP max threads: %d\n", omp_get_max_threads());
    for (int r = 0; r < iters; ++r) {
        timer.start("omp_dot");
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < db_size; ++i) {
            const float* vec = db.data() + static_cast<size_t>(i) * embedding_dim;
            float sum = 0.0f;
            for (int d = 0; d < embedding_dim; ++d) {
                sum += vec[d] * query[d];
            }
            scores[i] = sum;
        }
        omp_dot_ms += timer.end("omp_dot", false);

        timer.start("omp_topk");
        topk_omp = compute_topk(scores, k);
        omp_topk_ms += timer.end("omp_topk", false);
    }
    omp_dot_ms /= iters;
    omp_topk_ms /= iters;
    double omp_total_ms = omp_dot_ms + omp_topk_ms;
    std::printf("[V0-omp]    dot: %.3f ms | topk: %.3f ms | total: %.3f ms (Speedup vs single: %.2fx)\n",
                omp_dot_ms, omp_topk_ms, omp_total_ms, single_total_ms / omp_total_ms);
    verify_against_gt(data_path, topk_omp, scores, "V0-omp");

    std::printf("\nTop-%d results (V0-omp):\n", k);
    for (int i = 0; i < k; ++i) {
        std::printf("  #%2d  idx=%8d  score=%.6f\n", i + 1, topk_omp[i], scores[topk_omp[i]]);
    }

    return 0;
}
