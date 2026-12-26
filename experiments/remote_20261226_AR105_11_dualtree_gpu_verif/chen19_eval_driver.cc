/*
 * chen19_eval_driver.cc — Clean C++11 benchmark driver for official Chen et al. (NeurIPS 2019)
 * `chenhongge/treeVerification` (unmodified tree_func.hpp / box.hpp / svmreader.hpp).
 *
 * Silences verbose stdout inside tree_func.hpp so I/O does not penalize Chen'19,
 * runs unmodified dfs() + find_reachable_leaves() + find_k_partite_clique() across
 * levels L = 1..max_level, and flushes one JSON record per completed level.
 */

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

// Minimal stub for unused read_libsvm() helper in unmodified box.hpp (avoiding libuv/boost)
struct _StubRow { std::vector<double> f_data; };
struct example_data { std::vector<_StubRow> data_mat; std::vector<int> y; };
struct svm_reader { svm_reader(const std::string&, example_data&) {} void load() {} };

#include "tree_func.hpp"

using namespace std;
using namespace std::chrono;
using json = nlohmann::json;

struct NullBuf : public std::streambuf {
    int overflow(int c) override { return c; }
};

static void read_libsvm_simple(const string& path, vector<vector<double>>& ori_X, vector<int>& ori_y) {
    ifstream fin(path);
    string line;
    int max_dim = 0;
    vector<vector<pair<int, double>>> raw_rows;
    while (getline(fin, line)) {
        if (line.empty()) continue;
        istringstream iss(line);
        double lbl = 0.0;
        if (!(iss >> lbl)) continue;
        ori_y.push_back(lbl > 0.5 ? 1 : 0);
        vector<pair<int, double>> row;
        string tok;
        while (iss >> tok) {
            size_t pos = tok.find(':');
            if (pos == string::npos) continue;
            int idx = stoi(tok.substr(0, pos));
            double val = stod(tok.substr(pos + 1));
            if (idx + 1 > max_dim) max_dim = idx + 1;
            row.push_back({idx, val});
        }
        raw_rows.push_back(std::move(row));
    }
    ori_X.assign(raw_rows.size(), vector<double>(max_dim, 0.0));
    for (size_t i = 0; i < raw_rows.size(); ++i) {
        for (const auto& kv : raw_rows[i]) {
            if (kv.first >= 0 && kv.first < max_dim) ori_X[i][kv.first] = kv.second;
        }
    }
}

int main(int argc, char** argv) {
    if (argc < 8) {
        fprintf(stderr, "Usage: %s <model.json> <points.libsvm> <q_idx> <eps> <max_clique> <max_level> <sign>\n", argv[0]);
        return 2;
    }
    string model_file = argv[1];
    string points_file = argv[2];
    int q_idx = atoi(argv[3]);
    double eps = atof(argv[4]);
    int max_clique = atoi(argv[5]);
    int max_level = atoi(argv[6]);
    double sign = atof(argv[7]); // +1.0 => maximize sum f_t (label=0); -1.0 => maximize -sum f_t (label=1)
    int label = (sign > 0.0) ? 0 : 1;

    // Redirect std::cout during library parsing & search to eliminate stdout I/O penalty
    NullBuf null_buf;
    streambuf* orig_cout = cout.rdbuf(&null_buf);

    vector<vector<double>> ori_X;
    vector<int> ori_y;
    read_libsvm_simple(points_file, ori_X, ori_y);
    if (q_idx < 0 || q_idx >= (int)ori_X.size()) {
        cout.rdbuf(orig_cout);
        fprintf(stderr, "Invalid q_idx %d (size=%zu)\n", q_idx, ori_X.size());
        return 3;
    }

    ifstream tree_data(model_file);
    json model;
    tree_data >> model;

    vector<vector<Leaf>> all_tree_leaves;
    all_tree_leaves.reserve(model.size());
    for (size_t i = 0; i < model.size(); ++i) {
        interval_map<int, Interval> no_constr;
        vector<Leaf> one_tree_leaves;
        dfs(model[i], (int)i, no_constr, one_tree_leaves, -1);
        all_tree_leaves.push_back(std::move(one_tree_leaves));
    }

    // Time ONLY query verification (find_reachable_leaves + multi-level k-partite clique merging)
    auto t0 = high_resolution_clock::now();
    vector<vector<Leaf>> new_nodes_array = find_reachable_leaves(
        ori_X[q_idx], all_tree_leaves, eps, label, -1, 2, 0, false, -100
    );

    // Level 0 (independent-tree sum, before any clique merging)
    double l0_sum = 0.0;
    for (const auto& tleaves : new_nodes_array) {
        double best = (label == 0) ? -1e300 : 1e300;
        for (const auto& lf : tleaves) {
            if (label == 0) best = max(best, lf.value);
            else best = min(best, lf.value);
        }
        l0_sum += best;
    }
    double l0_ub = (sign > 0.0) ? l0_sum : -l0_sum;
    double t_l0 = duration<double>(high_resolution_clock::now() - t0).count();
    fprintf(stdout,
            "{\"level\": 0, \"max_clique\": %d, \"ub\": %.12f, \"elapsed_s\": %.6f, \"n_groups\": %zu, \"reached_root\": %s}\n",
            max_clique, l0_ub, t_l0, new_nodes_array.size(),
            (new_nodes_array.size() <= 1 ? "true" : "false"));
    fflush(stdout);

    for (int l = 0; l < max_level; ++l) {
        auto res = find_k_partite_clique(new_nodes_array, max_clique, eps, label, -1, 2, false);
        double raw_val = get<1>(res);
        new_nodes_array = std::move(get<0>(res));
        double ub_l = (sign > 0.0) ? raw_val : -raw_val;
        double elapsed_s = duration<double>(high_resolution_clock::now() - t0).count();
        size_t tot_cliques = 0;
        for (const auto& g : new_nodes_array) tot_cliques += g.size();
        bool reached_root = (new_nodes_array.size() <= 1);
        fprintf(stdout,
                "{\"level\": %d, \"max_clique\": %d, \"ub\": %.12f, \"elapsed_s\": %.6f, \"n_groups\": %zu, \"total_cliques\": %zu, \"reached_root\": %s}\n",
                l + 1, max_clique, ub_l, elapsed_s, new_nodes_array.size(), tot_cliques,
                (reached_root ? "true" : "false"));
        fflush(stdout);
        if (reached_root) break;
    }

    cout.rdbuf(orig_cout);
    return 0;
}
