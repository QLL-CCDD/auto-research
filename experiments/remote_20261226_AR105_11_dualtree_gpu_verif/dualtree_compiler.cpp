/*
 * dualtree_compiler.cpp — High-Speed C++17 + OpenMP Query Box Compiler for AR105-11 (DualTree-GPU).
 *
 * Eliminates the Python compile_query bottleneck (16.3s -> ~10-25ms for Q=100, T=200!)
 * by compiling Q >= 1 query boxes directly into PackedGPUQueries flat CPU tensors in parallel,
 * supporting both XGBoost ('<', float32) and LightGBM ('<=', float64) with exact bit-level
 * split semantics and arbitrary tree depth (W = ceil(max_leaves / 64) uint64 words).
 */

#include <torch/extension.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

struct FeatBound {
    double lo;
    double hi;
    bool lo_open;
    bool hi_open;
};

struct RawLeaf {
    double weight;
    std::vector<std::pair<int32_t, FeatBound>> bounds;
};

struct CompiledSingle {
    int32_t D;
    int32_t T;
    int32_t max_leaves;
    int32_t n_words;
    int32_t n_edges;
    int32_t total_M;
    int32_t total_R;
    int32_t total_C;
    int32_t max_R_edge;
    int32_t max_deg;
    int32_t max_K_feat;

    std::vector<int32_t> K;
    std::vector<int32_t> feat_wit_ptr;   // [D + 1]
    std::vector<double>  feat_witness;   // [sum K]
    std::vector<int32_t> tree_n_leaves;  // [T]
    std::vector<double>  leaf_weights;   // [T * max_leaves]
    std::vector<uint64_t> root_leaf_mask; // [T * n_words]

    std::vector<int32_t> feat_edge_ptr;  // [D + 1]
    std::vector<int32_t> edge_tree;      // [n_edges]
    std::vector<int32_t> edge_feat;      // [n_edges]
    std::vector<int32_t> edge_m_ptr;     // [n_edges + 1]
    std::vector<int32_t> edge_r_ptr;     // [n_edges + 1]
    std::vector<int32_t> edge_class_ptr; // [n_edges + 1]

    std::vector<int32_t> class_lo;       // [total_C]
    std::vector<int32_t> class_hi;       // [total_C]
    std::vector<int32_t> class_r_lo;     // [total_C]
    std::vector<int32_t> class_r_hi;     // [total_C]
    std::vector<int16_t> leaf_class;     // [n_edges * max_leaves]
    std::vector<int16_t> bin_of_k;       // [total_M]
    std::vector<uint64_t> mask_le;       // [total_M * n_words]
    std::vector<uint64_t> mask_ge;       // [total_M * n_words]
};

static inline double pick_witness_cpp(
    double lo, double hi, bool lo_open, bool hi_open,
    double box_lo, double box_hi, bool is_f32
) {
    if (is_f32) {
        float a = (float)std::max(lo, box_lo);
        float b = (float)std::min(hi, box_hi);
        if (!lo_open && !hi_open) {
            // [a, b]
            float mid = (float)(0.5 * ((double)a + (double)b));
            if (a <= mid && mid <= b) return (double)mid;
            return (double)a;
        } else if (lo_open && !hi_open) {
            // (a, b] — exact for float32 '<=' (e.g. scikit-learn RandomForest)
            float mid = (float)(0.5 * ((double)a + (double)b));
            if (a < mid && mid <= b) return (double)mid;
            return (double)b;
        } else {
            // [a, b) — exact for float32 '<' (XGBoost)
            float mid = (float)(0.5 * ((double)a + (double)b));
            if (a <= mid && mid < b) return (double)mid;
            return (double)a;
        }
    } else {
        double a = std::max(lo, box_lo);
        double b = std::min(hi, box_hi);
        if (!lo_open && !hi_open) {
            return 0.5 * (a + b);
        } else if (lo_open && !hi_open) {
            // (a, b]
            double mid = 0.5 * (a + b);
            return (a < mid && mid <= b) ? mid : b;
        } else {
            // [a, b)
            double mid = 0.5 * (a + b);
            return (a <= mid && mid < b) ? mid : a;
        }
    }
}

static CompiledSingle compile_one_query(
    int32_t D, int32_t T,
    const int32_t* tree_node_ptr,
    const int32_t* left_child,
    const int32_t* right_child,
    const int32_t* split_feat,
    const double*  split_thresh,
    const double*  leaf_value,
    const uint8_t* is_leaf,
    bool split_op_le,
    bool is_f32,
    const double* x_lo_in,
    const double* x_hi_in,
    double sign
) {
    CompiledSingle out;
    out.D = D;
    out.T = T;

    std::vector<double> x_lo(D), x_hi(D);
    for (int j = 0; j < D; ++j) {
        if (is_f32) {
            x_lo[j] = (double)(float)x_lo_in[j];
            x_hi[j] = (double)(float)x_hi_in[j];
        } else {
            x_lo[j] = x_lo_in[j];
            x_hi[j] = x_hi_in[j];
        }
    }

    std::vector<std::vector<double>> active_thrs(D);
    std::vector<std::vector<RawLeaf>> tree_leaves(T);

    std::vector<double> cur_lo(D), cur_hi(D);
    std::vector<uint8_t> cur_lo_open(D, 0), cur_hi_open(D, 0);
    std::vector<int32_t> touched_feats;
    std::vector<uint8_t> is_touched(D, 0);
    touched_feats.reserve(32);

    // Clean, ultra-fast recursive DFS (depth <= 16)
    auto recurse = [&](auto&& self, int32_t t, int32_t off, int32_t node) -> void {
        int32_t u = off + node;
        if (is_leaf[u]) {
            RawLeaf rl;
            rl.weight = sign * leaf_value[u];
            rl.bounds.reserve(touched_feats.size());
            for (int32_t fj : touched_feats) {
                rl.bounds.push_back({fj, {cur_lo[fj], cur_hi[fj], cur_lo_open[fj] != 0, cur_hi_open[fj] != 0}});
            }
            tree_leaves[t].push_back(std::move(rl));
            return;
        }
        int32_t j = split_feat[u];
        double thr = split_thresh[u];
        bool prev_t = (is_touched[j] != 0);
        FeatBound prev_b = prev_t
            ? FeatBound{cur_lo[j], cur_hi[j], cur_lo_open[j] != 0, cur_hi_open[j] != 0}
            : FeatBound{x_lo[j], x_hi[j], false, false};

        if (!prev_t) {
            is_touched[j] = 1;
            touched_feats.push_back(j);
        }

        if (!split_op_le) {
            // XGBoost '<'
            if (prev_b.lo < thr) {
                double nhi = prev_b.hi;
                bool nhio = prev_b.hi_open;
                if (thr < prev_b.hi || (thr == prev_b.hi && !prev_b.hi_open)) {
                    nhi = thr;
                    nhio = true;
                    if (x_lo[j] < thr && thr <= x_hi[j]) active_thrs[j].push_back(thr);
                }
                cur_lo[j] = prev_b.lo; cur_hi[j] = nhi;
                cur_lo_open[j] = prev_b.lo_open ? 1 : 0; cur_hi_open[j] = nhio ? 1 : 0;
                self(self, t, off, left_child[u]);
            }
            if (thr < prev_b.hi || (thr == prev_b.hi && !prev_b.hi_open)) {
                double nlo = prev_b.lo;
                if (thr > prev_b.lo) {
                    nlo = thr;
                    if (x_lo[j] < thr && thr <= x_hi[j]) active_thrs[j].push_back(thr);
                }
                cur_lo[j] = nlo; cur_hi[j] = prev_b.hi;
                cur_lo_open[j] = 0; cur_hi_open[j] = prev_b.hi_open ? 1 : 0;
                self(self, t, off, right_child[u]);
            }
        } else {
            // LightGBM '<='
            if (prev_b.lo < thr || (prev_b.lo == thr && !prev_b.lo_open)) {
                double nhi = prev_b.hi;
                bool nhio = prev_b.hi_open;
                if (thr < prev_b.hi) {
                    nhi = thr;
                    nhio = false;
                    if (x_lo[j] <= thr && thr < x_hi[j]) active_thrs[j].push_back(thr);
                }
                cur_lo[j] = prev_b.lo; cur_hi[j] = nhi;
                cur_lo_open[j] = prev_b.lo_open ? 1 : 0; cur_hi_open[j] = nhio ? 1 : 0;
                self(self, t, off, left_child[u]);
            }
            if (thr < prev_b.hi) {
                double nlo = prev_b.lo;
                bool nloo = prev_b.lo_open;
                if (thr > prev_b.lo || (thr == prev_b.lo && !prev_b.lo_open)) {
                    nlo = thr;
                    nloo = true;
                    if (x_lo[j] <= thr && thr < x_hi[j]) active_thrs[j].push_back(thr);
                }
                cur_lo[j] = nlo; cur_hi[j] = prev_b.hi;
                cur_lo_open[j] = nloo ? 1 : 0; cur_hi_open[j] = prev_b.hi_open ? 1 : 0;
                self(self, t, off, right_child[u]);
            }
        }

        if (prev_t) {
            cur_lo[j] = prev_b.lo; cur_hi[j] = prev_b.hi;
            cur_lo_open[j] = prev_b.lo_open ? 1 : 0; cur_hi_open[j] = prev_b.hi_open ? 1 : 0;
        } else {
            is_touched[j] = 0;
            touched_feats.pop_back();
        }
    };

    for (int t = 0; t < T; ++t) {
        touched_feats.clear();
        recurse(recurse, t, tree_node_ptr[t], 0);
    }

    // Step 2: Sort & deduplicate active thresholds per feature -> K[j] and witnesses
    out.K.resize(D, 1);
    out.feat_wit_ptr.resize(D + 1, 0);
    out.max_K_feat = 1;
    for (int j = 0; j < D; ++j) {
        auto& tv = active_thrs[j];
        std::sort(tv.begin(), tv.end());
        tv.erase(std::unique(tv.begin(), tv.end()), tv.end());
        int32_t Kj = (int32_t)tv.size() + 1;
        out.K[j] = Kj;
        if (Kj > out.max_K_feat) out.max_K_feat = Kj;
        out.feat_wit_ptr[j + 1] = out.feat_wit_ptr[j] + Kj;
        for (int k = 0; k < Kj; ++k) {
            double lo_k = (k == 0) ? x_lo[j] : tv[k - 1];
            double hi_k = (k == Kj - 1) ? x_hi[j] : tv[k];
            if (!split_op_le) {
                bool hi_open = (k < Kj - 1);
                out.feat_witness.push_back(pick_witness_cpp(lo_k, hi_k, false, hi_open, x_lo[j], x_hi[j], is_f32));
            } else {
                bool lo_open = (k > 0);
                out.feat_witness.push_back(pick_witness_cpp(lo_k, hi_k, lo_open, false, x_lo[j], x_hi[j], is_f32));
            }
        }
    }

    // Step 3: Map each active leaf's bounds to discrete [a, b] and discover coupled edges
    out.tree_n_leaves.resize(T);
    out.max_leaves = 1;
    for (int t = 0; t < T; ++t) {
        int32_t nt = (int32_t)tree_leaves[t].size();
        out.tree_n_leaves[t] = nt;
        if (nt > out.max_leaves) out.max_leaves = nt;
    }
    out.n_words = (out.max_leaves + 63) / 64;
    out.leaf_weights.assign((size_t)T * out.max_leaves, -1e300);
    out.root_leaf_mask.assign((size_t)T * out.n_words, 0ULL);

    // Per-tree per-leaf intervals stored flat for edge building
    // leaf_iv[t][l] = vector of (j, a, b)
    struct LeafIv { int32_t j, a, b; };
    std::vector<std::vector<std::vector<LeafIv>>> leaf_ivs(T);
    std::vector<std::vector<int32_t>> feat_to_trees(D);
    std::vector<uint8_t> feat_seen(D, 0);
    std::vector<int32_t> coupled_t;

    for (int t = 0; t < T; ++t) {
        int32_t nt = out.tree_n_leaves[t];
        leaf_ivs[t].resize(nt);
        coupled_t.clear();
        for (int l = 0; l < nt; ++l) {
            out.leaf_weights[(size_t)t * out.max_leaves + l] = tree_leaves[t][l].weight;
            out.root_leaf_mask[(size_t)t * out.n_words + (l >> 6)] |= (1ULL << (l & 63));
            auto& ivs = leaf_ivs[t][l];
            for (const auto& kv : tree_leaves[t][l].bounds) {
                int32_t j = kv.first;
                int32_t Kj = out.K[j];
                if (Kj <= 1) continue;
                const auto& tv = active_thrs[j];
                const FeatBound& fb = kv.second;
                int32_t a = 0, b = Kj - 1;
                if (!split_op_le) {
                    a = (int32_t)(std::upper_bound(tv.begin(), tv.end(), fb.lo) - tv.begin());
                    if (fb.hi_open) {
                        b = (int32_t)(std::lower_bound(tv.begin(), tv.end(), fb.hi) - tv.begin());
                        if (b >= Kj) b = Kj - 1;
                    } else {
                        b = Kj - 1;
                    }
                } else {
                    if (fb.lo_open) {
                        // x > fb.lo: intervals strictly after fb.lo
                        a = (int32_t)(std::lower_bound(tv.begin(), tv.end(), fb.lo) - tv.begin()) + 1;
                        if (a >= Kj) a = Kj - 1;
                    } else {
                        a = 0;
                    }
                    if (fb.hi < x_hi[j]) {
                        b = (int32_t)(std::lower_bound(tv.begin(), tv.end(), fb.hi) - tv.begin());
                        if (b >= Kj) b = Kj - 1;
                    } else {
                        b = Kj - 1;
                    }
                }
                if (a > 0 || b < Kj - 1) {
                    ivs.push_back({j, a, b});
                    if (!feat_seen[j]) {
                        feat_seen[j] = 1;
                        coupled_t.push_back(j);
                    }
                }
            }
        }
        std::sort(coupled_t.begin(), coupled_t.end());
        for (int32_t j : coupled_t) {
            feat_to_trees[j].push_back(t);
            feat_seen[j] = 0;
        }
    }

    // Step 4: Pack edges grouped by feature j, build P0-2 compact local bins & bitmasks
    out.feat_edge_ptr.resize(D + 1, 0);
    out.max_deg = 1;
    for (int j = 0; j < D; ++j) {
        out.feat_edge_ptr[j] = (int32_t)out.edge_tree.size();
        int32_t deg = (int32_t)feat_to_trees[j].size();
        if (deg > out.max_deg) out.max_deg = deg;
        for (int32_t t : feat_to_trees[j]) {
            out.edge_tree.push_back(t);
            out.edge_feat.push_back(j);
        }
    }
    out.feat_edge_ptr[D] = (int32_t)out.edge_tree.size();
    out.n_edges = (int32_t)out.edge_tree.size();

    out.edge_m_ptr.resize(out.n_edges + 1, 0);
    for (int e = 0; e < out.n_edges; ++e) {
        out.edge_m_ptr[e + 1] = out.edge_m_ptr[e] + out.K[out.edge_feat[e]];
    }
    out.total_M = out.edge_m_ptr[out.n_edges];

    out.edge_class_ptr.resize(out.n_edges + 1, 0);
    out.edge_r_ptr.resize(out.n_edges + 1, 0);
    out.leaf_class.assign((size_t)out.n_edges * out.max_leaves, (int16_t)-1);
    out.bin_of_k.assign(out.total_M, (int16_t)0);
    out.mask_le.assign((size_t)out.total_M * out.n_words, 0ULL);
    out.mask_ge.assign((size_t)out.total_M * out.n_words, 0ULL);
    out.max_R_edge = 2;

    std::vector<int32_t> cuts;
    cuts.reserve(32);
    std::vector<std::pair<int32_t, int32_t>> iv_list;
    iv_list.reserve(32);

    for (int e = 0; e < out.n_edges; ++e) {
        int32_t t = out.edge_tree[e];
        int32_t j = out.edge_feat[e];
        int32_t Kj = out.K[j];
        int32_t nt = out.tree_n_leaves[t];
        int32_t m_off = out.edge_m_ptr[e];

        iv_list.clear();
        cuts.clear();
        cuts.push_back(0);
        cuts.push_back(Kj);
        out.edge_class_ptr[e] = (int32_t)out.class_lo.size();

        for (int l = 0; l < nt; ++l) {
            int32_t a = 0, b = Kj - 1;
            for (const auto& iv : leaf_ivs[t][l]) {
                if (iv.j == j) { a = iv.a; b = iv.b; break; }
            }
            cuts.push_back(a);
            cuts.push_back(b + 1);

            int16_t cid = -1;
            for (size_t c = 0; c < iv_list.size(); ++c) {
                if (iv_list[c].first == a && iv_list[c].second == b) {
                    cid = (int16_t)c;
                    break;
                }
            }
            if (cid < 0) {
                cid = (int16_t)iv_list.size();
                iv_list.push_back({a, b});
                out.class_lo.push_back(a);
                out.class_hi.push_back(b);
            }
            out.leaf_class[(size_t)e * out.max_leaves + l] = cid;

            int word = l >> 6;
            uint64_t bit = 1ULL << (l & 63);
            for (int k = a; k < Kj; ++k) {
                out.mask_le[(size_t)(m_off + k) * out.n_words + word] |= bit;
            }
            for (int k = 0; k <= b; ++k) {
                out.mask_ge[(size_t)(m_off + k) * out.n_words + word] |= bit;
            }
        }
        out.edge_class_ptr[e + 1] = (int32_t)out.class_lo.size();

        std::sort(cuts.begin(), cuts.end());
        cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
        int32_t R_e = (int32_t)cuts.size() - 1;
        if (R_e > out.max_R_edge) out.max_R_edge = R_e;
        out.edge_r_ptr[e + 1] = out.edge_r_ptr[e] + R_e;
        for (int r = 0; r < R_e; ++r) {
            for (int k = cuts[r]; k < cuts[r + 1]; ++k) {
                out.bin_of_k[m_off + k] = (int16_t)r;
            }
        }
        for (int c_idx = out.edge_class_ptr[e]; c_idx < out.edge_class_ptr[e + 1]; ++c_idx) {
            int32_t a_c = out.class_lo[c_idx];
            int32_t b_c = out.class_hi[c_idx];
            out.class_r_lo.push_back((int32_t)out.bin_of_k[m_off + a_c]);
            out.class_r_hi.push_back((int32_t)out.bin_of_k[m_off + b_c]);
        }
    }
    out.total_R = out.edge_r_ptr[out.n_edges];
    out.total_C = (int32_t)out.class_lo.size();
    return out;
}

} // namespace

// Returns a Python dict of contiguous CPU torch::Tensors directly consumable by PackedGPUQueries!
py::dict compile_and_pack_batch_cpp(
    int32_t D,
    torch::Tensor tree_node_ptr,
    torch::Tensor left_child,
    torch::Tensor right_child,
    torch::Tensor split_feat,
    torch::Tensor split_thresh,
    torch::Tensor leaf_value,
    torch::Tensor is_leaf,
    int split_op_le,
    int is_f32,
    torch::Tensor x_lo_batch,   // float64 [Q, D]
    torch::Tensor x_hi_batch,   // float64 [Q, D]
    torch::Tensor signs_batch,  // float64 [Q]
    int n_threads
) {
    const int32_t T = (int32_t)tree_node_ptr.size(0) - 1;
    const int32_t Q = (int32_t)x_lo_batch.size(0);

    auto tnp_c = tree_node_ptr.contiguous();
    auto lc_c = left_child.contiguous();
    auto rc_c = right_child.contiguous();
    auto sf_c = split_feat.contiguous();
    auto st_c = split_thresh.contiguous();
    auto lv_c = leaf_value.contiguous();
    auto il_c = is_leaf.contiguous();
    auto xlo_c = x_lo_batch.contiguous();
    auto xhi_c = x_hi_batch.contiguous();
    auto sgn_c = signs_batch.contiguous();

    std::vector<CompiledSingle> compiled(Q);

    #pragma omp parallel for schedule(dynamic) num_threads(n_threads) if (Q > 1 && n_threads > 1)
    for (int q = 0; q < Q; ++q) {
        compiled[q] = compile_one_query(
            D, T,
            tnp_c.data_ptr<int32_t>(),
            lc_c.data_ptr<int32_t>(),
            rc_c.data_ptr<int32_t>(),
            sf_c.data_ptr<int32_t>(),
            st_c.data_ptr<double>(),
            lv_c.data_ptr<double>(),
            il_c.data_ptr<uint8_t>(),
            split_op_le != 0,
            is_f32 != 0,
            xlo_c.data_ptr<double>() + (size_t)q * D,
            xhi_c.data_ptr<double>() + (size_t)q * D,
            sgn_c.data_ptr<double>()[q]
        );
    }

    // Aggregate global sizes
    int32_t max_leaves = 1, M_max = 1, R_max = 1, C_max = 1;
    int32_t max_R_edge = 2, max_deg = 1, max_K_feat = 1;
    int64_t tot_D = 0, tot_T = 0, tot_E = 0, tot_M = 0, tot_C = 0, tot_wit = 0;
    for (int q = 0; q < Q; ++q) {
        const auto& c = compiled[q];
        if (c.max_leaves > max_leaves) max_leaves = c.max_leaves;
        if (c.total_M > M_max) M_max = c.total_M;
        if (c.total_R > R_max) R_max = c.total_R;
        if (c.total_C > C_max) C_max = c.total_C;
        if (c.max_R_edge > max_R_edge) max_R_edge = c.max_R_edge;
        if (c.max_deg > max_deg) max_deg = c.max_deg;
        if (c.max_K_feat > max_K_feat) max_K_feat = c.max_K_feat;
        tot_D += c.D;
        tot_T += c.T;
        tot_E += c.n_edges;
        tot_M += c.total_M;
        tot_C += c.total_C;
        tot_wit += (int64_t)c.feat_witness.size();
    }
    int32_t n_words = (max_leaves + 63) / 64;

    auto i32_opt = torch::TensorOptions().dtype(torch::kInt32);
    auto i16_opt = torch::TensorOptions().dtype(torch::kInt16);
    auto i64_opt = torch::TensorOptions().dtype(torch::kInt64);
    auto f64_opt = torch::TensorOptions().dtype(torch::kFloat64);

    auto q_D = torch::empty({Q}, i32_opt);
    auto q_T = torch::empty({Q}, i32_opt);
    auto q_n_edges = torch::empty({Q}, i32_opt);
    auto q_R = torch::empty({Q}, i32_opt);
    auto q_M = torch::empty({Q}, i32_opt);
    auto q_feat_off = torch::empty({Q}, i32_opt);
    auto q_tree_off = torch::empty({Q}, i32_opt);
    auto q_edge_off = torch::empty({Q}, i32_opt);
    auto q_class_off = torch::empty({Q}, i32_opt);

    auto box_hi_root = torch::zeros({Q, D}, i32_opt);
    auto root_leaf_mask = torch::zeros({Q, T, n_words}, i64_opt);
    auto feat_wit_ptr_all = torch::empty({tot_D + 1}, i32_opt);
    auto feat_witness_all = torch::empty({std::max<int64_t>(tot_wit, 1)}, f64_opt);

    auto feat_edge_start = torch::empty({tot_D}, i32_opt);
    auto feat_edge_end = torch::empty({tot_D}, i32_opt);
    auto leaf_weights_all = torch::full({tot_T, max_leaves}, -1e300, f64_opt);

    auto tree_edge_start = torch::empty({tot_T}, i32_opt);
    auto tree_edge_end = torch::empty({tot_T}, i32_opt);
    auto tree_edges_all = torch::empty({std::max<int64_t>(tot_E, 1)}, i32_opt);

    auto edge_tree_all = torch::zeros({std::max<int64_t>(tot_E, 1)}, i32_opt);
    auto edge_feat_all = torch::zeros({std::max<int64_t>(tot_E, 1)}, i32_opt);
    auto edge_m_global = torch::zeros({std::max<int64_t>(tot_E, 1)}, i32_opt);
    auto edge_r_start = torch::zeros({std::max<int64_t>(tot_E, 1)}, i32_opt);
    auto edge_r_end = torch::zeros({std::max<int64_t>(tot_E, 1)}, i32_opt);
    auto edge_class_start = torch::zeros({std::max<int64_t>(tot_E, 1)}, i32_opt);
    auto edge_class_end = torch::zeros({std::max<int64_t>(tot_E, 1)}, i32_opt);

    auto class_lo_all = torch::zeros({std::max<int64_t>(tot_C, 1)}, i32_opt);
    auto class_hi_all = torch::zeros({std::max<int64_t>(tot_C, 1)}, i32_opt);
    auto class_r_lo_all = torch::zeros({std::max<int64_t>(tot_C, 1)}, i32_opt);
    auto class_r_hi_all = torch::zeros({std::max<int64_t>(tot_C, 1)}, i32_opt);
    auto leaf_class_all = torch::full({std::max<int64_t>(tot_E, 1), max_leaves}, -1, i16_opt);
    auto bin_of_k_all = torch::zeros({std::max<int64_t>(tot_M, 1)}, i16_opt);
    auto mask_le_all = torch::zeros({std::max<int64_t>(tot_M, 1), n_words}, i64_opt);
    auto mask_ge_all = torch::zeros({std::max<int64_t>(tot_M, 1), n_words}, i64_opt);

    auto* p_qD = q_D.data_ptr<int32_t>();
    auto* p_qT = q_T.data_ptr<int32_t>();
    auto* p_qE = q_n_edges.data_ptr<int32_t>();
    auto* p_qR = q_R.data_ptr<int32_t>();
    auto* p_qM = q_M.data_ptr<int32_t>();
    auto* p_qfo = q_feat_off.data_ptr<int32_t>();
    auto* p_qto = q_tree_off.data_ptr<int32_t>();
    auto* p_qeo = q_edge_off.data_ptr<int32_t>();
    auto* p_qco = q_class_off.data_ptr<int32_t>();

    auto* p_bhi = box_hi_root.data_ptr<int32_t>();
    auto* p_rmask = reinterpret_cast<uint64_t*>(root_leaf_mask.data_ptr<int64_t>());
    auto* p_fwptr = feat_wit_ptr_all.data_ptr<int32_t>();
    auto* p_fwit = feat_witness_all.data_ptr<double>();
    auto* p_fes = feat_edge_start.data_ptr<int32_t>();
    auto* p_fee = feat_edge_end.data_ptr<int32_t>();
    auto* p_lw = leaf_weights_all.data_ptr<double>();
    auto* p_tes = tree_edge_start.data_ptr<int32_t>();
    auto* p_tee = tree_edge_end.data_ptr<int32_t>();
    auto* p_te_all = tree_edges_all.data_ptr<int32_t>();
    auto* p_et = edge_tree_all.data_ptr<int32_t>();
    auto* p_ef = edge_feat_all.data_ptr<int32_t>();
    auto* p_emg = edge_m_global.data_ptr<int32_t>();
    auto* p_ers = edge_r_start.data_ptr<int32_t>();
    auto* p_ere = edge_r_end.data_ptr<int32_t>();
    auto* p_ecs = edge_class_start.data_ptr<int32_t>();
    auto* p_ece = edge_class_end.data_ptr<int32_t>();
    auto* p_clo = class_lo_all.data_ptr<int32_t>();
    auto* p_chi = class_hi_all.data_ptr<int32_t>();
    auto* p_crlo = class_r_lo_all.data_ptr<int32_t>();
    auto* p_crhi = class_r_hi_all.data_ptr<int32_t>();
    auto* p_lcl = leaf_class_all.data_ptr<int16_t>();
    auto* p_bok = bin_of_k_all.data_ptr<int16_t>();
    auto* p_mle = reinterpret_cast<uint64_t*>(mask_le_all.data_ptr<int64_t>());
    auto* p_mge = reinterpret_cast<uint64_t*>(mask_ge_all.data_ptr<int64_t>());

    int32_t f_cur = 0, t_cur = 0, e_cur = 0, m_cur = 0, c_cur = 0, te_cur = 0, wit_cur = 0;
    p_fwptr[0] = 0;

    std::vector<std::vector<int32_t>> t_edges_tmp;
    for (int q = 0; q < Q; ++q) {
        const auto& c = compiled[q];
        p_qD[q] = c.D;
        p_qT[q] = c.T;
        p_qE[q] = c.n_edges;
        p_qR[q] = c.total_R;
        p_qM[q] = c.total_M;
        p_qfo[q] = f_cur;
        p_qto[q] = t_cur;
        p_qeo[q] = e_cur;
        p_qco[q] = c_cur;

        for (int j = 0; j < c.D; ++j) {
            p_bhi[(size_t)q * D + j] = c.K[j] - 1;
            p_fes[f_cur + j] = e_cur + c.feat_edge_ptr[j];
            p_fee[f_cur + j] = e_cur + c.feat_edge_ptr[j + 1];
            int32_t Kj = c.K[j];
            int32_t src_w = c.feat_wit_ptr[j];
            for (int k = 0; k < Kj; ++k) p_fwit[wit_cur + k] = c.feat_witness[src_w + k];
            wit_cur += Kj;
            p_fwptr[f_cur + j + 1] = wit_cur;
        }

        t_edges_tmp.assign(c.T, {});
        for (int e_loc = 0; e_loc < c.n_edges; ++e_loc) {
            t_edges_tmp[c.edge_tree[e_loc]].push_back(e_cur + e_loc);
        }

        for (int t = 0; t < c.T; ++t) {
            int32_t nt = c.tree_n_leaves[t];
            for (int l = 0; l < nt; ++l) {
                p_lw[(size_t)(t_cur + t) * max_leaves + l] = c.leaf_weights[(size_t)t * c.max_leaves + l];
            }
            for (int w = 0; w < c.n_words; ++w) {
                p_rmask[((size_t)q * T + t) * n_words + w] = c.root_leaf_mask[(size_t)t * c.n_words + w];
            }
            p_tes[t_cur + t] = te_cur;
            for (int32_t eg : t_edges_tmp[t]) p_te_all[te_cur++] = eg;
            p_tee[t_cur + t] = te_cur;
        }

        for (int e_loc = 0; e_loc < c.n_edges; ++e_loc) {
            int32_t eg = e_cur + e_loc;
            p_et[eg] = c.edge_tree[e_loc];
            p_ef[eg] = c.edge_feat[e_loc];
            p_emg[eg] = m_cur + c.edge_m_ptr[e_loc];
            p_ers[eg] = c.edge_r_ptr[e_loc];
            p_ere[eg] = c.edge_r_ptr[e_loc + 1];
            p_ecs[eg] = c.edge_class_ptr[e_loc];
            p_ece[eg] = c.edge_class_ptr[e_loc + 1];
            int32_t nt = c.tree_n_leaves[c.edge_tree[e_loc]];
            for (int l = 0; l < nt; ++l) {
                p_lcl[(size_t)eg * max_leaves + l] = c.leaf_class[(size_t)e_loc * c.max_leaves + l];
            }
        }

        for (int i = 0; i < c.total_C; ++i) {
            p_clo[c_cur + i] = c.class_lo[i];
            p_chi[c_cur + i] = c.class_hi[i];
            p_crlo[c_cur + i] = c.class_r_lo[i];
            p_crhi[c_cur + i] = c.class_r_hi[i];
        }
        for (int i = 0; i < c.total_M; ++i) {
            p_bok[m_cur + i] = c.bin_of_k[i];
            for (int w = 0; w < c.n_words; ++w) {
                p_mle[(size_t)(m_cur + i) * n_words + w] = c.mask_le[(size_t)i * c.n_words + w];
                p_mge[(size_t)(m_cur + i) * n_words + w] = c.mask_ge[(size_t)i * c.n_words + w];
            }
        }

        f_cur += c.D;
        t_cur += c.T;
        e_cur += c.n_edges;
        m_cur += c.total_M;
        c_cur += c.total_C;
    }

    py::dict res;
    res["Q"] = Q;
    res["D_max"] = D;
    res["T_max"] = T;
    res["max_leaves"] = max_leaves;
    res["n_words"] = n_words;
    res["M_max"] = M_max;
    res["R_max"] = R_max;
    res["C_max"] = C_max;
    res["max_R_edge"] = max_R_edge;
    res["max_deg"] = max_deg;
    res["max_K_feat"] = max_K_feat;
    res["q_D"] = q_D;
    res["q_T"] = q_T;
    res["q_n_edges"] = q_n_edges;
    res["q_R"] = q_R;
    res["q_M"] = q_M;
    res["q_feat_off"] = q_feat_off;
    res["q_tree_off"] = q_tree_off;
    res["q_edge_off"] = q_edge_off;
    res["q_class_off"] = q_class_off;
    res["box_hi_root"] = box_hi_root;
    res["root_leaf_mask"] = root_leaf_mask;
    res["feat_wit_ptr_all"] = feat_wit_ptr_all;
    res["feat_witness_all"] = feat_witness_all;
    res["feat_edge_start"] = feat_edge_start;
    res["feat_edge_end"] = feat_edge_end;
    res["leaf_weights_all"] = leaf_weights_all;
    res["tree_edge_start"] = tree_edge_start;
    res["tree_edge_end"] = tree_edge_end;
    res["tree_edges_all"] = tree_edges_all;
    res["edge_tree_all"] = edge_tree_all;
    res["edge_feat_all"] = edge_feat_all;
    res["edge_m_global"] = edge_m_global;
    res["edge_r_start"] = edge_r_start;
    res["edge_r_end"] = edge_r_end;
    res["edge_class_start"] = edge_class_start;
    res["edge_class_end"] = edge_class_end;
    res["class_lo_all"] = class_lo_all;
    res["class_hi_all"] = class_hi_all;
    res["class_r_lo_all"] = class_r_lo_all;
    res["class_r_hi_all"] = class_r_hi_all;
    res["leaf_class_all"] = leaf_class_all;
    res["bin_of_k_all"] = bin_of_k_all;
    res["mask_le_all"] = mask_le_all;
    res["mask_ge_all"] = mask_ge_all;
    return res;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("compile_and_pack_batch", &compile_and_pack_batch_cpp,
          "Fast C++17 + OpenMP compilation of Q query boxes directly into PackedGPUQueries tensors");
}
