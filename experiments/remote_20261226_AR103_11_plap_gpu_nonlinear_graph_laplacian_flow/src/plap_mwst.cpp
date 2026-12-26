// plap_mwst.cpp
// Theorem 3: O(|V|) FP64 Maximum-Weight Spanning-Forest (MWST) Residual Flux Projection
// and Exact Fenchel-Rockafellar Global Duality Gap Certificate.
// Compiled with: g++ -O3 -march=native -shared -fPIC -o libplap_mwst.so plap_mwst.cpp

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

struct NeumaierSum {
    double sum = 0.0;
    double c = 0.0;
    inline void add(double x) {
        double t = sum + x;
        if (std::fabs(sum) >= std::fabs(x)) {
            c += (sum - t) + x;
        } else {
            c += (x - t) + sum;
        }
        sum = t;
    }
    inline double value() const { return sum + c; }
};

struct DSU {
    std::vector<int> parent;
    std::vector<int> rnk;
    DSU(int n) : parent(n), rnk(n, 0) {
        std::iota(parent.begin(), parent.end(), 0);
    }
    int find(int x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    }
    bool unite(int a, int b) {
        a = find(a);
        b = find(b);
        if (a == b) return false;
        if (rnk[a] < rnk[b]) std::swap(a, b);
        parent[b] = a;
        if (rnk[a] == rnk[b]) rnk[a]++;
        return true;
    }
};

struct MWSTHandle {
    int n = 0;
    int m = 0;
    bool pure_neumann = false;
    int root_node = 0;
    std::vector<int> is_free;
    std::vector<int> bfs_order;    // free nodes in BFS order from pinned boundary / root
    std::vector<int> parent_node;  // [n]
    std::vector<int> parent_edge;  // [n]
    std::vector<double> parent_sign; // [n]: +1.0 if eu[e]==u else -1.0
};

extern "C" {

// Build Maximum-Weight Spanning Forest from a GPU-presorted edge order (Phase 0.5: zero CPU sort!)
void* mwst_build_presorted(int n, int m, const int* eu, const int* ev,
                           const int* order, const double* cond, const int* is_free) {
    MWSTHandle* H = new MWSTHandle();
    H->n = n;
    H->m = m;
    H->is_free.assign(is_free, is_free + n);

    int n_free = 0;
    int first_pin = -1;
    for (int i = 0; i < n; ++i) {
        if (is_free[i]) n_free++;
        else if (first_pin < 0) first_pin = i;
    }
    H->pure_neumann = (n_free == n);

    DSU dsu(n);
    if (!H->pure_neumann) {
        for (int i = 0; i < n; ++i) {
            if (!is_free[i]) dsu.unite(first_pin, i);
        }
    }

    // Build tree adjacency directly from GPU-presorted edge order
    std::vector<std::vector<std::pair<int, int>>> adj(n);
    int target_edges = H->pure_neumann ? (n - 1) : n_free;
    int added = 0;
    for (int idx = 0; idx < m && added < target_edges; ++idx) {
        int e = order[idx];
        int u = eu[e], v = ev[e];
        if (dsu.unite(u, v)) {
            adj[u].push_back({v, e});
            adj[v].push_back({u, e});
            added++;
        }
    }

    H->parent_node.assign(n, -1);
    H->parent_edge.assign(n, -1);
    H->parent_sign.assign(n, 0.0);
    std::vector<uint8_t> vis(n, 0);
    std::vector<int> q;
    q.reserve(n);

    if (H->pure_neumann) {
        std::vector<double> deg_c(n, 0.0);
        for (int e = 0; e < m; ++e) {
            deg_c[eu[e]] += cond[e];
            deg_c[ev[e]] += cond[e];
        }
        int r0 = (int)(std::max_element(deg_c.begin(), deg_c.end()) - deg_c.begin());
        H->root_node = r0;
        vis[r0] = 1;
        q.push_back(r0);
    } else {
        for (int i = 0; i < n; ++i) {
            if (!is_free[i]) {
                vis[i] = 1;
                q.push_back(i);
            }
        }
    }

    H->bfs_order.clear();
    H->bfs_order.reserve(n);
    size_t head = 0;
    while (head < q.size()) {
        int u = q[head++];
        for (auto [v, e] : adj[u]) {
            if (!vis[v]) {
                vis[v] = 1;
                H->parent_node[v] = u;
                H->parent_edge[v] = e;
                H->parent_sign[v] = (eu[e] == v) ? 1.0 : -1.0;
                H->bfs_order.push_back(v);
                q.push_back(v);
            }
        }
    }
    return (void*)H;
}

// Build Maximum-Weight Spanning Forest rooted at Dirichlet pins (or max-deg node if Neumann)
void* mwst_build(int n, int m, const int* eu, const int* ev,
                 const double* cond, const double* w_base, const int* is_free) {
    std::vector<int> order(m);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        if (cond[a] != cond[b]) return cond[a] > cond[b];
        return w_base[a] > w_base[b];
    });
    return mwst_build_presorted(n, m, eu, ev, order.data(), cond, is_free);
}

void mwst_destroy(void* h_ptr) {
    if (h_ptr) delete (MWSTHandle*)h_ptr;
}

// O(|V|) bottom-up exact FP64 residual flux projection:
// Given y_io[m] (in/out) and target divergence b[n], modifies y_io in-place along the MWST
// so that (B^T y_io)[i] == b[i] for all free nodes (and all nodes if pure Neumann & sum(b)==0).
// Returns max conservation error on free nodes.
void mwst_project_flux(void* h_ptr, const int* eu, const int* ev,
                       const double* b, double* y_io, double* out_max_cons_err) {
    MWSTHandle* H = (MWSTHandle*)h_ptr;
    int n = H->n;
    int m = H->m;

    std::vector<double> div(n, 0.0);
    for (int e = 0; e < m; ++e) {
        double ye = y_io[e];
        div[eu[e]] += ye;
        div[ev[e]] -= ye;
    }

    std::vector<double> sub(n, 0.0);
    for (int i = 0; i < n; ++i) {
        if (H->is_free[i]) {
            sub[i] = b[i] - div[i];
        }
    }

    // Bottom-up pass: O(|V|)
    for (int idx = (int)H->bfs_order.size() - 1; idx >= 0; --idx) {
        int u = H->bfs_order[idx];
        int par = H->parent_node[u];
        int e = H->parent_edge[u];
        double s = sub[u];
        y_io[e] += H->parent_sign[u] * s;
        sub[par] += s;
    }

    // Recompute exact conservation error
    std::fill(div.begin(), div.end(), 0.0);
    for (int e = 0; e < m; ++e) {
        double ye = y_io[e];
        div[eu[e]] += ye;
        div[ev[e]] -= ye;
    }
    double max_err = 0.0;
    for (int i = 0; i < n; ++i) {
        if (H->is_free[i]) {
            double err = std::fabs(div[i] - b[i]);
            if (err > max_err) max_err = err;
        }
    }
    *out_max_cons_err = max_err;
}

// Compute exact FP64 Fenchel-Rockafellar Primal/Dual objectives & relative duality gap
// for Graph p-Laplacian:
//   Primal: min_{x|_L = g}  (1/p) sum_e w_e |(Bx)_e|^p - <b, x>
//   Dual:   max_{(B^T y)|_U = b|_U}  -(1/q) sum_e w_e^{1-q} |y_e|^q + sum_{i in L} x_i ((B^T y)_i - b_i)
void mwst_certify_plap(void* h_ptr, const int* eu, const int* ev, const double* w_base,
                       const double* x, const double* b, double p,
                       double* y_out,
                       double* out_primal, double* out_dual, double* out_rel_gap,
                       double* out_max_cons_err) {
    MWSTHandle* H = (MWSTHandle*)h_ptr;
    int n = H->n;
    int m = H->m;
    double q = p / (p - 1.0);
    double inv_p = 1.0 / p;
    double inv_q = 1.0 / q;

    // Natural flux y_tilde_e = w_e |d_e|^{p-2} d_e and Primal objective (Neumaier compensated sum!)
    NeumaierSum primal_sum;
    for (int e = 0; e < m; ++e) {
        double d = x[eu[e]] - x[ev[e]];
        double ad = std::fabs(d);
        double we = w_base[e];
        double f = (ad > 0.0) ? (we * std::pow(ad, p - 2.0) * d) : 0.0;
        y_out[e] = f;
        primal_sum.add(inv_p * we * std::pow(ad, p));
    }
    for (int i = 0; i < n; ++i) primal_sum.add(-b[i] * x[i]);
    double primal = primal_sum.value();

    // Exact O(|V|) MWST residual flux projection
    double max_err = 0.0;
    mwst_project_flux(h_ptr, eu, ev, b, y_out, &max_err);

    // Dual objective on strictly feasible y_out (Neumaier compensated sum!)
    std::vector<double> div(n, 0.0);
    NeumaierSum dual_flux_sum;
    for (int e = 0; e < m; ++e) {
        double ye = y_out[e];
        div[eu[e]] += ye;
        div[ev[e]] -= ye;
        double we = w_base[e];
        dual_flux_sum.add(inv_q * std::pow(we, 1.0 - q) * std::pow(std::fabs(ye), q));
    }
    NeumaierSum bnd_sum;
    for (int i = 0; i < n; ++i) {
        if (!H->is_free[i]) {
            bnd_sum.add(x[i] * (div[i] - b[i]));
        }
    }
    double dual = -dual_flux_sum.value() + bnd_sum.value();
    double gap = primal - dual;
    double denom = std::max({std::fabs(primal), std::fabs(dual), 1e-300});

    *out_primal = primal;
    *out_dual = dual;
    *out_rel_gap = gap / denom;
    *out_max_cons_err = max_err;
}

// Compute exact FP64 Fenchel-Rockafellar Primal/Dual objectives & relative duality gap
// for lq-Norm Network Flow (pure Neumann B^T f = d):
//   Primal: min_{B^T f = d}  (1/q) sum_e r_e |f_e|^q + <c, f>
//   Dual:   max_{phi}        <d, phi> - (1/p) sum_e r_e^{1-p} |(B phi)_e - c_e|^p
void mwst_certify_lq_flow(void* h_ptr, const int* eu, const int* ev,
                          const double* r_edge, const double* c_edge,
                          const double* d_node, const double* phi, double q,
                          double* f_io,
                          double* out_primal, double* out_dual, double* out_rel_gap,
                          double* out_max_cons_err) {
    MWSTHandle* H = (MWSTHandle*)h_ptr;
    int n = H->n;
    int m = H->m;
    double p = q / (q - 1.0);
    double inv_q = 1.0 / q;
    double inv_p = 1.0 / p;

    // Enforce exact flow conservation via MWST projection
    double max_err = 0.0;
    mwst_project_flux(h_ptr, eu, ev, d_node, f_io, &max_err);

    NeumaierSum primal_sum;
    NeumaierSum dual_pot_sum;
    for (int e = 0; e < m; ++e) {
        double fe = f_io[e];
        double re = r_edge[e];
        double ce = c_edge ? c_edge[e] : 0.0;
        primal_sum.add(inv_q * re * std::pow(std::fabs(fe), q) + ce * fe);
        double grad_phi = (phi[eu[e]] - phi[ev[e]]) - ce;
        dual_pot_sum.add(inv_p * std::pow(re, 1.0 - p) * std::pow(std::fabs(grad_phi), p));
    }
    NeumaierSum d_phi_sum;
    for (int i = 0; i < n; ++i) d_phi_sum.add(d_node[i] * phi[i]);
    double primal = primal_sum.value();
    double dual = d_phi_sum.value() - dual_pot_sum.value();
    double gap = primal - dual;
    double denom = std::max({std::fabs(primal), std::fabs(dual), 1e-300});

    *out_primal = primal;
    *out_dual = dual;
    *out_rel_gap = gap / denom;
    *out_max_cons_err = max_err;
}

} // extern "C"
