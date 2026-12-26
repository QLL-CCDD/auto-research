/*
 * High-speed C99 -O3 GPU-Batched Tree Search Engine for AR104-16 IsoTree-WM (Phase 0.0b).
 * Neural world model forward passes (encode, step_mctx, step_isotree) run batched on GPU in strict FP32;
 * tree selection & backup across B parallel environments run in C99 -O3 (zero Python loop overhead,
 * symmetric for B0 mctx reference and IsoTree-WM + all 15 steelmen & ablations).
 *
 * Arm IDs (0..16):
 *   0  B0_gumbel_muzero
 *   1  Veto1e_wavefront_min_j_v
 *   2  Veto1a_dmax_3
 *   3  Veto1a_dmax_5
 *   4  Veto1b_gamma_plan_090
 *   5  Veto1c_mcts_lambda_05
 *   6  Veto1d_steve_in_tree
 *   7  Veto1d_stop_when_uncertain
 *   8  Veto1f_mopo_in_mcts
 *   9  P04_ua_mcts
 *  10  P04_depth1_pess_steve
 *  11  P04_pure_drift_gate
 *  12  IsoTree_WM_Patched
 *  13  Abl_beta0_shrinkage_only
 *  14  Abl_no_ub_floor
 *  15  Abl_unmatched_vmix
 *  16  Abl_isotree_written_legacy
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define MAX_A 4

typedef struct {
    int B;
    int A;
    int max_nodes;
    int arm_id;
    int d_cap;
    float gamma_eff;
    float beta_eval;
    float beta_arm;
    float unc_thresh;

    /* Per-node arrays: length B * max_nodes (or * A) */
    int32_t *parent;
    int32_t *parent_act;
    int32_t *children;       /* (B, max_nodes, A) */
    int32_t *node_depth;
    float   *node_logits;    /* (B, max_nodes, A) */
    float   *node_prior;     /* (B, max_nodes, A) */
    float   *node_pi_imp;    /* (B, max_nodes, A) */
    float   *node_mu_v;
    float   *node_var_v;
    float   *node_min_v;
    float   *node_mu_post;
    float   *node_var_post;
    float   *node_vacc_post;
    float   *node_w_self;

    /* Per-edge arrays: length B * max_nodes * A */
    float   *edge_r;
    float   *edge_cont;
    float   *edge_vstep;
    int32_t *visit_n;
    float   *q_sum;
    float   *edge_mu_q;
    float   *edge_tau_q;
    float   *edge_vacc;
    uint8_t *edge_frozen_unc;

    /* Per-env arrays */
    int32_t *next_nid;       /* (B,) */
    uint8_t *active_root;    /* (B, A) */
    float   *gumbel;         /* (B, A) */
    int32_t *virt_n;         /* scratch (B, max_nodes, A) for k_sub > 1 */
} TreeBank;

static inline int nidx(const TreeBank *t, int b, int n) {
    return b * t->max_nodes + n;
}
static inline int eidx(const TreeBank *t, int b, int n, int a) {
    return (b * t->max_nodes + n) * t->A + a;
}

static inline void softmax_vec(const float *x, int A, float *out) {
    float mx = x[0];
    for (int a = 1; a < A; ++a) if (x[a] > mx) mx = x[a];
    float s = 0.0f;
    for (int a = 0; a < A; ++a) { out[a] = expf(x[a] - mx); s += out[a]; }
    float inv = 1.0f / (s > 1e-12f ? s : 1e-12f);
    for (int a = 0; a < A; ++a) out[a] *= inv;
}

static inline void compute_p02_sigma_vec(
    const float *q_iso, const float *prior, const int32_t *vn,
    float mu_v, float var_v, int A, float beta_arm, int matched_vmix,
    float *out_sig
) {
    int sum_n = 0, max_n = 0, n_vis = 0;
    float pi_sum = 0.0f, wq = 0.0f;
    for (int a = 0; a < A; ++a) {
        sum_n += vn[a];
        if (vn[a] > max_n) max_n = vn[a];
        if (vn[a] > 0) {
            n_vis++;
            pi_sum += prior[a];
            wq += prior[a] * q_iso[a];
        }
    }
    float sig_v = sqrtf((var_v > 0.0f ? var_v : 0.0f) + 1e-4f);
    float v_root = matched_vmix ? (mu_v - beta_arm * sig_v) : mu_v;
    float vmix = (pi_sum > 1e-8f) ? ((v_root + ((float)sum_n / pi_sum) * wq) / (1.0f + (float)sum_n)) : v_root;

    /* Find top-1 and top-2 among visited actions (exact top-ceil(|S|/2) for A in {3,4}) */
    float q_max = -1e30f, q_2nd = -1e30f;
    for (int a = 0; a < A; ++a) {
        if (vn[a] > 0) {
            float q = q_iso[a];
            if (q > q_max) { q_2nd = q_max; q_max = q; }
            else if (q > q_2nd) { q_2nd = q; }
        }
    }
    float anchor = (n_vis > 0) ? q_max : vmix;
    float span = (n_vis >= 2) ? (q_max - q_2nd) : 0.0f;
    float s_rob = (span > 0.1f) ? span : 0.1f;
    float mult = (50.0f + (float)max_n) * 0.1f;

    float vn_norm = (vmix - anchor) / s_rob;
    if (vn_norm < -3.0f) vn_norm = -3.0f;
    if (vn_norm > 0.0f) vn_norm = 0.0f;

    for (int a = 0; a < A; ++a) {
        float qn;
        if (vn[a] > 0) {
            qn = (q_iso[a] - anchor) / s_rob;
            if (qn < -3.0f) qn = -3.0f;
            if (qn > 0.0f) qn = 0.0f;
        } else {
            qn = vn_norm;
        }
        out_sig[a] = mult * qn;
    }
}

static inline void compute_std_sigma_vec(const float *q_comp, const int32_t *vn, int A, float *out_sig) {
    float qmin = q_comp[0], qmax = q_comp[0];
    int max_n = vn[0];
    for (int a = 1; a < A; ++a) {
        if (q_comp[a] < qmin) qmin = q_comp[a];
        if (q_comp[a] > qmax) qmax = q_comp[a];
        if (vn[a] > max_n) max_n = vn[a];
    }
    float span = qmax - qmin;
    if (span < 0.5f) span = 0.5f;
    float mult = (50.0f + (float)max_n) * 0.1f;
    for (int a = 0; a < A; ++a) {
        out_sig[a] = mult * ((q_comp[a] - qmin) / span);
    }
}

TreeBank *tree_create(int B, int A, int max_nodes, int arm_id, float gamma, float beta_eval, float unc_thresh) {
    TreeBank *t = (TreeBank *)calloc(1, sizeof(TreeBank));
    t->B = B;
    t->A = A;
    t->max_nodes = max_nodes;
    t->arm_id = arm_id;
    t->d_cap = (arm_id == 2) ? 3 : ((arm_id == 3) ? 5 : 16);
    t->gamma_eff = (arm_id == 4) ? 0.90f : gamma;
    t->beta_eval = beta_eval;
    t->beta_arm = (arm_id == 11 || arm_id == 13) ? 0.0f : beta_eval;
    t->unc_thresh = unc_thresh;

    size_t N = (size_t)B * (size_t)max_nodes;
    size_t E = N * (size_t)A;

    t->parent = (int32_t *)malloc(N * sizeof(int32_t));
    t->parent_act = (int32_t *)malloc(N * sizeof(int32_t));
    t->children = (int32_t *)malloc(E * sizeof(int32_t));
    t->node_depth = (int32_t *)calloc(N, sizeof(int32_t));
    t->node_logits = (float *)calloc(E, sizeof(float));
    t->node_prior = (float *)calloc(E, sizeof(float));
    t->node_pi_imp = (float *)calloc(E, sizeof(float));
    t->node_mu_v = (float *)calloc(N, sizeof(float));
    t->node_var_v = (float *)calloc(N, sizeof(float));
    t->node_min_v = (float *)calloc(N, sizeof(float));
    t->node_mu_post = (float *)calloc(N, sizeof(float));
    t->node_var_post = (float *)calloc(N, sizeof(float));
    t->node_vacc_post = (float *)calloc(N, sizeof(float));
    t->node_w_self = (float *)malloc(N * sizeof(float));

    t->edge_r = (float *)calloc(E, sizeof(float));
    t->edge_cont = (float *)malloc(E * sizeof(float));
    t->edge_vstep = (float *)calloc(E, sizeof(float));
    t->visit_n = (int32_t *)calloc(E, sizeof(int32_t));
    t->q_sum = (float *)calloc(E, sizeof(float));
    t->edge_mu_q = (float *)calloc(E, sizeof(float));
    t->edge_tau_q = (float *)calloc(E, sizeof(float));
    t->edge_vacc = (float *)calloc(E, sizeof(float));
    t->edge_frozen_unc = (uint8_t *)calloc(E, sizeof(uint8_t));

    t->next_nid = (int32_t *)malloc((size_t)B * sizeof(int32_t));
    t->active_root = (uint8_t *)malloc((size_t)B * (size_t)A * sizeof(uint8_t));
    t->gumbel = (float *)calloc((size_t)B * (size_t)A, sizeof(float));
    t->virt_n = (int32_t *)calloc(E, sizeof(int32_t));

    for (size_t i = 0; i < N; ++i) { t->parent[i] = -1; t->parent_act[i] = -1; t->node_w_self[i] = 1.0f; }
    for (size_t i = 0; i < E; ++i) { t->children[i] = -1; t->edge_cont[i] = 1.0f; }
    for (int b = 0; b < B; ++b) {
        t->next_nid[b] = 1;
        for (int a = 0; a < A; ++a) t->active_root[b * A + a] = 1;
    }
    return t;
}

void tree_free(TreeBank *t) {
    if (!t) return;
    free(t->parent); free(t->parent_act); free(t->children); free(t->node_depth);
    free(t->node_logits); free(t->node_prior); free(t->node_pi_imp);
    free(t->node_mu_v); free(t->node_var_v); free(t->node_min_v);
    free(t->node_mu_post); free(t->node_var_post); free(t->node_vacc_post); free(t->node_w_self);
    free(t->edge_r); free(t->edge_cont); free(t->edge_vstep); free(t->visit_n);
    free(t->q_sum); free(t->edge_mu_q); free(t->edge_tau_q); free(t->edge_vacc); free(t->edge_frozen_unc);
    free(t->next_nid); free(t->active_root); free(t->gumbel); free(t->virt_n);
    free(t);
}

void tree_init_root(
    TreeBank *t, const float *logits0, const float *mu_v0, const float *var_v0,
    const float *min_v0, const float *gumbel_in
) {
    int A = t->A;
    for (int b = 0; b < t->B; ++b) {
        int ni = nidx(t, b, 0);
        int ei = eidx(t, b, 0, 0);
        memcpy(t->node_logits + ei, logits0 + b * A, (size_t)A * sizeof(float));
        softmax_vec(t->node_logits + ei, A, t->node_prior + ei);
        memcpy(t->node_pi_imp + ei, t->node_prior + ei, (size_t)A * sizeof(float));
        t->node_mu_v[ni] = mu_v0[b];
        t->node_var_v[ni] = var_v0[b];
        t->node_min_v[ni] = min_v0[b];
        t->node_mu_post[ni] = (t->arm_id == 1) ? min_v0[b] : mu_v0[b];
        t->node_var_post[ni] = var_v0[b] + 1e-4f;
        t->node_vacc_post[ni] = 0.0f;
        memcpy(t->gumbel + b * A, gumbel_in + b * A, (size_t)A * sizeof(float));
    }
}

static void compute_node_scores(const TreeBank *t, int b, int u, int add_gumbel, float *out_sc) {
    int A = t->A;
    int ni = nidx(t, b, u);
    int ei = eidx(t, b, u, 0);
    const int32_t *vn = t->visit_n + ei;
    const float *logits = t->node_logits + ei;
    const float *prior = t->node_prior + ei;
    float sig[MAX_A];

    int arm = t->arm_id;
    if (arm >= 11 && arm <= 15) {
        float q_iso[MAX_A];
        for (int a = 0; a < A; ++a) q_iso[a] = t->edge_mu_q[ei + a] - t->beta_arm * t->edge_tau_q[ei + a];
        compute_p02_sigma_vec(q_iso, prior, vn, t->node_mu_v[ni], t->node_var_v[ni], A, t->beta_arm, (arm != 15), sig);
    } else if (arm == 10) {
        /* Depth-1 Pessimism + STEVE */
        float q_p[MAX_A];
        float v0_u = t->node_var_v[ni] + 1e-4f;
        for (int a = 0; a < A; ++a) {
            float td1 = sqrtf(t->edge_vstep[ei + a] + t->gamma_eff * t->gamma_eff * v0_u);
            q_p[a] = t->edge_mu_q[ei + a] - t->beta_eval * td1;
        }
        compute_p02_sigma_vec(q_p, prior, vn, t->node_mu_v[ni], t->node_var_v[ni], A, t->beta_eval, 1, sig);
    } else if (arm == 16) {
        /* Legacy unpatched 19d31b21 [-2, 1] norm */
        float qc[MAX_A], tc[MAX_A];
        float s0 = sqrtf((t->node_var_v[ni] > 0.0f ? t->node_var_v[ni] : 0.0f) + 1e-4f);
        float qmin = 1e30f, qmax = -1e30f;
        int max_n = 0;
        for (int a = 0; a < A; ++a) {
            if (vn[a] > max_n) max_n = vn[a];
            qc[a] = (vn[a] > 0) ? t->edge_mu_q[ei + a] : t->node_mu_v[ni];
            tc[a] = (vn[a] > 0) ? t->edge_tau_q[ei + a] : s0;
            if (qc[a] < qmin) qmin = qc[a];
            if (qc[a] > qmax) qmax = qc[a];
        }
        float span = (qmax - qmin > 1e-3f) ? (qmax - qmin) : 1e-3f;
        float mult = (50.0f + (float)max_n) * 0.1f;
        for (int a = 0; a < A; ++a) {
            float qn = (qc[a] - qmin - t->beta_eval * tc[a]) / span;
            if (qn < -2.0f) qn = -2.0f;
            if (qn > 1.0f) qn = 1.0f;
            sig[a] = mult * qn;
        }
    } else if (arm == 9) {
        /* UA-MCTS */
        float qc[MAX_A];
        for (int a = 0; a < A; ++a) {
            if (vn[a] > 0) qc[a] = (t->q_sum[ei + a] / (float)vn[a]) - t->beta_eval * sqrtf(t->edge_vacc[ei + a] + 1e-4f);
            else qc[a] = t->node_mu_v[ni];
        }
        compute_std_sigma_vec(qc, vn, A, sig);
    } else if (arm == 6) {
        /* STEVE-in-Tree */
        float qc[MAX_A];
        for (int a = 0; a < A; ++a) qc[a] = (vn[a] > 0) ? t->edge_mu_q[ei + a] : t->node_mu_v[ni];
        compute_std_sigma_vec(qc, vn, A, sig);
    } else {
        /* Visit-averaged Q (B0, min_J V, Dmax, gamma_plan, MCTS_lambda, StopWhenUnc, MOPO) */
        float vf = (arm == 1) ? t->node_min_v[ni] : t->node_mu_v[ni];
        float qc[MAX_A];
        for (int a = 0; a < A; ++a) qc[a] = (vn[a] > 0) ? (t->q_sum[ei + a] / (float)vn[a]) : vf;
        compute_std_sigma_vec(qc, vn, A, sig);
    }

    for (int a = 0; a < A; ++a) {
        out_sc[a] = logits[a] + sig[a] + (add_gumbel ? t->gumbel[b * A + a] : 0.0f);
    }
}

void tree_halve_root(TreeBank *t) {
    int A = t->A;
    for (int b = 0; b < t->B; ++b) {
        float sc[MAX_A];
        compute_node_scores(t, b, 0, 1, sc);
        int b1 = 0, b2 = 1;
        if (sc[b2] > sc[b1]) { int tmp = b1; b1 = b2; b2 = tmp; }
        for (int a = 2; a < A; ++a) {
            if (sc[a] > sc[b1]) { b2 = b1; b1 = a; }
            else if (sc[a] > sc[b2]) { b2 = a; }
        }
        for (int a = 0; a < A; ++a) t->active_root[b * A + a] = (uint8_t)(a == b1 || a == b2);
    }
}

void tree_select_wave(TreeBank *t, int k_sub, int32_t *out_lp, int32_t *out_la) {
    int B = t->B, A = t->A, d_cap = t->d_cap;
    int use_unc_stop = (t->arm_id == 7);

    if (k_sub > 1) {
        memcpy(t->virt_n, t->visit_n, (size_t)B * (size_t)t->max_nodes * (size_t)A * sizeof(int32_t));
    }
    int32_t *vn_use = (k_sub > 1) ? t->virt_n : t->visit_n;

    for (int b = 0; b < B; ++b) {
        for (int k = 0; k < k_sub; ++k) {
            /* Root Sequential Halving selection */
            int root_e = eidx(t, b, 0, 0);
            int root_a = 0, best_n = 1000000000;
            for (int a = 0; a < A; ++a) {
                if (t->active_root[b * A + a] && vn_use[root_e + a] < best_n) {
                    best_n = vn_use[root_e + a];
                    root_a = a;
                }
            }
            int cur = 0;
            int act = root_a;
            if (k_sub > 1) vn_use[root_e + act] += 1;

            int steps = 0;
            while (steps < d_cap - 1) {
                int ei = eidx(t, b, cur, act);
                int ch = t->children[ei];
                if (ch < 0 || t->node_depth[nidx(t, b, cur)] >= d_cap - 1) break;
                if (use_unc_stop && t->edge_frozen_unc[ei]) break;

                cur = ch;
                int cei = eidx(t, b, cur, 0);
                int sum_n = 0;
                for (int a = 0; a < A; ++a) sum_n += vn_use[cei + a];
                float denom = 1.0f + (float)sum_n;
                int best_a = 0;
                float best_s = -1e30f;
                for (int a = 0; a < A; ++a) {
                    float s = t->node_pi_imp[cei + a] - (float)vn_use[cei + a] / denom;
                    if (s > best_s) { best_s = s; best_a = a; }
                }
                act = best_a;
                if (k_sub > 1) vn_use[cei + act] += 1;
                steps++;
            }
            out_lp[b * k_sub + k] = cur;
            out_la[b * k_sub + k] = act;
        }
    }
}

void tree_backup_wave(
    TreeBank *t, int k_sub,
    const int32_t *lp_flat, const int32_t *la_flat,
    const float *r_flat, const float *cont_flat, const float *vstep_flat,
    const float *logits_flat, const float *mu_v_flat, const float *var_v_flat, const float *min_v_flat,
    int32_t *out_new_nid_flat
) {
    int B = t->B, A = t->A, arm = t->arm_id, d_cap = t->d_cap;
    float gamma_eff = t->gamma_eff;
    float beta_eval = t->beta_eval;
    int is_iso = (arm >= 11 && arm <= 15);
    int use_ub_floor = (arm != 14);
    int pure_drift_only = (arm == 11);
    int is_visit_avg = (arm <= 5 || arm == 7 || arm == 8);

    for (int b = 0; b < B; ++b) {
        for (int k = 0; k < k_sub; ++k) {
            int idx = b * k_sub + k;
            int lp = lp_flat[idx];
            int la = la_flat[idx];
            float rk = r_flat[idx];
            float ck = cont_flat[idx];
            float vsk = vstep_flat[idx];
            float vk = mu_v_flat[idx];
            float vark = var_v_flat[idx];
            float minvk = min_v_flat[idx];

            if (arm == 8) rk -= beta_eval * sqrtf(vsk + 1e-6f);

            int l_ni = nidx(t, b, lp);
            int l_ei = eidx(t, b, lp, la);
            int allocated = -1;

            if (t->children[l_ei] < 0 && t->node_depth[l_ni] < d_cap - 1 && t->next_nid[b] < t->max_nodes) {
                int nid = t->next_nid[b]++;
                allocated = nid;
                int c_ni = nidx(t, b, nid);
                int c_ei = eidx(t, b, nid, 0);
                t->children[l_ei] = nid;
                t->parent[c_ni] = lp;
                t->parent_act[c_ni] = la;
                t->node_depth[c_ni] = t->node_depth[l_ni] + 1;
                memcpy(t->node_logits + c_ei, logits_flat + idx * A, (size_t)A * sizeof(float));
                softmax_vec(t->node_logits + c_ei, A, t->node_prior + c_ei);
                memcpy(t->node_pi_imp + c_ei, t->node_prior + c_ei, (size_t)A * sizeof(float));
                t->node_mu_v[c_ni] = vk;
                t->node_var_v[c_ni] = vark;
                t->node_min_v[c_ni] = minvk;
                t->node_mu_post[c_ni] = (arm == 1) ? minvk : vk;
                t->node_var_post[c_ni] = vark + 1e-4f;
                t->node_vacc_post[c_ni] = 0.0f;
                t->edge_r[l_ei] = rk;
                t->edge_cont[l_ei] = ck;
                t->edge_vstep[l_ei] = vsk;
            }
            if (arm == 7 && vsk > t->unc_thresh) t->edge_frozen_unc[l_ei] = 1;
            out_new_nid_flat[idx] = allocated;

            float leaf_v = (arm == 1) ? minvk : vk;
            float g_val = (arm == 7 && vsk > t->unc_thresh) ? t->node_mu_v[l_ni] : (rk + gamma_eff * ck * leaf_v);

            int u = lp;
            int ua = la;
            while (u >= 0) {
                int uni = nidx(t, b, u);
                int uei0 = eidx(t, b, u, 0);
                int uei = uei0 + ua;
                t->visit_n[uei] += 1;

                if (is_visit_avg) {
                    t->q_sum[uei] += g_val;
                    float sc[MAX_A];
                    compute_node_scores(t, b, u, 0, sc);
                    softmax_vec(sc, A, t->node_pi_imp + uei0);
                } else {
                    if (!is_iso) t->q_sum[uei] += g_val;
                    int ch = t->children[uei];
                    float disc_e = gamma_eff * t->edge_cont[uei];
                    float vs_e = t->edge_vstep[uei];
                    float ch_mu = (ch >= 0) ? t->node_mu_post[nidx(t, b, ch)] : vk;
                    float ch_var = (ch >= 0) ? t->node_var_post[nidx(t, b, ch)] : (vark + 1e-4f);
                    float ch_va = (ch >= 0) ? t->node_vacc_post[nidx(t, b, ch)] : 0.0f;

                    t->edge_mu_q[uei] = t->edge_r[uei] + disc_e * ch_mu;
                    t->edge_tau_q[uei] = sqrtf(vs_e + disc_e * disc_e * ch_var + 1e-6f);
                    t->edge_vacc[uei] = vs_e + disc_e * disc_e * ch_va;

                    int sum_n = 0;
                    for (int a = 0; a < A; ++a) sum_n += t->visit_n[uei0 + a];
                    float inv_sn = 1.0f / (float)(sum_n > 0 ? sum_n : 1);
                    float p_vis = 0.0f, mu_vis = 0.0f, tau_vis = 0.0f, vacc_vis = 0.0f;
                    for (int a = 0; a < A; ++a) {
                        int n_a = t->visit_n[uei0 + a];
                        if (n_a > 0) {
                            float w_a = (float)n_a * inv_sn;
                            p_vis += t->node_prior[uei0 + a];
                            mu_vis += w_a * t->edge_mu_q[uei0 + a];
                            tau_vis += w_a * t->edge_tau_q[uei0 + a];
                            vacc_vis += w_a * t->edge_vacc[uei0 + a];
                        }
                    }
                    if (p_vis < 0.05f) p_vis = 0.05f;
                    if (p_vis > 1.0f) p_vis = 1.0f;
                    if (tau_vis < 0.01f) tau_vis = 0.01f;
                    if (vacc_vis < 0.0f) vacc_vis = 0.0f;

                    float mu_v_u = t->node_mu_v[uni];
                    float v0 = (t->node_var_v[uni] > 0.0f ? t->node_var_v[uni] : 0.0f) + 1e-4f;
                    float v1 = tau_vis * tau_vis;

                    if (is_iso) {
                        float w_self = vacc_vis / (vacc_vis + v0);
                        float mp = (1.0f - p_vis) * mu_v_u + p_vis * (w_self * mu_v_u + (1.0f - w_self) * mu_vis);
                        float vap = p_vis * (1.0f - w_self) * (1.0f - w_self) * vacc_vis;
                        float vp;
                        if (pure_drift_only) {
                            vp = v0;
                        } else {
                            float teff = w_self * w_self * v0 + (1.0f - w_self) * (1.0f - w_self) * v1;
                            float mv = (v0 < v1) ? v0 : v1;
                            float vp_vis = use_ub_floor ? ((teff > mv) ? teff : mv) : ((teff > 1e-4f) ? teff : 1e-4f);
                            if (vp_vis > v0) vp_vis = v0;
                            vp = (1.0f - p_vis) * v0 + p_vis * vp_vis;
                        }
                        t->node_mu_post[uni] = mp;
                        t->node_var_post[uni] = vp;
                        t->node_vacc_post[uni] = vap;
                        t->node_w_self[uni] = w_self;
                    } else if (arm == 9) {
                        t->node_vacc_post[uni] = vacc_vis;
                    } else if (arm == 16) {
                        float dpos = (mu_vis > mu_v_u) ? (mu_vis - mu_v_u) : 0.0f;
                        float v0_eff = v0 + 0.5f * dpos * dpos;
                        float c01 = 0.5f * sqrtf(v0) * gamma_eff * (tau_vis * 0.9f);
                        float den = v0_eff + v1 - 2.0f * c01;
                        if (den < 1e-8f) den = 1e-8f;
                        float ws = (v1 - c01) / den;
                        if (ws < 0.0f) ws = 0.0f;
                        if (ws > 1.0f) ws = 1.0f;
                        t->node_mu_post[uni] = ws * mu_v_u + (1.0f - ws) * mu_vis;
                        t->node_var_post[uni] = ws * ws * v0_eff + (1.0f - ws) * (1.0f - ws) * v1 + 2.0f * ws * (1.0f - ws) * c01;
                        t->node_w_self[uni] = ws;
                    } else {
                        /* STEVE or Depth-1 Pessimism + STEVE */
                        float ws = (v1 + 1e-4f) / (v0 + v1 + 1e-4f);
                        t->node_mu_post[uni] = ws * mu_v_u + (1.0f - ws) * mu_vis;
                        t->node_var_post[uni] = (v0 * (v1 + 1e-4f)) / (v0 + v1 + 1e-4f);
                        t->node_w_self[uni] = ws;
                    }

                    float sc[MAX_A];
                    compute_node_scores(t, b, u, 0, sc);
                    softmax_vec(sc, A, t->node_pi_imp + uei0);
                }

                int p = t->parent[uni];
                int pa = t->parent_act[uni];
                if (p < 0) break;
                if (!is_iso) {
                    int pei = eidx(t, b, p, pa);
                    if (arm == 5) {
                        g_val = t->edge_r[pei] + gamma_eff * t->edge_cont[pei] * (0.5f * t->node_mu_v[uni] + 0.5f * g_val);
                    } else {
                        g_val = t->edge_r[pei] + gamma_eff * t->edge_cont[pei] * g_val;
                    }
                }
                u = p;
                ua = pa;
            }
        }
    }
}

static int cmp_float(const void *a, const void *b) {
    float fa = *(const float *)a, fb = *(const float *)b;
    return (fa > fb) - (fa < fb);
}

void tree_finalize(TreeBank *t, int32_t *out_actions, float *out_diag3) {
    int B = t->B, A = t->A;
    float sum_max_d = 0.0f;
    float max_tau_viol = 0.0f;
    int is_iso_or_leg = (t->arm_id >= 11 && t->arm_id <= 16);

    float *w_buf = (float *)malloc((size_t)B * (size_t)t->max_nodes * sizeof(float));
    int w_cnt = 0;

    for (int b = 0; b < B; ++b) {
        float sc[MAX_A];
        compute_node_scores(t, b, 0, 1, sc);
        int best_a = 0;
        float best_v = -1e30f;
        for (int a = 0; a < A; ++a) {
            if (t->active_root[b * A + a] && sc[a] > best_v) {
                best_v = sc[a];
                best_a = a;
            }
        }
        out_actions[b] = best_a;

        int md = 0;
        int n_alloc = t->next_nid[b];
        for (int u = 0; u < n_alloc; ++u) {
            int uni = nidx(t, b, u);
            if (t->node_depth[uni] > md) md = t->node_depth[uni];
            int uei0 = eidx(t, b, u, 0);
            int sn = 0;
            for (int a = 0; a < A; ++a) sn += t->visit_n[uei0 + a];
            if (sn > 0) w_buf[w_cnt++] = t->node_w_self[uni];
        }
        sum_max_d += (float)md;

        if (is_iso_or_leg) {
            int rei0 = eidx(t, b, 0, 0);
            for (int a = 0; a < A; ++a) {
                if (t->visit_n[rei0 + a] > 0 && t->children[rei0 + a] >= 0) {
                    int ch = t->children[rei0 + a];
                    float disc = t->gamma_eff * t->edge_cont[rei0 + a];
                    float vd1 = t->edge_vstep[rei0 + a] + disc * disc * (t->node_var_v[nidx(t, b, ch)] + 1e-4f);
                    float td1 = sqrtf(vd1 + 1e-6f);
                    float viol = t->edge_tau_q[rei0 + a] - td1;
                    if (viol > max_tau_viol) max_tau_viol = viol;
                }
            }
        }
    }

    float med_w = 1.0f;
    if (w_cnt > 0) {
        qsort(w_buf, (size_t)w_cnt, sizeof(float), cmp_float);
        med_w = w_buf[w_cnt / 2];
    }
    free(w_buf);

    out_diag3[0] = sum_max_d / (float)B;
    out_diag3[1] = med_w;
    out_diag3[2] = max_tau_viol;
}
