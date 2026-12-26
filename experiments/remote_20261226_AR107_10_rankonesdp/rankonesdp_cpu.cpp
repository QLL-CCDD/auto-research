// AR107-10 RankOneSDP: Fair Warmed 32-Core CPU C++/OpenMP + OpenBLAS + SIMD Steelman
// Incorporates Audit #84 P0-3 (direct T_ij(z_i+z_j) >= 0) and P0-5 (branchless 4-sweep FP64 Cyclic Jacobi).
// + LAPACK dsyevd_ exact reference for Check 2.

#include <omp.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <vector>

extern "C" {
void cblas_dgemm(int Order, int TransA, int TransB,
                 int M, int N, int K,
                 double alpha, const double *A, int lda,
                 const double *B, int ldb,
                 double beta, double *C, int ldc);
void openblas_set_num_threads(int num_threads);
void dsyevd_(const char* jobz, const char* uplo, const int* n,
             double* a, const int* lda, double* w,
             double* work, const int* lwork,
             int* iwork, const int* liwork, int* info);
}

static constexpr int CBLAS_ROW_MAJOR = 101;
static constexpr int CBLAS_NO_TRANS  = 111;

// P0-5: Identical Branchless 4-Sweep FP64 Cyclic Jacobi 3x3 EVD
static inline void jacobi_rot3_cpu(
    double &app, double &aqq, double &apq, double &apr, double &aqr,
    double &v0p, double &v1p, double &v2p,
    double &v0q, double &v1q, double &v2q)
{
    double abs_apq = std::fabs(apq);
    bool do_rot = (abs_apq > 1e-18 * (std::fabs(app) + std::fabs(aqq) + 1e-300));
    double safe_apq = do_rot ? apq : 1.0;
    double tau = (aqq - app) / (2.0 * safe_apq);
    double t = std::copysign(1.0 / (std::fabs(tau) + std::sqrt(1.0 + tau * tau)), tau);
    double c = do_rot ? (1.0 / std::sqrt(1.0 + t * t)) : 1.0;
    double s = do_rot ? (t * c) : 0.0;

    double c2 = c*c, s2 = s*s, cs2 = 2.0*c*s;
    double new_pp = c2*app - cs2*apq + s2*aqq;
    double new_qq = s2*app + cs2*apq + c2*aqq;
    double new_pr = c*apr - s*aqr;
    double new_qr = s*apr + c*aqr;
    app = new_pp; aqq = new_qq; apq = do_rot ? 0.0 : apq; apr = new_pr; aqr = new_qr;

    double nv0p = c*v0p - s*v0q; double nv0q = s*v0p + c*v0q;
    double nv1p = c*v1p - s*v1q; double nv1q = s*v1p + c*v1q;
    double nv2p = c*v2p - s*v2q; double nv2q = s*v2p + c*v2q;
    v0p = nv0p; v0q = nv0q; v1p = nv1p; v1q = nv1q; v2p = nv2p; v2q = nv2q;
}

static inline void proj_psd3x3_cpu(
    double a00, double a01, double a02, double a11, double a12, double a22,
    double &p00, double &p01, double &p02, double &p11, double &p12, double &p22)
{
    double q = (a00 + a11 + a22) * (1.0 / 3.0);
    double b00 = a00 - q, b11 = a11 - q, b22 = a22 - q;
    double p2 = b00*b00 + b11*b11 + b22*b22 + 2.0*(a01*a01 + a02*a02 + a12*a12);
    double s_scale = std::sqrt(p2 * (1.0 / 6.0));
    double inv_s = (s_scale > 1e-300) ? (1.0 / s_scale) : 0.0;

    double m00 = b00*inv_s, m11 = b11*inv_s, m22 = b22*inv_s;
    double m01 = a01*inv_s, m02 = a02*inv_s, m12 = a12*inv_s;
    double v00=1, v10=0, v20=0, v01=0, v11=1, v21=0, v02=0, v12=0, v22=1;

    for (int sw = 0; sw < 4; ++sw) {
        jacobi_rot3_cpu(m00, m11, m01, m02, m12, v00, v10, v20, v01, v11, v21);
        jacobi_rot3_cpu(m00, m22, m02, m01, m12, v00, v10, v20, v02, v12, v22);
        jacobi_rot3_cpu(m11, m22, m12, m01, m02, v01, v11, v21, v02, v12, v22);
    }

    double l0 = std::fmax(q + s_scale * m00, 0.0);
    double l1 = std::fmax(q + s_scale * m11, 0.0);
    double l2 = std::fmax(q + s_scale * m22, 0.0);
    p00 = l0*v00*v00 + l1*v01*v01 + l2*v02*v02;
    p01 = l0*v00*v10 + l1*v01*v11 + l2*v02*v12;
    p02 = l0*v00*v20 + l1*v01*v21 + l2*v02*v22;
    p11 = l0*v10*v10 + l1*v11*v11 + l2*v12*v12;
    p12 = l0*v10*v20 + l1*v11*v21 + l2*v12*v22;
    p22 = l0*v20*v20 + l1*v21*v21 + l2*v22*v22;
}

struct CPUSolver {
    int p, r_max, E_max, k_card, n_threads, r, E, m_max;
    double y0;
    std::vector<double> Q, c, mu;
    std::vector<double> x, x_trial, g, g_trial, dir, S_hist, Y_hist;
    std::vector<int> ei, ej;
    std::vector<double> Y3, Yt3, W6, Wt6, lam_z, xi;
    std::vector<double> Bdiag, D_eff, Qbeta, QV, z_proj;
    std::vector<std::vector<double>> tl_gbeta, tl_gz, tl_Deff, tl_gV;
};

static void cpu_eval_phi_grad(
    CPUSolver* S, const std::vector<double>& x_in, std::vector<double>& g_out,
    double rho, double rho_z, double rho_mu, double* out_phi)
{
    int p = S->p, r = S->r, E = S->E, nt = S->n_threads;
    int N = p * (r + 2);
    const double* beta = x_in.data();
    const double* V    = x_in.data() + p;
    const double* z    = x_in.data() + p + (size_t)p * r;

    std::fill(g_out.begin(), g_out.begin() + N, 0.0);
    std::fill(S->D_eff.begin(), S->D_eff.end(), 0.0);
    double* gbeta = g_out.data();
    double* gV    = g_out.data() + p;
    double* gz    = g_out.data() + p + (size_t)p * r;

    cblas_dgemm(CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, CBLAS_NO_TRANS,
                p, 1, p, 1.0, S->Q.data(), p, beta, 1, 0.0, S->Qbeta.data(), 1);
    if (r > 0) {
        cblas_dgemm(CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, CBLAS_NO_TRANS,
                    p, r, p, 1.0, S->Q.data(), p, V, r, 0.0, S->QV.data(), r);
    }

    double loss_2x2 = 0.0;
    #pragma omp parallel for schedule(static) reduction(+:loss_2x2) num_threads(nt) if(p >= 256)
    for (int i = 0; i < p; ++i) {
        double bi = beta[i], bd = bi * bi;
        const double* vi = V + (size_t)i * r;
        for (int c = 0; c < r; ++c) bd += vi[c] * vi[c];
        S->Bdiag[i] = bd;

        double ys = S->Y3[3*i], yr = S->Y3[3*i+1], yd = S->Y3[3*i+2];
        double m00 = ys - rho * z[i], m01 = yr - rho * bi, m11 = yd - rho * bd;
        double tr = m00 + m11, diff = m00 - m11;
        double disc = std::sqrt(diff*diff + 4.0*m01*m01);
        double l0 = 0.5*(tr - disc), l1 = 0.5*(tr + disc);
        double ts, t_r, td;
        if (l0 >= 0.0) { ts=m00; t_r=m01; td=m11; }
        else if (l1 <= 0.0) { ts=0; t_r=0; td=0; }
        else {
            double vx, vy;
            if (std::fabs(m01) > 1e-30*(std::fabs(m00)+std::fabs(m11)+1e-300)) {
                if (diff >= 0.0) { vx = 0.5*(diff+disc); vy = m01; }
                else { vx = m01; vy = 0.5*(-diff+disc); }
                double inv = 1.0 / std::sqrt(vx*vx + vy*vy);
                vx *= inv; vy *= inv;
            } else {
                vx = (m00 >= m11) ? 1.0 : 0.0; vy = (m00 >= m11) ? 0.0 : 1.0;
            }
            ts = l1*vx*vx; t_r = l1*vx*vy; td = l1*vy*vy;
        }
        S->Yt3[3*i] = ts; S->Yt3[3*i+1] = t_r; S->Yt3[3*i+2] = td;
        double fy = (ts*ts + 2.0*t_r*t_r + td*td) - (ys*ys + 2.0*yr*yr + yd*yd);
        double ll = fy / (2.0 * rho);
        double mui = S->mu[i], xit = 0.0;
        if (mui > 0.0) {
            double xii = S->xi[i], a = bi + xii / rho_mu, thr = mui / rho_mu;
            double u_s = (a > thr) ? (a - thr) : ((a < -thr) ? (a + thr) : 0.0);
            xit = std::fmin(mui, std::fmax(-mui, xii + rho_mu * bi));
            ll += mui*std::fabs(u_s) + xii*(bi - u_s) + 0.5*rho_mu*(bi - u_s)*(bi - u_s);
        }
        gz[i] -= ts;
        gbeta[i] += (-2.0 * t_r + xit);
        S->D_eff[i] += td;
        loss_2x2 += ll;
    }

    double loss_3x3 = 0.0;
    if (E > 0) {
        int e_nt = (E >= 2048) ? nt : ((E >= 512) ? std::min(nt, 8) : 1);
        #pragma omp parallel num_threads(e_nt) reduction(+:loss_3x3)
        {
            int tid = omp_get_thread_num();
            double* lgb = S->tl_gbeta[tid].data();
            double* lgz = S->tl_gz[tid].data();
            double* lde = S->tl_Deff[tid].data();
            double* lgv = S->tl_gV[tid].data();
            std::memset(lgb, 0, sizeof(double)*p);
            std::memset(lgz, 0, sizeof(double)*p);
            std::memset(lde, 0, sizeof(double)*p);
            if (r > 0) std::memset(lgv, 0, sizeof(double)*(size_t)p*r);

            #pragma omp for schedule(static)
            for (int e = 0; e < E; ++e) {
                int i = S->ei[e], j = S->ej[e];
                double bi = beta[i], bj = beta[j];
                const double* vi = V + (size_t)i * r;
                const double* vj = V + (size_t)j * r;
                double dot = 0.0;
                for (int c = 0; c < r; ++c) dot += vi[c] * vj[c];
                double bij = bi * bj + dot;

                const double* we = S->W6.data() + 6LL * e;
                double wt=we[0], wa=we[1], wg=we[2], waa=we[3], wcc=we[4], wbb=we[5];
                double tt, ta, tg, taa, tcc, tbb;
                proj_psd3x3_cpu(
                    wt - rho*(z[i] + z[j]), wa - rho*bi, wg - rho*bj,
                    waa - rho*S->Bdiag[i], wcc - rho*bij, wbb - rho*S->Bdiag[j],
                    tt, ta, tg, taa, tcc, tbb);
                double* wto = S->Wt6.data() + 6LL * e;
                wto[0]=tt; wto[1]=ta; wto[2]=tg; wto[3]=taa; wto[4]=tcc; wto[5]=tbb;

                double f_wt = tt*tt + taa*taa + tbb*tbb + 2.0*(ta*ta + tg*tg + tcc*tcc);
                double f_w  = wt*wt + waa*waa + wbb*wbb + 2.0*(wa*wa + wg*wg + wcc*wcc);
                loss_3x3 += (f_wt - f_w) / (2.0 * rho);

                lgz[i] -= tt; lgz[j] -= tt;
                lgb[i] += -2.0*ta - 2.0*tcc*bj;
                lgb[j] += -2.0*tg - 2.0*tcc*bi;
                lde[i] += taa; lde[j] += tbb;
                if (tcc != 0.0 && r > 0) {
                    double sc = -2.0 * tcc;
                    double* gv_i = lgv + (size_t)i * r;
                    double* gv_j = lgv + (size_t)j * r;
                    for (int c = 0; c < r; ++c) {
                        gv_i[c] += sc * vj[c];
                        gv_j[c] += sc * vi[c];
                    }
                }
            }
        }
        #pragma omp parallel for schedule(static) num_threads(e_nt) if(p >= 256 && e_nt > 1)
        for (int i = 0; i < p; ++i) {
            double sb = 0.0, sz = 0.0, sd = 0.0;
            for (int t = 0; t < e_nt; ++t) {
                sb += S->tl_gbeta[t][i]; sz += S->tl_gz[t][i]; sd += S->tl_Deff[t][i];
            }
            gbeta[i] += sb; gz[i] += sz; S->D_eff[i] += sd;
            if (r > 0) {
                double* dst = gV + (size_t)i * r;
                for (int t = 0; t < e_nt; ++t) {
                    const double* src = S->tl_gV[t].data() + (size_t)i * r;
                    for (int c = 0; c < r; ++c) dst[c] += src[c];
                }
            }
        }
    }

    double loss_quad = 0.0;
    #pragma omp parallel for schedule(static) reduction(+:loss_quad) num_threads(nt) if(p >= 256)
    for (int i = 0; i < p; ++i) {
        double bi = beta[i], di = S->D_eff[i], qbi = S->Qbeta[i], ci = S->c[i];
        gbeta[i] += 2.0 * (qbi - ci - di * bi);
        double ll = -2.0 * ci * bi + bi * qbi;
        const double* vi = V + (size_t)i * r;
        const double* qvi = S->QV.data() + (size_t)i * r;
        double* gvi = gV + (size_t)i * r;
        for (int c = 0; c < r; ++c) {
            gvi[c] += 2.0 * (qvi[c] - di * vi[c]);
            ll += vi[c] * qvi[c];
        }
        loss_quad += ll;
    }

    double sum0 = 0.0, vmax = -1e300;
    for (int i = 0; i < p; ++i) {
        double v = z[i] + S->lam_z[i] / rho_z;
        sum0 += std::fmin(1.0, std::fmax(0.0, v));
        vmax = std::fmax(vmax, v);
    }
    double tau = 0.0;
    if (sum0 > (double)S->k_card) {
        double lo = 0.0, hi = std::fmax(0.0, vmax);
        for (int it = 0; it < 54; ++it) {
            double mid = 0.5 * (lo + hi), s = 0.0;
            for (int i = 0; i < p; ++i) s += std::fmin(1.0, std::fmax(0.0, z[i] + S->lam_z[i] / rho_z - mid));
            if (s > (double)S->k_card) lo = mid; else hi = mid;
        }
        tau = 0.5 * (lo + hi);
    }
    double loss_z = 0.0;
    for (int i = 0; i < p; ++i) {
        double zi = z[i], lzi = S->lam_z[i];
        double zp = std::fmin(1.0, std::fmax(0.0, zi + lzi / rho_z - tau));
        S->z_proj[i] = zp;
        double lzt = lzi + rho_z * (zi - zp);
        gz[i] += lzt;
        loss_z += (lzt*lzt - lzi*lzi) / (2.0 * rho_z);
    }
    *out_phi = S->y0 + loss_quad + loss_2x2 + loss_3x3 + loss_z;
}

extern "C" {

void cpu_evd3x3_lapack_dsyevd(int N, const double* A6, double* evals, double* evecs) {
    #pragma omp parallel for schedule(static)
    for (int idx = 0; idx < N; ++idx) {
        const double* a = A6 + 6LL * idx;
        double M[9] = { a[0], a[1], a[2], a[1], a[3], a[4], a[2], a[4], a[5] };
        double w[3], work[64];
        int iwork[32], n = 3, lda = 3, lwork = 64, liwork = 32, info = 0;
        dsyevd_("V", "L", &n, M, &lda, w, work, &lwork, iwork, &liwork, &info);
        evals[3LL*idx+0] = w[0]; evals[3LL*idx+1] = w[1]; evals[3LL*idx+2] = w[2];
        if (evecs) for (int k = 0; k < 9; ++k) evecs[9LL*idx+k] = M[k];
    }
}

void* cpu_solver_create(
    int p, int r_max, int E_max, int n_threads,
    const double* h_Q, const double* h_c, double y0, int k_card, const double* h_mu)
{
    int blas_nt = (p >= 512) ? n_threads : ((p >= 256) ? std::min(n_threads, 8) : std::min(n_threads, 4));
    openblas_set_num_threads(blas_nt);
    omp_set_num_threads(n_threads);
    CPUSolver* S = new CPUSolver();
    S->p = p; S->r_max = r_max; S->E_max = std::max(E_max, 1);
    S->k_card = k_card; S->y0 = y0; S->n_threads = n_threads;
    S->r = 0; S->E = 0; S->m_max = 12;

    S->Q.assign(h_Q, h_Q + (size_t)p*p);
    S->c.assign(h_c, h_c + p);
    S->mu.assign(h_mu, h_mu + p);

    int cap_N = p * (r_max + 2);
    S->x.resize(cap_N); S->x_trial.resize(cap_N);
    S->g.resize(cap_N); S->g_trial.resize(cap_N); S->dir.resize(cap_N);
    S->S_hist.resize((size_t)S->m_max * cap_N);
    S->Y_hist.resize((size_t)S->m_max * cap_N);
    S->ei.resize(S->E_max); S->ej.resize(S->E_max);
    S->Y3.resize(3*p); S->Yt3.resize(3*p);
    S->W6.resize(6LL*S->E_max); S->Wt6.resize(6LL*S->E_max);
    S->lam_z.resize(p); S->xi.resize(p);
    S->Bdiag.resize(p); S->D_eff.resize(p); S->Qbeta.resize(p);
    S->QV.resize((size_t)p * std::max(r_max, 1)); S->z_proj.resize(p);
    S->tl_gbeta.resize(n_threads, std::vector<double>(p));
    S->tl_gz.resize(n_threads, std::vector<double>(p));
    S->tl_Deff.resize(n_threads, std::vector<double>(p));
    S->tl_gV.resize(n_threads, std::vector<double>((size_t)p * std::max(r_max, 1)));
    return S;
}

void cpu_solver_destroy(void* handle) { delete (CPUSolver*)handle; }

void cpu_solver_set_state(
    void* handle, int r, int E,
    const double* h_beta, const double* h_V, const double* h_z,
    const int* h_ei, const int* h_ej,
    const double* h_Y3, const double* h_W6,
    const double* h_lam_z, const double* h_xi)
{
    CPUSolver* S = (CPUSolver*)handle;
    int p = S->p; S->r = r; S->E = E;
    std::memcpy(S->x.data(), h_beta, sizeof(double)*p);
    if (r > 0) std::memcpy(S->x.data() + p, h_V, sizeof(double)*(size_t)p*r);
    std::memcpy(S->x.data() + p + (size_t)p*r, h_z, sizeof(double)*p);
    if (E > 0) {
        std::memcpy(S->ei.data(), h_ei, sizeof(int)*E);
        std::memcpy(S->ej.data(), h_ej, sizeof(int)*E);
        std::memcpy(S->W6.data(), h_W6, sizeof(double)*6LL*E);
    }
    std::memcpy(S->Y3.data(), h_Y3, sizeof(double)*3*p);
    std::memcpy(S->lam_z.data(), h_lam_z, sizeof(double)*p);
    std::memcpy(S->xi.data(), h_xi, sizeof(double)*p);
}

void cpu_solver_get_state(
    void* handle, double* h_beta, double* h_V, double* h_z,
    double* h_Y3, double* h_W6, double* h_lam_z, double* h_xi)
{
    CPUSolver* S = (CPUSolver*)handle;
    int p = S->p, r = S->r, E = S->E;
    if (h_beta) std::memcpy(h_beta, S->x.data(), sizeof(double)*p);
    if (h_V && r > 0) std::memcpy(h_V, S->x.data() + p, sizeof(double)*(size_t)p*r);
    if (h_z) std::memcpy(h_z, S->x.data() + p + (size_t)p*r, sizeof(double)*p);
    if (h_Y3) std::memcpy(h_Y3, S->Y3.data(), sizeof(double)*3*p);
    if (h_W6 && E > 0) std::memcpy(h_W6, S->W6.data(), sizeof(double)*6LL*E);
    if (h_lam_z) std::memcpy(h_lam_z, S->lam_z.data(), sizeof(double)*p);
    if (h_xi) std::memcpy(h_xi, S->xi.data(), sizeof(double)*p);
}

void cpu_solver_run_lbfgs(
    void* handle, double rho, double rho_z, double rho_mu,
    int max_iters, double gtol, int m_hist,
    int* out_iters, double* out_phi, double* out_gnorm)
{
    CPUSolver* S = (CPUSolver*)handle;
    int N = S->p * (S->r + 2);
    int m = std::min(std::max(m_hist, 1), S->m_max);
    int nt = S->n_threads;

    double phi = 0.0;
    cpu_eval_phi_grad(S, S->x, S->g, rho, rho_z, rho_mu, &phi);
    double g2 = 0.0;
    #pragma omp parallel for reduction(+:g2) num_threads(nt) if(N >= 16384)
    for (int i = 0; i < N; ++i) g2 += S->g[i] * S->g[i];
    double gnorm = std::sqrt(g2);

    std::vector<double> rho_hist(m, 0.0), alpha_buf(m, 0.0);
    int hist_cnt = 0, hist_head = 0;
    double gamma_h = 1.0;

    int it = 0;
    for (; it < max_iters; ++it) {
        if (gnorm <= gtol) break;
        #pragma omp parallel for num_threads(nt) if(N >= 16384)
        for (int i = 0; i < N; ++i) S->dir[i] = -S->g[i];
        for (int idx = 0; idx < hist_cnt; ++idx) {
            int slot = (hist_head - 1 - idx + m) % m;
            const double* s_slot = S->S_hist.data() + (size_t)slot * N;
            const double* y_slot = S->Y_hist.data() + (size_t)slot * N;
            double sq = 0.0;
            #pragma omp parallel for reduction(+:sq) num_threads(nt) if(N >= 16384)
            for (int i = 0; i < N; ++i) sq += s_slot[i] * S->dir[i];
            double a = rho_hist[slot] * sq;
            alpha_buf[idx] = a;
            #pragma omp parallel for num_threads(nt) if(N >= 16384)
            for (int i = 0; i < N; ++i) S->dir[i] -= a * y_slot[i];
        }
        #pragma omp parallel for num_threads(nt) if(N >= 16384)
        for (int i = 0; i < N; ++i) S->dir[i] *= gamma_h;
        for (int idx = hist_cnt - 1; idx >= 0; --idx) {
            int slot = (hist_head - 1 - idx + m) % m;
            const double* s_slot = S->S_hist.data() + (size_t)slot * N;
            const double* y_slot = S->Y_hist.data() + (size_t)slot * N;
            double yq = 0.0;
            #pragma omp parallel for reduction(+:yq) num_threads(nt) if(N >= 16384)
            for (int i = 0; i < N; ++i) yq += y_slot[i] * S->dir[i];
            double coeff = alpha_buf[idx] - rho_hist[slot] * yq;
            #pragma omp parallel for num_threads(nt) if(N >= 16384)
            for (int i = 0; i < N; ++i) S->dir[i] += coeff * s_slot[i];
        }

        double g_dot_d = 0.0;
        #pragma omp parallel for reduction(+:g_dot_d) num_threads(nt) if(N >= 16384)
        for (int i = 0; i < N; ++i) g_dot_d += S->g[i] * S->dir[i];
        if (g_dot_d >= 0.0 || !std::isfinite(g_dot_d)) {
            hist_cnt = 0; hist_head = 0; gamma_h = 1.0;
            #pragma omp parallel for num_threads(nt) if(N >= 16384)
            for (int i = 0; i < N; ++i) S->dir[i] = -S->g[i];
            g_dot_d = -(gnorm * gnorm);
        }

        double step = (hist_cnt == 0) ? std::fmin(1.0, 1.0 / std::fmax(gnorm, 1.0)) : 1.0;
        double phi_new = phi;
        bool accepted = false;
        for (int ls = 0; ls < 18; ++ls) {
            #pragma omp parallel for num_threads(nt) if(N >= 16384)
            for (int i = 0; i < N; ++i) S->x_trial[i] = S->x[i] + step * S->dir[i];
            cpu_eval_phi_grad(S, S->x_trial, S->g_trial, rho, rho_z, rho_mu, &phi_new);
            if (std::isfinite(phi_new) && phi_new <= phi + 1e-4 * step * g_dot_d) {
                accepted = true; break;
            }
            step *= 0.5;
        }
        if (!accepted) {
            if (hist_cnt > 0) { hist_cnt = 0; hist_head = 0; gamma_h = 1.0; continue; }
            break;
        }

        int slot = hist_head;
        double* s_slot = S->S_hist.data() + (size_t)slot * N;
        double* y_slot = S->Y_hist.data() + (size_t)slot * N;
        double sy = 0.0, yy = 0.0, ng2 = 0.0;
        #pragma omp parallel for reduction(+:sy,yy,ng2) num_threads(nt) if(N >= 16384)
        for (int i = 0; i < N; ++i) {
            double sv = S->x_trial[i] - S->x[i], yv = S->g_trial[i] - S->g[i];
            s_slot[i] = sv; y_slot[i] = yv;
            sy += sv * yv; yy += yv * yv;
            ng2 += S->g_trial[i] * S->g_trial[i];
        }
        S->x.swap(S->x_trial); S->g.swap(S->g_trial);
        phi = phi_new; gnorm = std::sqrt(ng2);
        if (sy > 1e-14 * std::sqrt(yy) && yy > 1e-30) {
            rho_hist[slot] = 1.0 / sy; gamma_h = sy / yy;
            hist_head = (hist_head + 1) % m;
            if (hist_cnt < m) hist_cnt++;
        }
    }
    *out_iters = it; *out_phi = phi; *out_gnorm = gnorm;
}

void cpu_solver_update_duals(void* handle, double rho, double rho_z, double rho_mu, double* out_pfeas) {
    CPUSolver* S = (CPUSolver*)handle;
    int p = S->p, r = S->r, E = S->E;
    double phi_tmp = 0.0;
    cpu_eval_phi_grad(S, S->x, S->g, rho, rho_z, rho_mu, &phi_tmp);

    const double* beta = S->x.data();
    const double* z    = S->x.data() + p + (size_t)p * r;
    double pfeas_sq = 0.0;
    for (int i = 0; i < p; ++i) {
        double d0=(S->Yt3[3*i]-S->Y3[3*i])/rho, d1=(S->Yt3[3*i+1]-S->Y3[3*i+1])/rho, d2=(S->Yt3[3*i+2]-S->Y3[3*i+2])/rho;
        S->Y3[3*i]=S->Yt3[3*i]; S->Y3[3*i+1]=S->Yt3[3*i+1]; S->Y3[3*i+2]=S->Yt3[3*i+2];
        double dz = z[i] - S->z_proj[i];
        S->lam_z[i] += rho_z * dz;
        if (S->mu[i] > 0.0) S->xi[i] = std::fmin(S->mu[i], std::fmax(-S->mu[i], S->xi[i] + rho_mu * beta[i]));
        pfeas_sq += d0*d0 + 2.0*d1*d1 + d2*d2 + dz*dz;
    }
    #pragma omp parallel for reduction(+:pfeas_sq) num_threads(S->n_threads)
    for (int e = 0; e < E; ++e) {
        double* wo = S->W6.data() + 6LL * e;
        const double* wt = S->Wt6.data() + 6LL * e;
        double d0=(wt[0]-wo[0])/rho, d1=(wt[1]-wo[1])/rho, d2=(wt[2]-wo[2])/rho;
        double d3=(wt[3]-wo[3])/rho, d4=(wt[4]-wo[4])/rho, d5=(wt[5]-wo[5])/rho;
        for (int k = 0; k < 6; ++k) wo[k] = wt[k];
        pfeas_sq += d0*d0 + d3*d3 + d5*d5 + 2.0*(d1*d1 + d2*d2 + d4*d4);
    }
    *out_pfeas = std::sqrt(std::fmax(pfeas_sq, 0.0));
}

void cpu_solver_screen_pairs(
    void* handle, double eps_in, double eps_zero, int max_out,
    int* h_out_i, int* h_out_j, double* h_out_viol, int* out_total_found)
{
    CPUSolver* S = (CPUSolver*)handle;
    int p = S->p, r = S->r, nt = S->n_threads;
    const double* beta = S->x.data();
    const double* V    = S->x.data() + p;
    const double* z    = S->x.data() + p + (size_t)p * r;

    #pragma omp parallel for schedule(static) num_threads(nt)
    for (int i = 0; i < p; ++i) {
        double bd = beta[i] * beta[i];
        const double* vi = V + (size_t)i * r;
        for (int c = 0; c < r; ++c) bd += vi[c] * vi[c];
        S->Bdiag[i] = bd;
    }

    std::vector<std::vector<int>> ti(nt), tj(nt);
    std::vector<std::vector<double>> tv(nt);
    #pragma omp parallel num_threads(nt)
    {
        int tid = omp_get_thread_num();
        #pragma omp for schedule(dynamic, 8)
        for (int i = 0; i < p; ++i) {
            double zi = z[i], bi = beta[i], bii = S->Bdiag[i];
            const double* vi = V + (size_t)i * r;
            for (int j = i + 1; j < p; ++j) {
                double wij = zi + z[j];
                if (wij >= 1.0 - 1e-12) continue;
                double bjj = S->Bdiag[j];
                if (bii < eps_zero && bjj < eps_zero) continue;
                const double* vj = V + (size_t)j * r;
                double dot = 0.0;
                for (int c = 0; c < r; ++c) dot += vi[c] * vj[c];
                double bij = bi * beta[j] + dot;
                double wp = std::fmax(wij, 0.0);
                double d11 = wp*bii - bi*bi, d22 = wp*bjj - beta[j]*beta[j], d12 = wp*bij - bi*beta[j];
                double lmin = 0.5 * ((d11 + d22) - std::sqrt((d11 - d22)*(d11 - d22) + 4.0*d12*d12));
                if (lmin < -eps_in) {
                    ti[tid].push_back(i); tj[tid].push_back(j); tv[tid].push_back(lmin);
                }
            }
        }
    }
    int total = 0;
    for (int t = 0; t < nt; ++t) total += (int)ti[t].size();
    *out_total_found = total;
    int pos = 0;
    for (int t = 0; t < nt && pos < max_out; ++t) {
        for (size_t m = 0; m < ti[t].size() && pos < max_out; ++m) {
            h_out_i[pos] = ti[t][m]; h_out_j[pos] = tj[t][m]; h_out_viol[pos] = tv[t][m]; pos++;
        }
    }
}

} // extern "C"
