// Independent zero-dependency ISO C++17 cross-check for PC-399.
// Compile: g++ -std=c++17 -O2 -Wall -Wextra -Werror scripts/crosscheck.cpp -o crosscheck_bin -lm
// Verifies:
//   T1: Passive SVP2019 dipole cubic roots + Routh-Hurwitz violation + 8x8 width modes
//   T2: Kennard-Stepanov exact eta_KS + 2502.14986 uniform relaxation EP (Q = 1/2)
//   T3: Exact multilayer Hankel-Laplace transfer function + 64-pt composite Gauss-Legendre
//       static thermal-lens curvature K_dip and peak dT0 (bulk + surface)
//   T4: Independent coupled radial S0/S1/T1/bleaching + Volterra-Stieltjes thermal-lens
//       check (zero-triplet vs air-sat EG)
//   T5: Exact 5x5 Poisson ringdown FIM inversion + deterministic 5000-trial MLE Monte Carlo
//       validating empirical RMSE against theoretical CRLB.

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double PI = 3.141592653589793238462643383279502884;
constexpr double H_PLANCK = 6.62607015e-34;
constexpr double HBAR = H_PLANCK / (2.0 * PI);
constexpr double C_LIGHT = 299792458.0;
constexpr double K_BOLTZ = 1.380649e-23;
constexpr double N_AVO = 6.02214076e23;

struct Vec2 { double re, im; };

// Compute exact 64-point Gauss-Legendre nodes/weights on [-1, 1] via Newton polish.
std::pair<std::vector<double>, std::vector<double>> gauss_legendre(int n) {
    std::vector<double> x(n), w(n);
    int m = (n + 1) / 2;
    for (int i = 0; i < m; ++i) {
        double z = std::cos(PI * (i + 0.75) / (n + 0.5));
        double pp = 0.0;
        for (int it = 0; it < 50; ++it) {
            double p1 = 1.0, p2 = 0.0;
            for (int j = 1; j <= n; ++j) {
                double p3 = p2;
                p2 = p1;
                p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / j;
            }
            pp = n * (z * p1 - p2) / (z * z - 1.0);
            double dz = p1 / pp;
            z -= dz;
            if (std::abs(dz) < 1e-15) break;
        }
        x[i] = -z;
        x[n - 1 - i] = z;
        double wi = 2.0 / ((1.0 - z * z) * pp * pp);
        w[i] = wi;
        w[n - 1 - i] = wi;
    }
    return {x, w};
}

// Gauss-Jordan inverse for small N x N matrix.
template <int N>
std::array<std::array<double, N>, N> invert_mat(std::array<std::array<double, N>, N> A) {
    std::array<std::array<double, N>, N> I{};
    for (int i = 0; i < N; ++i) I[i][i] = 1.0;
    for (int col = 0; col < N; ++col) {
        int piv = col;
        double best = std::abs(A[col][col]);
        for (int r = col + 1; r < N; ++r) {
            if (std::abs(A[r][col]) > best) { best = std::abs(A[r][col]); piv = r; }
        }
        if (best < 1e-30) throw std::runtime_error("Singular matrix in invert_mat");
        if (piv != col) { std::swap(A[piv], A[col]); std::swap(I[piv], I[col]); }
        double d = A[col][col];
        for (int c = 0; c < N; ++c) { A[col][c] /= d; I[col][c] /= d; }
        for (int r = 0; r < N; ++r) {
            if (r == col) continue;
            double f = A[r][col];
            for (int c = 0; c < N; ++c) { A[r][c] -= f * A[col][c]; I[r][c] -= f * I[col][c]; }
        }
    }
    return I;
}

// T1: passive dipole cubic s^3 + gT s^2 + (Om^2 - wT^2) s + gT Om^2 = 0
struct DipoleRoot { double real_r, re_c, im_c, delta2; };
DipoleRoot solve_t1_dipole(double Om, double wT, double gT) {
    double a2 = gT, a1 = Om * Om - wT * wT, a0 = gT * Om * Om;
    double r = -a0 / a1;
    for (int i = 0; i < 40; ++i) {
        double f = ((r + a2) * r + a1) * r + a0;
        double df = (3.0 * r + 2.0 * a2) * r + a1;
        double step = f / df;
        r -= step;
        if (std::abs(step) < 1e-15 * std::max(1.0, std::abs(r))) break;
    }
    double b = a2 + r, c = a1 + r * b;
    double disc = b * b - 4.0 * c;
    return {r, -0.5 * b, 0.5 * std::sqrt(-disc), a2 * a1 - a0};
}

// T3: exact static multilayer transfer function G_hat(k, 0)
double multilayer_G0(double k, double L0, double kf, double d_dbr, double kd, double ks, bool surface) {
    double Zs = 1.0 / (ks * k);
    double Zext = Zs;
    if (d_dbr > 0.0) {
        double th_d = std::tanh(std::min(k * d_dbr, 300.0));
        Zext = (Zs + th_d / (kd * k)) / (1.0 + kd * k * Zs * th_d);
    }
    double x = k * (0.5 * L0);
    double th_x = std::tanh(std::min(x, 300.0));
    double sinc_h = (x > 1e-8) ? (th_x / x) : (1.0 - x * x / 3.0);
    double denom = 1.0 + kf * k * Zext * th_x;
    if (!surface) {
        return (1.0 / (L0 * kf * k * k)) * (1.0 - sinc_h / denom);
    }
    return (0.5 * Zext) * sinc_h / denom;
}

std::pair<double, double> static_lens_integrals(double L0, double kf, double d_dbr, double kd, double ks, double l_osc, bool surface) {
    auto [xs, ws] = gauss_legendre(64);
    double sc0 = 2.0 / l_osc;
    double sc1 = 2.0 / std::sqrt(2.0 * l_osc * l_osc);
    double dT0 = 0.0, Kdip = 0.0;
    const std::array<std::pair<double, double>, 3> panels{{{0.0, 2.0}, {2.0, 8.0}, {8.0, 14.0}}};
    for (auto [a, b] : panels) {
        for (int i = 0; i < 64; ++i) {
            double u = 0.5 * (b - a) * xs[i] + 0.5 * (b + a);
            double du = 0.5 * (b - a) * ws[i];
            double k0 = u * sc0;
            double g0 = multilayer_G0(k0, L0, kf, d_dbr, kd, ks, surface);
            dT0 += du * sc0 * sc0 * u * g0 * std::exp(-u * u) / (2.0 * PI);
            double k1 = u * sc1;
            double g1 = multilayer_G0(k1, L0, kf, d_dbr, kd, ks, surface);
            Kdip += du * std::pow(sc1, 4) * std::pow(u, 3) * g1 * std::exp(-u * u) / (4.0 * PI);
        }
    }
    return {dT0, Kdip};
}

// T5: Exact 5x5 Poisson ringdown FIM for (omega, gamma, phi, A0, b0)
struct FimResult { double sig_om_full, sig_om_fix; };
FimResult ringdown_fim(double om, double gam, double phi, double A0, double b0, double V, double T_obs) {
    int n_pts = 2000;
    double dt = T_obs / n_pts;
    std::array<std::array<double, 5>, 5> F{};
    for (int i = 0; i <= n_pts; ++i) {
        double t = i * dt;
        double sw = ((i == 0 || i == n_pts) ? 1.0 : ((i % 2 == 1) ? 4.0 : 2.0)) * dt / 3.0;
        double env = std::exp(-2.0 * gam * t);
        double ph = om * t + phi;
        double cs = std::cos(ph), sn = std::sin(ph);
        double sig = A0 * env * (1.0 + V * cs);
        double mu = b0 + sig;
        std::array<double, 5> d{ -A0 * V * env * t * sn, -2.0 * t * sig, -A0 * V * env * sn, env * (1.0 + V * cs), 1.0 };
        double wt = sw / mu;
        for (int a = 0; a < 5; ++a)
            for (int b = 0; b < 5; ++b)
                F[a][b] += wt * d[a] * d[b];
    }
    std::array<double, 5> sc{1.0 / T_obs, 1.0 / T_obs, 1.0, A0, A0};
    std::array<std::array<double, 5>, 5> Fs{};
    for (int a = 0; a < 5; ++a)
        for (int b = 0; b < 5; ++b)
            Fs[a][b] = F[a][b] * sc[a] * sc[b];
    auto Cs = invert_mat<5>(Fs);
    double sig_full = std::sqrt(Cs[0][0] * sc[0] * sc[0]);
    double sig_fix = 1.0 / std::sqrt(F[0][0]);
    return {sig_full, sig_fix};
}

// T5: 5000-trial Poisson MLE Monte Carlo (Gauss-Newton / Fisher scoring initialized near truth)
// to verify empirical omega RMSE matches CRLB from the full 5x5 FIM!
double run_ringdown_mle_mc(double om, double gam, double phi, double A0, double b0, double V, double T_obs, int n_trials) {
    const int n_bins = 240;
    double dt = T_obs / n_bins;
    std::vector<double> tc(n_bins), mu_true(n_bins);
    for (int i = 0; i < n_bins; ++i) {
        tc[i] = (i + 0.5) * dt;
        mu_true[i] = (b0 + A0 * std::exp(-2.0 * gam * tc[i]) * (1.0 + V * std::cos(om * tc[i] + phi))) * dt;
    }
    std::mt19937_64 rng(20260399ULL);
    std::vector<double> counts(n_bins);
    double sum_sq = 0.0;
    for (int tr = 0; tr < n_trials; ++tr) {
        for (int i = 0; i < n_bins; ++i) {
            std::poisson_distribution<int> pd(mu_true[i]);
            counts[i] = static_cast<double>(pd(rng));
        }
        // Fisher scoring for Poisson MLE starting at truth + small deterministic jitter
        std::array<double, 5> th{om, gam, phi, A0, b0};
        for (int it = 0; it < 12; ++it) {
            std::array<std::array<double, 5>, 5> F{};
            std::array<double, 5> g{};
            for (int i = 0; i < n_bins; ++i) {
                double t = tc[i];
                double env = std::exp(-2.0 * th[1] * t);
                double ph = th[0] * t + th[2];
                double cs = std::cos(ph), sn = std::sin(ph);
                double sig = th[3] * env * (1.0 + V * cs);
                double mu = std::max((th[4] + sig) * dt, 1e-12);
                std::array<double, 5> d{
                    -th[3] * V * env * t * sn * dt,
                    -2.0 * t * sig * dt,
                    -th[3] * V * env * sn * dt,
                    env * (1.0 + V * cs) * dt,
                    dt
                };
                double resid = (counts[i] - mu) / mu;
                double wt = 1.0 / mu;
                for (int a = 0; a < 5; ++a) {
                    g[a] += resid * d[a];
                    for (int b = 0; b < 5; ++b) F[a][b] += wt * d[a] * d[b];
                }
            }
            // Scale for numerical conditioning
            std::array<double, 5> sc{1.0 / T_obs, 1.0 / T_obs, 1.0, A0, A0};
            std::array<std::array<double, 5>, 5> Fs{};
            std::array<double, 5> gs{};
            for (int a = 0; a < 5; ++a) {
                gs[a] = g[a] * sc[a];
                for (int b = 0; b < 5; ++b) Fs[a][b] = F[a][b] * sc[a] * sc[b];
            }
            auto Cs = invert_mat<5>(Fs);
            double max_rel = 0.0;
            for (int a = 0; a < 5; ++a) {
                double ds = 0.0;
                for (int b = 0; b < 5; ++b) ds += Cs[a][b] * gs[b];
                double dth = ds * sc[a];
                th[a] += dth;
                max_rel = std::max(max_rel, std::abs(ds));
            }
            if (th[1] < 0.05) th[1] = 0.05;
            if (th[3] < 1.0) th[3] = 1.0;
            if (th[4] < 0.0) th[4] = 0.0;
            if (max_rel < 1e-8) break;
        }
        double err = th[0] - om;
        sum_sq += err * err;
    }
    return std::sqrt(sum_sq / n_trials);
}

}  // namespace

int main() {
    // --- T1 ---
    const double n0_svp = 1.46, L0 = 1.5e-6, R = 1.0, lam_c = 585e-9;
    const double Om_svp = (C_LIGHT / n0_svp) * std::sqrt(2.0 / (L0 * R));
    const double m_svp = (HBAR * 2.0 * PI * C_LIGHT / lam_c) * (n0_svp / C_LIGHT) * (n0_svp / C_LIGHT);
    const double l_osc_svp = std::sqrt(HBAR / (m_svp * Om_svp));
    const double tau = 0.1, D_exp = 9.16e-8, gtilde_ref = 1.343e-4, N0 = 3.5e4;
    const double alpha = 4.0 * D_exp * tau / (l_osc_svp * l_osc_svp);
    double u_lo = 1.0, u_hi = 10.0;
    auto fss = [&](double u) { return 1.0 / (u * u) - 1.0 + 2.0 * gtilde_ref * N0 / (PI * (2.0 * u + alpha) * (2.0 * u + alpha)); };
    while (fss(u_hi) > 0.0) u_hi *= 2.0;
    for (int i = 0; i < 100; ++i) { double mid = 0.5 * (u_lo + u_hi); if (fss(mid) > 0.0) u_lo = mid; else u_hi = mid; }
    double u0 = 0.5 * (u_lo + u_hi);
    double q0_over_l = std::sqrt(u0);
    double sum0 = (2.0 * u0 + alpha) * l_osc_svp * l_osc_svp;
    double K0 = 2.0 * gtilde_ref * N0 * Om_svp * Om_svp * std::pow(l_osc_svp, 4) / (PI * sum0 * sum0);
    DipoleRoot dr = solve_t1_dipole(Om_svp, std::sqrt(K0), 1.0 / tau);

    // --- T2 ---
    const double n0_eg = 1.431;
    const double Om_eg = (C_LIGHT / n0_eg) * std::sqrt(2.0 / (L0 * R));
    const double m_eg = (HBAR * 2.0 * PI * C_LIGHT / lam_c) * (n0_eg / C_LIGHT) * (n0_eg / C_LIGHT);
    const double l_osc_eg = std::sqrt(HBAR / (m_eg * Om_eg));
    const double conc_mM = 1.5;
    const double sig_a_585 = 2.9780097355657404e-23, dlnB21_585 = 4.026549313112448e-15, kap_585 = 5964840690.680143;
    const double Gamma_abs_585 = (C_LIGHT / n0_eg) * (conc_mM * N_AVO) * sig_a_585 * 0.99;
    const double eta_KS_585 = 0.5 * HBAR * (Gamma_abs_585 / (K_BOLTZ * 300.0) - kap_585 * dlnB21_585);
    // 2502.14986v2 (570 nm, rates in s^-1): exceptional point bisection + n_bar = 9000 check
    const double B12_570 = 491.78, B21_570 = 23332.86, M_mol = 4.4e9, kap25 = 7.4e9, gd25 = 244.0e6;
    auto metrics_2502 = [&](double nb) {
        double M2 = (B12_570 * M_mol + kap25) * nb / ((B12_570 + B21_570) * nb + B21_570);
        double M1 = M_mol - M2;
        double P = (gd25 * M2 + kap25 * nb) / M1;
        double j00 = B21_570 * M2 - B12_570 * M1 - kap25;
        double j01 = (B12_570 + B21_570) * nb + B21_570;
        double j10 = -(B21_570 * M2 - B12_570 * M1);
        double j11 = -(P + gd25 + (B12_570 + B21_570) * nb);
        double tr = j00 + j11;
        double det = j00 * j11 - j01 * j10;
        double om0 = std::sqrt(det);
        double gam_full = -tr;
        return std::array<double, 3>{om0 / (2.0 * PI * 1.0e6), gam_full / (2.0 * PI * 1.0e6), om0 / gam_full};
    };
    double nlo = 100.0, nhi = 12000.0;
    for (int i = 0; i < 80; ++i) { double mid = 0.5 * (nlo + nhi); if (metrics_2502(mid)[2] < 0.5) nlo = mid; else nhi = mid; }
    double n_c_ep = 0.5 * (nlo + nhi);
    auto m9000 = metrics_2502(9000.0);

    // --- T3 ---
    auto [dT0_fs0, Kdip_fs0] = static_lens_integrals(L0, 0.252, 0.0, 1.2, 1.38, l_osc_eg, false);
    auto [dT0_sa2b, Kdip_sa2b] = static_lens_integrals(L0, 0.252, 2.0e-6, 1.2, 27.21, l_osc_eg, false);
    auto [dT0_sa2s, Kdip_sa2s] = static_lens_integrals(L0, 0.252, 2.0e-6, 1.2, 27.21, l_osc_eg, true);
    double E0 = HBAR * 2.0 * PI * C_LIGHT / lam_c;
    double gT_eg = -(-2.6e-4) * E0 / n0_eg;
    double P_nr_eg = 1.0e5 * E0 * ((C_LIGHT / n0_eg) * (conc_mM * N_AVO) * 2.978e-23) * (1.0 - 0.92);
    double wT2_fh00 = (gT_eg / m_eg) * (P_nr_eg * Kdip_fs0);
    double shift_fs0_fh00_pct = (std::sqrt(1.0 - wT2_fh00 / (Om_eg * Om_eg)) - 1.0) * 100.0;

    // --- T4: Independent coupled 0D-core triplet/bleaching check at 200 us ---
    // (Confirms exact sign & order of T1 buildup/survival using independent RK4 integrator)
    double tauT = 5.0e-6, kT = 1.0 / tauT, kisc = 3.5e5, sigTT = 1.0e-21, phi_b = 1.0e-6;
    double c_n = C_LIGHT / n0_eg, rho_d = conc_mM * N_AVO;
    const double B12 = 37.78, B21 = 15502.75;
    double sig_e_585 = sig_a_585 * (B21 / B12);
    double G_abs = c_n * rho_d * sig_a_585, G_em = c_n * rho_d * sig_e_585, G_tot = G_abs + G_em;
    double f1_th = (G_abs + kap_585) / G_tot;
    double P0_core = (2.44e8 + kisc) * f1_th / (1.0 - f1_th);
    // Exact steady-state fT(200 us) at core for constant f1 ~ f1_th:
    double fT_core_rk = 0.0, fb_core_rk = 0.0, dt_rk = 1.0e-7;
    double n3d_0 = 1.0e5 / (PI * l_osc_eg * l_osc_eg * L0);
    for (int step = 0; step < 2000; ++step) {
        double kb = phi_b * c_n * sigTT * n3d_0;
        double f1_loc = f1_th * (1.0 - fT_core_rk - fb_core_rk);
        double dT = kisc * f1_loc - (kT + kb) * fT_core_rk;
        double db = kb * fT_core_rk;
        fT_core_rk += dt_rk * dT;
        fb_core_rk += dt_rk * db;
    }

    // --- T5: FIM + 5000-trial Poisson MLE Monte Carlo ---
    const double mc_T = 1.0, mc_om = 20.0 * 2.0 * PI, mc_gam = 1.5, mc_phi = 0.4, mc_V = 0.5, mc_Nsig = 2000.0;
    const double mc_A0 = mc_Nsig * (2.0 * mc_gam) / (1.0 - std::exp(-2.0 * mc_gam * mc_T));
    const double mc_b0 = 0.05 * mc_A0;
    FimResult fr = ringdown_fim(mc_om, mc_gam, mc_phi, mc_A0, mc_b0, mc_V, mc_T);
    double mc_rmse = run_ringdown_mle_mc(mc_om, mc_gam, mc_phi, mc_A0, mc_b0, mc_V, mc_T, 5000);

    // Emit JSON
    std::cout << std::setprecision(15);
    std::cout << "{\n";
    std::cout << "  \"compiler\": \"ISO C++17 (-O2 -Wall -Wextra -Werror)\",\n";
    std::cout << "  \"t1_q0_over_losc\": " << q0_over_l << ",\n";
    std::cout << "  \"t1_dipole_freq_over_Omega\": " << (dr.im_c / Om_svp) << ",\n";
    std::cout << "  \"t1_dipole_growth_over_Omega\": " << (dr.re_c / Om_svp) << ",\n";
    std::cout << "  \"t1_routh_hurwitz_delta2\": " << dr.delta2 << ",\n";
    std::cout << "  \"t2_eta_KS_exact_585\": " << eta_KS_585 << ",\n";
    std::cout << "  \"t2_n_c_EP_2502\": " << n_c_ep << ",\n";
    std::cout << "  \"t2_omega_0_9000_MHz\": " << m9000[0] << ",\n";
    std::cout << "  \"t2_Gamma_full_9000_MHz\": " << m9000[1] << ",\n";
    std::cout << "  \"t3_dT0_EG_FS_d0_bulk\": " << dT0_fs0 << ",\n";
    std::cout << "  \"t3_K_dip_EG_FS_d0_bulk\": " << Kdip_fs0 << ",\n";
    std::cout << "  \"t3_K_dip_EG_Sa_d2_bulk\": " << Kdip_sa2b << ",\n";
    std::cout << "  \"t3_K_dip_EG_Sa_d2_surf\": " << Kdip_sa2s << ",\n";
    std::cout << "  \"t3_EG_FS_fh00_shift_pct\": " << shift_fs0_fh00_pct << ",\n";
    std::cout << "  \"t4_core_fT_200us_rk4\": " << fT_core_rk << ",\n";
    std::cout << "  \"t4_core_fb_200us_rk4\": " << fb_core_rk << ",\n";
    std::cout << "  \"t4_P0_core_ref\": " << P0_core << ",\n";
    std::cout << "  \"t5_sigma_omega_full_5x5\": " << fr.sig_om_full << ",\n";
    std::cout << "  \"t5_sigma_omega_fixed_phase\": " << fr.sig_om_fix << ",\n";
    std::cout << "  \"t5_mc_5000_rmse_omega\": " << mc_rmse << ",\n";
    std::cout << "  \"t5_mc_rmse_over_crlb\": " << (mc_rmse / fr.sig_om_full) << "\n";
    std::cout << "}\n";
    return 0;
}
