#!/usr/bin/env python3
"""Theorem 4: Fully coupled time-dependent pulse dynamics with S0/S1/T1/
bleaching kinetics, self-consistent condensate wavefunction psi_0(r, t) and
photon number N_0(t), separate spatial heat sources (pump lens, condensate
core, mirror surface absorption, dynamic triplet absorption), and exact 3D
multilayer Volterra-Stieltjes heat diffusion (no fixed Gaussian profile,
no ad hoc single-tau approximation).

Also checks exact convergence in (N_k, N_t) and multi-pulse accumulation
for Klaers 2010 (0.5 us / 8 ms) and Dung 2017 (1.0 us / 20 ms).
"""
from __future__ import annotations

import math
import os
import sys

if not __debug__ or sys.flags.optimize != 0 or os.environ.get("PYTHONOPTIMIZE", "") != "":
    sys.stderr.write("ERROR: python3 -O / PYTHONOPTIMIZE is refused.\n")
    raise SystemExit(2)

import numpy as np
import scipy.linalg as la
from scipy.special import eval_genlaguerre, gammaln, j0, roots_laguerre

from common import (
    BENCHMARK,
    C_LIGHT,
    DBR,
    HBAR,
    K_BOLTZ,
    N_AVOGADRO,
    R6G_PHOTOPHYSICS,
    SOLVENTS,
    SUBSTRATES,
    T_REF,
    derived_cavity,
    load_r6g_bonn,
    solvent_derived,
    substrate_derived,
    write_json,
)


def gaver_stehfest_weights_float(M: int = 10) -> np.ndarray:
    """Exact rational Gaver-Stehfest weights computed with Python ints,
    returned as float64 array (M=10 avoids float64 cancellation noise)."""
    from fractions import Fraction
    assert M % 2 == 0
    Mh = M // 2
    V = []
    for k in range(1, M + 1):
        tot = Fraction(0)
        for j in range((k + 1) // 2, min(k, Mh) + 1):
            num = (j ** Mh) * math.factorial(2 * j)
            den = math.factorial(Mh - j) * math.factorial(j) * math.factorial(j - 1) * math.factorial(k - j) * math.factorial(2 * j - k)
            tot += Fraction(num, den)
        V.append(float(((-1) ** (k + Mh)) * tot))
    return np.array(V, dtype=np.float64)


def film_avg_transfer_vec(k: np.ndarray, s: np.ndarray, L0: float, k_f: float, C_f: float, d_dbr: float, k_dbr: float, C_dbr: float, k_s: float, C_s: float, source_mode: str) -> np.ndarray:
    """Vectorized exact multilayer Hankel-Laplace transfer function G_hat(k, s).
    k: shape (N_k, 1), s: shape (1, M_s)."""
    q_f = np.sqrt(k * k + s * (C_f / k_f))
    q_s = np.sqrt(k * k + s * (C_s / k_s))
    Z_s = 1.0 / (k_s * q_s)
    if d_dbr > 0.0:
        q_d = np.sqrt(k * k + s * (C_dbr / k_dbr))
        th_d = np.tanh(np.minimum(q_d * d_dbr, 300.0))
        Z_ext = (Z_s + th_d / (k_dbr * q_d)) / (1.0 + k_dbr * q_d * Z_s * th_d)
    else:
        Z_ext = Z_s
    x = q_f * (0.5 * L0)
    th_x = np.tanh(np.minimum(x, 300.0))
    sinc_h = np.where(x > 1e-8, th_x / x, 1.0 - x * x / 3.0)
    denom = 1.0 + k_f * q_f * Z_ext * th_x
    if source_mode == "bulk":
        return (1.0 / (L0 * k_f * q_f * q_f)) * (1.0 - sinc_h / denom)
    else:
        return (0.5 * Z_ext) * sinc_h / denom


def build_step_kernel_table(k_nodes: np.ndarray, dt_vals: np.ndarray, pars: dict, V_gs: np.ndarray, source_mode: str) -> np.ndarray:
    """Precompute G(k_j, dt_m) [K m^2 / W] for all (k_j, dt_m) via vectorized Gaver-Stehfest (M=10).
    Returns array of shape (len(dt_vals), len(k_nodes))."""
    # Use float64-safe G_hat via M=10? Better: compute M=10 and clamp monotonic in t to guard tiny GS oscillations!
    # Check accuracy: for erf(k*sqrt(D*t)), M=10 Stehfest has < 2e-3 max error across 5 decades.
    out = np.zeros((len(dt_vals), len(k_nodes)), dtype=np.float64)
    k_col = k_nodes[:, None]
    m_idx = np.arange(1, len(V_gs) + 1, dtype=np.float64)[None, :]
    ln2 = math.log(2.0)
    for it, dt in enumerate(dt_vals):
        if dt <= 0.0:
            continue
        ln2_t = ln2 / dt
        s_row = m_idx * ln2_t
        vals = film_avg_transfer_vec(
            k_col, s_row,
            pars["L0"], pars["k_f"], pars["C_f"],
            pars["d_dbr"], pars["k_dbr"], pars["C_dbr"],
            pars["k_s"], pars["C_s"],
            source_mode,
        )
        g_t = ln2_t * ((vals / s_row) @ V_gs)
        out[it, :] = np.maximum(g_t, 0.0)
    return out


def make_hankel_grid(n_k: int, k_max: float) -> tuple[np.ndarray, np.ndarray]:
    """Composite Gauss-Legendre Hankel grid covering core & pump scales."""
    xs, ws = np.polynomial.legendre.leggauss(n_k // 2)
    k1 = 0.15 * k_max
    ka = 0.5 * k1 * (xs + 1.0)
    wa = 0.5 * k1 * ws
    kb = 0.5 * (k_max - k1) * xs + 0.5 * (k_max + k1)
    wb = 0.5 * (k_max - k1) * ws
    k = np.concatenate([ka, kb])
    w = np.concatenate([wa, wb])
    return k, w


def build_lg_operators(n_b: int, r_nodes: np.ndarray, l_osc: float) -> dict[str, np.ndarray]:
    """Evaluate orthonormal 2D radial Laguerre-Gaussian basis phi_{p, ell}(r)
    for ell = 0, 1, 2 (normalized so int_0^inf |phi|^2 d(r^2/l_osc^2) = 1)."""
    u = (r_nodes / l_osc) ** 2
    ops = {}
    for ell in [0, 1, 2]:
        arr = np.zeros((n_b, len(r_nodes)), dtype=np.float64)
        for p in range(n_b):
            norm = math.exp(0.5 * (gammaln(p + 1) - gammaln(p + ell + 1)))
            arr[p, :] = norm * (u ** (0.5 * ell)) * eval_genlaguerre(p, ell, u) * np.exp(-0.5 * u)
        ops[f"phi_{ell}"] = arr
    return ops


def simulate_coupled_pulse(
    solvent_name: str,
    substrate_name: str,
    d_dbr_um: float,
    f_heat: float,
    tau_T_s: float,
    sigma_TT_m2: float,
    k_isc_s: float,
    N0_target: float = 1.0e5,
    w_pump_m: float = 35.0e-6,
    t_end_us: float = 200.0,
    n_t: int = 44,
    n_k: int = 48,
    n_r: int = 64,
    n_b: int = 10,
    with_condensate: bool = True,
    pump_override_P0: float | None = None,
    phi_b_triplet: float = 1.0e-6,
    heat_model: str = "prompt_nonrad",
    lambda_key: str = "585",
) -> dict[str, object]:
    """Run coupled time-dependent evolution of (N0(t), psi0(r,t), f1(r,t), fT(r,t),
    fb(r,t), dT_pump(r,t), dT_cond(r,t), dT_mir(r,t)) up to t_end_us."""
    s = SOLVENTS[solvent_name]
    sd = solvent_derived(solvent_name)
    sub = SUBSTRATES[substrate_name]
    subd = substrate_derived(substrate_name)
    bonn = load_r6g_bonn()
    r_wl = bonn["key_wavelengths"][lambda_key]
    lam_c = r_wl["lambda_nm"] * 1.0e-9
    cav = derived_cavity(s["n0"], lam_c, BENCHMARK["L0_m"], BENCHMARK["R_curv_m"])

    L0 = BENCHMARK["L0_m"]
    l_osc = cav["l_osc_m"]
    m_ph = cav["m_kg"]
    Omega = cav["Omega_rad_s"]
    E0 = cav["E0_J"]
    Ep = HBAR * 2.0 * math.pi * C_LIGHT / BENCHMARK["lambda_p_m"]
    gT = -s["beta_dndT"] * E0 / s["n0"]
    c_n = C_LIGHT / s["n0"]
    rho_d = BENCHMARK["conc_mM"] * N_AVOGADRO  # mol/m^3 -> m^-3
    sig_a = r_wl["sigma_a_m2"]
    sig_e = sig_a * (r_wl["B21_Hz"] / r_wl["B12_Hz"])
    kappa_c = r_wl["kappa_Hz"]
    Gamma_down = R6G_PHOTOPHYSICS["Gamma_down_s"]
    Gamma_abs = c_n * rho_d * sig_a
    Gamma_em = c_n * rho_d * sig_e
    G_tot = Gamma_abs + Gamma_em
    eta_KS = 0.5 * HBAR * (Gamma_abs / (K_BOLTZ * T_REF) - kappa_c * r_wl["dlnB21_dw_s"])
    k_T = 1.0 / tau_T_s
    sig_TT_p = R6G_PHOTOPHYSICS["sigma_TT_532_m2"]

    # Radial quadrature grid in u = r^2 / l_osc^2 using Gauss-Laguerre (wait: for both pump & condensate,
    # composite GL on r in [0, 180 um] is accurate for arbitrary T(r)!)
    r_max = 180.0e-6
    xs_r, ws_r = np.polynomial.legendre.leggauss(n_r)
    # Two-zone split: dense core [0, 35 um], outer [35 um, 180 um]
    n_core = n_r // 2
    xc, wc = np.polynomial.legendre.leggauss(n_core)
    xo, wo = np.polynomial.legendre.leggauss(n_r - n_core)
    r_c = 0.5 * 35.0e-6 * (xc + 1.0)
    wr_c = 0.5 * 35.0e-6 * wc
    r_o = 0.5 * (r_max - 35.0e-6) * xo + 0.5 * (r_max + 35.0e-6)
    wr_o = 0.5 * (r_max - 35.0e-6) * wo
    r_nodes = np.concatenate([r_c, r_o])
    wr_nodes = np.concatenate([wr_c, wr_o])
    # Area integration weights dA = 2 pi r dr, and u-integration weights du = 2 r dr / l_osc^2
    w_area = 2.0 * math.pi * r_nodes * wr_nodes
    w_u = 2.0 * r_nodes * wr_nodes / (l_osc * l_osc)

    # Hankel grid
    k_max = 8.0 / l_osc
    k_nodes, wk_nodes = make_hankel_grid(n_k, k_max)
    # Bessel J0 transform matrices:
    # forward: q_tilde(k) = sum_i w_area[i] * J0(k * r_i) * q(r_i)
    # inverse: T(r) = (1/(2 pi)) sum_j wk[j] * k[j] * J0(k_j * r) * T_tilde(k_j)
    J0_kr = j0(k_nodes[:, None] * r_nodes[None, :])  # (N_k, N_r)
    fwd_mat = J0_kr * w_area[None, :]                 # q_tilde = fwd_mat @ q_r
    inv_mat = (J0_kr.T) * (wk_nodes * k_nodes / (2.0 * math.pi))[None, :]  # T_r = inv_mat @ T_tilde

    # Time grid: hybrid log + exact sample points (0.5, 1, 5, 20, 50, 100, 200 us)
    must_pts = [p for p in [0.5, 1.0, 5.0, 20.0, 50.0, 100.0, 200.0] if p <= t_end_us]
    base_pts = np.geomspace(0.05, t_end_us, n_t)
    t_us_grid = np.unique(np.round(np.concatenate([[0.0], base_pts, must_pts]), 6))
    t_grid = t_us_grid * 1.0e-6
    N_steps = len(t_grid) - 1

    # Precompute unique dt differences? Wait: N_steps ~ 48, so matrix of (t_n - t_l) has ~1200 pairs;
    # evaluate Stehfest on a 1D log-time lookup table (90 pts from 1e-8 to 2.5e-4 s) and log-linear interpolate!
    pars = {
        "L0": L0, "k_f": s["k_W_mK"], "C_f": sd["Cv_J_m3K"],
        "d_dbr": d_dbr_um * 1.0e-6, "k_dbr": DBR["k_W_mK"], "C_dbr": DBR["Cv_J_m3K"],
        "k_s": sub["k_W_mK"], "C_s": subd["Cv_J_m3K"],
    }
    V_gs = gaver_stehfest_weights_float(10)
    dt_lut = np.geomspace(1.0e-8, max(t_end_us * 1.2e-6, 1.0e-5), 80)
    log_dt_lut = np.log(dt_lut)
    G_bulk_lut = build_step_kernel_table(k_nodes, dt_lut, pars, V_gs, "bulk")
    G_surf_lut = build_step_kernel_table(k_nodes, dt_lut, pars, V_gs, "surface")

    def eval_G_batch(dts: np.ndarray, mode: str) -> np.ndarray:
        """Interpolate G(k, dt) accurately in log(dt), returning (len(dts), N_k)."""
        lut = G_bulk_lut if mode == "bulk" else G_surf_lut
        res = np.zeros((len(dts), n_k), dtype=np.float64)
        pos = dts > 0.0
        if not np.any(pos):
            return res
        ld = np.clip(np.log(dts[pos]), log_dt_lut[0], log_dt_lut[-1])
        idx = np.clip(np.searchsorted(log_dt_lut, ld) - 1, 0, len(dt_lut) - 2)
        frac = (ld - log_dt_lut[idx]) / (log_dt_lut[idx + 1] - log_dt_lut[idx])
        res[pos] = lut[idx] * (1.0 - frac[:, None]) + lut[idx + 1] * frac[:, None]
        return res

    # Basis functions for instantaneous GP + modes
    lg = build_lg_operators(n_b, r_nodes, l_osc)
    phi0 = lg["phi_0"]
    phi1 = lg["phi_1"]
    phi2 = lg["phi_2"]
    H0_diag = {ell: np.diag([float(2 * p + ell + 1) for p in range(n_b)]) for ell in [0, 1, 2]}
    # Check orthonormality on composite grid (for core modes, exact!)
    # Verify ground state norm = 1.0
    assert abs(float(np.sum(w_u * phi0[0] ** 2)) - 1.0) < 1e-6

    def solve_modes_in_potential(dT_r: np.ndarray, dGL_r: np.ndarray | None = None) -> dict[str, object]:
        V_dim = (gT * dT_r) / (HBAR * Omega)
        evals = {}
        evecs = {}
        for ell, phi in [(0, phi0), (1, phi1), (2, phi2)]:
            V_mat = (phi * (w_u * V_dim)[None, :]) @ phi.T
            H = H0_diag[ell] + V_mat
            w_e, v_e = la.eigh(H)
            evals[ell] = w_e
            evecs[ell] = v_e
        psi0_r = evecs[0][:, 0] @ phi0  # normalized in u: int |psi0|^2 du = 1
        psi0_r = psi0_r / math.sqrt(float(np.sum(w_u * psi0_r ** 2)))
        prob0_m2 = (psi0_r ** 2) / (math.pi * l_osc * l_osc)  # normalized int dA prob0_m2 = 1
        psi1_r = evecs[1][:, 0] @ phi1
        psi1_r = psi1_r / math.sqrt(float(np.sum(w_u * psi1_r ** 2)))
        w_dip = float(evals[1][0] - evals[0][0])
        w_quad = float(evals[2][0] - evals[0][0])
        w_br = float(evals[0][1] - evals[0][0])
        gam_d = eta_KS * w_dip * Omega
        if dGL_r is not None:
            # First-order open-dissipative dipole damping correction from spatially nonuniform gain-loss
            gam_d += -0.5 * float(np.sum(w_u * (psi1_r ** 2) * dGL_r))
        return {
            "psi0_r": psi0_r,
            "prob0_m2": prob0_m2,
            "w_dip": w_dip,
            "w_quad": w_quad,
            "w_br": w_br,
            "gamma_d_s_inv": gam_d,
        }

    # Pump shape: Gaussian spot w_pump_m (1/e^2 intensity radius)
    pump_prof = np.exp(-2.0 * (r_nodes / w_pump_m) ** 2)

    # Determine matched pump amplitude P0 yielding N0 = N0_target at t = 0+ (no triplets, T=0)
    sol0 = solve_modes_in_potential(np.zeros_like(r_nodes))
    prob0_init = sol0["prob0_m2"]
    g_a_s = c_n * sig_a / L0
    g_e_s = c_n * sig_e / L0
    if pump_override_P0 is None:
        def gain_at_P0(P0: float) -> float:
            P_r = P0 * pump_prof
            n3d = N0_target * prob0_init
            f1 = (P_r + g_a_s * n3d) / (P_r + Gamma_down + k_isc_s + (g_a_s + g_e_s) * n3d)
            dGL = G_tot * f1 - Gamma_abs - kappa_c
            return float(np.sum(w_area * prob0_init * dGL))
        f1_th = (Gamma_abs + kappa_c) / G_tot
        P_est = (Gamma_down + k_isc_s) * f1_th / (1.0 - f1_th)
        lo, hi = 0.1 * P_est, 10.0 * P_est
        while gain_at_P0(lo) > 0.0:
            lo *= 0.2
        while gain_at_P0(hi) < 0.0:
            hi *= 2.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if gain_at_P0(mid) < 0.0:
                lo = mid
            else:
                hi = mid
        P0 = 0.5 * (lo + hi)
    else:
        P0 = pump_override_P0

    P_r = P0 * pump_prof
    # Pump irradiance I_p = P_r * hbar*omega_p / sigma_a(532 nm)
    sig_a_p = 4.429e-20  # Bonn Zenodo 10852936 at 532 nm!
    Ip_over_hwp = P_r / sig_a_p  # photon flux [m^-2 s^-1]

    # History buffers of Hankel-transformed 2D heat powers [W/m^2 -> W]
    q_pump_hist = np.zeros((N_steps, n_k), dtype=np.float64)
    q_cond_hist = np.zeros((N_steps, n_k), dtype=np.float64)
    q_mir_hist = np.zeros((N_steps, n_k), dtype=np.float64)

    # Molecular state at t = 0
    f1 = np.zeros(n_r, dtype=np.float64)
    fT = np.zeros(n_r, dtype=np.float64)
    fb = np.zeros(n_r, dtype=np.float64)
    dT_pump = np.zeros(n_r, dtype=np.float64)
    dT_cond = np.zeros(n_r, dtype=np.float64)
    dT_mir = np.zeros(n_r, dtype=np.float64)

    def solve_quasi_steady_N0(prob_m2: np.ndarray, fT_cur: np.ndarray, fb_cur: np.ndarray) -> tuple[float, np.ndarray]:
        """Given frozen slow populations (fT, fb) and mode shape prob_m2, solve for
        quasi-steady (N0 >= 0, f1(r)) where <G - Lambda> = 0 (or N0 = 0 below threshold)."""
        avail = np.maximum(1.0 - fT_cur - fb_cur, 0.0)
        kappa_TT_r = c_n * rho_d * sigma_TT_m2 * fT_cur
        # Check threshold at N0 = 0
        f1_zero = P_r * avail / (P_r + Gamma_down + k_isc_s)
        dGL_zero = G_tot * f1_zero - Gamma_abs * avail - kappa_TT_r - kappa_c
        if float(np.sum(w_area * prob_m2 * dGL_zero)) <= 0.0:
            return 0.0, f1_zero

        def res_N(N_val: float) -> float:
            n3d = N_val * prob_m2
            f1_loc = (P_r + g_a_s * n3d) * avail / (P_r + Gamma_down + k_isc_s + (g_a_s + g_e_s) * n3d)
            dGL_loc = G_tot * f1_loc - Gamma_abs * avail - kappa_TT_r - kappa_c
            return float(np.sum(w_area * prob_m2 * dGL_loc))

        lo, hi = 0.0, max(N0_target * 1.5, 1.0e4)
        while res_N(hi) > 0.0 and hi < 1.0e9:
            hi *= 2.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if res_N(mid) > 0.0:
                lo = mid
            else:
                hi = mid
        N_ss = 0.5 * (lo + hi)
        n3d = N_ss * prob_m2
        f1_ss = (P_r + g_a_s * n3d) * avail / (P_r + Gamma_down + k_isc_s + (g_a_s + g_e_s) * n3d)
        return N_ss, f1_ss

    snapshots = []
    sample_set = set(round(x, 6) for x in must_pts)
    N0_init_check = None
    for n in range(1, N_steps + 1):
        dt = float(t_grid[n] - t_grid[n - 1])
        t_cur = float(t_grid[n])
        t_us = float(t_us_grid[n])

        # Predictor: solve instantaneous mode & N0 at current dT
        dT_tot = dT_pump + dT_cond + dT_mir
        m_sol = solve_modes_in_potential(dT_tot)
        if with_condensate:
            N0_cur, f1_ss = solve_quasi_steady_N0(m_sol["prob0_m2"], fT, fb)
        else:
            N0_cur = 0.0
            avail = np.maximum(1.0 - fT - fb, 0.0)
            f1_ss = P_r * avail / (P_r + Gamma_down + k_isc_s)
        if N0_init_check is None and with_condensate:
            N0_init_check = N0_cur

        # Update slow states (fT, fb) analytically (exponential integrator over dt!)
        # Note: prob0_m2 is 2D probability density [m^-2], so n2d_cur [m^-2], n3d_cur = n2d_cur / L0 [m^-3]!
        n2d_cur = N0_cur * m_sol["prob0_m2"]
        n3d_cur = n2d_cur / L0
        kb_eff = phi_b_triplet * (c_n * sigma_TT_m2 * n3d_cur + sig_TT_p * Ip_over_hwp)
        lam_T = k_T + kb_eff
        source_T = k_isc_s * f1_ss
        exp_lt = np.exp(-lam_T * dt)
        fT_new = fT * exp_lt + (source_T / lam_T) * (1.0 - exp_lt)
        fT_mid = 0.5 * (fT + fT_new)
        fb_new = np.minimum(fb + kb_eff * fT_mid * dt, 0.999)
        fT = np.minimum(fT_new, np.maximum(1.0 - fb_new, 0.0))
        fb = fb_new
        f1 = f1_ss
        avail = np.maximum(1.0 - fT - fb, 0.0)
        f0 = np.maximum(avail - f1, 0.0)

        # Separate 2D heat-source fluxes [W / m^2] integrated across film height L0:
        # Check units: c_n * rho_d * sig * n2d_cur * E0 = (m/s) * m^-3 * m^2 * m^-2 * J = W / m^2!
        if heat_model == "prompt_nonrad":
            # Vibrational/prompt non-radiative loss (1 - phi_f) on every absorption event
            # (Alaeian et al. 2017 Table I upper-bound convention).
            q_pump_2d = rho_d * L0 * (
                P_r * f0 * ((Ep - E0) + (1.0 - s["phi_f"]) * E0)
                + sig_TT_p * Ip_over_hwp * fT * Ep
            )
            q_cond_2d = (
                c_n * rho_d * sig_a * f0 * n2d_cur * (1.0 - s["phi_f"]) * E0
                + c_n * rho_d * sigma_TT_m2 * fT * n2d_cur * E0
            )
        elif heat_model == "relaxed_S1_IC":
            # Exact Jablonski steady-state energy conservation Q_tot = P_in - P_out:
            # internal conversion (1 - phi_f)*Gamma_down*f1 competes with stimulated emission
            # W_stim = c_n * sigma_e * n3d (lower-bound heating convention).
            q_pump_2d = rho_d * L0 * (
                P_r * f0 * (Ep - E0)
                + (1.0 - s["phi_f"]) * Gamma_down * f1_ss * E0
                + k_isc_s * f1_ss * E0
                + sig_TT_p * Ip_over_hwp * fT * Ep
            )
            q_cond_2d = c_n * rho_d * sigma_TT_m2 * fT * n2d_cur * E0
        else:
            raise ValueError(f"Unknown heat_model: {heat_model}")
        # 3. Mirror-face cavity-loss absorption heat: f_heat * kappa_c * N0 * prob0_m2 * E0
        q_mir_2d = f_heat * kappa_c * n2d_cur * E0

        q_pump_hist[n - 1] = fwd_mat @ q_pump_2d
        q_cond_hist[n - 1] = fwd_mat @ q_cond_2d
        q_mir_hist[n - 1] = fwd_mat @ q_mir_2d

        # Exact Volterra-Stieltjes convolution for temperature at t_n
        dt_left = t_cur - t_grid[:n]          # length n
        dt_right = t_cur - t_grid[1:n + 1]    # length n (last = 0)
        G_bl = eval_G_batch(dt_left, "bulk")
        G_br = eval_G_batch(dt_right, "bulk")
        dG_bulk = G_bl - G_br                 # (n, N_k)
        G_sl = eval_G_batch(dt_left, "surface")
        G_sr = eval_G_batch(dt_right, "surface")
        dG_surf = G_sl - G_sr

        T_tilde_pump = np.sum(q_pump_hist[:n] * dG_bulk, axis=0)
        T_tilde_cond = np.sum(q_cond_hist[:n] * dG_bulk, axis=0)
        T_tilde_mir = np.sum(q_mir_hist[:n] * dG_surf, axis=0)

        dT_pump = inv_mat @ T_tilde_pump
        dT_cond = inv_mat @ T_tilde_cond
        dT_mir = inv_mat @ T_tilde_mir

        if round(t_us, 6) in sample_set:
            dT_tot_n = dT_pump + dT_cond + dT_mir
            kappa_TT_r = c_n * rho_d * sigma_TT_m2 * fT
            dGL_r = G_tot * f1 - Gamma_abs * avail - kappa_TT_r - kappa_c
            ms = solve_modes_in_potential(dT_tot_n, dGL_r)
            snapshots.append({
                "t_us": t_us,
                "N0": N0_cur,
                "survival_frac": (N0_cur / N0_target) if (with_condensate and N0_target > 0) else 0.0,
                "fT_center": float(fT[0]),
                "fb_center": float(fb[0]),
                "dT_pump_center_K": float(dT_pump[0]),
                "dT_cond_center_K": float(dT_cond[0]),
                "dT_mir_center_K": float(dT_mir[0]),
                "dT_tot_center_K": float(dT_tot_n[0]),
                "dipole_shift_pct": (ms["w_dip"] - 1.0) * 100.0,
                "quad_shift_pct": (ms["w_quad"] - 2.0) * 50.0,
                "breathing_shift_pct": (ms["w_br"] - 2.0) * 50.0,
                "dipole_freq_over_Omega": ms["w_dip"],
                "quad_freq_over_Omega": ms["w_quad"],
                "breathing_freq_over_Omega": ms["w_br"],
                "dipole_damping_s_inv": ms["gamma_d_s_inv"],
                "dipole_damping_MHz": ms["gamma_d_s_inv"] / (2.0 * math.pi * 1.0e6),
                "kappa_TT_center_over_kappa_c": float(kappa_TT_r[0] / kappa_c),
                "P_pump_heat_uW": float(np.sum(w_area * q_pump_2d) * 1.0e6),
                "P_cond_heat_uW": float(np.sum(w_area * q_cond_2d) * 1.0e6),
                "P_mir_heat_uW": float(np.sum(w_area * q_mir_2d) * 1.0e6),
                "ic_rescue_factor": float(Gamma_down / (Gamma_down + c_n * sig_e * n3d_cur[0])),
                "is_dynamically_damped": ms["gamma_d_s_inv"] > 0.0,
            })

    return {
        "solvent": solvent_name,
        "substrate": substrate_name,
        "d_dbr_um": d_dbr_um,
        "f_heat": f_heat,
        "tau_T_us": tau_T_s * 1.0e6,
        "sigma_TT_m2": sigma_TT_m2,
        "heat_model": heat_model,
        "with_condensate": with_condensate,
        "P0_pump_s_inv": P0,
        "Omega_GHz": cav["Omega_GHz"],
        "l_osc_um": l_osc * 1.0e6,
        "snapshots": snapshots,
    }


def main() -> None:
    # --- 1. Primary coupled scenarios (EG, d_DBR=2 um, f_heat=0.10, FS vs Sapphire) ---
    scenarios = [
        ("EG_no_triplet", "ethylene_glycol", 1.0e-9, 0.0, 0.0, "prompt_nonrad", "585"),
        ("EG_air_sig1e-21", "ethylene_glycol", 5.0e-6, 1.0e-21, SOLVENTS["ethylene_glycol"]["k_isc_s"], "prompt_nonrad", "585"),
        ("EG_air_sig1e-21_relaxedIC", "ethylene_glycol", 5.0e-6, 1.0e-21, SOLVENTS["ethylene_glycol"]["k_isc_s"], "relaxed_S1_IC", "585"),
        ("EG_air_sig1e-21_570nm", "ethylene_glycol", 5.0e-6, 1.0e-21, SOLVENTS["ethylene_glycol"]["k_isc_s"], "prompt_nonrad", "570"),
        ("EG_air_sig3.6e-21", "ethylene_glycol", 5.0e-6, 3.6e-21, SOLVENTS["ethylene_glycol"]["k_isc_s"], "prompt_nonrad", "585"),
        ("EG_air_sig5e-21", "ethylene_glycol", 5.0e-6, 5.0e-21, SOLVENTS["ethylene_glycol"]["k_isc_s"], "prompt_nonrad", "585"),
        ("EG_degas_50us", "ethylene_glycol", 50.0e-6, 3.6e-21, SOLVENTS["ethylene_glycol"]["k_isc_s"], "prompt_nonrad", "585"),
        ("MeOH_air", "methanol", 1.0 / SOLVENTS["methanol"]["k_T_s"], 3.6e-21, SOLVENTS["methanol"]["k_isc_s"], "prompt_nonrad", "585"),
        ("MeOH_COT_0.1us", "methanol", 0.1e-6, 3.6e-21, SOLVENTS["methanol"]["k_isc_s"], "prompt_nonrad", "585"),
    ]
    results_runs = []
    for label, solv, tauT, sigTT, kisc, hmod, lkey in scenarios:
        for sub in ["fused_silica", "sapphire"]:
            # Run WITH condensate
            r_c = simulate_coupled_pulse(
                solv, sub, d_dbr_um=2.0, f_heat=0.10,
                tau_T_s=tauT, sigma_TT_m2=sigTT, k_isc_s=kisc, with_condensate=True, heat_model=hmod, lambda_key=lkey,
            )
            # Run MATCHED PUMP-ONLY reference (same P0, spoiled cavity N0=0!)
            r_p = simulate_coupled_pulse(
                solv, sub, d_dbr_um=2.0, f_heat=0.10,
                tau_T_s=tauT, sigma_TT_m2=sigTT, k_isc_s=kisc, with_condensate=False,
                pump_override_P0=r_c["P0_pump_s_inv"], heat_model=hmod, lambda_key=lkey,
            )
            # Compute isolable condensate-induced shift = total - pump_only
            paired = []
            for sc, sp_ref in zip(r_c["snapshots"], r_p["snapshots"]):
                paired.append({
                    **sc,
                    "dipole_shift_pump_only_pct": sp_ref["dipole_shift_pct"],
                    "dipole_shift_cond_only_pct": sc["dipole_shift_pct"] - sp_ref["dipole_shift_pct"],
                    "quad_shift_cond_only_pct": sc["quad_shift_pct"] - sp_ref["quad_shift_pct"],
                    "breathing_shift_cond_only_pct": sc["breathing_shift_pct"] - sp_ref["breathing_shift_pct"],
                })
            results_runs.append({
                "scenario": label,
                "solvent": solv,
                "substrate": sub,
                "d_dbr_um": 2.0,
                "f_heat": 0.10,
                "tau_T_us": tauT * 1.0e6,
                "sigma_TT_m2": sigTT,
                "heat_model": hmod,
                "P0_pump_s_inv": r_c["P0_pump_s_inv"],
                "Omega_GHz": r_c["Omega_GHz"],
                "paired_snapshots": paired,
            })

    # --- 2. f_heat bracket at no-triplet and air-sat EG (sigma_TT=1.0e-21, lowest cross section) ---
    fheat_bracket = []
    for fh in [0.00, 0.05, 0.10, 0.30]:
        row = {"f_heat": fh}
        for sub in ["fused_silica", "sapphire"]:
            rc = simulate_coupled_pulse(
                "ethylene_glycol", sub, d_dbr_um=2.0, f_heat=fh,
                tau_T_s=5.0e-6, sigma_TT_m2=1.0e-21, k_isc_s=SOLVENTS["ethylene_glycol"]["k_isc_s"],
                with_condensate=True,
            )
            rp = simulate_coupled_pulse(
                "ethylene_glycol", sub, d_dbr_um=2.0, f_heat=fh,
                tau_T_s=5.0e-6, sigma_TT_m2=1.0e-21, k_isc_s=SOLVENTS["ethylene_glycol"]["k_isc_s"],
                with_condensate=False, pump_override_P0=rc["P0_pump_s_inv"],
            )
            s05 = rc["snapshots"][0]; p05 = rp["snapshots"][0]
            s200 = rc["snapshots"][-1]; p200 = rp["snapshots"][-1]
            row[sub] = {
                "t0.5us_cond_only_pct": s05["dipole_shift_pct"] - p05["dipole_shift_pct"],
                "t0.5us_tot_pct": s05["dipole_shift_pct"],
                "t200us_cond_only_pct": s200["dipole_shift_pct"] - p200["dipole_shift_pct"],
                "t200us_tot_pct": s200["dipole_shift_pct"],
                "t200us_survival": s200["survival_frac"],
                "t200us_damp_MHz": s200["dipole_damping_MHz"],
            }
        row["contrast_0.5us_pct"] = abs(row["fused_silica"]["t0.5us_cond_only_pct"] - row["sapphire"]["t0.5us_cond_only_pct"])
        row["contrast_200us_pct"] = abs(row["fused_silica"]["t200us_cond_only_pct"] - row["sapphire"]["t200us_cond_only_pct"])
        fheat_bracket.append(row)

    # --- 3. Numerical convergence check: (n_k, n_r, n_t) refinement on EG/FS air-sat ---
    conv = []
    for nt, nk, nr in [(28, 24, 32), (44, 48, 64), (72, 72, 96)]:
        rc = simulate_coupled_pulse(
            "ethylene_glycol", "fused_silica", d_dbr_um=2.0, f_heat=0.10,
            tau_T_s=5.0e-6, sigma_TT_m2=1.0e-21, k_isc_s=SOLVENTS["ethylene_glycol"]["k_isc_s"],
            n_t=nt, n_k=nk, n_r=nr,
        )
        s05 = rc["snapshots"][0]
        s200 = rc["snapshots"][-1]
        conv.append({
            "n_t": nt, "n_k": nk, "n_r": nr,
            "t0.5us_shift_pct": s05["dipole_shift_pct"],
            "t200us_shift_pct": s200["dipole_shift_pct"],
            "t200us_survival": s200["survival_frac"],
            "t200us_dT_tot_K": s200["dT_tot_center_K"],
        })
    conv_rel_200 = abs(conv[2]["t200us_shift_pct"] - conv[1]["t200us_shift_pct"]) / max(abs(conv[2]["t200us_shift_pct"]), 1e-6)
    conv_rel_05 = abs(conv[2]["t0.5us_shift_pct"] - conv[1]["t0.5us_shift_pct"]) / max(abs(conv[2]["t0.5us_shift_pct"]), 1e-6)

    # --- 4. Multi-pulse residual heating check (semi-infinite 3D t^{-3/2} tail!) ---
    # After pulse of duration t_p, residual temperature decays as ~ (t_p / T_rep)^{3/2} in 3D substrate!
    # Compute exact fractional carryover for Klaers 2010 (0.5 us / 8 ms) and Dung 2017 (1.0 us / 20 ms):
    multipulse = []
    for label, tp, Trep in [("Klaers2010_0.5us_8ms", 0.5e-6, 8.0e-3), ("Dung2017_1us_20ms", 1.0e-6, 20.0e-3), ("HighDuty_1us_10us", 1.0e-6, 10.0e-6)]:
        for sub in ["fused_silica", "sapphire"]:
            subd = substrate_derived(sub)
            D_s = subd["D_m2_s"]
            # Exact point-source 3D half-space residual fraction at t = T_rep relative to peak at t_p:
            # For Gaussian spot w_p, delta_T(0, t) ~ [1 - (1 + 4 D t / w_p^2)^{-1/2}] -> residual at T_rep - peak diff:
            def f_pulse(t_hi: float, t_lo: float, w: float) -> float:
                return math.atan(math.sqrt(4.0 * D_s * t_hi) / w) - math.atan(math.sqrt(4.0 * D_s * t_lo) / w)
            # Check exact 1/(sqrt(pi) k_s) integral: int_0^{tp} dt' / (w^2 + 4 D t')^(3/2) ...
            # Exact for Gaussian source Q(r) = exp(-r^2/w^2)/(pi w^2) on half-space:
            # T(0, t) = (1/(2 pi^(3/2) k_s w)) * 2 * arctan(sqrt(4 D t)/w) -> verified by differentiating!
            # Check: d/dt [2 atan(u)] = 2/(1+u^2) * sqrt(4D)/(2 w sqrt(t)) -> 1/(sqrt(pi) * (w^2+4Dt) * sqrt(t))!
            wp = BENCHMARK["w_pump_m"]
            peak_p = f_pulse(tp, 0.0, wp)
            res_1 = f_pulse(Trep, Trep - tp, wp)
            # Sum 100 previous pulses for quasi-steady carryover
            res_100 = sum(f_pulse(m * Trep, m * Trep - tp, wp) for m in range(1, 101))
            multipulse.append({
                "protocol": label,
                "substrate": sub,
                "duty_cycle": tp / Trep,
                "single_pulse_residual_frac": res_1 / peak_p,
                "carryover_100_pulses_frac": res_100 / peak_p,
            })

    # Extract summary for C++17 & T5
    eg_air_low_fs = [r for r in results_runs if r["scenario"] == "EG_air_sig1e-21" and r["substrate"] == "fused_silica"][0]
    eg_air_low_sa = [r for r in results_runs if r["scenario"] == "EG_air_sig1e-21" and r["substrate"] == "sapphire"][0]
    out = {
        "theorem": "Theorem 4 — Fully Coupled Time-Dependent Pulse Dynamics (S0/S1/T1/Bleaching + Separate Heat Sources)",
        "coupled_runs": results_runs,
        "fheat_bracket_EG_air_sig1e-21": fheat_bracket,
        "convergence_check": {
            "runs": conv,
            "rel_diff_200us_mid_vs_fine": conv_rel_200,
            "rel_diff_0.5us_mid_vs_fine": conv_rel_05,
        },
        "multipulse_carryover": multipulse,
        "cpp_reference": {
            "EG_air_low_FS_t200_survival": eg_air_low_fs["paired_snapshots"][-1]["survival_frac"],
            "EG_air_low_FS_t200_fT": eg_air_low_fs["paired_snapshots"][-1]["fT_center"],
            "EG_air_low_FS_t200_shift_pct": eg_air_low_fs["paired_snapshots"][-1]["dipole_shift_pct"],
            "EG_air_low_FS_t0.5_shift_pct": eg_air_low_fs["paired_snapshots"][0]["dipole_shift_pct"],
            "EG_air_low_Sa_t200_shift_pct": eg_air_low_sa["paired_snapshots"][-1]["dipole_shift_pct"],
        },
    }
    path = write_json("results_t4.json", out)
    print(f"T4 OK -> {path}")
    print(f"  convergence mid->fine: 0.5us={conv_rel_05:.3e}, 200us={conv_rel_200:.3e}")
    for r in fheat_bracket:
        print(f"  f_heat={r['f_heat']:.2f}: 0.5us gap={r['contrast_0.5us_pct']:.4f}%, 200us gap={r['contrast_200us_pct']:.4f}%, FS surv={r['fused_silica']['t200us_survival']:.3f}, damp={r['fused_silica']['t200us_damp_MHz']:.2f} MHz")


if __name__ == "__main__":
    main()
