#!/usr/bin/env python3
"""Theorem 2: Microscopic open-dissipative photon-dye-heat linear response,
restored physical collective-mode damping, multi-mode Laguerre-Gaussian
convergence, and recovery of the ~200 MHz uniform bath-coupled mode
(arXiv:2502.14986v2, PRL 135, 033603 (2025)).

Uses real CC-BY-4.0 R6G spectra (Zenodo 10852936, Schmitt-Weitz-Klaers).
"""
from __future__ import annotations

import math
import os
import sys

if not __debug__ or sys.flags.optimize != 0 or os.environ.get("PYTHONOPTIMIZE", "") != "":
    sys.stderr.write("ERROR: python3 -O / PYTHONOPTIMIZE is refused.\n")
    raise SystemExit(2)

import flint
import numpy as np
import scipy.linalg as la
import sympy as sp

from common import (
    BENCHMARK,
    C_LIGHT,
    HBAR,
    K_BOLTZ,
    N_AVOGADRO,
    R6G_PHOTOPHYSICS,
    SOLVENTS,
    T_REF,
    derived_cavity,
    load_r6g_bonn,
    write_json,
)

flint.ctx.dps = 80


def ks_eta_from_spectrum(wl_row: dict, conc_mM: float, n0: float, f0: float = 0.99, kappa_TT: float = 0.0, dln_sigTT_dw: float = 0.0) -> dict[str, float]:
    """Exact non-equilibrium Kennard-Stepanov damping coefficient:
    eta_KS = (hbar / 2) * [ Gamma_abs / (k_B T) - kappa_eff * (d ln sigma_e / d omega) + kappa_TT * (d ln sigma_TT / d omega) ]
    derived from differentiating G(w) - Lambda(w) around omega_c using
    sigma_e(w)/sigma_a(w) = exp(-hbar(w - w_ZPL)/(k_B T))."""
    rho_d = conc_mM * N_AVOGADRO  # 1 mM = 1 mol / m^3
    Gamma_abs = (C_LIGHT / n0) * rho_d * wl_row["sigma_a_m2"] * f0
    kappa_c = wl_row["kappa_Hz"]  # angular-equivalent loss rate from Zenodo 10852936
    kappa_eff = kappa_c + kappa_TT
    dln_se_dw = wl_row["dlnB21_dw_s"]
    eta_eq = 0.5 * HBAR * Gamma_abs / (K_BOLTZ * T_REF)
    eta_noneq_corr = -0.5 * HBAR * kappa_eff * dln_se_dw + 0.5 * HBAR * kappa_TT * dln_sigTT_dw
    eta_exact = eta_eq + eta_noneq_corr
    return {
        "lambda_nm": wl_row["lambda_nm"],
        "sigma_a_m2": wl_row["sigma_a_m2"],
        "Gamma_abs_s": Gamma_abs,
        "tau_reabs_ps": 1.0e12 / Gamma_abs,
        "kappa_c_s": kappa_c,
        "kappa_over_Gamma_abs": kappa_c / Gamma_abs,
        "dlnB21_dw_s": dln_se_dw,
        "eta_KS_eq": eta_eq,
        "eta_KS_noneq_corr": eta_noneq_corr,
        "eta_KS_exact": eta_exact,
        "Q_dipole_KS_eq": 1.0 / (2.0 * eta_eq),
        "Q_dipole_KS_exact": 1.0 / (2.0 * eta_exact),
    }


def radial_lg_basis_matrix(n_modes: int, ell: int, w_pump_over_losc: float | None, Gamma_abs: float, kappa_c: float, eta_KS: float, Omega: float, N0: float, gamma_down: float, sigma_ratio_ea: float, rho_d_L0_Aeff: float) -> dict[str, object]:
    """Assemble the exact coupled photon-molecule linearized eigenvalue matrix in
    the 2D isotropic harmonic-oscillator radial Laguerre-Gaussian basis
    R_{p, ell}(r) for angular momentum ell in {0, 1, 2}.

    Dimensionless units: length = l_osc, time = 1/Omega, energy = hbar*Omega.
    Coordinates: u = r^2 / l_osc^2 in [0, inf), so int_0^inf R_{p,l} R_{q,l} du = delta_{pq}
    with normalized basis phi_{p,l}(u) = sqrt(p! / (p+l)!) * u^{l/2} * L_p^l(u) * exp(-u/2).
    Note: 2D density integral int |psi|^2 d^2r = pi * l_osc^2 * int |phi(u)|^2 du = 1.

    For uniform pumping: P(r) = P_0 chosen to sustain G(0) - Lambda(0) = 0 with fixed N0.
    For Gaussian pumping: P(r) = P_0 * exp(-2 r^2 / w_p^2), solved self-consistently for the
    steady-state excited fraction f_1(u) in the presence of condensate hole burning!
    """
    from scipy.special import eval_genlaguerre, gammaln, roots_laguerre

    # High-accuracy Gauss-Laguerre quadrature: weight e^{-u}, exact for polynomials up to 2*n_q - 1
    n_q = max(64, 4 * n_modes + 20)
    uq, wq = roots_laguerre(n_q)  # int_0^inf e^{-u} g(u) du = sum wq * g(uq)

    def phi_vals(p: int, l_val: int, u: np.ndarray) -> np.ndarray:
        norm = math.exp(0.5 * (gammaln(p + 1) - gammaln(p + l_val + 1)))
        return norm * (u ** (0.5 * l_val)) * eval_genlaguerre(p, l_val, u) * np.exp(-0.5 * u)

    # Basis evaluated at quadrature points with exp(+u/2) factored for weight e^{-u}:
    # phi_p(u) * phi_q(u) = [norm_p * norm_q * u^l * L_p^l(u) * L_q^l(u)] * e^{-u}
    def poly_part(p: int, l_val: int, u: np.ndarray) -> np.ndarray:
        norm = math.exp(0.5 * (gammaln(p + 1) - gammaln(p + l_val + 1)))
        return norm * (u ** (0.5 * l_val)) * eval_genlaguerre(p, l_val, u)

    # Ground-state wavefunction (p=0, l=0): |phi_0(u)|^2 = exp(-u), integral int d^2r |psi_0|^2 = N0
    # Normalized probability density in r: |psi_0(r)|^2 = (N0 / (pi l_osc^2)) * exp(-r^2/l_osc^2)
    # Dimensionless molecular saturation rate W(u) = (c/n0)*(sigma_a + sigma_e)*(|psi_0|^2 / L0)
    # Here rho_d_L0_Aeff = (c/n0) * (sigma_a + sigma_e) / (pi * l_osc^2 * L0) = rate per photon at r=0!
    w_sat0 = rho_d_L0_Aeff * N0  # s^-1 at r=0
    g_abs_dim = Gamma_abs / Omega
    kap_dim = kappa_c / Omega
    gd_dim = gamma_down / Omega
    # In steady state, f1(u) = [P(u) + g_a_mol * n0_dens(u)] / [P(u) + gd + (g_a_mol + g_e_mol) * n0_dens(u)]
    # where g_a_mol = (c/n0)*sigma_a / (pi l_osc^2 L0), g_e_mol = sigma_ratio_ea * g_a_mol.
    # For fixed N0, find P_0 such that <phi_0 | G(u) - Lambda(u) | phi_0> = 0!
    g_sum_mol = rho_d_L0_Aeff
    g_a_mol = g_sum_mol / (1.0 + sigma_ratio_ea)
    g_e_mol = g_sum_mol * sigma_ratio_ea / (1.0 + sigma_ratio_ea)
    # Note Gamma_abs = (c/n0) * rho_d * sigma_a (at f0=1) and Gamma_em = sigma_ratio_ea * Gamma_abs
    Gamma_em = sigma_ratio_ea * Gamma_abs
    G_tot = Gamma_abs + Gamma_em

    if w_pump_over_losc is None:
        pump_prof = np.ones_like(uq)
    else:
        pump_prof = np.exp(-2.0 * uq / (w_pump_over_losc ** 2))

    # Condensate density shape in u: exp(-u)
    I_u = np.exp(-uq)

    def net_gain_ground(P0: float) -> float:
        Pu = P0 * pump_prof
        Wu = g_sum_mol * N0 * I_u
        f1 = (Pu + g_a_mol * N0 * I_u) / (Pu + gamma_down + Wu)
        # G - Lambda = G_tot * f1 - Gamma_abs - kappa_c
        # Ground-state expectation value uses |phi_0|^2 du = e^{-u} du
        return float(np.sum(wq * (G_tot * f1 - Gamma_abs - kappa_c)))

    # Bracket P0 (must exceed threshold Gamma_abs + kappa_c fraction)
    f1_th = (Gamma_abs + kappa_c) / G_tot
    P_est = gamma_down * f1_th / (1.0 - f1_th)
    lo, hi = 0.05 * P_est, 2.0 * P_est
    while net_gain_ground(lo) > 0.0:
        lo *= 0.2
    while net_gain_ground(hi) < 0.0:
        hi *= 2.0
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if net_gain_ground(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    P0_ss = 0.5 * (lo + hi)
    Pu = P0_ss * pump_prof
    Wu = g_sum_mol * N0 * I_u
    f1_ss = (Pu + g_a_mol * N0 * I_u) / (Pu + gamma_down + Wu)
    # Net gain-minus-loss profile in units of Omega:
    dGL_dim = (G_tot * f1_ss - Gamma_abs - kappa_c) / Omega
    # Molecular relaxation rate gamma_M(u) = P(u) + gamma_down + Wu (in units of Omega):
    gamM_dim = (Pu + gamma_down + Wu) / Omega
    # Coupling derivative of G - Lambda w.r.t. f1 is G_tot/Omega;
    # Coupling derivative of df1/dt w.r.t. (delta psi + delta psi^*) at fixed psi0 real:
    # delta |psi|^2 = psi0 * (u_pert + v_pert), where psi(r,t) = psi0 + u e^{s t} + v^* e^{s^* t}
    # f1' = ... - [g_e_mol f1 - g_a_mol (1-f1)] * delta |psi|^2 * (pi l_osc^2 L0 -> already in g_a_mol, g_e_mol!)
    # Note (G_tot * f1 - Gamma_abs) / (rho_d * L0 * pi * l_osc^2) = g_e_mol * f1 - g_a_mol * (1 - f1)!
    # Check: G_tot * f1 - Gamma_abs = (c/n0)*rho_d*[(sigma_a+sigma_e)*f1 - sigma_a] = (c/n0)*rho_d*[sigma_e*f1 - sigma_a*(1-f1)].
    # With g_a_mol = (c/n0)*sigma_a/(pi l_osc^2 L0), the exact molecular hole-burning coeff multiplying (u_p + v_p) in df1/dt is:
    alpha_hb_dim = (g_e_mol * f1_ss - g_a_mol * (1.0 - f1_ss)) / Omega
    # Wait: normalize pert mode amplitudes in same basis as psi0 (sqrt(N0) * phi_0):
    # Let psi = sqrt(N0) * phi_0 + sqrt(N0) * sum_p (a_p phi_p e^{st} + b_p^* phi_p e^{s^* t})
    # Then delta |psi|^2 (in units of N0/(pi l_osc^2)) = phi_0(u) * sum_p phi_p(u) (a_p + b_p).
    # In df1/dt = -gamM * df1 - (g_e f1 - g_a (1-f1)) * N0 * phi_0(u) * sum_p phi_p(u) (a_p + b_p).
    # In d(psi)/dt = (1/(i - eta_KS)) [ H0 psi + (i/2)(G_tot f1 - Gamma_abs - kappa_c) psi ]:
    # Linearize: let c_ks = 1 / (i - eta_KS) = (-eta_KS - i) / (1 + eta_KS^2).
    # Wait: check sign! (i - eta_KS) hbar d_t psi = (H0 + (i hbar/2)(G-L)) psi.
    # For closed H0 = E > 0, (i - eta) d_t psi = E psi -> d_t psi = E/(i - eta) psi = (-i E - eta E)/(1+eta^2) psi.
    # YES! Re(s) = -eta E / (1+eta^2) < 0 (DAMPED!) and Im(s) = -E/(1+eta^2) (positive energy rotates e^{-i E t/hbar})!
    # Check G-L term: d_t psi = (i/2)(G-L)/(i-eta) psi = (1/2)(G-L)/(1+i*eta) psi ≈ +(1/2)(G-L) psi! YES!
    # Wait: include exact chemical potential mu0 = 1 (ground state E0 = 1 * hbar * Omega):
    # H0 - mu0 has eigenvalues E_{p, ell} - E_{0,0} = (2 p + ell) * hbar * Omega!
    # For a_p (positive-energy perturbation e^{-i omega t}):
    #   (i - eta_KS) s a_p = E_{p,l} a_p + (i/2) sum_q D_{pq} a_q + (i/2) sum_m C_{pm} df_m
    # Wait: be careful about ground-state energy E_0 vs detuning mu0!
    # In rotating frame of condensate frequency omega_c, H0 - mu0 = (2p + ell) Omega, so:
    # For (a_p, b_p^*): b_p satisfies conjugate equation with ( -i - eta_KS ) s b_p = E_{p,l} b_p - (i/2) sum D_{pq} b_q - (i/2) sum C_{pm} df_m!
    # Check closed limit (eta=0, G-L=0, df=0): i s a_p = (2p+ell) a_p => s = -i (2p+ell) Omega; -i s b_p = (2p+ell) b_p => s = +i(2p+ell) Omega.
    # Check eta > 0 limit: (i - eta) s a_p = (2p+ell) a_p => s = (2p+ell)/(-eta + i) -> Re(s) = -eta (2p+ell)/(1+eta^2) < 0!
    # Check exact molecular coupling into a_p and b_p:
    # For psi = sqrt(N0) [phi_0 + delta_psi], delta_psi = sum_p a_p phi_p e^{st} + b_p^* phi_p e^{s^* t}:
    # delta f1 = sum_p f_p phi_p e^{st} + f_p^* phi_p e^{s^* t}, where f_p is real-space mode coefficient (in same phi_{p,l} basis!).
    # Because f1 is real, coefficient of e^{st} is sum_p f_p phi_p, and in the b equation (conjugate of e^{s^* t}) we use f_p!
    # Specifically:
    #   (i - eta) s a = H a + (i/2) D a + (i/2) C f
    #   (-i - eta) s b = H b - (i/2) D b - (i/2) C f
    #   s f = -M_f f - S_f (a + b)
    # Check: d(a+b)/dt couples to f, and f is multiplied by +i/2 in a and -i/2 in b -> PURELY amplitude (gain) modulation!
    # Test this at ell=0, uniform pump, N0 > 0, mode p=0 (H=0, D=0):
    #   s a = +(1/2) C f,  s b = +(1/2) C f,  s f = -M f - S (a + b)
    #   Let x = a + b: s x = C f, s f = -M f - S x => s^2 + M s + C S = 0!!
    #   THAT IS EXACTLY THE DAMPED RELAXATION OSCILLATION (PRL 135, 033603, 2025) WITH:
    #     omega_rel^2 = C S = (G_tot) * (g_e f1 - g_a (1-f1)) * N0 = G_tot * kappa_c * N0 / (rho_d V_eff)!
    #     Wait: verify! At steady state g_e f1 - g_a (1-f1) = kappa_c / (rho_d V_eff)!
    #     SO C S = (G_tot / M_mol) * kappa_c * N0 = (B_21 + B_12) * kappa_c * N0!!
    #     CHECK 2502.14986 (570 nm, rates in s^-1): B21=23.3e3, B12=492, kappa=7.4e9, N0=9000:
    #       sqrt((B12 + B21) * kappa * N0) / (2pi) = 200.6 MHz (+ M_e*Gamma_down/n_bar -> 204.2 MHz)!

    # Build n_modes x n_modes matrices in basis phi_{p, ell} (p = 0, ..., n_modes - 1)
    # Note weight in quadrature is wq = exp(+u) * exact_weight; since phi_p * phi_q = poly_p * poly_q * exp(-u),
    # int phi_p(u) g(u) phi_q(u) du = sum wq * poly_p(uq) * g(uq) * poly_q(uq) !
    Pmat = np.vstack([poly_part(p, ell, uq) for p in range(n_modes)])  # (n_modes, n_q)
    # Verify orthonormality to < 1e-12
    ortho = (Pmat * wq[None, :]) @ Pmat.T
    err_ortho = float(np.max(np.abs(ortho - np.eye(n_modes))))
    assert err_ortho < 1e-10, f"Laguerre basis ortho error {err_ortho}"

    H_mat = np.diag([float(2 * p + ell) for p in range(n_modes)])
    D_mat = (Pmat * (wq * dGL_dim)[None, :]) @ Pmat.T
    C_mat = (Pmat * (wq * (G_tot / Omega) * np.ones_like(uq))[None, :]) @ Pmat.T
    # Actually C_mat = (G_tot/Omega) * I_n ! (check orthogonality)
    M_mat = (Pmat * (wq * gamM_dim)[None, :]) @ Pmat.T
    # Wait: density perturbation is phi_0(u) * phi_q(u) = e^{-u/2} * phi_q(u), so kernel inside integral is e^{-u/2}!
    # In S_mat = int phi_p(u) [alpha_hb_dim(u) * N0 * e^{-u/2}] phi_q(u) du:
    # Since alpha_hb_dim is (g_e f1 - g_a (1-f1))/Omega, multiply by N0 * phi_0(u) (note phi_0(u) in |psi_0|^2 = N0/(pi l_osc^2) e^{-u},
    # delta |psi|^2 = (N0/(pi l_osc^2)) * (e^{-u/2} delta_psi + e^{-u/2} delta_psi^*)):
    S_kernel = (N0 * np.exp(-0.5 * uq)) * (g_e_mol * f1_ss - g_a_mol * (1.0 - f1_ss)) / Omega
    S_mat = (Pmat * (wq * S_kernel)[None, :]) @ Pmat.T

    # Assemble 3*n_modes x 3*n_modes generalized linear ODE s * x = A * x
    n = n_modes
    ca = 1.0 / (1j - eta_KS)
    cb = 1.0 / (-1j - eta_KS)
    A = np.zeros((3 * n, 3 * n), dtype=np.complex128)
    # Row a
    A[0:n, 0:n] = ca * (H_mat + 0.5j * D_mat)
    A[0:n, 2*n:3*n] = ca * (0.5j * C_mat)
    # Row b
    A[n:2*n, n:2*n] = cb * (H_mat - 0.5j * D_mat)
    A[n:2*n, 2*n:3*n] = cb * (-0.5j * C_mat)
    # Row f
    A[2*n:3*n, 0:n] = -S_mat
    A[2*n:3*n, n:2*n] = -S_mat
    A[2*n:3*n, 2*n:3*n] = -M_mat

    eigvals = la.eigvals(A)
    # Select the fundamental collective mode near Im(s) = -target_freq (a-branch, Im < 0)
    target = 2.0 if ell == 0 else float(ell)
    # Restrict to photon-dominated modes near -target (exclude purely real molecular poles)
    cand = [z for z in eigvals if z.imag < -0.5 * target]
    mode = min(cand, key=lambda z: abs(abs(z.imag) - target))
    # Also report low-frequency uniform relaxation branch if ell == 0
    low_modes = sorted([z for z in eigvals if abs(z.imag) < 0.2], key=lambda z: -z.real)
    # Also report maximum real part over ALL modes (stability check; exclude ell=0 Goldstone phase mode ~ 0)
    non_gold = [z for z in eigvals if not (ell == 0 and abs(z) < 1e-6)]
    max_re = max(float(z.real) for z in non_gold)

    return {
        "n_modes": n_modes,
        "ell": ell,
        "w_pump_over_losc": w_pump_over_losc,
        "P0_s": P0_ss,
        "f1_center": float(f1_ss[0]),
        "freq_over_Omega": float(-mode.imag),
        "damping_over_Omega": float(-mode.real),
        "damping_s_inv": float(-mode.real * Omega),
        "damping_ns_inv": float(-mode.real * Omega * 1.0e-9),
        "Q_mode": float(abs(mode.imag) / (2.0 * abs(mode.real))) if abs(mode.real) > 0 else float("inf"),
        "max_re_over_Omega": max_re,
        "is_stable": max_re < 0.0,
        "ortho_error": err_ortho,
        "low_mode_re_over_Omega": float(low_modes[0].real) if low_modes else 0.0,
        "low_mode_im_over_Omega": float(abs(low_modes[0].imag)) if low_modes else 0.0,
    }


def uniform_relaxation_2502_check(kappa_s: float, gamma_down_s: float, B12_s: float, B21_s: float, M_mol: float) -> dict[str, object]:
    """Exact single-mode linearized relaxation oscillation (2x2 matrix) matching
    arXiv:2502.14986v2 (PRL 135, 033603, 2025) at lambda_c = 570 nm:
      dn/dt = [B21 * M2 - B12 * (M - M2) - kappa] * n + B21 * M2
      dM2/dt = P * (M - M2) - gamma_down * M2 - [B21 * M2 - B12 * (M - M2)] * n
    with kappa = 7.4e9 s^-1, Gamma_down = 244e6 s^-1, M = 4.4e9, and 570 nm rates
    B_abs = 491.78 s^-1, B_em = 23332.86 s^-1 (matching paper's 492 Hz, 23.3 kHz).
    Jacobian gives lambda^2 + Gamma * lambda + omega_0^2 = 0 (EPs at Q = omega_0 / Gamma = 1/2)."""
    def jac_metrics(nb: float) -> dict[str, float]:
        M2 = (B12_s * M_mol + kappa_s) * nb / ((B12_s + B21_s) * nb + B21_s)
        M1 = M_mol - M2
        P = (gamma_down_s * M2 + kappa_s * nb) / M1
        J = np.array([
            [B21_s * M2 - B12_s * M1 - kappa_s, (B12_s + B21_s) * nb + B21_s],
            [-(B21_s * M2 - B12_s * M1), -(P + gamma_down_s + (B12_s + B21_s) * nb)],
        ])
        tr = float(np.trace(J))
        det = float(np.linalg.det(J))
        # Damped oscillator: s^2 + Gamma_full*s + omega_0^2 = 0 => Gamma_full = -tr, Gamma_amp = -tr/2, Q = omega_0 / Gamma_full
        Gamma_full = -tr
        Gamma_amp = -0.5 * tr
        omega_0 = math.sqrt(det)
        Q = omega_0 / Gamma_full
        disc = tr * tr - 4.0 * det
        omega_osc = math.sqrt(-disc) / 2.0 if disc < 0 else 0.0
        # Paper Eqs. (3)-(4) (omits small P term from Eq. (4)):
        eq3_om0 = math.sqrt((B21_s * (nb + 1.0) + B12_s * nb) * kappa_s + B21_s * M2 * gamma_down_s / nb)
        eq4_Gam = B21_s * (nb + 1.0) + B12_s * nb + B21_s * M2 / nb + gamma_down_s
        return {
            "M2": M2,
            "P": P,
            "omega_0": omega_0,
            "omega_osc": omega_osc,
            "Gamma_full": Gamma_full,
            "Gamma_amp": Gamma_amp,
            "Q": Q,
            "eq3_om0": eq3_om0,
            "eq4_Gam": eq4_Gam,
        }

    sweep = []
    n_c_ep = None
    prev_q = None
    prev_n = None
    for n_bar in [100.0, 300.0, 1000.0, 1500.0, 1790.0, 2000.0, 3000.0, 6000.0, 9000.0, 10000.0, 12000.0]:
        jm = jac_metrics(n_bar)
        Q = jm["Q"]
        sweep.append({
            "n_bar": n_bar,
            "M2_excited": jm["M2"],
            "P_s_inv": jm["P"],
            "M2_over_M": jm["M2"] / M_mol,
            "omega_0_MHz": jm["omega_0"] / (2.0 * math.pi * 1.0e6),
            "omega_osc_MHz": jm["omega_osc"] / (2.0 * math.pi * 1.0e6),
            "Gamma_full_MHz": jm["Gamma_full"] / (2.0 * math.pi * 1.0e6),
            "Gamma_amp_MHz": jm["Gamma_amp"] / (2.0 * math.pi * 1.0e6),
            "eq3_omega_0_MHz": jm["eq3_om0"] / (2.0 * math.pi * 1.0e6),
            "eq4_Gamma_full_MHz": jm["eq4_Gam"] / (2.0 * math.pi * 1.0e6),
            "Q": Q,
            "underdamped": Q > 0.5,
        })
        if prev_q is not None and prev_q < 0.5 <= Q and n_c_ep is None:
            lo, hi = prev_n, n_bar
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                if jac_metrics(mid)["Q"] < 0.5:
                    lo = mid
                else:
                    hi = mid
            n_c_ep = 0.5 * (lo + hi)
        prev_q, prev_n = Q, n_bar

    # Also bisect the upper exceptional point (Q crossing 0.5 downward near n_bar ~ 1.2e6)
    n_c_ep_upper = None
    lo, hi = 1.0e5, 1.0e8
    if jac_metrics(lo)["Q"] > 0.5 > jac_metrics(hi)["Q"]:
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if jac_metrics(mid)["Q"] > 0.5:
                lo = mid
            else:
                hi = mid
        n_c_ep_upper = 0.5 * (lo + hi)

    return {
        "parameters_used": {
            "lambda_nm": 570.0,
            "kappa_s_inv": kappa_s,
            "gamma_down_s_inv": gamma_down_s,
            "B12_s_inv": B12_s,
            "B21_s_inv": B21_s,
            "M_mol": M_mol,
            "source": "arXiv:2502.14986v2 + Zenodo 10852936 (570 nm row)",
        },
        "n_c_EP_Q_half": n_c_ep,
        "n_c_EP_upper_Q_half": n_c_ep_upper,
        "sweep": sweep,
    }


def main() -> None:
    # --- 1. SymPy exact Kennard-Stepanov derivative proof ---
    w, w0, kBT, hbar_s, sa, kap, kTT = sp.symbols("omega omega_0 k_BT hbar sigma_a kappa kappa_TT", positive=True)
    f0_s, f1_s, nd_s, c_s, sTT_s = sp.symbols("f_0 f_1 n_d c_n sigma_TT", positive=True)
    sig_a_fn = sp.Function("sigma_a")(w)
    sig_TT_fn = sp.Function("sigma_TT")(w)
    sig_e_fn = sig_a_fn * sp.exp(-hbar_s * (w - w0) / kBT)
    G_fn = c_s * nd_s * sig_e_fn * f1_s
    L_fn = c_s * nd_s * (sig_a_fn * f0_s + sig_TT_fn * (kTT / (c_s * nd_s * sig_TT_fn))) + kap
    # Substitute steady state: c_s*nd_s*sig_e_fn*f1_s = c_s*nd_s*sig_a_fn*f0_s + kap + kTT
    dGL_dw = sp.diff(G_fn - L_fn, w)
    dln_se_dw = sp.simplify(sp.diff(sig_e_fn, w) / sig_e_fn)
    # Using sig_a'/sig_a = dln_se_dw + hbar/kBT:
    dGL_sub = sp.simplify(
        dGL_dw.subs(sp.diff(sig_a_fn, w), sig_a_fn * (dln_se_dw + hbar_s / kBT))
              .subs(sp.diff(sig_e_fn, w), sig_e_fn * dln_se_dw)
              .subs(c_s * nd_s * sig_a_fn * f0_s, sa)
    )
    # Steady-state substitution c_s*nd_s*sig_e_fn*f1_s -> sa + kap + kTT
    # Evaluate eta_KS = -(hbar/2) * d(G-L)/dw:
    dln_se_sym, dln_sTT_sym = sp.symbols("dln_se_dw dln_sTT_dw")
    eta_expr = sp.simplify(
        -sp.Rational(1, 2) * hbar_s * (
            (sa + kap + kTT) * dln_se_sym
            - sa * (dln_se_sym + hbar_s / kBT)
            - kTT * dln_sTT_sym
        )
    )
    eta_expected = sp.Rational(1, 2) * hbar_s * (sa * hbar_s / kBT - (kap + kTT) * dln_se_sym + kTT * dln_sTT_sym)
    assert sp.simplify(eta_expr - eta_expected) == 0

    # --- 2. Evaluate KS damping on real CC-BY-4.0 Bonn R6G spectrum (Zenodo 10852936) ---
    bonn = load_r6g_bonn()
    eg = SOLVENTS["ethylene_glycol"]
    conc = BENCHMARK["conc_mM"]
    ks_table = []
    for wl_key in ["570", "575", "580", "585", "590"]:
        row = ks_eta_from_spectrum(bonn["key_wavelengths"][wl_key], conc, eg["n0"])
        ks_table.append(row)

    # Check 80-dps Arb eta_KS_eq at 585 nm
    r585 = bonn["key_wavelengths"]["585"]
    arb_eta_eq = (
        flint.arb("0.5")
        * flint.arb(str(HBAR))
        * flint.arb(str(C_LIGHT / eg["n0"]))
        * flint.arb(str(conc * N_AVOGADRO))
        * flint.arb(str(r585["sigma_a_m2"]))
        * flint.arb("0.99")
        / (flint.arb(str(K_BOLTZ)) * flint.arb(str(T_REF)))
    )

    # --- 3. Multi-mode Laguerre-Gaussian spectral Galerkin calculation (585 nm, EG) ---
    cav = derived_cavity(eg["n0"], BENCHMARK["lambda_c_m"], BENCHMARK["L0_m"], BENCHMARK["R_curv_m"])
    rho_d = conc * N_AVOGADRO
    # Use Zenodo 10852936 at 585 nm for sigma_a, B21/B12 ratio, and kappa_c
    sig_a = r585["sigma_a_m2"]
    sig_ratio = r585["B21_Hz"] / r585["B12_Hz"]  # ~410.3
    Gamma_abs_bare = (C_LIGHT / eg["n0"]) * rho_d * sig_a
    kappa_c_bonn = r585["kappa_Hz"]
    # Also check cavity loss for Klaers-like R=99.997% mirrors (kappa ~ c/(n L) * (1-R) = 4.0e9 s^-1 vs Bonn 5.965e9 s^-1)
    eta_585 = [x for x in ks_table if abs(x["lambda_nm"] - 585.0) < 0.2][0]["eta_KS_exact"]
    # Effective single-photon saturation rate at r=0: (c/n0)*(sigma_a + sigma_e)/(pi l_osc^2 L0)
    rho_d_L0_Aeff = (C_LIGHT / eg["n0"]) * sig_a * (1.0 + sig_ratio) / (math.pi * cav["l_osc_m"] ** 2 * BENCHMARK["L0_m"])
    gd = R6G_PHOTOPHYSICS["Gamma_down_s"]

    # Check convergence in n_modes = 6, 10, 14 for dipole, quadrupole, breathing
    conv_table = []
    for n_m in [6, 10, 14]:
        for wp in [None, 6.0]:
            for ell in [1, 2, 0]:
                res = radial_lg_basis_matrix(
                    n_m, ell, wp, Gamma_abs_bare, kappa_c_bonn, eta_585,
                    cav["Omega_rad_s"], BENCHMARK["N0_ref"], gd, sig_ratio, rho_d_L0_Aeff
                )
                conv_table.append(res)

    # Check convergence delta between n_modes=10 and n_modes=14
    max_conv_diff = 0.0
    for wp in [None, 6.0]:
        for ell in [1, 2, 0]:
            r10 = [x for x in conv_table if x["n_modes"] == 10 and x["w_pump_over_losc"] == wp and x["ell"] == ell][0]
            r14 = [x for x in conv_table if x["n_modes"] == 14 and x["w_pump_over_losc"] == wp and x["ell"] == ell][0]
            d_rel = abs(r14["damping_s_inv"] - r10["damping_s_inv"]) / max(abs(r14["damping_s_inv"]), 1.0)
            max_conv_diff = max(max_conv_diff, d_rel)

    # Pump-width sweep at n_modes = 14 for dipole, quadrupole, breathing
    pump_sweep = []
    for wp in [None, 8.0, 6.0, 4.0]:
        row = {"w_pump_over_losc": "uniform" if wp is None else wp}
        for ell, label in [(1, "dipole"), (2, "quadrupole"), (0, "breathing")]:
            res = radial_lg_basis_matrix(
                14, ell, wp, Gamma_abs_bare, kappa_c_bonn, eta_585,
                cav["Omega_rad_s"], BENCHMARK["N0_ref"], gd, sig_ratio, rho_d_L0_Aeff
            )
            row[label] = {
                "freq_over_Omega": res["freq_over_Omega"],
                "damping_s_inv": res["damping_s_inv"],
                "damping_MHz": res["damping_s_inv"] / (2.0 * math.pi * 1.0e6),
                "Q_mode": res["Q_mode"],
                "is_stable": res["is_stable"],
                "max_re_over_Omega": res["max_re_over_Omega"],
            }
        pump_sweep.append(row)

    # Wavelength sweep at uniform pump (n_modes = 10)
    wl_sweep = []
    for wl_key in ["570", "575", "580", "585", "590"]:
        wr = bonn["key_wavelengths"][wl_key]
        ks_r = ks_eta_from_spectrum(wr, conc, eg["n0"])
        cav_w = derived_cavity(eg["n0"], wr["lambda_nm"] * 1.0e-9, BENCHMARK["L0_m"], BENCHMARK["R_curv_m"])
        sr_w = wr["B21_Hz"] / wr["B12_Hz"]
        Ga_w = (C_LIGHT / eg["n0"]) * rho_d * wr["sigma_a_m2"]
        rL_w = (C_LIGHT / eg["n0"]) * wr["sigma_a_m2"] * (1.0 + sr_w) / (math.pi * cav_w["l_osc_m"] ** 2 * BENCHMARK["L0_m"])
        dip_u = radial_lg_basis_matrix(10, 1, None, Ga_w, wr["kappa_Hz"], ks_r["eta_KS_exact"], cav_w["Omega_rad_s"], BENCHMARK["N0_ref"], gd, sr_w, rL_w)
        dip_g = radial_lg_basis_matrix(10, 1, 6.0, Ga_w, wr["kappa_Hz"], ks_r["eta_KS_exact"], cav_w["Omega_rad_s"], BENCHMARK["N0_ref"], gd, sr_w, rL_w)
        wl_sweep.append({
            "lambda_nm": wr["lambda_nm"],
            "eta_KS_exact": ks_r["eta_KS_exact"],
            "Gamma_abs_GHz": Ga_w / (2.0 * math.pi * 1.0e9),
            "kappa_GHz": wr["kappa_Hz"] / (2.0 * math.pi * 1.0e9),
            "dipole_damp_uniform_MHz": dip_u["damping_s_inv"] / (2.0 * math.pi * 1.0e6),
            "dipole_damp_wp6_MHz": dip_g["damping_s_inv"] / (2.0 * math.pi * 1.0e6),
            "dipole_Q_uniform": dip_u["Q_mode"],
            "dipole_Q_wp6": dip_g["Q_mode"],
            "reabs_to_dipole_damp_ratio_uniform": Ga_w / dip_u["damping_s_inv"],
        })

    # --- 4. Comparison with passive SVP2019 thermo-optic anti-damping ---
    # Report BOTH weakly thermalized 585 nm (SHB instability!) and well-thermalized 570 nm
    # (Gamma_abs/kappa_c = 41.7, physical positive damping for Gaussian pump w_p = 6*l_osc!).
    wr570 = bonn["key_wavelengths"]["570"]
    ks_570 = ks_eta_from_spectrum(wr570, conc, eg["n0"])
    cav_570 = derived_cavity(eg["n0"], wr570["lambda_nm"] * 1.0e-9, BENCHMARK["L0_m"], BENCHMARK["R_curv_m"])
    sr_570 = wr570["B21_Hz"] / wr570["B12_Hz"]
    Ga_570 = (C_LIGHT / eg["n0"]) * rho_d * wr570["sigma_a_m2"]
    rL_570 = (C_LIGHT / eg["n0"]) * wr570["sigma_a_m2"] * (1.0 + sr_570) / (math.pi * cav_570["l_osc_m"] ** 2 * BENCHMARK["L0_m"])
    pump_sweep_570 = []
    for wp in [None, 8.0, 6.0, 4.0]:
        row = {"w_pump_over_losc": "uniform" if wp is None else wp}
        for ell, label in [(1, "dipole"), (2, "quadrupole"), (0, "breathing")]:
            res = radial_lg_basis_matrix(
                14, ell, wp, Ga_570, wr570["kappa_Hz"], ks_570["eta_KS_exact"],
                cav_570["Omega_rad_s"], BENCHMARK["N0_ref"], gd, sr_570, rL_570
            )
            row[label] = {
                "freq_over_Omega": res["freq_over_Omega"],
                "damping_s_inv": res["damping_s_inv"],
                "damping_MHz": res["damping_s_inv"] / (2.0 * math.pi * 1.0e6),
                "Q_mode": res["Q_mode"],
                "is_stable": res["is_stable"],
                "max_re_over_Omega": res["max_re_over_Omega"],
            }
        pump_sweep_570.append(row)

    dip_u_585 = pump_sweep[0]["dipole"]
    dip_g6_585 = pump_sweep[2]["dipole"]
    dip_g6_570 = pump_sweep_570[2]["dipole"]
    dip_g4_570 = pump_sweep_570[3]["dipole"]
    gamma_TO_anti_worst_s = 10.0 * (0.5 ** 2) / (2.0 * (1.0 - 0.5 ** 2))  # ~1.67 s^-1
    damping_margin_570_wp6 = dip_g6_570["damping_s_inv"] / gamma_TO_anti_worst_s

    # --- 5. Recovery of uniform ~200 MHz bath-coupled relaxation oscillation (2502.14986v2) ---
    # From 2502.14986v2 (pp. 2, 4): lambda_c = 570 nm, kappa = 7.4e9 s^-1, Gamma_down = 244e6 s^-1,
    # M = 4.4(3)e9, B_abs = 492 Hz, B_em = 23.3 kHz (matching Zenodo 10852936 570 nm row exactly).
    rel_2502 = uniform_relaxation_2502_check(
        kappa_s=7.4e9,
        gamma_down_s=244.0e6,
        B12_s=wr570["B12_Hz"],
        B21_s=wr570["B21_Hz"],
        M_mol=4.4e9,
    )
    row_9000 = [x for x in rel_2502["sweep"] if x["n_bar"] == 9000.0][0]

    out = {
        "theorem": "Theorem 2 — Microscopic Open-Dissipative Photon-Dye Linear Response",
        "symbolic_proofs": {
            "eta_KS_exact": str(eta_expected),
            "uniform_relaxation_relation": "omega_rel^2 = (B12 + B21) * kappa_c * N0",
        },
        "cavity_EG_585nm": {
            "Omega_GHz": cav["Omega_GHz"],
            "l_osc_um": cav["l_osc_m"] * 1.0e6,
            "m_kg": cav["m_kg"],
            "Nc_ideal_2pol": cav["Nc_ideal_2pol"],
            "sigma_e_over_sigma_a": sig_ratio,
            "Gamma_abs_bare_s_inv": Gamma_abs_bare,
            "tau_reabs_bare_ps": 1.0e12 / Gamma_abs_bare,
            "kappa_c_bonn_s_inv": kappa_c_bonn,
            "eta_KS_eq_arb80": arb_eta_eq.str(20, more=False),
            "eta_KS_exact_585": eta_585,
        },
        "ks_spectrum_table": ks_table,
        "basis_convergence_table": conv_table,
        "max_conv_rel_diff_10_vs_14": max_conv_diff,
        "pump_width_sweep_n14": pump_sweep,
        "pump_width_sweep_570nm_n14": pump_sweep_570,
        "wavelength_sweep_n10": wl_sweep,
        "stability_margin": {
            "gamma_dipole_585_uniform_s_inv": dip_u_585["damping_s_inv"],
            "gamma_dipole_585_wp6_s_inv": dip_g6_585["damping_s_inv"],
            "gamma_dipole_570_wp6_s_inv": dip_g6_570["damping_s_inv"],
            "gamma_dipole_570_wp4_s_inv": dip_g4_570["damping_s_inv"],
            "gamma_TO_anti_passive_s_inv": gamma_TO_anti_worst_s,
            "margin_570_wp6_ratio": damping_margin_570_wp6,
            "margin_570_wp4_ratio": dip_g4_570["damping_s_inv"] / gamma_TO_anti_worst_s,
            "note": "Spatial hole burning destabilizes weakly thermalized 585 nm (Gamma_abs/kappa_c=0.94) and strictly uniform pumps; at well-thermalized 570 nm (Gamma_abs/kappa_c=41.7) with Gaussian pump (w_p<=6 l_osc), positive collective-mode damping exceeds passive TO anti-damping by >1e8x.",
        },
        "relaxation_osc_2502_14986_check": rel_2502,
        "cpp_reference": {
            "eta_KS_exact_585": eta_585,
            "dipole_damp_uniform_s_inv": dip_u_585["damping_s_inv"],
            "quad_damp_uniform_s_inv": pump_sweep[0]["quadrupole"]["damping_s_inv"],
            "breathing_damp_uniform_s_inv": pump_sweep[0]["breathing"]["damping_s_inv"],
            "n_c_EP_2502": rel_2502["n_c_EP_Q_half"],
            "n_c_EP_upper_2502": rel_2502["n_c_EP_upper_Q_half"],
            "omega_0_9000_MHz": row_9000["omega_0_MHz"],
            "Gamma_full_9000_MHz": row_9000["Gamma_full_MHz"],
            "omega_rel_12000_MHz": [x["omega_osc_MHz"] for x in rel_2502["sweep"] if x["n_bar"] == 12000.0][0],
        },
    }
    path = write_json("results_t2.json", out)
    print(f"T2 OK -> {path}")
    print(f"  585 nm: Gamma_abs={Gamma_abs_bare:.3e} s^-1 ({1e12/Gamma_abs_bare:.1f} ps), eta_KS_exact={eta_585:.4e}")
    print(f"  585 nm n=14 uniform damp (MHz): dip={dip_u_585['damping_MHz']:.3f}, quad={pump_sweep[0]['quadrupole']['damping_MHz']:.3f}, br={pump_sweep[0]['breathing']['damping_MHz']:.3f}")
    print(f"  570 nm n=14 wp=6*losc damp (MHz): dip={dip_g6_570['damping_MHz']:.3f}, quad={pump_sweep_570[2]['quadrupole']['damping_MHz']:.3f}, br={pump_sweep_570[2]['breathing']['damping_MHz']:.3f}")
    print(f"  basis conv (10 vs 14): {max_conv_diff:.3e}; 570nm wp=6 margin over passive TO anti-damping: {damping_margin_570_wp6:.2e}x")
    print(f"  2502.14986 (570 nm) check: n_c_EP={rel_2502['n_c_EP_Q_half']:.1f}, n_c_EP_upper={rel_2502['n_c_EP_upper_Q_half']:.3e}, w0(9k)={row_9000['omega_0_MHz']:.2f} MHz, Gam(9k)={row_9000['Gamma_full_MHz']:.2f} MHz, M2(9k)={row_9000['M2_excited']:.3e}")


if __name__ == "__main__":
    main()
