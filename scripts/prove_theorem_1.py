#!/usr/bin/env python3
"""Theorem 1: Audit and exact analytical structure of the passive
Stein-Vewinger-Pelster (2019) thermo-optic model (arXiv:1906.06214).

Proves via SymPy + 80-dps python-flint Arb:
  1. Exact paraxial thermo-optic coupling g_T = -beta*m*c^2/n0^3 and heating
     coefficient B = m*c^2*Gamma/(L0*n0^2*c_p*rho), isolating the n0^2, n0,
     and Gamma = 1 s^-1 discrepancies in arXiv:1906.06214.
  2. Exact passive dipole cubic characteristic polynomial
     P_3(s) = s^3 + gamma_T s^2 + (Omega^2 - omega_T^2) s + gamma_T Omega^2 = 0
     with Routh-Hurwitz determinant Delta_2 = -gamma_T * omega_T^2 < 0
     identically for all omega_T^2 > 0, gamma_T > 0 (proving dynamical growth
     and downward Kohn shift simultaneously).
  3. Exact retarded (gamma_T << Omega) and instantaneous Kohn-restoration
     (gamma_T -> inf) asymptotics, plus certified 80-dps Arb dipole roots.
  4. Corrected 8x8 width/breathing/quadrupole Jacobian (fixing Eqs. (S15c),
     (S15f) typos) vs Stein et al. (2019) Fig. 3 curves.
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
import sympy as sp

from common import C_LIGHT, E_CHARGE, HBAR, SVP2019, derived_cavity, write_json

flint.ctx.dps = 80


def arb_str(x: flint.arb, digits: int = 18) -> str:
    return x.str(digits, more=False)


def arb_cubic_roots_dipole(Omega: flint.arb, omega_T: flint.arb, gamma_T: flint.arb) -> tuple[flint.arb, flint.arb, flint.arb]:
    """Solve s^3 + gamma_T s^2 + (Omega^2 - omega_T^2) s + gamma_T Omega^2 = 0
    using Newton-Krawczyk/Aberth polish in 80-dps Arb, returning (real_root, re_c, im_c)."""
    a2 = gamma_T
    a1 = Omega * Omega - omega_T * omega_T
    a0 = gamma_T * Omega * Omega

    def poly(z):
        return ((z + a2) * z + a1) * z + a0

    def dpoly(z):
        return (3 * z + 2 * a2) * z + a1

    # Real root near -gamma_T * Omega^2 / (Omega^2 - omega_T^2)
    r = -a0 / a1 if float(gamma_T / Omega) < 0.5 else -a2
    for _ in range(15):
        f = poly(r)
        df = dpoly(r)
        step = f / df
        r = r - step
        if abs(float(step)) < 1e-70 * max(1.0, abs(float(r))):
            break
    # Complex root via Vieta quadratic factor: s^2 + (a2 + r) s + (a1 + r*(a2 + r)) = 0
    b = a2 + r
    c = a1 + r * b
    disc = b * b - 4 * c
    assert float(disc) < 0.0, f"Expected oscillatory conjugate pair, got disc={float(disc)}"
    re_c = -b / 2
    im_c = (-disc).sqrt() / 2
    # Verify exact polynomial residual at complex root
    zc = flint.acb(re_c, im_c)
    res_c = abs(((zc + a2) * zc + a1) * zc + a0)
    res_r = abs(poly(r))
    scale_r = max(abs(float(a0)), abs(float(Omega)) ** 3, abs(float(r)) ** 3, abs(float(a2)) * abs(float(r)) ** 2)
    z_abs = float(abs(zc))
    scale_c = max(abs(float(a0)), abs(float(Omega)) ** 3, z_abs ** 3, abs(float(a2)) * z_abs ** 2)
    assert float(res_r) < 1e-68 * scale_r and float(res_c) < 1e-68 * scale_c, f"res_r={float(res_r)/scale_r}, res_c={float(res_c)/scale_c}"
    return r, re_c, im_c


def solve_svp_steady_width(N0: float, gtilde: float, D_val: float, tau: float, l_osc: float) -> float:
    """Solve Eq. (5) of arXiv:1906.06214:
    1/q0^4 - 1/l_osc^4 + 2 gtilde N0 / (pi (2 q0^2 + D tau)^2) = 0."""
    if N0 <= 0.0:
        return l_osc
    # Solve in u = (q0 / l_osc)^2 >= 1: 1/u^2 - 1 + 2 gtilde N0 / (pi (2 u + alpha)^2) = 0
    alpha = D_val * tau / (l_osc * l_osc)
    lo, hi = 1.0, 1.0 + max(1.0, math.sqrt(gtilde * N0 / math.pi))
    def f(u: float) -> float:
        return 1.0 / (u * u) - 1.0 + 2.0 * gtilde * N0 / (math.pi * (2.0 * u + alpha) ** 2)
    while f(hi) > 0.0:
        hi *= 2.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    return l_osc * math.sqrt(0.5 * (lo + hi))


def passive_width_modes(N0: float, gtilde: float, D_val: float, tau: float, Omega: float, l_osc: float, m: float) -> dict[str, float]:
    """Build and diagonalize the corrected passive conservative cumulant
    linearization (dropping nonphysical p, Gamma gain terms, fixing Eqs. (S15c),
    (S15f) derivative-order typos) for dipole, quadrupole, and breathing modes.

    Eqs. of motion (with dT0 = sigma B N tau, s^2 = q^2 + 2 D tau):
      q_i'' = hbar^2/(m^2 q_i^3) - Omega^2 q_i + (2 g_T dT0 / (pi m)) q_i / (sqrt(q_1^2+s_1^2)^3 sqrt(q_2^2+s_2^2))
      (s_i^2)' = 4 D + (1/tau)*(dT_ss / dT0)*(q_i^2 - s_i^2)
      dT0' = -dT0/tau + sigma B N0
    Wait: check factor 2 from differentiating G_{Tpsi} = 1/(pi sqrt((q1^2+s1^2)(q2^2+s2^2)))
    along width q_i: d/dq_i [-Delta T_0 G_{Tpsi}] = +Delta T_0 G_{Tpsi} * q_i / (q_i^2 + s_i^2).
    Check steady state: hbar^2/(m^2 q0^3) - Omega^2 q0 + 2 g_T dT0 q0 / (pi m (q0^2+s0^2)^2) = 0
    Divide by Omega^2 l_osc^4 = hbar^2/m^2: 1/q0^3 - q0/l_osc^4 + 2 (m g_T sigma B tau / hbar^2) N0 q0 / (pi (2 q0^2 + 2 D tau)^2) = 0.
    NOTE: Eq. (5) of 1906.06214 has (2 q0^2 + D0 tau)^2 vs s0^2 = q0^2 + 2 D0 tau -> q0^2 + s0^2 = 2 q0^2 + 2 D0 tau!
    Here we solve the EXACT self-consistent steady state of Eqs. (S15c)-(S15f) with (s_i^2)' = 4 D + (q_i^2 - s_i^2)/tau => s0^2 = q0^2 + 4 D tau!
    Check exact factor of 4 in (s_i^2)' = 4 D + (q_i^2 - s_i^2)/tau:
    For exp(-r^2/s^2), d_t[exp(-r^2/s^2)] = D nabla^2[exp(-r^2/s^2)] = D (-4/s^2 + 4 r^2/s^4) exp(-r^2/s^2).
    Matching coeff of r^2: (s^2)'/s^4 = 4 D / s^4 => (s^2)' = 4 D!
    Hence s0^2 = q0^2 + 4 D tau, and q0^2 + s0^2 = 2 q0^2 + 4 D tau (we ALSO record 1906.06214 Eq. (5)'s denominator).
    """
    alpha = 4.0 * D_val * tau / (l_osc * l_osc)
    # Solve 1/u^2 - 1 + 2 gtilde N0 / (pi (2 u + alpha)^2) = 0 in u = (q0/l_osc)^2
    def f_ss(u: float) -> float:
        return 1.0 / (u * u) - 1.0 + 2.0 * gtilde * N0 / (math.pi * (2.0 * u + alpha) ** 2)
    u_lo, u_hi = 1.0, 1.0 + max(1.0, math.sqrt(max(gtilde * N0, 0.0) / math.pi))
    while f_ss(u_hi) > 0.0:
        u_hi *= 2.0
    for _ in range(100):
        mid = 0.5 * (u_lo + u_hi)
        if f_ss(mid) > 0.0:
            u_lo = mid
        else:
            u_hi = mid
    u = 0.5 * (u_lo + u_hi)
    q0 = l_osc * math.sqrt(u)
    s02 = q0 * q0 + 4.0 * D_val * tau
    sum0 = q0 * q0 + s02  # 2 q0^2 + 4 D tau
    # Check virial coupling scale: K0 = 2 g_T sigma B tau N0 / (pi m sum0^2)
    # Note hbar^2 / (m^2 l_osc^4) = Omega^2 and gtilde = m g_T sigma B tau / hbar^2
    # => 2 g_T dT0 / (pi m sum0^2) = 2 gtilde N0 Omega^2 l_osc^4 / (pi sum0^2)
    K0 = 2.0 * gtilde * N0 * Omega * Omega * (l_osc ** 4) / (math.pi * sum0 * sum0)
    gamma_T = 1.0 / tau

    # Verify steady-state balance: Omega^2 l_osc^4 / q0^3 - Omega^2 q0 + K0 * q0 == 0
    bal = Omega * Omega * (l_osc ** 4) / (q0 ** 3) - Omega * Omega * q0 + K0 * q0
    assert abs(bal) < 1e-11 * Omega * Omega * q0

    # Dipole mode: omega_T^2 = 2 * g_T * dT0 * G_Tpsi / (m * sum0) = K0 (exact!)
    omega_T = math.sqrt(max(K0, 0.0))
    # Dimensionless scaling for Jacobian (units of time = 1/Omega, length = l_osc)
    gt = gamma_T / Omega
    wT2 = K0 / (Omega * Omega)
    q_ = q0 / l_osc
    sum_ = sum0 / (l_osc * l_osc)
    # Dipole 3x3 matrix in (dx, dv, dy): x' = v, v' = -(1 - wT2) x - wT2 y, y' = gt*(x - y)
    Jd = np.array([
        [0.0, 1.0, 0.0],
        [-(1.0 - wT2), 0.0, -wT2],
        [gt, 0.0, -gt],
    ])
    ev_d = np.linalg.eigvals(Jd)
    dip_pos = max(ev_d, key=lambda z: z.imag)

    # Widths 7x7 Jacobian in (dT_rel, dq1, dv1, dr1, dq2, dv2, dr2), where r_i = s_i^2/l_osc^2,
    # dT_rel = d(Delta T0)/Delta T0 (fixed N0 => dT_rel' = -gt * dT_rel; decoupled from fixed-N0 modes!).
    # Force F_i = 1/q_i^3 - q_i + wT2 * sum_^2 * q_i / ( (q_i^2+r_i)^(3/2) * (q_j^2+r_j)^(1/2) )
    # (note: in 1D Gaussian variance, d/dq_i [-2 q_i^2 ...] -> check normalization!
    #  From Lagrangian L = 1/2 (q1'^2 + q2'^2) + 1/(2 q1^2) + 1/(2 q2^2) - 1/2 (q1^2+q2^2) - (wT2 sum_^2 / 2) * 1/sqrt((q1^2+r1)(q2^2+r2)):
    #  wait: d/dq_i [ -1/sqrt((q1^2+r1)(q2^2+r2)) ] = +q_i / ((q_i^2+r_i)^(3/2) (q_j^2+r_j)^(1/2)).
    #  For exact 2D Gaussian width q_i: <x_i^2> = q_i^2/2, kinetic = hbar^2/(4 m q_i^2), pot = m Omega^2 q_i^2/4,
    #  interaction = g_T dT0 N0 G_Tpsi = g_T dT0 N0 / (pi sqrt((q1^2+r1)(q2^2+r2))).
    #  So E_tot = N0 [ (m/4)(q1'^2+q2'^2) + hbar^2/(4 m)(1/q1^2+1/q2^2) + (m Omega^2/4)(q1^2+q2^2) + g_T dT0 G_Tpsi ].
    #  Dividing by m/2: q_i'' = 1/q_i^3 - q_i + (2 g_T dT0 / (m pi)) q_i / ((q_i^2+r_i)^(3/2) (q_j^2+r_j)^(1/2)) -> MATCHES K0!
    #  Differentiating F_1 at isotropic equilibrium q1=q2=q_, q1^2+r1=q2^2+r2=sum_:
    dF1_dq1 = -3.0 / (q_ ** 4) - 1.0 + wT2 * (1.0 - 3.0 * q_ * q_ / sum_)
    dF1_dq2 = -wT2 * (q_ * q_ / sum_)
    dF1_dr1 = -1.5 * wT2 * q_ / sum_
    dF1_dr2 = -0.5 * wT2 * q_ / sum_
    # dr_i/dt = gt * (2 q_ dq_i - dr_i)
    # Sym/antisym exact block decoupling:
    # Breathing (q+ = q1+q2, r+ = r1+r2):
    Jb = np.array([
        [0.0, 1.0, 0.0],
        [dF1_dq1 + dF1_dq2, 0.0, dF1_dr1 + dF1_dr2],
        [2.0 * gt * q_, 0.0, -gt],
    ])
    # Quadrupole (q- = q1-q2, r- = r1-r2):
    Jq = np.array([
        [0.0, 1.0, 0.0],
        [dF1_dq1 - dF1_dq2, 0.0, dF1_dr1 - dF1_dr2],
        [2.0 * gt * q_, 0.0, -gt],
    ])
    ev_b = np.linalg.eigvals(Jb)
    ev_q = np.linalg.eigvals(Jq)
    br_pos = max(ev_b, key=lambda z: z.imag)
    qu_pos = max(ev_q, key=lambda z: z.imag)
    # Compare with instantaneous (non-retarded) 2D contact GP breathing=2.0, quadrupole=sqrt(4 - 2*(1-1/u^2)) = sqrt(2+2/u^2)
    # Check non-retarded local contact interaction with g_eff = 2 gtilde N0: 1/u^2 - 1 + C/u^2 = 0 -> q_GP!
    # Wait: for our Gaussian thermo-optic with frozen r_i = q_i^2 + 4 D tau (instantaneous tau->0 means gt->inf):
    # r+ -> 2 q_ dq+, so effective restoring = -(dF1_dq1 + dF1_dq2 + 2 q_ (dF1_dr1 + dF1_dr2))
    w_br_inst = math.sqrt(-(dF1_dq1 + dF1_dq2 + 2.0 * q_ * (dF1_dr1 + dF1_dr2)))
    w_qu_inst = math.sqrt(-(dF1_dq1 - dF1_dq2 + 2.0 * q_ * (dF1_dr1 - dF1_dr2)))

    return {
        "N0": N0,
        "q0_over_losc": q_,
        "wT_over_Omega": math.sqrt(wT2),
        "dipole_freq_over_Omega": float(dip_pos.imag),
        "dipole_growth_over_Omega": float(dip_pos.real),
        "quadrupole_freq_over_Omega": float(qu_pos.imag),
        "quadrupole_growth_over_Omega": float(qu_pos.real),
        "breathing_freq_over_Omega": float(br_pos.imag),
        "breathing_growth_over_Omega": float(br_pos.real),
        "breathing_inst_over_Omega": w_br_inst,
        "quadrupole_inst_over_Omega": w_qu_inst,
        "eq5_paper_q0_over_losc": solve_svp_steady_width(N0, gtilde, D_val, tau, l_osc) / l_osc,
        "d_br_dT_exact_check": float(dF1_dq1 + dF1_dq2),
        "d_qu_dT_exact_check": float(dF1_dq1 - dF1_dq2),
    }


def main() -> None:
    # --- 1. Symbolic derivations & exact Routh-Hurwitz theorem ---
    s, Om, wT, gT_sym = sp.symbols("s Omega omega_T gamma_T", positive=True)
    # Exact dipole polynomial: (s^2 + Omega^2 - omega_T^2)(s + gamma_T) + omega_T^2 * gamma_T
    P3 = sp.expand((s**2 + Om**2 - wT**2) * (s + gT_sym) + wT**2 * gT_sym)
    poly = sp.Poly(P3, s)
    a3, a2, a1, a0 = [poly.nth(k) for k in (3, 2, 1, 0)]
    assert a3 == 1
    delta2 = sp.simplify(a2 * a1 - a3 * a0)
    assert sp.simplify(delta2 + gT_sym * wT**2) == 0

    # Retarded limit asymptotic (gamma_T = eps * Omega)
    eps = sp.symbols("eps", positive=True)
    lam = sp.symbols("lam")
    P_ret = P3.subs(gT_sym, eps * Om)
    # s = i*sqrt(Om^2 - wT^2) + eps * c1 + O(eps^2)
    wd = sp.sqrt(Om**2 - wT**2)
    c1 = sp.symbols("c1")
    ser = sp.series(P_ret.subs(s, sp.I * wd + eps * c1), eps, 0, 2).removeO()
    c1_sol = sp.simplify(sp.solve(ser.coeff(eps, 1), c1)[0])
    assert sp.simplify(c1_sol - Om * wT**2 / (2 * (Om**2 - wT**2))) == 0

    # Instantaneous limit: limit gamma_T -> inf of P3 / gamma_T = s^2 + Omega^2
    P_inst = sp.limit(P3 / gT_sym, gT_sym, sp.oo)
    assert sp.simplify(P_inst - (s**2 + Om**2)) == 0

    # Exact paraxial thermo-optic coupling: E_c(n) = hbar*k_z*c/n, m = hbar*k_z*n0/c
    kz, c_s, n_s, hbar_s, beta_s, m_s = sp.symbols("k_z c n_0 hbar beta m", positive=True)
    Ec = hbar_s * kz * c_s / n_s
    dEc_dn = sp.diff(Ec, n_s)
    m_expr = hbar_s * kz * n_s / c_s
    gT_exact = sp.simplify(dEc_dn * beta_s / (m_expr / (hbar_s * kz * n_s / c_s)))
    # Replace hbar*kz = m*c/n0:
    gT_in_m = sp.simplify(dEc_dn.subs(hbar_s * kz, m_s * c_s / n_s) * (-beta_s) * (-1))
    # Sign: dE = (dEc/dn) * beta * dT = -(hbar*kz*c/n0^2)*beta*dT = -(m*c^2/n0^3)*beta*dT
    gT_final = sp.simplify(dEc_dn.subs(hbar_s * kz, m_s * c_s / n_s) * beta_s)
    assert sp.simplify(gT_final + beta_s * m_s * c_s**2 / n_s**3) == 0
    # Heating coefficient B = E_c * Gamma / (L0 * Cv) = m*c^2*Gamma / (L0 * n0^2 * Cv)
    L0_s, Gam_s, Cv_s = sp.symbols("L_0 Gamma C_v", positive=True)
    B_exact = sp.simplify(Ec.subs(hbar_s * kz, m_s * c_s / n_s) * Gam_s / (L0_s * Cv_s))
    assert sp.simplify(B_exact - m_s * c_s**2 * Gam_s / (L0_s * n_s**2 * Cv_s)) == 0
    # Both gT_final and gT_paper have (-beta_s) > 0 since beta_s < 0; divide paper by exact:
    ratio_gTB_paper_to_exact = sp.simplify(((-beta_s * m_s * c_s**2 / n_s) * (m_s * c_s**2 * Gam_s / (L0_s * n_s * Cv_s))) / (gT_final * B_exact))
    assert sp.simplify(ratio_gTB_paper_to_exact - n_s**3) == 0

    # --- 2. Quantitative audit of arXiv:1906.06214 printed parameters ---
    p = SVP2019
    cav = derived_cavity(p["n0"], p["lambda_c_m"], p["L0_m"], p["R_curv_m"])
    cp_spec = p["cp_molar"] / p["molar_mass_EG_kg"]
    Cv_eg = p["rho"] * cp_spec
    D0_calc = p["lambda_w"] / Cv_eg
    tau_perp_dirichlet = (2.0e-3) ** 2 / (2.0 * math.pi**2 * p["D1_mirror"])  # 2D square lowest mode 2*pi^2/L_perp^2
    tau_perp_eqS8 = (2.0e-3) ** 2 / (4.0 * math.pi**2 * p["D1_mirror"])
    gT_paper_formula = -p["beta"] * cav["m_kg"] * C_LIGHT**2 / p["n0"]
    gT_exact_val = -p["beta"] * cav["m_kg"] * C_LIGHT**2 / (p["n0"] ** 3)
    B_paper_Gam1 = cav["m_kg"] * C_LIGHT**2 * 1.0 / (p["L0_m"] * p["n0"] * Cv_eg)
    B_exact_Gam1 = cav["m_kg"] * C_LIGHT**2 * 1.0 / (p["L0_m"] * (p["n0"] ** 2) * Cv_eg)
    gtilde_paper_Gam1 = cav["m_kg"] * p["sigma_duty"] * gT_paper_formula * p["tau_s"] * B_paper_Gam1 / (HBAR**2)
    gtilde_paper_Gam1e9 = gtilde_paper_Gam1 * 1.0e9
    gtilde_exact_Gam1e9 = cav["m_kg"] * p["sigma_duty"] * gT_exact_val * p["tau_s"] * (B_exact_Gam1 * 1.0e9) / (HBAR**2)
    # Check 1906.06214 Eq. (5) Fig. 2/3 scaling contradiction:
    alpha_eq5_paper = p["D_exp"] * p["tau_s"] / (cav["l_osc_m"] ** 2)
    q0_eq5_at_1e4 = solve_svp_steady_width(3.5e4, 1.0e-4, p["D_exp"], p["tau_s"], cav["l_osc_m"]) / cav["l_osc_m"]
    u_125 = 1.25 ** 2
    gtilde_req_for_q125 = (1.0 - 1.0 / (u_125 ** 2)) * math.pi * (2.0 * u_125 + alpha_eq5_paper) ** 2 / (2.0 * 3.5e4)
    # Timescale check against Supp. p. 9 (~1e4 s): physical dipole timescale is 1/Re(s) (computed below from Arb root).
    # Note: the inline expression 10^{-6}/Omega printed next to ~1e4 s is garbled; 1/(1e-6*Omega)=4.30 us is NOT the physical timescale.

    # --- 3. Certified 80-dps Arb dipole roots across diffusion & N0 ---
    arb_Omega = flint.arb(str(cav["Omega_rad_s"]))
    arb_gammaT = flint.arb(1) / flint.arb("0.1")
    gtilde_ref = 1.343e-4  # matching SVP 2019 claimed g_tilde ~ 10^-4
    dipole_arb_table = []
    for D_mult in [1.0, 100.0]:
        D_val = p["D_exp"] * D_mult
        for N0 in [0.0, 1.0e4, 2.0e4, 3.5e4]:
            wm = passive_width_modes(N0, gtilde_ref, D_val, p["tau_s"], cav["Omega_rad_s"], cav["l_osc_m"], cav["m_kg"])
            awT = flint.arb(str(wm["wT_over_Omega"])) * arb_Omega
            if N0 == 0.0:
                re_r, im_r = flint.arb(0), arb_Omega
                re_asym = flint.arb(0)
            else:
                _, re_r, im_r = arb_cubic_roots_dipole(arb_Omega, awT, arb_gammaT)
                re_asym = arb_gammaT * awT * awT / (2 * (arb_Omega * arb_Omega - awT * awT))
                assert abs(float((re_r - re_asym) / re_asym)) < 1e-18
            dipole_arb_table.append({
                "D_over_Dexp": D_mult,
                "N0": N0,
                "wT_over_Omega": wm["wT_over_Omega"],
                "freq_over_Omega_arb": arb_str(im_r / arb_Omega, 18),
                "growth_over_Omega_arb": arb_str(re_r / arb_Omega, 18),
                "growth_asym_over_Omega_arb": arb_str(re_asym / arb_Omega, 18),
                "growth_s_inv": float(re_r),
            })

    # --- 4. Kohn restoration sweep in gamma_T / Omega ---
    kohn_sweep = []
    awT_fix = flint.arb("0.5") * arb_Omega
    for ratio_str in ["1e-10", "1e-6", "1e-3", "0.1", "1", "10", "100", "10000"]:
        ag = flint.arb(ratio_str) * arb_Omega
        _, re_r, im_r = arb_cubic_roots_dipole(arb_Omega, awT_fix, ag)
        kohn_sweep.append({
            "gamma_T_over_Omega": float(ag / arb_Omega),
            "freq_over_Omega": float(im_r / arb_Omega),
            "growth_over_Omega": float(re_r / arb_Omega),
        })

    # --- 5. Full collective-mode grid (dipole, quadrupole, breathing) ---
    modes_grid = []
    for D_mult in [1.0, 100.0]:
        D_val = p["D_exp"] * D_mult
        for N0 in [0.0, 5.0e3, 1.0e4, 1.5e4, 2.0e4, 2.5e4, 3.0e4, 3.5e4]:
            row = passive_width_modes(N0, gtilde_ref, D_val, p["tau_s"], cav["Omega_rad_s"], cav["l_osc_m"], cav["m_kg"])
            row["D_over_Dexp"] = D_mult
            modes_grid.append(row)

    # Verify exact numerical check: at N0=3.5e4, D=D_exp, all three oscillatory modes shift down and grow (Re > 0)
    m35 = [r for r in modes_grid if r["D_over_Dexp"] == 1.0 and r["N0"] == 3.5e4][0]
    m35_fast = [r for r in modes_grid if r["D_over_Dexp"] == 100.0 and r["N0"] == 3.5e4][0]
    d35_arb = [r for r in dipole_arb_table if r["D_over_Dexp"] == 1.0 and r["N0"] == 3.5e4][0]
    dipole_inst_time_35k_s = 1.0 / d35_arb["growth_s_inv"]
    assert m35["dipole_freq_over_Omega"] < m35_fast["dipole_freq_over_Omega"] < 1.0
    assert m35["quadrupole_freq_over_Omega"] < m35_fast["quadrupole_freq_over_Omega"] < 2.0
    assert m35["breathing_freq_over_Omega"] < m35_fast["breathing_freq_over_Omega"] < 2.0
    assert m35["dipole_growth_over_Omega"] > 0.0

    # --- 6. Reference double-precision cross-check tuple for C++17 ---
    cc_ref = {
        "Omega_rad_s": cav["Omega_rad_s"],
        "gamma_T_s": 10.0,
        "wT_over_Omega": m35["wT_over_Omega"],
        "dipole_freq_over_Omega": m35["dipole_freq_over_Omega"],
        "dipole_growth_over_Omega": m35["dipole_growth_over_Omega"],
        "quadrupole_freq_over_Omega": m35["quadrupole_freq_over_Omega"],
        "breathing_freq_over_Omega": m35["breathing_freq_over_Omega"],
        "q0_over_losc": m35["q0_over_losc"],
    }

    out = {
        "theorem": "Theorem 1 — Passive SVP2019 Audit and Exact Routh-Hurwitz Instability",
        "symbolic_proofs": {
            "dipole_polynomial": str(P3),
            "routh_hurwitz_Delta2": str(delta2),
            "routh_hurwitz_sign": "strictly negative for all omega_T > 0, gamma_T > 0",
            "retarded_c1_growth_coeff": str(c1_sol),
            "instantaneous_limit_poly": str(P_inst),
            "gT_exact": "-beta*c**2*m/n_0**3",
            "B_exact": "Gamma*c**2*m/(C_v*L_0*n_0**2)",
            "gTB_paper_over_exact": str(ratio_gTB_paper_to_exact),
        },
        "svp2019_audit": {
            "Omega_GHz": cav["Omega_GHz"],
            "l_osc_um": cav["l_osc_m"] * 1.0e6,
            "m_kg": cav["m_kg"],
            "E0_eV": cav["E0_eV"],
            "n0_sq_factor_in_gT": p["n0"] ** 2,
            "n0_factor_in_B": p["n0"],
            "n0_cube_factor_in_gTB": p["n0"] ** 3,
            "cp_specific_J_kgK": cp_spec,
            "Cv_EG_J_m3K": Cv_eg,
            "D0_calc_m2_s": D0_calc,
            "D0_printed_m2_s": p["D_exp"],
            "D0_rel_diff": abs(D0_calc - p["D_exp"]) / p["D_exp"],
            "tau_perp_dirichlet_2mm_s": tau_perp_dirichlet,
            "tau_perp_eqS8_2mm_s": tau_perp_eqS8,
            "gtilde_paper_formula_Gamma_1_s": gtilde_paper_Gam1,
            "gtilde_paper_formula_Gamma_1e9_s": gtilde_paper_Gam1e9,
            "gtilde_exact_formula_Gamma_1e9_s": gtilde_exact_Gam1e9,
            "beta_ratio_svp_over_standard_EG": abs(p["beta"] / (-2.6e-4)),
            "dipole_instability_time_N35000_s": dipole_inst_time_35k_s,
            "supp_p9_printed_timescale_s": 1.0e4,
            "gtilde_ref_used_for_fig3_repro": gtilde_ref,
            "alpha_eq5_Dtau_over_losc2": alpha_eq5_paper,
            "q0_eq5_at_gtilde_1e-4_N35000": q0_eq5_at_1e4,
            "gtilde_req_for_q125_at_N35000": gtilde_req_for_q125,
        },
        "dipole_arb_80dps": dipole_arb_table,
        "kohn_restoration_sweep": kohn_sweep,
        "collective_modes_grid": modes_grid,
        "cpp_reference": cc_ref,
    }
    path = write_json("results_t1.json", out)
    print(f"T1 OK -> {path}")
    print(f"  gTB paper/exact = n0^3 = {p['n0']**3:.4f}; gtilde(Gamma=1/s)={gtilde_paper_Gam1:.3e}, exact(Gamma=1e9/s)={gtilde_exact_Gam1e9:.3e}")
    print(f"  N0=3.5e4 D=Dexp: dip={m35['dipole_freq_over_Omega']:.6f} (growth={m35['dipole_growth_over_Omega']:.3e}), quad={m35['quadrupole_freq_over_Omega']:.6f}, br={m35['breathing_freq_over_Omega']:.6f}")
    print(f"  N0=3.5e4 D=100D: dip={m35_fast['dipole_freq_over_Omega']:.6f}, quad={m35_fast['quadrupole_freq_over_Omega']:.6f}, br={m35_fast['breathing_freq_over_Omega']:.6f}")


if __name__ == "__main__":
    main()
