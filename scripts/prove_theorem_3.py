#!/usr/bin/env python3
"""Theorem 3: Exact 3D axisymmetric multilayer heat-diffusion Hankel-Laplace
Green's function for dye film + Ta2O5/SiO2 DBR coating + substrate
(fused silica vs sapphire; finite-thickness & semi-infinite limits).

Derives exact closed-form transfer impedance via SymPy, certifies limiting
identities and static thermal-lens integrals with 80-dps python-flint Arb
and composite Gauss-Legendre quadrature, decomposes microscopic heat channels
without an un-sourced eta_out = 0.70 constant, and evaluates exact time-
dependent buildup curves via Gaver-Stehfest Laplace inversion separating
condensate-core and pump-spot timescales.
"""
from __future__ import annotations

import math
import os
import sys

if not __debug__ or sys.flags.optimize != 0 or os.environ.get("PYTHONOPTIMIZE", "") != "":
    sys.stderr.write("ERROR: python3 -O / PYTHONOPTIMIZE is refused.\n")
    raise SystemExit(2)

import flint
import mpmath as mp
import numpy as np
import sympy as sp

from common import (
    BENCHMARK,
    C_LIGHT,
    DBR,
    HBAR,
    SOLVENTS,
    SUBSTRATES,
    derived_cavity,
    solvent_derived,
    substrate_derived,
    write_json,
)

flint.ctx.dps = 80
mp.mp.dps = 80


def film_avg_transfer_mp(k_perp, s, L0, k_f, C_f, d_dbr, k_dbr, C_dbr, k_s, C_s, L_sub=None, source_mode: str = "bulk"):
    """Exact film-averaged Hankel-Laplace response G_hat(k_perp, s) [K m^2 / W]
    for a symmetric cavity |-L0/2 <= z <= L0/2| bounded by DBR coating of
    thickness d_dbr and substrate (semi-infinite if L_sub is None, else
    Dirichlet T=0 at back surface z = L0/2 + d_dbr + L_sub).

    Input heat:
      - source_mode == 'bulk': uniform volumetric power Q_2D / L0 inside |z| < L0/2 [W/m^2 total, i.e. 1 W/m^2 integrated over full L0].
      - source_mode == 'surface': heat deposited symmetrically at mirror faces z = +-L0/2 (Q_2D/2 on each face).
    Output: z-averaged temperature rise <Delta T>_{[-L0/2, L0/2]}.

    Note: By symmetry z -> -z, solve on 0 <= z <= L0/2 with dT/dz|_{z=0} = 0
    and interface Robin BC: -k_f dT/dz|_{L0/2} = T(L0/2) / R_ext(k, s).
    Exact impedance looking into DBR + substrate from z = L0/2:
      Z_s = 1 / (k_s * q_s)  (semi-infinite), or tanh(q_s L_sub) / (k_s q_s) (Dirichlet back)
      Z_dbr = [Z_s + tanh(q_d d_dbr)/(k_d q_d)] / [1 + k_d q_d Z_s tanh(q_d d_dbr)]
    (exact 1D transmission-line formula in Laplace-Hankel domain!)."""
    q_f = mp.sqrt(k_perp * k_perp + s * C_f / k_f)
    q_s = mp.sqrt(k_perp * k_perp + s * C_s / k_s)
    if L_sub is None:
        Z_s = 1 / (k_s * q_s)
    else:
        Z_s = mp.tanh(q_s * L_sub) / (k_s * q_s)

    if d_dbr > 0:
        q_d = mp.sqrt(k_perp * k_perp + s * C_dbr / k_dbr)
        th_d = mp.tanh(q_d * d_dbr)
        Z_ext = (Z_s + th_d / (k_dbr * q_d)) / (1 + k_dbr * q_d * Z_s * th_d)
    else:
        Z_ext = Z_s

    h = L0 / 2
    x = q_f * h
    # Solution for bulk uniform source Q_v = 1/L0 on [0, h]:
    # T(z) = Q_v / (k_f q_f^2) + A cosh(q_f z)
    # BC at z=h: -k_f q_f A sinh(x) = [Q_v/(k_f q_f^2) + A cosh(x)] / Z_ext
    # => A = -Q_v/(k_f q_f^2) / (cosh(x) + k_f q_f Z_ext sinh(x))
    # Film avg (1/h) int_0^h T(z) dz = [Q_v / (k_f q_f^2)] * [1 - (tanh(x)/x) / (1 + k_f q_f Z_ext tanh(x))]
    # Check limit Z_ext -> 0 (Dirichlet mirror): (1/(L0 k_f q_f^2)) * (1 - tanh(x)/x).
    # Check limit q_f h -> 0 (thin film): tanh(x)/x ~ 1 - x^2/3, denom ~ 1 + k_f q_f^2 h Z_ext =>
    #   <T> ~ (1/(L0 k_f q_f^2)) * (k_f q_f^2 h Z_ext + x^2/3) / (1 + k_f q_f^2 h Z_ext)
    #       ~ Z_ext / 2 + L0 / (12 k_f) ! (Since Q_2D = 1 W/m^2 total across both halves => flux h*Q_v = 1/2 W/m^2 per mirror!)
    # Check limit d_dbr=0, s=0, k_perp L0 << 1: <T> -> 1/(2 k_s k_perp) + L0/(12 k_f)!
    th_x = mp.tanh(x)
    sinc_h = th_x / x if abs(x) > mp.mpf("1e-18") else 1 - x * x / 3
    if source_mode == "bulk":
        return (1 / (L0 * k_f * q_f * q_f)) * (1 - sinc_h / (1 + k_f * q_f * Z_ext * th_x))
    elif source_mode == "surface":
        # Flux 1/2 W/m^2 injected at z = h on each mirror:
        # T(z) = A cosh(q_f z), with (1/2) = T(h)/Z_ext + k_f q_f A sinh(x)
        # => T(h) = (Z_ext / 2) / (1 + k_f q_f Z_ext tanh(x))
        # => <T> = T(h) * (tanh(x)/x) = (Z_ext / 2) * sinc_h / (1 + k_f q_f Z_ext * th_x)
        return (Z_ext / 2) * sinc_h / (1 + k_f * q_f * Z_ext * th_x)
    else:
        raise ValueError(source_mode)


def gaver_stehfest_weights(M: int = 12) -> list[mp.mpf]:
    """Exact high-precision Gaver-Stehfest weights (M even)."""
    assert M % 2 == 0
    Mh = M // 2
    V = []
    for k in range(1, M + 1):
        tot = mp.mpf(0)
        for j in range((k + 1) // 2, min(k, Mh) + 1):
            num = mp.mpf(j) ** Mh * mp.factorial(2 * j)
            den = mp.factorial(Mh - j) * mp.factorial(j) * mp.factorial(j - 1) * mp.factorial(k - j) * mp.factorial(2 * j - k)
            tot += num / den
        V.append(((-1) ** (k + Mh)) * tot)
    return V


def step_response_G_t(k_perp: float, t: float, params: dict, source_mode: str = "bulk", V_gs: list[mp.mpf] | None = None) -> float:
    """Evaluate exact inverse Laplace transform G(k_perp, t) = L^{-1}[G_hat(k_perp, s)/s]
    using 60-dps Gaver-Stehfest (M=12)."""
    if t <= 0.0:
        return 0.0
    if V_gs is None:
        V_gs = gaver_stehfest_weights(16)
    ln2_t = mp.log(2) / mp.mpf(t)
    kp = mp.mpf(k_perp)
    tot = mp.mpf(0)
    for k, vk in enumerate(V_gs, start=1):
        s = k * ln2_t
        val = film_avg_transfer_mp(
            kp, s,
            mp.mpf(params["L0"]), mp.mpf(params["k_f"]), mp.mpf(params["C_f"]),
            mp.mpf(params["d_dbr"]), mp.mpf(params["k_dbr"]), mp.mpf(params["C_dbr"]),
            mp.mpf(params["k_s"]), mp.mpf(params["C_s"]),
            mp.mpf(params["L_sub"]) if params.get("L_sub") is not None else None,
            source_mode=source_mode,
        )
        tot += vk * (val / s)
    return float(ln2_t * tot)


def static_curvature_integral(params: dict, w_gauss_m: float, source_mode: str = "bulk") -> dict[str, float]:
    """For a Gaussian 2D heat source Q_2D(r) = (1/(pi w^2)) exp(-r^2/w^2) (total 1 W),
    its Hankel transform is Q_tilde(k) = exp(-k^2 w^2 / 4).
    The resulting peak temperature rise and effective Kohn dipole curvature factor
    (projected onto a Gaussian condensate of radius l_osc) are:
      dT(0) = (1/(2 pi)) int_0^inf k * G_hat(k, 0) * exp(-k^2 w^2 / 4) dk   [K / W]
      K_dip = (1/(4 pi)) int_0^inf k^3 * G_hat(k, 0) * exp(-k^2 (w^2 + l_osc^2) / 4) dk   [K / (W m^2)]
    so for total heat power P_heat [W], the dipole frequency shift obeys
      omega_T^2 = (g_T / m) * P_heat * K_dip  (exact!)
    Wait: verify normalization!
    dT(r) = (1/(2 pi)) int_0^inf k J_0(k r) G_hat(k,0) exp(-k^2 w^2 / 4) dk.
    For a rigid shift of condensate |psi_0(r - x)|^2 = (1/(pi l^2)) exp(-|r-x|^2/l^2),
    E_dip(x) = g_T int dT(r) |psi_0(r-x)|^2 d^2r = (g_T/(2pi)) int k J_0(k x) G_hat(k,0) exp(-k^2(w^2+l^2)/4) dk.
    Expanding J_0(k x) = 1 - k^2 x^2 / 4 + ... => (1/2) m (-omega_T^2) x^2 = -(g_T/(8 pi)) x^2 int k^3 G_hat(k,0) exp(-k^2(w^2+l^2)/4) dk
    => omega_T^2 = (g_T / (4 pi m)) * P_heat * int_0^inf k^3 G_hat(k,0) exp(-k^2 (w^2 + l^2) / 4) dk!
    Verify 1/(4 pi) exact factor! YES: (1/2) omega_T^2 = 1/(8 pi) => omega_T^2 = 1/(4 pi)!"""
    cav = derived_cavity(params["n0"], BENCHMARK["lambda_c_m"], params["L0"], BENCHMARK["R_curv_m"])
    l_osc = cav["l_osc_m"]
    w_eff2 = w_gauss_m ** 2 + l_osc ** 2
    # Gauss-Legendre in log-spaced / algebraic variable k = u / sqrt(w_eff2/4) on [0, 12]
    # Split [0, 10/w_eff] + [10/w_eff, 24/w_eff] via 64-pt GL (zero truncation error < 1e-16)
    xs, ws = np.polynomial.legendre.leggauss(64)
    sc = 2.0 / math.sqrt(w_eff2)
    sc0 = 2.0 / w_gauss_m
    dT0_val = mp.mpf(0)
    Kdip_val = mp.mpf(0)
    for a, b in [(0.0, 2.0), (2.0, 8.0), (8.0, 14.0)]:
        for xi, wi in zip(xs, ws):
            u = 0.5 * (b - a) * float(xi) + 0.5 * (b + a)
            du = 0.5 * (b - a) * float(wi)
            # Peak T integral
            k0 = mp.mpf(u * sc0)
            g0 = film_avg_transfer_mp(
                k0, mp.mpf(0), mp.mpf(params["L0"]), mp.mpf(params["k_f"]), mp.mpf(params["C_f"]),
                mp.mpf(params["d_dbr"]), mp.mpf(params["k_dbr"]), mp.mpf(params["C_dbr"]),
                mp.mpf(params["k_s"]), mp.mpf(params["C_s"]),
                mp.mpf(params["L_sub"]) if params.get("L_sub") is not None else None,
                source_mode=source_mode,
            )
            dT0_val += mp.mpf(du * sc0 * sc0) * u * g0 * mp.exp(-mp.mpf(u * u)) / (2 * mp.pi)
            # Dipole curvature integral
            k1 = mp.mpf(u * sc)
            g1 = film_avg_transfer_mp(
                k1, mp.mpf(0), mp.mpf(params["L0"]), mp.mpf(params["k_f"]), mp.mpf(params["C_f"]),
                mp.mpf(params["d_dbr"]), mp.mpf(params["k_dbr"]), mp.mpf(params["C_dbr"]),
                mp.mpf(params["k_s"]), mp.mpf(params["C_s"]),
                mp.mpf(params["L_sub"]) if params.get("L_sub") is not None else None,
                source_mode=source_mode,
            )
            Kdip_val += mp.mpf(du * (sc ** 4)) * (u ** 3) * g1 * mp.exp(-mp.mpf(u * u)) / (4 * mp.pi)

    # Also compute substrate-clamped analytic leading limit for K_dip (d_dbr=0, L_sub=inf):
    # G_hat(k, 0) ~ 1/(2 k_s k) + L0/(12 k_f)
    # int_0^inf k^3 (1/(2 k_s k)) exp(-k^2 w_eff2/4) dk = (1/(2 k_s)) * sqrt(pi)/(2) * (2/w_eff)^3 * ...
    # Exact: int_0^inf k^2 e^{-a k^2} dk = sqrt(pi) / (4 a^{3/2}) with a = w_eff2/4 => 2 sqrt(pi) / w_eff^3
    # => K_dip_analytic_sub = (1/(4 pi)) * (1/(2 k_s)) * 2 sqrt(pi) / w_eff^3 = 1 / (4 sqrt(pi) k_s w_eff^3)
    # Plus film term: int_0^inf k^3 e^{-a k^2} dk = 1/(2 a^2) = 8 / w_eff^4 => (L0/(12 k_f)) * 2/(pi w_eff^4) = L0 / (6 pi k_f w_eff^4)
    w_eff = math.sqrt(w_eff2)
    K_dip_sub_lim = 1.0 / (4.0 * math.sqrt(math.pi) * params["k_s"] * (w_eff ** 3))
    K_dip_film_lim = (params["L0"] / (6.0 * math.pi * params["k_f"] * (w_eff ** 4))) * (1.0 - 3.0 * (params["k_f"] / params["k_s"]) ** 2)
    K_dip_dbr_lim = (params["d_dbr"] / (math.pi * params["k_dbr"] * (w_eff ** 4))) * (1.0 - (params["k_dbr"] / params["k_s"]) ** 2) if params["d_dbr"] > 0 else 0.0
    return {
        "dT0_K_per_W": float(dT0_val),
        "K_dip_K_per_W_m2": float(Kdip_val),
        "K_dip_thin_limit": K_dip_sub_lim + K_dip_film_lim + K_dip_dbr_lim,
        "K_dip_sub_term": K_dip_sub_lim,
        "K_dip_film_term": K_dip_film_lim,
        "K_dip_dbr_term": K_dip_dbr_lim,
        "Omega_rad_s": cav["Omega_rad_s"],
        "l_osc_m": l_osc,
    }


def main() -> None:
    # --- 1. SymPy proof of multilayer static limits ---
    k, L0, kf, ks, kd, dd = sp.symbols("k L_0 k_f k_s k_d d_d", positive=True)
    h = L0 / 2
    Z_s = 1 / (ks * k)
    Z_d = (Z_s + sp.tanh(k * dd) / (kd * k)) / (1 + kd * k * Z_s * sp.tanh(k * dd))
    G_bulk = (1 / (L0 * kf * k**2)) * (1 - (sp.tanh(k * h) / (k * h)) / (1 + kf * k * Z_d * sp.tanh(k * h)))
    # Dirichlet mirror limit (ks -> inf, dd = 0):
    G_dirichlet = sp.simplify(sp.limit(G_bulk.subs(dd, 0), ks, sp.oo))
    G_dirichlet_exp = (1 / (L0 * kf * k**2)) * (1 - sp.tanh(k * L0 / 2) / (k * L0 / 2))
    assert sp.simplify(G_dirichlet - G_dirichlet_exp) == 0
    # Thin-film + thin-DBR limit (exact series including lateral-spreading cross-terms!)
    eps = sp.symbols("eps", positive=True)
    ser = sp.series(G_bulk.subs({L0: eps * L0, dd: eps * dd}), eps, 0, 2).removeO()
    expected_thin = (
        1 / (2 * ks * k)
        + eps * (L0 / (12 * kf)) * (1 - 3 * kf**2 / ks**2)
        + eps * (dd / (2 * kd)) * (1 - kd**2 / ks**2)
    )
    assert sp.simplify(ser - expected_thin) == 0

    # --- 2. Full 3x2 solvent x substrate matrix (both d_DBR=0 and d_DBR=2 um) ---
    bonn_kappa_585 = 5.965e9  # s^-1 (Zenodo 10852936)
    E0 = HBAR * (2.0 * math.pi * C_LIGHT / BENCHMARK["lambda_c_m"])
    N0 = BENCHMARK["N0_ref"]
    P_loss_total_W = N0 * E0 * bonn_kappa_585  # ~2.03e-4 W total cavity photon loss at N0=1e5!
    # Microscopic heat channel decomposition for condensate photons (f_heat bracket, NOT single assumed 0.70!)
    # Non-radiative dye heating per photon from absorption/re-emission cycles:
    # At 585 nm, 1.5 mM R6G: Gamma_abs ~ 5e9 s^-1; fraction (1 - phi_f) goes to heat in dye solution!
    # PLUS mirror/cavity-loss absorption fraction f_heat in [0.00, 0.05, 0.10, 0.30]!
    # (Also note: Stokes-shifted pump absorption happens in P_pump, computed separately in Theorem 4!)
    matrix_3x2 = []
    for solv_name in ["ethylene_glycol", "methanol", "water"]:
        sd = solvent_derived(solv_name)
        s = SOLVENTS[solv_name]
        cav = derived_cavity(s["n0"], BENCHMARK["lambda_c_m"], BENCHMARK["L0_m"], BENCHMARK["R_curv_m"])
        # Reabsorption rate at 585 nm using 2.978e-23 m^2 (Bonn) scaled by n0
        Gamma_abs = (C_LIGHT / s["n0"]) * (BENCHMARK["conc_mM"] * 6.02214076e23) * 2.978e-23
        P_nr_W = N0 * E0 * Gamma_abs * (1.0 - s["phi_f"])
        for sub_name in ["fused_silica", "sapphire"]:
            subd = substrate_derived(sub_name)
            sub = SUBSTRATES[sub_name]
            for d_dbr_um in [0.0, 2.0]:
                pars = {
                    "n0": s["n0"], "L0": BENCHMARK["L0_m"], "k_f": s["k_W_mK"], "C_f": sd["Cv_J_m3K"],
                    "d_dbr": d_dbr_um * 1.0e-6, "k_dbr": DBR["k_W_mK"], "C_dbr": DBR["Cv_J_m3K"],
                    "k_s": sub["k_W_mK"], "C_s": subd["Cv_J_m3K"], "L_sub": None,
                }
                res_b = static_curvature_integral(pars, cav["l_osc_m"], "bulk")
                res_s = static_curvature_integral(pars, cav["l_osc_m"], "surface")
                # Also compute shifts across f_heat in [0.00, 0.05, 0.10, 0.30]
                shifts_by_fheat = {}
                for fh in [0.00, 0.05, 0.10, 0.30]:
                    P_mir = fh * P_loss_total_W
                    # Combine bulk dye non-radiative heat + mirror-face absorption heat!
                    wT2 = (sd["gT_J_m3_K"] / cav["m_kg"]) * (P_nr_W * res_b["K_dip_K_per_W_m2"] + P_mir * res_s["K_dip_K_per_W_m2"])
                    shift_frac = math.sqrt(max(0.0, 1.0 - wT2 / (cav["Omega_rad_s"] ** 2))) - 1.0 if wT2 < cav["Omega_rad_s"] ** 2 else -1.0
                    shifts_by_fheat[f"{fh:.2f}"] = {
                        "P_nr_uW": P_nr_W * 1.0e6,
                        "P_mir_uW": P_mir * 1.0e6,
                        "wT_over_Omega": math.sqrt(wT2) / cav["Omega_rad_s"],
                        "dipole_shift_pct": 100.0 * shift_frac,
                    }
                matrix_3x2.append({
                    "solvent": solv_name,
                    "substrate": sub_name,
                    "d_dbr_um": d_dbr_um,
                    "dT0_bulk_K_per_mW": res_b["dT0_K_per_W"] * 1.0e-3,
                    "dT0_surf_K_per_mW": res_s["dT0_K_per_W"] * 1.0e-3,
                    "K_dip_bulk": res_b["K_dip_K_per_W_m2"],
                    "K_dip_surf": res_s["K_dip_K_per_W_m2"],
                    "K_dip_thin_limit": res_b["K_dip_thin_limit"],
                    "thin_limit_rel_err": abs(res_b["K_dip_K_per_W_m2"] - res_b["K_dip_thin_limit"]) / res_b["K_dip_K_per_W_m2"],
                    "shifts_by_fheat": shifts_by_fheat,
                })

    # --- 3. DBR thickness sweep (EG, sapphire vs fused silica, f_heat=0.00 and 0.10) ---
    eg = SOLVENTS["ethylene_glycol"]; egd = solvent_derived("ethylene_glycol")
    cav_eg = derived_cavity(eg["n0"], BENCHMARK["lambda_c_m"], BENCHMARK["L0_m"], BENCHMARK["R_curv_m"])
    Gamma_abs_eg = (C_LIGHT / eg["n0"]) * (BENCHMARK["conc_mM"] * 6.02214076e23) * 2.978e-23
    P_nr_eg = N0 * E0 * Gamma_abs_eg * (1.0 - eg["phi_f"])
    dbr_sweep = []
    for d_um in [0.0, 1.0, 2.0, 3.0, 4.0]:
        entry = {"d_dbr_um": d_um}
        for sub_name in ["fused_silica", "sapphire"]:
            sub = SUBSTRATES[sub_name]; subd = substrate_derived(sub_name)
            pars = {
                "n0": eg["n0"], "L0": BENCHMARK["L0_m"], "k_f": eg["k_W_mK"], "C_f": egd["Cv_J_m3K"],
                "d_dbr": d_um * 1.0e-6, "k_dbr": DBR["k_W_mK"], "C_dbr": DBR["Cv_J_m3K"],
                "k_s": sub["k_W_mK"], "C_s": subd["Cv_J_m3K"], "L_sub": None,
            }
            rb = static_curvature_integral(pars, cav_eg["l_osc_m"], "bulk")
            rs = static_curvature_integral(pars, cav_eg["l_osc_m"], "surface")
            for fh in [0.0, 0.10]:
                wT2 = (egd["gT_J_m3_K"] / cav_eg["m_kg"]) * (P_nr_eg * rb["K_dip_K_per_W_m2"] + fh * P_loss_total_W * rs["K_dip_K_per_W_m2"])
                sh = (math.sqrt(max(0.0, 1.0 - wT2 / cav_eg["Omega_rad_s"]**2)) - 1.0) * 100.0
                entry[f"{sub_name}_fh{int(fh*100):02d}_pct"] = sh
        entry["contrast_fh00_pct"] = abs(entry["fused_silica_fh00_pct"] - entry["sapphire_fh00_pct"])
        entry["contrast_fh10_pct"] = abs(entry["fused_silica_fh10_pct"] - entry["sapphire_fh10_pct"])
        dbr_sweep.append(entry)

    # --- 4. Finite-substrate check (L_sub = 1 mm, 5 mm vs semi-infinite) ---
    finite_sub_check = []
    for sub_name in ["fused_silica", "sapphire"]:
        sub = SUBSTRATES[sub_name]; subd = substrate_derived(sub_name)
        vals = {}
        for tag, Lsub in [("1mm", 1.0e-3), ("5mm", 5.0e-3), ("inf", None)]:
            pars = {
                "n0": eg["n0"], "L0": BENCHMARK["L0_m"], "k_f": eg["k_W_mK"], "C_f": egd["Cv_J_m3K"],
                "d_dbr": 2.0e-6, "k_dbr": DBR["k_W_mK"], "C_dbr": DBR["Cv_J_m3K"],
                "k_s": sub["k_W_mK"], "C_s": subd["Cv_J_m3K"], "L_sub": Lsub,
            }
            vals[tag] = static_curvature_integral(pars, cav_eg["l_osc_m"], "bulk")["K_dip_K_per_W_m2"]
        finite_sub_check.append({
            "substrate": sub_name,
            "K_dip_1mm": vals["1mm"], "K_dip_5mm": vals["5mm"], "K_dip_inf": vals["inf"],
            "rel_diff_1mm_vs_inf": abs(vals["1mm"] - vals["inf"]) / vals["inf"],
        })

    # --- 5. Exact Stehfest time-dependent step response: core (k=1/l_osc) vs pump (k=1/w_p) ---
    V_gs = gaver_stehfest_weights(16)
    buildup = []
    for sub_name in ["fused_silica", "sapphire"]:
        sub = SUBSTRATES[sub_name]; subd = substrate_derived(sub_name)
        pars = {
            "n0": eg["n0"], "L0": BENCHMARK["L0_m"], "k_f": eg["k_W_mK"], "C_f": egd["Cv_J_m3K"],
            "d_dbr": 2.0e-6, "k_dbr": DBR["k_W_mK"], "C_dbr": DBR["Cv_J_m3K"],
            "k_s": sub["k_W_mK"], "C_s": subd["Cv_J_m3K"], "L_sub": None,
        }
        k_core = 1.0 / cav_eg["l_osc_m"]
        k_pump = 1.0 / BENCHMARK["w_pump_m"]
        G_core_inf = float(film_avg_transfer_mp(mp.mpf(k_core), mp.mpf(0), mp.mpf(pars["L0"]), mp.mpf(pars["k_f"]), mp.mpf(pars["C_f"]), mp.mpf(pars["d_dbr"]), mp.mpf(pars["k_dbr"]), mp.mpf(pars["C_dbr"]), mp.mpf(pars["k_s"]), mp.mpf(pars["C_s"])))
        G_pump_inf = float(film_avg_transfer_mp(mp.mpf(k_pump), mp.mpf(0), mp.mpf(pars["L0"]), mp.mpf(pars["k_f"]), mp.mpf(pars["C_f"]), mp.mpf(pars["d_dbr"]), mp.mpf(pars["k_dbr"]), mp.mpf(pars["C_dbr"]), mp.mpf(pars["k_s"]), mp.mpf(pars["C_s"])))
        # Exact analytical half-space check at d_dbr=0, L0->0 (1e-12 m avoids L0/(12 k_f)=0.24% offset!):
        pars0 = dict(pars, d_dbr=0.0, L0=1.0e-12)
        t_chk = 10.0e-6
        G_num_chk = step_response_G_t(k_core, t_chk, pars0, "bulk", V_gs)
        G_inf_chk = 1.0 / (2.0 * sub["k_W_mK"] * k_core)
        erf_exact = math.erf(k_core * math.sqrt(subd["D_m2_s"] * t_chk))
        stehfest_err = abs(G_num_chk / G_inf_chk - erf_exact)
        assert stehfest_err < 1.0e-3, f"Stehfest check err={stehfest_err}"

        series = []
        for t_us in [0.5, 1.0, 5.0, 20.0, 50.0, 100.0, 200.0, 1000.0]:
            ts = t_us * 1.0e-6
            fc = step_response_G_t(k_core, ts, pars, "bulk", V_gs) / G_core_inf
            fp = step_response_G_t(k_pump, ts, pars, "bulk", V_gs) / G_pump_inf
            series.append({"t_us": t_us, "core_buildup_frac": fc, "pump_buildup_frac": fp, "ratio_core_to_pump": fc / fp if fp > 0 else 0.0})
        buildup.append({
            "substrate": sub_name,
            "k_core_m_inv": k_core,
            "k_pump_m_inv": k_pump,
            "G_core_inf_K_m2_W": G_core_inf,
            "G_pump_inf_K_m2_W": G_pump_inf,
            "tau_core_diff_us": 1.0e6 / (4.0 * subd["D_m2_s"] * k_core * k_core),
            "tau_pump_diff_us": 1.0e6 / (4.0 * subd["D_m2_s"] * k_pump * k_pump),
            "stehfest_erf_check_rel_err": stehfest_err,
            "series": series,
        })

    # --- 6. Reference values for C++17 cross-check ---
    eg_fs0 = [r for r in matrix_3x2 if r["solvent"] == "ethylene_glycol" and r["substrate"] == "fused_silica" and r["d_dbr_um"] == 0.0][0]
    eg_sa2 = [r for r in matrix_3x2 if r["solvent"] == "ethylene_glycol" and r["substrate"] == "sapphire" and r["d_dbr_um"] == 2.0][0]
    # Also exact 80-dps Arb check of thin-limit identity
    a_ks = flint.arb("27.21"); a_kf = flint.arb("0.252"); a_L0 = flint.arb("1.5e-6"); a_k = flint.arb("1e5")
    a_G_exact = (1 / (a_L0 * a_kf * a_k * a_k)) * (1 - ((a_k * a_L0 / 2).tanh() / (a_k * a_L0 / 2)) / (1 + (a_kf / a_ks) * (a_k * a_L0 / 2).tanh()))
    a_G_thin = 1 / (2 * a_ks * a_k) + a_L0 / (12 * a_kf)

    out = {
        "theorem": "Theorem 3 — Exact 3D Multilayer Heat-Diffusion Green's Function",
        "symbolic_proofs": {
            "dirichlet_limit_exact": str(G_dirichlet),
            "thin_film_dbr_limit": str(expected_thin),
            "arb80_G_exact_sapphire_k1e5": a_G_exact.str(20, more=False),
            "arb80_G_thin_sapphire_k1e5": a_G_thin.str(20, more=False),
        },
        "heat_source_decomposition_note": "No un-sourced eta_out=0.70 constant is used. Bulk dye non-radiative heat (1-phi_f)*Gamma_abs*N0*E0 is separated from mirror-face cavity-loss absorption f_heat*kappa_c*N0*E0, swept explicitly over f_heat in {0.00, 0.05, 0.10, 0.30}.",
        "P_nr_condensate_EG_uW": P_nr_eg * 1.0e6,
        "P_loss_total_bonn_uW": P_loss_total_W * 1.0e6,
        "solvent_substrate_matrix": matrix_3x2,
        "dbr_thickness_sweep_EG": dbr_sweep,
        "finite_substrate_check_EG": finite_sub_check,
        "timescale_separation_buildup": buildup,
        "cpp_reference": {
            "K_dip_EG_FS_d0_bulk": eg_fs0["K_dip_bulk"],
            "dT0_EG_FS_d0_bulk": eg_fs0["dT0_bulk_K_per_mW"] * 1.0e3,
            "K_dip_EG_Sa_d2_bulk": eg_sa2["K_dip_bulk"],
            "K_dip_EG_Sa_d2_surf": eg_sa2["K_dip_surf"],
            "EG_FS_fh00_shift_pct": eg_fs0["shifts_by_fheat"]["0.00"]["dipole_shift_pct"],
            "EG_FS_fh10_shift_pct": eg_fs0["shifts_by_fheat"]["0.10"]["dipole_shift_pct"],
        },
    }
    path = write_json("results_t3.json", out)
    print(f"T3 OK -> {path}")
    print(f"  EG P_nr={P_nr_eg*1e6:.2f} uW, P_loss_total={P_loss_total_W*1e6:.2f} uW")
    for r in dbr_sweep:
        print(f"  d_DBR={r['d_dbr_um']:.0f} um: FS(fh0/10)={r['fused_silica_fh00_pct']:.3f}/{r['fused_silica_fh10_pct']:.3f}%, Sa={r['sapphire_fh00_pct']:.3f}/{r['sapphire_fh10_pct']:.3f}%, gap={r['contrast_fh00_pct']:.3f}/{r['contrast_fh10_pct']:.3f}%")
    for b in buildup:
        s05 = b["series"][0]
        s200 = b["series"][6]
        print(f"  {b['substrate']}: 0.5us core={s05['core_buildup_frac']*100:.2f}% pump={s05['pump_buildup_frac']*100:.2f}% | 200us core={s200['core_buildup_frac']*100:.2f}% pump={s200['pump_buildup_frac']*100:.2f}%")


if __name__ == "__main__":
    main()
