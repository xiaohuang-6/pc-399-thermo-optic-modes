#!/usr/bin/env python3
"""Theorem 5: Rigorous Fisher Information / Cramer-Rao Lower Bound (CRLB) for
experimental resolvability of PC-399 collective-mode shifts.

Computes:
  1. Readout A — Finite-window Poisson photon-counting ringdown spectroscopy:
     mu(t) = b0 + A0 * exp(-2 gamma t) * [1 + V cos(omega t + phi)]
     Full 5x5 FIM inversion over theta = (omega, gamma, phi, A0, b0) — NOT
     fixing nuisance parameters — vs fixed-phase bound, across gamma*T_obs,
     visibility V, and background ratio b0/A0.
  2. Readout B — Spectral Lorentzian peak-centroid Poisson CRLB:
     SymPy exact proof sigma_omega = sqrt(2) * gamma / sqrt(N_det) for a pure
     Lorentzian, plus finite-background / spectral-binning numerical FIM.
  3. Full 4-run differential error propagation:
     Delta_diff = (w_FS^cond - w_FS^ref) - (w_Sa^cond - w_Sa^ref)
     sigma_diff = sqrt(s_FS,c^2 + s_FS,r^2 + s_Sa,c^2 + s_Sa,r^2 + s_sys^2)
     using the actual coupled shifts and dampings from Theorem 4 (results_t4.json)
     for 0.5 us, 1.0 us, 50 us, and 200 us pulses!
"""
from __future__ import annotations

import json
import math
import os
import sys

if not __debug__ or sys.flags.optimize != 0 or os.environ.get("PYTHONOPTIMIZE", "") != "":
    sys.stderr.write("ERROR: python3 -O / PYTHONOPTIMIZE is refused.\n")
    raise SystemExit(2)

import numpy as np
import sympy as sp

from common import DATA_DIR, write_json


def ringdown_poisson_fim(
    omega: float,
    gamma: float,
    phi: float,
    A0: float,
    b0: float,
    V: float,
    T_obs: float,
    n_quad: int = 800,
) -> dict[str, object]:
    """Exact 5x5 Poisson FIM for mu(t) = b0 + A0*exp(-2*gamma*t)*(1 + V*cos(omega*t + phi))
    over t in [0, T_obs], with theta = (omega, gamma, phi, A0, b0).
    Units: [A0] = [b0] = counts / s, [omega] = [gamma] = rad / s, [T_obs] = s.
    Uses composite Simpson/trapezoid rule on >= 800 points (resolving oscillations
    if omega*T_obs is large, we automatically enforce >= 24 pts per cycle)."""
    cycles = omega * T_obs / (2.0 * math.pi)
    n_pts = max(n_quad, int(min(12000, max(800, 24 * math.ceil(cycles)))))
    if n_pts % 2 == 1:
        n_pts += 1
    t = np.linspace(0.0, T_obs, n_pts + 1)
    dt = T_obs / n_pts
    # Simpson weights
    sw = np.ones_like(t)
    sw[1:-1:2] = 4.0
    sw[2:-2:2] = 2.0
    sw *= dt / 3.0

    env = np.exp(-2.0 * gamma * t)
    ph = omega * t + phi
    cs = np.cos(ph)
    sn = np.sin(ph)
    sig = A0 * env * (1.0 + V * cs)
    mu = b0 + sig
    # Partial derivatives w.r.t. (omega, gamma, phi, A0, b0)
    d_om = -A0 * V * env * t * sn
    d_gm = -2.0 * t * sig
    d_ph = -A0 * V * env * sn
    d_A0 = env * (1.0 + V * cs)
    d_b0 = np.ones_like(t)
    J = np.vstack([d_om, d_gm, d_ph, d_A0, d_b0])  # (5, N)
    FIM = (J * (sw / mu)[None, :]) @ J.T
    # Scale parameters to well-conditioned units for inversion: (T_obs, T_obs, 1, A0, A0)
    scales = np.array([1.0 / T_obs, 1.0 / T_obs, 1.0, A0, A0])
    # Scaled FIM = diag(scales) @ FIM @ diag(scales)
    FIM_s = (FIM * scales[:, None]) * scales[None, :]
    cov_s = np.linalg.inv(FIM_s)
    cov = (cov_s * scales[:, None]) * scales[None, :]

    # Total expected signal photons in [0, T_obs]
    N_sig = float(np.sum(sw * sig))
    N_bg = float(b0 * T_obs)
    sigma_om_full = math.sqrt(float(cov[0, 0]))
    sigma_om_fixed_phase = 1.0 / math.sqrt(float(FIM[0, 0]))
    # High-cycle analytic approximation (unknown phi, V<<1, b0=0, gamma*T>>1):
    # I_ww ~ (A0 V^2 / 2) * int_0^inf t^2 e^{-2gt} dt = (A0 V^2 / 2) * 2 / (2g)^3 = A0 V^2 / (8 g^3)
    # I_wp ~ (A0 V^2 / 2) * int_0^inf t e^{-2gt} dt = A0 V^2 / (8 g^2)
    # I_pp ~ (A0 V^2 / 2) * int_0^inf e^{-2gt} dt = A0 V^2 / (4 g)
    # Schur complement: I_ww - I_wp^2 / I_pp = A0 V^2 / (8 g^3) - A0 V^2 / (16 g^3) = A0 V^2 / (16 g^3)!
    # Since N_sig = A0 / (2 g): sigma_om_asym = sqrt(8) * gamma / (V * sqrt(N_sig)) (vs fixed phase: 2 * gamma / (V * sqrt(N_sig))!)
    # CHECK THAT EXACT sqrt(2) PENALTY FOR UNKNOWN PHASE!!
    sigma_om_asym_unk = math.sqrt(8.0) * gamma / (V * math.sqrt(max(N_sig, 1.0)))
    sigma_om_asym_fix = 2.0 * gamma / (V * math.sqrt(max(N_sig, 1.0)))

    return {
        "N_sig": N_sig,
        "N_bg": N_bg,
        "gamma_T_obs": gamma * T_obs,
        "sigma_omega_full_5x5_rad_s": sigma_om_full,
        "sigma_omega_fixed_phase_rad_s": sigma_om_fixed_phase,
        "unknown_phase_penalty_ratio": sigma_om_full / sigma_om_fixed_phase,
        "sigma_omega_asym_unk_rad_s": sigma_om_asym_unk,
        "sigma_omega_asym_fix_rad_s": sigma_om_asym_fix,
        "FIM_5x5_diag": [float(FIM[i, i]) for i in range(5)],
    }


def lorentzian_poisson_fim(gamma_rad_s: float, N_sig: float, bg_per_gamma: float = 0.0, span_in_gamma: float = 20.0, bin_in_gamma: float = 0.1) -> dict[str, float]:
    """Exact binned Poisson FIM for spectral Lorentzian + flat background:
    mu(w) = N_sig * dw * (gamma/pi)/((w - w0)^2 + gamma^2) + bg_per_gamma * dw / gamma."""
    edges = np.arange(-span_in_gamma * gamma_rad_s, span_in_gamma * gamma_rad_s + 0.5 * bin_in_gamma * gamma_rad_s, bin_in_gamma * gamma_rad_s)
    wc = 0.5 * (edges[:-1] + edges[1:])
    dw = np.diff(edges)
    L = (gamma_rad_s / math.pi) / (wc * wc + gamma_rad_s * gamma_rad_s)
    dL_dw0 = 2.0 * wc * (gamma_rad_s / math.pi) / ((wc * wc + gamma_rad_s * gamma_rad_s) ** 2)
    mu = N_sig * L * dw + bg_per_gamma * (dw / gamma_rad_s)
    dmu_dw0 = N_sig * dL_dw0 * dw
    dmu_dN = L * dw
    dmu_dG = N_sig * dw * ((1.0 / math.pi) * (wc * wc - gamma_rad_s * gamma_rad_s) / ((wc * wc + gamma_rad_s * gamma_rad_s) ** 2))
    dmu_dB = dw / gamma_rad_s
    # Note by parity, w0 is orthogonal to (N, gamma, B)!
    I_w0 = float(np.sum((dmu_dw0 ** 2) / mu))
    sig_w0 = 1.0 / math.sqrt(I_w0)
    sig_pure = math.sqrt(2.0) * gamma_rad_s / math.sqrt(N_sig)
    return {
        "N_sig": N_sig,
        "bg_per_gamma": bg_per_gamma,
        "sigma_omega_rad_s": sig_w0,
        "sigma_omega_pure_cont": sig_pure,
        "degradation_factor": sig_w0 / sig_pure,
    }


def main() -> None:
    # --- 1. SymPy exact CRLB identities ---
    # (a) Pure Lorentzian centroid Fisher info: int_{-inf}^{inf} (L'(x))^2 / L(x) dx = 1 / (2 gamma^2)
    x, g = sp.symbols("x gamma", real=True, positive=True)
    L = (g / sp.pi) / (x**2 + g**2)
    norm_L = sp.simplify(sp.integrate(L, (x, -sp.oo, sp.oo)))
    assert norm_L == 1
    I_Lor = sp.simplify(sp.integrate(sp.diff(L, x) ** 2 / L, (x, -sp.oo, sp.oo)))
    assert sp.simplify(I_Lor - 1 / (2 * g**2)) == 0
    # (b) High-cycle Poisson ringdown (V << 1, b0 = 0, gamma*T_obs -> inf):
    #     Schur complement penalty factor = sqrt(2)!
    t = sp.symbols("t", real=True, positive=True)
    I_ww = sp.integrate(t**2 * sp.exp(-2 * g * t), (t, 0, sp.oo))
    I_wp = sp.integrate(t * sp.exp(-2 * g * t), (t, 0, sp.oo))
    I_pp = sp.integrate(sp.exp(-2 * g * t), (t, 0, sp.oo))
    schur = sp.simplify(I_ww - I_wp**2 / I_pp)
    penalty_sq = sp.simplify(I_ww / schur)
    assert penalty_sq == 2

    # --- 2. Load actual coupled shifts & dampings from Theorem 4 ---
    with open(os.path.join(DATA_DIR, "results_t4.json"), encoding="utf-8") as f:
        t4 = json.load(f)

    # --- 3. Readout A: Ringdown FIM across gamma*T_obs & visibility V (fixed realistic N_sig=1e5) ---
    eg_570_fs = [r for r in t4["coupled_runs"] if r["scenario"] == "EG_air_sig1e-21_570nm" and r["substrate"] == "fused_silica"][0]
    Omega_rad_s = 2.0 * math.pi * eg_570_fs["Omega_GHz"] * 1.0e9
    gamma_typ = 2.0 * math.pi * 10.0e6  # 10 MHz typical mode damping (order of T2/T4!)
    ringdown_sweep = []
    for gT_obs in [0.5, 1.0, 2.0, 3.0, 5.0]:
        T_obs = gT_obs / gamma_typ
        # Choose A0 so N_sig = A0/(2 gamma) * (1 - exp(-2 g T)) = 1.0e5
        A0 = 1.0e5 * (2.0 * gamma_typ) / (1.0 - math.exp(-2.0 * gT_obs))
        res = ringdown_poisson_fim(Omega_rad_s, gamma_typ, 0.37, A0, 0.01 * A0, 0.25, T_obs)
        res["gT_obs"] = gT_obs
        res["sigma_over_Omega"] = res["sigma_omega_full_5x5_rad_s"] / Omega_rad_s
        ringdown_sweep.append(res)

    # --- 4. Full 4-run differential error budget across surviving, strictly damped regimes ---
    # Design specifications (explicitly labeled as illustrative design targets, NOT measured apparatus!)
    # Systematic calibration error floor (cavity length/curvature drift between runs): delta_Omega/Omega = 5e-5 (0.005%)
    sys_rel = 5.0e-5
    budget_targets = [
        ("EG_air_sig1e-21_570nm", 0.5),
        ("EG_air_sig1e-21_570nm", 1.0),
        ("EG_air_sig1e-21_570nm", 5.0),
        ("MeOH_air", 50.0),
        ("MeOH_air", 200.0),
    ]
    budgets = []
    for scen_name, t_us in budget_targets:
        fs_run = [r for r in t4["coupled_runs"] if r["scenario"] == scen_name and r["substrate"] == "fused_silica"][0]
        sa_run = [r for r in t4["coupled_runs"] if r["scenario"] == scen_name and r["substrate"] == "sapphire"][0]
        Omega_s = 2.0 * math.pi * fs_run["Omega_GHz"] * 1.0e9
        s_fs = [x for x in fs_run["paired_snapshots"] if abs(x["t_us"] - t_us) < 1e-4][0]
        s_sa = [x for x in sa_run["paired_snapshots"] if abs(x["t_us"] - t_us) < 1e-4][0]
        d_fs = abs(s_fs["dipole_shift_cond_only_pct"]) / 100.0
        d_sa = abs(s_sa["dipole_shift_cond_only_pct"]) / 100.0
        d_diff = abs(s_fs["dipole_shift_cond_only_pct"] - s_sa["dipole_shift_cond_only_pct"]) / 100.0
        gam_fs = s_fs["dipole_damping_s_inv"]
        gam_sa = s_sa["dipole_damping_s_inv"]
        assert s_fs["survival_frac"] > 0.05 and s_sa["survival_frac"] > 0.05, f"Condensate extinct at {scen_name} t={t_us}"
        assert gam_fs > 0.0 and gam_sa > 0.0, f"Expected strictly damped rate at {scen_name} t={t_us} us, got {gam_fs}, {gam_sa}"
        l_fs_1 = lorentzian_poisson_fim(gam_fs, 1.0e6, bg_per_gamma=5.0e4)
        l_sa_1 = lorentzian_poisson_fim(gam_sa, 1.0e6, bg_per_gamma=5.0e4)
        c_spec_fs = (l_fs_1["sigma_omega_rad_s"] / Omega_s) * 1.0e3
        c_spec_sa = (l_sa_1["sigma_omega_rad_s"] / Omega_s) * 1.0e3

        def req_N_5sigma(signal: float, c_var_sum: float, sys_floor: float) -> float | None:
            budget_stat = (signal / 5.0) ** 2 - sys_floor ** 2
            if budget_stat <= 0.0:
                return None
            return c_var_sum / budget_stat

        N_fs_5sig_spec = req_N_5sigma(d_fs, 2.0 * c_spec_fs ** 2, sys_rel)
        N_diff_5sig_spec = req_N_5sigma(d_diff, 2.0 * (c_spec_fs ** 2 + c_spec_sa ** 2), math.sqrt(2.0) * sys_rel)
        A0_fs = 1.0e6 * (2.0 * gam_fs) / (1.0 - math.exp(-6.0))
        A0_sa = 1.0e6 * (2.0 * gam_sa) / (1.0 - math.exp(-6.0))
        r_fs_1 = ringdown_poisson_fim(Omega_s, gam_fs, 0.37, A0_fs, 0.01 * A0_fs, 0.25, 3.0 / gam_fs)
        r_sa_1 = ringdown_poisson_fim(Omega_s, gam_sa, 0.37, A0_sa, 0.01 * A0_sa, 0.25, 3.0 / gam_sa)
        c_rd_fs = (r_fs_1["sigma_omega_full_5x5_rad_s"] / Omega_s) * 1.0e3
        c_rd_sa = (r_sa_1["sigma_omega_full_5x5_rad_s"] / Omega_s) * 1.0e3
        N_fs_5sig_rd = req_N_5sigma(d_fs, 2.0 * c_rd_fs ** 2, sys_rel)
        N_diff_5sig_rd = req_N_5sigma(d_diff, 2.0 * (c_rd_fs ** 2 + c_rd_sa ** 2), math.sqrt(2.0) * sys_rel)

        budgets.append({
            "scenario": scen_name,
            "t_us": t_us,
            "FS_survival_frac": s_fs["survival_frac"],
            "Sa_survival_frac": s_sa["survival_frac"],
            "FS_cond_shift_pct": s_fs["dipole_shift_cond_only_pct"],
            "Sa_cond_shift_pct": s_sa["dipole_shift_cond_only_pct"],
            "diff_contrast_pct": abs(s_fs["dipole_shift_cond_only_pct"] - s_sa["dipole_shift_cond_only_pct"]),
            "FS_damping_MHz": s_fs["dipole_damping_MHz"],
            "Sa_damping_MHz": s_sa["dipole_damping_MHz"],
            "FS_shift_over_HWHM": (d_fs * Omega_s) / gam_fs,
            "spec_N_per_run_5sig_FS": N_fs_5sig_spec,
            "spec_N_per_run_5sig_diff": N_diff_5sig_spec,
            "ringdown_N_per_run_5sig_FS": N_fs_5sig_rd,
            "ringdown_N_per_run_5sig_diff": N_diff_5sig_rd,
            "sigma_diff_spec_at_N1e6_pct": math.sqrt(2.0 * (c_spec_fs**2 + c_spec_sa**2) / 1.0e6 + 2.0 * sys_rel**2) * 100.0,
            "sigma_diff_rd_at_N1e6_pct": math.sqrt(2.0 * (c_rd_fs**2 + c_rd_sa**2) / 1.0e6 + 2.0 * sys_rel**2) * 100.0,
            "SNR_diff_spec_4run_at_N1e6": d_diff / math.sqrt(2.0 * (c_spec_fs**2 + c_spec_sa**2) / 1.0e6 + 2.0 * sys_rel**2),
            "SNR_diff_rd_4run_at_N1e6": d_diff / math.sqrt(2.0 * (c_rd_fs**2 + c_rd_sa**2) / 1.0e6 + 2.0 * sys_rel**2),
        })

    # --- 5. Reference tuple for C++17 5x5 FIM + 5000-trial Poisson MLE Monte Carlo ---
    # Moderate frequency so 5000 MLE trials execute cleanly in ~1 s in C++17 (dimensionless omega*T_obs = 40*pi, gamma*T_obs = 2.0)!
    # Note: dimensionless CRLB sigma(omega * T_obs) depends only on (omega*T_obs, gamma*T_obs, phi, N_sig, b0/A0, V)!
    mc_T = 1.0
    mc_om = 20.0 * 2.0 * math.pi  # 20 cycles in window
    mc_gam = 1.5
    mc_phi = 0.4
    mc_V = 0.5
    mc_N_sig = 2000.0
    mc_A0 = mc_N_sig * (2.0 * mc_gam) / (1.0 - math.exp(-2.0 * mc_gam * mc_T))
    mc_b0 = 0.05 * mc_A0
    mc_ref = ringdown_poisson_fim(mc_om, mc_gam, mc_phi, mc_A0, mc_b0, mc_V, mc_T, n_quad=1200)

    out = {
        "theorem": "Theorem 5 — Exact Ringdown & Spectral Poisson FIM / CRLB with 4-Run Error Propagation",
        "symbolic_proofs": {
            "lorentzian_fisher_info": str(I_Lor),
            "lorentzian_crlb": "sqrt(2) * gamma / sqrt(N_det)",
            "ringdown_unknown_phase_penalty_sq": str(penalty_sq),
            "ringdown_asym_unknown_phase_crlb": "sqrt(8) * gamma / (V * sqrt(N_sig))",
        },
        "design_spec_disclaimer": "All N_sig, visibility V, background b0/A0, spectral bin width, and systematic drift delta_Omega/Omega = 5e-5 are explicitly declared illustrative design specifications, NOT measured experimental apparatus specifications.",
        "ringdown_gTobs_sweep": ringdown_sweep,
        "four_run_differential_budgets": budgets,
        "cpp_mc_reference": {
            "T_obs": mc_T,
            "omega": mc_om,
            "gamma": mc_gam,
            "phi": mc_phi,
            "V": mc_V,
            "A0": mc_A0,
            "b0": mc_b0,
            "N_sig": mc_ref["N_sig"],
            "sigma_omega_full_5x5": mc_ref["sigma_omega_full_5x5_rad_s"],
            "sigma_omega_fixed_phase": mc_ref["sigma_omega_fixed_phase_rad_s"],
        },
    }
    path = write_json("results_t5.json", out)
    print(f"T5 OK -> {path}")
    print(f"  MC ref: CRLB_5x5={mc_ref['sigma_omega_full_5x5_rad_s']:.5f}, fixed_phi={mc_ref['sigma_omega_fixed_phase_rad_s']:.5f}, penalty={mc_ref['unknown_phase_penalty_ratio']:.4f}")
    for b in budgets:
        print(f"  t={b['t_us']:5.1f} us: diff={b['diff_contrast_pct']:.4f}%, FS_shift/HWHM={b['FS_shift_over_HWHM']:.3f}, N_5sig_spec_diff={b['spec_N_per_run_5sig_diff']}, N_5sig_rd_diff={b['ringdown_N_per_run_5sig_diff']}")


if __name__ == "__main__":
    main()
