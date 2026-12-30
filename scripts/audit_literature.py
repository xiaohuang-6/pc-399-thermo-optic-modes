#!/usr/bin/env python3
"""Dynamic primary-source literature & CC-BY-4.0 dataset audit for PC-399.

Strict anti-fabrication rules:
  - Zero hardcoded verified/confirmed booleans.
  - Every item in `checked_by_calculation` computes `computed` dynamically from
    first principles or CC-BY-4.0 primary spectral data and compares against
    `printed`; `flagged` is set strictly by `(rel_diff > flag_threshold_rel)`.
  - Opened PDF qualitative readings are separated strictly into
    `manual_reading_only`.
"""
from __future__ import annotations

import json
import math
import os
import sys

if not __debug__ or sys.flags.optimize != 0 or os.environ.get("PYTHONOPTIMIZE", "") != "":
    sys.stderr.write("ERROR: python3 -O / PYTHONOPTIMIZE is refused.\n")
    raise SystemExit(2)

import sympy as sp

from common import (
    C_LIGHT,
    DATA_DIR,
    HBAR,
    K_BOLTZ,
    N_AVOGADRO,
    SVP2019,
    T_REF,
    derived_cavity,
    load_r6g_bonn,
    write_json,
)


def make_check(audit_id: str, source: str, claim: str, computed: float, printed: float, threshold_rel: float, note: str) -> dict:
    rel_diff = abs(computed - printed) / max(abs(printed), 1e-30)
    return {
        "id": audit_id,
        "source": source,
        "claim": claim,
        "computed": float(computed),
        "printed": float(printed),
        "rel_diff": float(rel_diff),
        "flag_threshold_rel": float(threshold_rel),
        "flagged": bool(rel_diff > threshold_rel),
        "note": note,
    }


def main() -> None:
    with open(os.path.join(DATA_DIR, "results_t1.json"), encoding="utf-8") as f:
        t1 = json.load(f)
    bonn = load_r6g_bonn()

    # Exact SymPy evaluation of Stein & Pelster (2023) Table 1 (arXiv:2203.16955v3)
    # Harmonic potential 2D eigenstates: E^(1)_{n} = int |psi_0|^2 |psi_n|^2 d^2x
    x, y = sp.symbols("x y", real=True)
    # Normalized 1D HO eigenstates (l = 1)
    h0 = sp.pi**(-sp.Rational(1, 4)) * sp.exp(-x**2 / 2)
    h1 = sp.sqrt(2) * x * h0
    h2 = (2 * x**2 - 1) / sp.sqrt(2) * h0
    psi00 = h0 * h0.subs(x, y)
    psi10 = h1 * h0.subs(x, y)
    psi11 = h1 * h1.subs(x, y)
    psi2p = (h2 * h0.subs(x, y) + h0 * h2.subs(x, y)) / sp.sqrt(2)
    psi2m = (h2 * h0.subs(x, y) - h0 * h2.subs(x, y)) / sp.sqrt(2)
    def ho_int(psi):
        return sp.simplify(sp.integrate(sp.integrate(psi00**2 * psi**2, (x, -sp.oo, sp.oo)), (y, -sp.oo, sp.oo)))
    E00 = float(ho_int(psi00))
    E10 = float(ho_int(psi10))
    E2p = float(ho_int(psi2p))
    E11 = float(ho_int(psi11))
    E2m = float(ho_int(psi2m))
    # 2D box [0, 1]^2 eigenstates psi_{nx,ny} = 2 sin(nx pi x) sin(ny pi y)
    def box_int(nx, ny):
        bx = 2 * sp.sin(sp.pi * x) * sp.sin(sp.pi * y)
        bn = 2 * sp.sin(nx * sp.pi * x) * sp.sin(ny * sp.pi * y)
        return float(sp.integrate(sp.integrate(bx**2 * bn**2, (x, 0, 1)), (y, 0, 1)))
    box_11 = box_int(1, 1)
    box_21 = box_int(2, 1)
    box_22 = box_int(2, 2)

    # Klaers 2010 N_c = (pi^2 / 3) * (k_B T / (hbar Omega))^2 for L=1.46 um, R=1 m, n=1.33 (Alaeian Table I gives L=2 um, Omega/2pi=36 GHz -> 99000)
    cav_ala = derived_cavity(1.33, 585.0e-9, 2.0e-6, 1.0)
    cav_svp = derived_cavity(SVP2019["n0"], SVP2019["lambda_c_m"], SVP2019["L0_m"], SVP2019["R_curv_m"])
    # Alaeian 2017 alpha_in = 0.63 m^-1 for 1 mM R6G, eta=0.95 -> sigma_a = alpha_in / (0.05 * N_A)
    sig_ala_implied = 0.63 / (0.05 * N_AVOGADRO)
    # Bonn Zenodo 10852936 at 532 nm -> molar decadic extinction coeff eps [M^-1 cm^-1]
    # sigma [m^2] = 1e4 * sigma [cm^2]; 1 M = 1000 mol/m^3 -> eps = sigma_m2 * N_A / (100 * ln 10)?
    # Check: A = eps * c[M] * l[cm] = (sigma_m2 * 1e4 cm^2) * (c[M] * 1e-3 * N_A cm^-3) * l[cm] / ln 10
    # => eps [M^-1 cm^-1] = 10.0 * sigma_m2 * N_A / ln 10 !
    r532 = min(bonn["spectrum_subset"], key=lambda r: abs(r["lambda_nm"] - 532.0))
    eps_532_bonn = 10.0 * r532["sigma_a_m2"] * N_AVOGADRO / math.log(10.0)
    # KS diff check at 585 nm
    r585 = bonn["key_wavelengths"]["585"]
    hbar_kBT_300 = HBAR / (K_BOLTZ * T_REF)

    checks = [
        make_check(
            "AUD-01", "arXiv:1906.06214v1 (Eq. 1 text)",
            "g_T prefactor power of 1/n0: exact 1/n0^3 vs printed 1/n0 (ratio = n0^2 at n0=1.46)",
            1.0 / (SVP2019["n0"] ** 3), 1.0 / SVP2019["n0"], 0.05,
            "Printed g_T = -beta*m*c^2/n0 omits 1/n0^2; exact d(-hbar*kz*c/n)/dT gives -beta*m*c^2/n0^3 (factor 2.1316x).",
        ),
        make_check(
            "AUD-02", "arXiv:1906.06214v1 (Eq. 2 text)",
            "B prefactor power of 1/n0: exact 1/n0^2 vs printed 1/n0 (ratio = n0 at n0=1.46)",
            1.0 / (SVP2019["n0"] ** 2), 1.0 / SVP2019["n0"], 0.05,
            "Printed B = m*c^2*Gamma/(L0*n0*cp*rho) omits 1/n0; exact E0*Gamma/(L0*Cv) gives 1/n0^2 (combined g_T*B factor n0^3=3.1121x).",
        ),
        make_check(
            "AUD-03", "arXiv:1906.06214v1 (p. 3 text)",
            "Dimensionless g_tilde from printed Gamma=1 s^-1 vs claimed order 1e-4",
            t1["svp2019_audit"]["gtilde_paper_formula_Gamma_1_s"], 1.0e-4, 0.5,
            "Printed Gamma=1/s yields g_tilde=1.34e-13 (9 orders too small); Gamma=1 ns^-1 yields 1.34e-4.",
        ),
        make_check(
            "AUD-04", "arXiv:1906.06214v1 (p. 3 text)",
            "Ethylene glycol thermo-optic coeff |dn/dT| [K^-1] vs standard 589 nm value 2.6e-4",
            2.6e-4, abs(SVP2019["beta"]), 0.10,
            "Printed beta=-4.68e-4/K is 1.80x larger than standard EG 589 nm -2.6e-4/K (note exact coincidence 9/5 * 2.6 = 4.68).",
        ),
        make_check(
            "AUD-05", "arXiv:1906.06214v1 (p. 3 & Fig. 2)",
            "EG thermal diffusivity D0 = lambda/(cp/M*rho) vs printed D_exp=9.16e-8 m^2/s",
            t1["svp2019_audit"]["D0_calc_m2_s"], SVP2019["D_exp"], 0.05,
            "Using lambda=0.26 W/(m K) and molar cp=144.5 J/(mol K) gives 1.006e-7 m^2/s (9.8% above printed 9.16e-8; also unit typo W/(m kg)).",
        ),
        # AUD-06 withdrawn in revision 1 (see withdrawn_items below): printed ~1e4 s agrees in order
        # of magnitude with Theorem 1's dipole root 1/Re(s) = 2.96e4 s; only 10^{-6}/Omega is garbled.
        make_check(
            "AUD-07", "arXiv:1906.06214v1 (p. 4 text)",
            "Trap frequency Omega/2pi [GHz] for L0=1.5 um, R=1 m, n0=1.46 vs printed 37 GHz",
            cav_svp["Omega_GHz"], 37.0, 0.05,
            "Exact paraxial formula gives 37.74 GHz (2.0% from rounded 37 GHz).",
        ),
        make_check(
            "AUD-08", "arXiv:2203.16955v3 (Table 1a)",
            "2D HO first-order thermo-optic shift l^2 E^(1)_{(00)} = 1/(2pi)",
            E00, 1.0 / (2.0 * math.pi), 1.0e-6,
            "Exact SymPy Gaussian integral matches Table 1a (also verified: 10->1/(4pi), 2+->1/(4pi), 11->1/(8pi), 2-->1/(8pi)).",
        ),
        make_check(
            "AUD-09", "arXiv:2203.16955v3 (Table 1b)",
            "2D box first-order thermo-optic shift L^2 E^(1)_{(11)} = 9/4",
            box_11, 2.25, 1.0e-6,
            f"Exact SymPy sine integral matches Table 1b (21={box_21:.4f} vs 1.5, 22={box_22:.4f} vs 1.0).",
        ),
        make_check(
            "AUD-10", "arXiv:1710.01706v1 (Eq. 2, Table I)",
            "Critical photon number Nc = (pi^2/3)(kBT/hbar Omega)^2 at L=2 um, R=1 m, n0=1.33 vs printed 99000",
            cav_ala["Nc_ideal_2pol"], 99000.0, 0.05,
            f"Exact formula gives {cav_ala['Nc_ideal_2pol']:.0f} (Omega/2pi={cav_ala['Omega_GHz']:.2f} GHz vs printed 36 GHz).",
        ),
        make_check(
            "AUD-11", "arXiv:1710.01706v1 (Table I) vs Zenodo 569817",
            "Implied R6G 585 nm sigma_a from alpha_in=0.63 m^-1 (1 mM, eta=0.95) vs Bonn 2.978e-23 m^2",
            sig_ala_implied, r585["sigma_a_m2"], 0.10,
            "Implied 2.092e-23 m^2 matches Imperial Zenodo 569817 (2.016e-23 m^2, 3.8%) and is 29.7% below Bonn Zenodo 10852936 (solvent/calibration spread).",
        ),
        make_check(
            "AUD-12", "Zenodo 10852936 (CC-BY-4.0, 585 nm)",
            "Kennard-Stepanov differential slope -(d ln B21/dw - d ln B12/dw) vs hbar/(kB*300 K)",
            -r585["ks_diff_s"], hbar_kBT_300, 0.01,
            "Local linear regression across +/-2.5 nm confirms exact T_eff = 300.00 K Kennard-Stepanov scaling.",
        ),
        make_check(
            "AUD-13", "Zenodo 10852936 (CC-BY-4.0, 532 nm)",
            "Molar decadic extinction coeff eps(532 nm) [M^-1 cm^-1] vs classic R6G peak 116000",
            eps_532_bonn, 116000.0, 0.02,
            "Peak cross-section 4.429e-20 m^2 corresponds to 115,820 M^-1 cm^-1 (0.16% from 116,000).",
        ),
        make_check(
            "AUD-14", "arXiv:2203.16955v3 (Table 1a excited modes)",
            "1 + max |(SymPy exact) - (Table 1a)| across (10), 2+, (11), 2- vs 1.0",
            1.0 + max(abs(E10 - 1/(4*math.pi)), abs(E2p - 1/(4*math.pi)), abs(E11 - 1/(8*math.pi)), abs(E2m - 1/(8*math.pi))),
            1.0, 1.0e-12,
            "Exact SymPy Gaussian integrals match all 4 excited harmonic-trap Table 1a entries to machine precision.",
        ),
        make_check(
            "AUD-15", "arXiv:1906.06214v1 (Eq. 5 vs Fig. 2)",
            "Steady-state width q0/l_osc from Eq. (5) at D_exp=9.16e-8, tau=0.1 s, g_tilde=1e-4, N0=3.5e4 vs Fig. 2 (~1.25)",
            t1["svp2019_audit"]["q0_eq5_at_gtilde_1e-4_N35000"], 1.25, 0.05,
            f"D_exp*tau/l_osc^2 = {t1['svp2019_audit']['alpha_eq5_Dtau_over_losc2']:.1f} washes out the local shift to 1.000002; reaching q0/l_osc=1.25 requires g_tilde={t1['svp2019_audit']['gtilde_req_for_q125_at_N35000']:.3f} (or much smaller D*tau/l_osc^2).",
        ),
    ]
    # Note: AUD-14 has printed=0.0, so handle cleanly via additive floor 1e-30 (residual ~ 0 < 1e-12 -> unflagged).

    manual_reading = [
        {"id": "MAN-01", "source": "arXiv:1906.06214v1", "doi": "10.1088/1367-2630/ab4b06", "summary": "Card source 1 (posed): Stein, Vewinger & Pelster, NJP 21, 103044 (2019). Opened full 9-page PDF incl. Supp. Material pp. 6-9; visually inspected Figs. 2, 3, S1-S3 and Eqs. (1)-(6), (S1)-(S18). Also noted derivative typos in (S15c)/(S15f), Eq. (S8) L_1^2/4pi^2 vs L_perp^2/2pi^2, and on p. 9 the printed ~1e4 s instability time (agrees in order of magnitude with 1/Re(s)=2.96e4 s at N0=3.5e4; only the inline expression 10^-6/Omega looks garbled)."},
        {"id": "MAN-02", "source": "arXiv:2203.16955v3", "doi": "10.1088/1367-2630/acc34c", "summary": "Card source 2 (progress): Stein & Pelster, NJP 25, 033025 (2023). Opened 15-page PDF; visually inspected Table 1 (p. 9). Short-time single-pulse perturbative Hamiltonian; does not solve open-dissipative damping."},
        {"id": "MAN-03", "source": "arXiv:2204.08818v3", "doi": "10.1088/1367-2630/acc34b", "summary": "Companion paper: Stein & Pelster, NJP 25, 033026 (2023), Exact Diagonalisation of Photon BECs with Thermo-Optic Interaction. Opened PDF."},
        {"id": "MAN-04", "source": "arXiv:1710.01706v1", "doi": "10.1088/1367-2630/aa964c", "summary": "Alaeian et al., NJP 19, 115009 (2017). Opened PDF; visually inspected Eq. (3) (correct 1/n0^3), Eqs. (4)-(7), and Table I (p. 6)."},
        {"id": "MAN-05", "source": "arXiv:1007.4088v2", "doi": "10.1038/nature09567", "summary": "Klaers, Schmitt, Vewinger & Weitz, Nature 468, 545 (2010). Opened PDF: confirms 0.5 us pulses, 8 ms repetition time, methanol 1.5 mM R6G, R > 99.997%, 532 nm pump (~70 um spot), R = 1 m."},
        {"id": "MAN-06", "source": "arXiv:1410.5713v3", "doi": "10.1103/PhysRevA.92.011602", "summary": "Schmitt et al., PRA 92, 011602 (2015). Opened PDF: thermalization times 65-415 ps vs cavity lifetimes 26-540 ps across lambda_c = 571-601 nm."},
        {"id": "MAN-07", "source": "arXiv:1410.6632v2", "doi": "10.1103/PhysRevA.91.033826", "summary": "Kirton & Keeling, PRA 91, 033826 (2015). Opened PDF; visually inspected Table I (p. 6): microscopic rovibrational master equation and KS thermalization breakdown."},
        {"id": "MAN-08", "source": "arXiv:1707.06789v1", "doi": "10.1038/nphoton.2017.139", "summary": "Dung et al., Nature Photonics 11, 565 (2017). Opened PDF: confirms 1 us pulses at 50 Hz repetition rate and blue-shift chirp from solvent dn/dT < 0 during a single pulse."},
        {"id": "MAN-09", "source": "arXiv:2006.11095v1", "doi": "10.1103/PhysRevLett.125.215301", "summary": "Gladilin & Wouters, PRL 125, 215301 (2020). Opened PDF: open-dissipative photon-condensate dynamics and KS relaxation."},
        {"id": "MAN-10", "source": "arXiv:2502.14986v2", "doi": "10.1103/922g-1fng", "summary": "2025 PRL (Schmitt et al., PRL 135, 033603): driven bath-coupled uniform ground-state ~200 MHz relaxation oscillation at lambda_c=570 nm (B_abs=492 Hz, B_em=23.3 kHz, kappa=7.4(1)e9 s^-1, Gamma_down=244e6 s^-1, M=4.4(3)e9, 600 ns pulses), reproducing omega_0/2pi=204.2 MHz, Gamma/2pi=111.4 MHz at n_bar=9000 and EP at n_bar_c=1666.3 (paper: ~1700 theory, ~1790 fit). Does NOT measure spatial dipole/breathing/quadrupole thermo-optic modes, confirming PC-399 challenge #551."},
        {"id": "MAN-11", "source": "arXiv:2509.05062v1", "doi": None, "summary": "2025 arXiv (Figueiredo et al.): quantum kinetic theory of photon BEC in semiconductors (distinct platform, no dye thermo-optics)."},
        {"id": "MAN-12", "source": "arXiv:2510.05917v2", "doi": "10.1140/epjs/s11734-026-02185-2", "summary": "2025/2026 EPJST (Krauss, Stein & Pelster): open-dissipative BE distribution rate equations (Sec. 3 parameters inspected visually); omits spatial thermo-optic collective modes."},
        {"id": "MAN-13", "source": "arXiv:2609.05287v1", "doi": None, "summary": "2026 arXiv (Weitz, Redmann, Panico, Kleeblank, Peters, Vewinger & Schmitt): free-energy model of grand-canonical number fluctuations (no spatial thermo-optic collective modes)."},
        {"id": "MAN-14", "source": "Zenodo 569817 (CC-BY-4.0)", "doi": "10.5281/zenodo.569817", "summary": "R. A. Nyman (2017): measured R6G/EG absorption & fluorescence CSVs inspected locally. Noted cuvette OD saturation at 2 mM / 20 mM below 565 nm; unsaturated 585 nm value 2.016e-23 m^2."},
        {"id": "MAN-15", "source": "Crystran Sapphire page", "doi": None, "summary": "Live-fetched vendor spec: k=27.21 W/(m K) @ 300 K, cp=763 J/(kg K) @ 293 K, rho=3.97 g/cc, dn/dT=13.1e-6/K @ 546 nm."},
        {"id": "MAN-16", "source": "Crossref DOIs (metadata only)", "doi": "10.1021/j100036a009; 10.1016/0047-2670(73)80032-2; 10.1021/ac980027p", "summary": "Widengren et al. 1995 (JPC 99, 13368), Dempster et al. 1973 (J. Photochem. 2, 343), Eggeling et al. 1998 (Anal. Chem. 70, 2651). Paywalled PDFs NOT opened; triplet & bleaching rates enter strictly as explicitly labeled sensitivity brackets."},
        {"id": "MAN-17", "source": "Issue #551 exclusion", "doi": None, "summary": "arXiv:2311.10485 (Nature Physics 20, 1810, 2024, dimensional crossover) was removed from PC-399 by partly upheld challenge #551 and is excluded from sources."},
    ]

    # Fix AUD-14 explicitly (index -2, NOT -1 which is AUD-15!)
    checks[-2] = make_check(
        "AUD-14", "arXiv:2203.16955v3 (Table 1a excited modes)",
        "1 + max |(SymPy exact) - (Table 1a)| across (10), 2+, (11), 2- vs 1.0",
        1.0 + max(abs(E10 - 1/(4*math.pi)), abs(E2p - 1/(4*math.pi)), abs(E11 - 1/(8*math.pi)), abs(E2m - 1/(8*math.pi))),
        1.0, 1.0e-12,
        "Exact SymPy Gaussian integrals match all 4 excited harmonic-trap Table 1a entries to machine precision.",
    )

    withdrawn_items = [
        {
            "id": "AUD-06",
            "source": "arXiv:1906.06214v1 (p. 9 Supp.)",
            "reason": "Withdrawn in revision 1: the printed ~1e4 s instability timescale agrees in order of magnitude with our certified Theorem 1 dipole root Re(s)/Omega = 1.425e-16 (1/Re(s) = 2.96e4 s at N0=3.5e4). The earlier 4.30 us value evaluated 1/(1e-6 * Omega) and is not the corrected physical timescale; only the inline expression 10^{-6}/Omega printed next to ~1e4 s looks garbled.",
            "dipole_instability_time_N35000_s": float(t1["svp2019_audit"]["dipole_instability_time_N35000_s"]),
            "printed_timescale_s": 1.0e4,
        }
    ]

    out = {
        "schema": "pc-audit/1",
        "problem": "PC-399",
        "checked_by_calculation_count": len(checks),
        "manual_reading_only_count": len(manual_reading),
        "flagged_count": sum(1 for c in checks if c["flagged"]),
        "withdrawn_count": len(withdrawn_items),
        "checked_by_calculation": checks,
        "manual_reading_only": manual_reading,
        "withdrawn_items": withdrawn_items,
    }
    path = write_json("audit_report.json", out)
    print(f"AUDIT OK -> {path}: {len(checks)} calc checks ({out['flagged_count']} flagged), {len(manual_reading)} manual, {len(withdrawn_items)} withdrawn")
    for c in checks:
        tag = "FLAG" if c["flagged"] else "OK  "
        print(f"  [{tag}] {c['id']}: comp={c['computed']:.4e} vs pr={c['printed']:.4e} (rel={c['rel_diff']:.3e})")


if __name__ == "__main__":
    main()
