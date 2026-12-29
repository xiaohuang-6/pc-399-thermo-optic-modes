#!/usr/bin/env python3
"""Shared exact SI constants, exit-2 optimize guard, CC-BY-4.0 R6G spectral
loader, and documented material/dye parameters for PC-399."""
from __future__ import annotations

import json
import math
import os
import sys

if not __debug__ or sys.flags.optimize != 0 or os.environ.get("PYTHONOPTIMIZE", "") != "":
    sys.stderr.write("ERROR: python3 -O / PYTHONOPTIMIZE is refused.\n")
    raise SystemExit(2)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, "data")

# Exact SI 2019 defining constants
H_PLANCK = 6.62607015e-34       # J s
HBAR = H_PLANCK / (2.0 * math.pi)
C_LIGHT = 299792458.0           # m / s
K_BOLTZ = 1.380649e-23          # J / K
N_AVOGADRO = 6.02214076e23      # mol^-1
E_CHARGE = 1.602176634e-19      # C

# Reference temperature
T_REF = 300.0                   # K

# Cavity Benchmark I (Bonn-like microcavity)
BENCHMARK = {
    "lambda_c_m": 585.0e-9,
    "lambda_p_m": 532.0e-9,
    "L0_m": 1.5e-6,
    "R_curv_m": 1.0,
    "T_K": T_REF,
    "N0_ref": 1.0e5,
    "conc_mM": 1.5,
    "w_pump_m": 35.0e-6,        # 1/e^2 intensity radius (~70 um FWHM-like spot)
    "pulse_klaers_s": 0.5e-6,   # Klaers et al. Nature 468, 545 (2010), arXiv:1007.4088
    "rep_klaers_s": 8.0e-3,
    "pulse_dung_s": 1.0e-6,     # Dung et al. Nat. Phot. 11, 565 (2017), arXiv:1707.06789
    "rep_dung_s": 20.0e-3,      # 50 Hz
}

# SVP 2019 printed parameters (arXiv:1906.06214), retained ONLY for Theorem 1 audit
SVP2019 = {
    "lambda_c_m": 585.0e-9,
    "L0_m": 1.5e-6,
    "R_curv_m": 1.0,
    "n0": 1.46,
    "lambda_w": 0.26,            # printed W/(m kg) [typo for W/(m K)]
    "cp_molar": 144.5,           # printed J/(mol K)
    "molar_mass_EG_kg": 0.062068,
    "rho": 1110.0,               # kg/m^3
    "beta": -4.68e-4,            # K^-1 (printed in 1906.06214)
    "D_exp": 9.16e-8,            # m^2/s (printed in Fig. 2 & Fig. 3 of 1906.06214)
    "D1_mirror": 1.0e-6,         # m^2/s
    "tau_s": 0.1,                # s
    "sigma_duty": 1.0 / 16000.0,
    "Gamma_printed_s": 1.0,      # printed 1/s (likely typo for 1/ns)
}

# Solvent thermophysical properties near 293-300 K
# Each entry carries an explicit provenance tag.
SOLVENTS = {
    "ethylene_glycol": {
        "label": "Ethylene glycol (MEG)",
        "n0": 1.431,
        "beta_dndT": -2.6e-4,     # K^-1 (standard optical ref at 589 nm; bracket -2.4e-4 to -2.6e-4)
        "k_W_mK": 0.252,          # W/(m K)
        "rho_kg_m3": 1114.0,      # kg/m^3
        "cp_J_kgK": 2410.0,       # J/(kg K)
        "phi_f": 0.92,            # R6G fluorescence quantum yield bracket [0.90, 0.95]
        "k_isc_s": 3.5e5,         # Widengren et al. 1995 (10.1021/j100036a009) air-sat EG
        "k_T_s": 2.0e5,           # tau_T = 5.0 us air-sat EG (Widengren 1995)
        "provenance": "handbook_and_widengren1995_bracket",
    },
    "methanol": {
        "label": "Methanol",
        "n0": 1.330,
        "beta_dndT": -4.0e-4,     # K^-1 (vs -4.8e-4 in Alaeian 2017 Table I)
        "k_W_mK": 0.199,          # W/(m K) (vs 0.168 in Alaeian 2017 Table I)
        "rho_kg_m3": 788.4,       # kg/m^3
        "cp_J_kgK": 2515.0,       # J/(kg K)
        "phi_f": 0.95,            # Alaeian 2017 Table I (arXiv:1710.01706)
        "k_isc_s": 3.0e6,         # Widengren et al. 1995 air-sat methanol
        "k_T_s": 3.5e6,           # tau_T = 0.286 us air-sat methanol
        "provenance": "handbook_and_widengren1995_bracket",
    },
    "water": {
        "label": "Water",
        "n0": 1.333,
        "beta_dndT": -1.0e-4,     # K^-1 at ~298 K
        "k_W_mK": 0.606,          # W/(m K) at 298 K
        "rho_kg_m3": 997.0,       # kg/m^3 at 298 K
        "cp_J_kgK": 4182.0,       # J/(kg K) at 298 K
        "phi_f": 0.90,            # typical R6G in water
        "k_isc_s": 1.1e6,         # Widengren et al. 1995 air-sat water
        "k_T_s": 0.49e6,          # tau_T = 2.04 us air-sat water
        "provenance": "handbook_and_widengren1995_bracket",
    },
}

# Mirror substrates near 293-300 K
SUBSTRATES = {
    "fused_silica": {
        "label": "Fused silica (SiO2)",
        "k_W_mK": 1.38,           # Corning 7980 / Heraeus standard
        "rho_kg_m3": 2203.0,
        "cp_J_kgK": 703.0,
        "dn_dT": 1.0e-5,          # K^-1
        "provenance": "vendor_spec_corning_heraeus",
    },
    "sapphire": {
        "label": "Sapphire (Al2O3)",
        "k_W_mK": 27.21,          # Crystran live-fetched @ 300 K (bracket 23-40 W/(m K))
        "rho_kg_m3": 3970.0,      # Crystran live-fetched
        "cp_J_kgK": 763.0,        # Crystran live-fetched @ 293 K
        "dn_dT": 1.31e-5,         # Crystran live-fetched @ 546 nm
        "provenance": "live_vendor_crystran_fetched",
    },
}

# Thin-film Ta2O5/SiO2 DBR coating effective cross-plane properties
DBR = {
    "k_W_mK": 1.2,                # typical IBS Ta2O5/SiO2 effective stack [1.0, 1.5]
    "Cv_J_m3K": 2.0e6,            # J/(m^3 K)
    "d_nominal_m": 2.0e-6,        # ~10-15 quarter-wave pairs around 585 nm
    "provenance": "literature_thin_film_bracket",
}

# Triplet & bleaching parameter brackets for R6G (clearly labeled as brackets)
R6G_PHOTOPHYSICS = {
    "tau_s1_s": 4.0e-9,           # ~4 ns singlet lifetime (Gamma_down = 2.5e8 s^-1; cf. 244 MHz in 2502.14986)
    "Gamma_down_s": 2.44e8,       # s^-1, directly read from arXiv:2502.14986v2 Fig. 3(c)
    "sigma_TT_585_bracket_m2": [1.0e-21, 3.6e-21, 5.0e-21],  # Dempster 1973 / ~9.7e3 M^-1cm^-1 -> 3.7e-21 m^2
    "sigma_TT_532_m2": 3.0e-22,   # weak pump-wavelength T-T absorption bracket
    "phi_b_triplet": 1.0e-6,      # Eggeling 1998 order-of-magnitude photobleaching yield bracket
    "provenance": "2502.14986_and_dempster1973_eggeling1998_bracket",
}


def derived_cavity(n0: float, lambda_c_m: float = 585.0e-9, L0_m: float = 1.5e-6, R_m: float = 1.0) -> dict[str, float]:
    omega_c = 2.0 * math.pi * C_LIGHT / lambda_c_m
    E0_J = HBAR * omega_c
    m_kg = E0_J * (n0 / C_LIGHT) ** 2
    Omega_rad_s = (C_LIGHT / n0) * math.sqrt(2.0 / (L0_m * R_m))
    l_osc_m = math.sqrt(HBAR / (m_kg * Omega_rad_s))
    Nc_ideal = (math.pi ** 2 / 3.0) * (K_BOLTZ * T_REF / (HBAR * Omega_rad_s)) ** 2
    return {
        "omega_c_rad_s": omega_c,
        "E0_J": E0_J,
        "E0_eV": E0_J / E_CHARGE,
        "m_kg": m_kg,
        "Omega_rad_s": Omega_rad_s,
        "Omega_GHz": Omega_rad_s / (2.0 * math.pi * 1.0e9),
        "l_osc_m": l_osc_m,
        "Nc_ideal_2pol": Nc_ideal,
    }


def solvent_derived(name: str) -> dict[str, float]:
    s = SOLVENTS[name]
    Cv = s["rho_kg_m3"] * s["cp_J_kgK"]
    D = s["k_W_mK"] / Cv
    gT = -s["beta_dndT"] * HBAR * (2.0 * math.pi * C_LIGHT / BENCHMARK["lambda_c_m"]) / s["n0"]
    return {"Cv_J_m3K": Cv, "D_m2_s": D, "gT_J_m3_K": gT}


def substrate_derived(name: str) -> dict[str, float]:
    s = SUBSTRATES[name]
    Cv = s["rho_kg_m3"] * s["cp_J_kgK"]
    D = s["k_W_mK"] / Cv
    return {"Cv_J_m3K": Cv, "D_m2_s": D}


def load_r6g_bonn() -> dict:
    with open(os.path.join(DATA_DIR, "r6g_bonn_subset.json"), encoding="utf-8") as f:
        return json.load(f)


def write_json(name: str, obj: dict) -> str:
    path = os.path.join(DATA_DIR, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.write("\n")
    return path
