#!/usr/bin/env python3
"""Master verification suite for PC-399 ("Thermo-optic shift of collective
modes in a dye-cavity photon condensate").

Supports:
  - default: validate committed data/*.json, compile & execute ISO C++17
    crosscheck (-std=c++17 -O2 -Wall -Wextra -Werror), run 32 adversarial
    tamper tests (math/physics + audit integrity + manifest SHA-256), check
    PYC_COUNT=0, and verify manifest.json SHA-256 digests.
  - --recompute: rerun T1-T5, audit_literature.py, and C++17 crosscheck.cpp
    into data/*.json first (used by double-run determinism gate).
  - --skip-manifest: skip manifest check (used during --recompute passes).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

if not __debug__ or sys.flags.optimize != 0 or os.environ.get("PYTHONOPTIMIZE", "") != "":
    sys.stderr.write("ERROR: python3 -O / PYTHONOPTIMIZE is refused.\n")
    raise SystemExit(2)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")
DATA = os.path.join(ROOT, "data")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_cmd(cmd: list[str], cwd: str = ROOT) -> subprocess.CompletedProcess[str]:
    res = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"Command failed ({res.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    return res


def load_json(name: str) -> dict:
    with open(os.path.join(DATA, name), encoding="utf-8") as f:
        return json.load(f)


def check_cpp_crosscheck(write_out: bool = False) -> dict:
    with tempfile.TemporaryDirectory() as td:
        bin_path = os.path.join(td, "crosscheck_bin")
        run_cmd([
            "g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
            os.path.join(SCRIPTS, "crosscheck.cpp"), "-o", bin_path, "-lm",
        ])
        res = run_cmd([bin_path])
        dc = json.loads(res.stdout)
    if write_out:
        with open(os.path.join(DATA, "crosscheck_cpp.json"), "w", encoding="utf-8") as f:
            json.dump(dc, f, indent=2, sort_keys=True)
            f.write("\n")
    return dc


def arb_mid_rad(s: str) -> tuple[float, float]:
    """Parse a python-flint Arb interval string '[mid +/- rad]'."""
    s = s.strip()
    if s.startswith("[") and "+/-" in s:
        inner = s[1:-1]
        mid_s, rad_s = inner.split("+/-")
        return float(mid_s.strip()), float(rad_s.strip())
    return float(s), 0.0


def validate_data(d1: dict, d2: dict, d3: dict, d4: dict, d5: dict, da: dict, dc: dict) -> dict[str, float]:
    """Validate all physics invariants, convergence checks, audit integrity,
    and ISO C++17 cross-check residuals."""
    # --- T1: Passive SVP2019 Audit & Routh-Hurwitz Instability ---
    s1 = d1["symbolic_proofs"]
    assert s1["routh_hurwitz_Delta2"] == "-gamma_T*omega_T**2"
    assert s1["gTB_paper_over_exact"] == "n_0**3"
    assert s1["instantaneous_limit_poly"] == "Omega**2 + s**2"
    a1 = d1["svp2019_audit"]
    assert 2.13 < a1["n0_sq_factor_in_gT"] < 2.14
    assert 3.11 < a1["n0_cube_factor_in_gTB"] < 3.12
    assert a1["gtilde_paper_formula_Gamma_1_s"] < 1.0e-12
    assert 1.0e-5 < a1["gtilde_exact_formula_Gamma_1e9_s"] < 1.0e-3
    assert 1.79 < a1["beta_ratio_svp_over_standard_EG"] < 1.81
    assert 1.0e4 < a1["dipole_instability_time_N35000_s"] < 5.0e4
    for row in d1["dipole_arb_80dps"]:
        if row["N0"] > 0:
            gm, gr = arb_mid_rad(row["growth_over_Omega_arb"])
            fm, fr = arb_mid_rad(row["freq_over_Omega_arb"])
            assert gm - gr > 0.0, f"Arb growth lower bound not > 0: {row['growth_over_Omega_arb']}"
            assert fm + fr < 1.0, f"Arb freq upper bound not < 1: {row['freq_over_Omega_arb']}"
    # Kohn restoration limit as gamma_T/Omega -> 1e4
    ks_last = d1["kohn_restoration_sweep"][-1]
    assert abs(ks_last["freq_over_Omega"] - 1.0) < 1.0e-7
    assert ks_last["growth_over_Omega"] < 1.0e-4
    # Faster diffusion weakens shift
    mg = d1["collective_modes_grid"]
    m_slow = [r for r in mg if r["D_over_Dexp"] == 1.0 and r["N0"] == 3.5e4][0]
    m_fast = [r for r in mg if r["D_over_Dexp"] == 100.0 and r["N0"] == 3.5e4][0]
    assert m_slow["dipole_freq_over_Omega"] < m_fast["dipole_freq_over_Omega"] < 1.0
    assert m_slow["quadrupole_freq_over_Omega"] < m_fast["quadrupole_freq_over_Omega"] < 2.0
    assert m_slow["breathing_freq_over_Omega"] < m_fast["breathing_freq_over_Omega"] < 2.0

    # --- T2: Microscopic Open-Dissipative Photon-Dye Response ---
    assert d2["cavity_EG_585nm"]["eta_KS_exact_585"] > 0.0
    assert d2["max_conv_rel_diff_10_vs_14"] < 5.0e-3
    # Weakly thermalized 585 nm uniform pump exhibits SHB instability; well-thermalized 570 nm wp<=6 is damped!
    assert d2["pump_width_sweep_n14"][0]["dipole"]["damping_s_inv"] < 0.0
    for row in d2["pump_width_sweep_570nm_n14"][2:]:  # wp = 6, 4 l_osc
        for mode in ("dipole", "quadrupole", "breathing"):
            assert row[mode]["damping_s_inv"] > 0.0
    assert d2["stability_margin"]["margin_570_wp6_ratio"] > 1.0e7
    ep = d2["relaxation_osc_2502_14986_check"]["n_c_EP_Q_half"]
    assert ep is not None and 1500.0 < ep < 1900.0
    assert 200.0 < d2["cpp_reference"]["omega_0_9000_MHz"] < 208.0
    assert 108.0 < d2["cpp_reference"]["Gamma_full_9000_MHz"] < 115.0

    # --- T3: Exact 3D Multilayer Heat-Diffusion Green's Function ---
    assert len(d3["solvent_substrate_matrix"]) == 12  # 3 solvents x 2 substrates x 2 d_DBR
    assert len(d3["dbr_thickness_sweep_EG"]) == 5
    # Verify substrate advantage: sapphire shifts less than fused silica
    d0 = [r for r in d3["dbr_thickness_sweep_EG"] if r["d_dbr_um"] == 0.0][0]
    d2_ = [r for r in d3["dbr_thickness_sweep_EG"] if r["d_dbr_um"] == 2.0][0]
    assert abs(d0["sapphire_fh10_pct"]) < abs(d0["fused_silica_fh10_pct"])
    # Adding 2 um DBR reduces sapphire thermal advantage (increases sapphire shift magnitude)
    assert abs(d2_["sapphire_fh10_pct"]) > abs(d0["sapphire_fh10_pct"])
    for b in d3["timescale_separation_buildup"]:
        assert b["stehfest_erf_check_rel_err"] < 1.0e-3
        assert b["tau_pump_diff_us"] > 10.0 * b["tau_core_diff_us"]
        # Core builds up faster than pump at 0.5 us
        assert b["series"][0]["core_buildup_frac"] > b["series"][0]["pump_buildup_frac"]

    # --- T4: Fully Coupled Time-Dependent Pulse Dynamics ---
    assert len(d4["coupled_runs"]) == 18  # 9 scenarios x 2 substrates
    assert d4["convergence_check"]["rel_diff_200us_mid_vs_fine"] < 2.0e-2
    assert d4["convergence_check"]["rel_diff_0.5us_mid_vs_fine"] < 2.0e-2
    assert len(d4["fheat_bracket_EG_air_sig1e-21"]) == 4
    # Check that higher f_heat yields larger shift contrast at 200 us
    fb = d4["fheat_bracket_EG_air_sig1e-21"]
    assert fb[-1]["contrast_200us_pct"] > fb[0]["contrast_200us_pct"]
    # Check air-sat EG lowest sigma_TT survives at 200 us and stimulated-emission IC rescue < 1
    eg_low_fs = [r for r in d4["coupled_runs"] if r["scenario"] == "EG_air_sig1e-21" and r["substrate"] == "fused_silica"][0]
    s200 = eg_low_fs["paired_snapshots"][-1]
    assert s200["survival_frac"] > 0.30
    assert 0.0 < s200["ic_rescue_factor"] < 0.8
    assert abs(s200["dT_pump_center_K"] + s200["dT_cond_center_K"] + s200["dT_mir_center_K"] - s200["dT_tot_center_K"]) < 1.0e-9
    # Check well-thermalized 570 nm scenario is dynamically damped at 200 us!
    eg_570_fs = [r for r in d4["coupled_runs"] if r["scenario"] == "EG_air_sig1e-21_570nm" and r["substrate"] == "fused_silica"][0]
    assert eg_570_fs["paired_snapshots"][-1]["is_dynamically_damped"] is True

    # --- T5: Fisher Information / CRLB & 4-Run Error Propagation ---
    assert d5["symbolic_proofs"]["ringdown_unknown_phase_penalty_sq"] == "2"
    assert d5["symbolic_proofs"]["lorentzian_fisher_info"] == "1/(2*gamma**2)"
    for row in d5["ringdown_gTobs_sweep"]:
        assert row["sigma_omega_full_5x5_rad_s"] > row["sigma_omega_fixed_phase_rad_s"] > 0.0
    assert len(d5["four_run_differential_budgets"]) >= 4
    for b in d5["four_run_differential_budgets"]:
        assert b["SNR_diff_spec_4run_at_N1e6"] >= 0.0
        assert b["SNR_diff_rd_4run_at_N1e6"] >= 0.0

    # --- Dynamic primary-source audit (zero hardcoded verified/confirmed booleans) ---
    assert da["checked_by_calculation_count"] == len(da["checked_by_calculation"]) >= 12
    assert da["manual_reading_only_count"] == len(da["manual_reading_only"]) >= 15
    assert da["flagged_count"] == sum(1 for x in da["checked_by_calculation"] if x["flagged"])
    assert da["flagged_count"] >= 5  # catches real SVP2019 discrepancies!
    assert all(item["id"] != "AUD-06" for item in da["checked_by_calculation"])
    assert any(w["id"] == "AUD-06" for w in da.get("withdrawn_items", []))
    for item in da["checked_by_calculation"]:
        assert "verified" not in item and "confirmed" not in item
        assert isinstance(item["computed"], (int, float)) and isinstance(item["printed"], (int, float))
        recomp = abs(item["computed"] - item["printed"]) / max(abs(item["printed"]), 1e-30)
        assert abs(recomp - item["rel_diff"]) < 1e-12
        assert item["flagged"] == (recomp > item["flag_threshold_rel"])

    # --- Independent ISO C++17 cross-check residuals ---
    def rdiff(a: float, b: float) -> float:
        return abs(a - b) / max(abs(b), 1e-30)

    r_t1_freq = max(
        rdiff(dc["t1_q0_over_losc"], d1["cpp_reference"]["q0_over_losc"]),
        rdiff(dc["t1_dipole_freq_over_Omega"], d1["cpp_reference"]["dipole_freq_over_Omega"]),
    )
    r_t1_growth = rdiff(dc["t1_dipole_growth_over_Omega"], d1["cpp_reference"]["dipole_growth_over_Omega"])
    r_t1 = max(r_t1_freq, r_t1_growth)
    assert dc["t1_routh_hurwitz_delta2"] < 0.0
    assert r_t1_freq < 1.0e-14, f"T1 C++ freq/q0 mismatch: {r_t1_freq}"
    # Growth rate is 1.425e-16 * Omega; float64 Vieta (a2 + r) cancels 5 digits against 80-dps Arb.
    assert r_t1_growth < 1.0e-10, f"T1 C++ growth mismatch: {r_t1_growth}"

    r_t2 = max(
        rdiff(dc["t2_eta_KS_exact_585"], d2["cpp_reference"]["eta_KS_exact_585"]),
        rdiff(dc["t2_n_c_EP_2502"], d2["cpp_reference"]["n_c_EP_2502"]),
        rdiff(dc["t2_omega_0_9000_MHz"], d2["cpp_reference"]["omega_0_9000_MHz"]),
        rdiff(dc["t2_Gamma_full_9000_MHz"], d2["cpp_reference"]["Gamma_full_9000_MHz"]),
    )
    assert r_t2 < 1.0e-10, f"T2 C++ mismatch: {r_t2}"

    r_t3 = max(
        rdiff(dc["t3_dT0_EG_FS_d0_bulk"], d3["cpp_reference"]["dT0_EG_FS_d0_bulk"]),
        rdiff(dc["t3_K_dip_EG_FS_d0_bulk"], d3["cpp_reference"]["K_dip_EG_FS_d0_bulk"]),
        rdiff(dc["t3_K_dip_EG_Sa_d2_bulk"], d3["cpp_reference"]["K_dip_EG_Sa_d2_bulk"]),
        rdiff(dc["t3_K_dip_EG_Sa_d2_surf"], d3["cpp_reference"]["K_dip_EG_Sa_d2_surf"]),
        rdiff(dc["t3_EG_FS_fh00_shift_pct"], d3["cpp_reference"]["EG_FS_fh00_shift_pct"]),
    )
    assert r_t3 < 1.0e-11, f"T3 C++ mismatch: {r_t3}"

    # T4 0D RK4 core order-of-magnitude check vs full radial model (fT positive, bounded, same decade)
    assert 0.0 < dc["t4_core_fT_200us_rk4"] < 0.2
    assert 0.2 < dc["t4_core_fT_200us_rk4"] / max(d4["cpp_reference"]["EG_air_low_FS_t200_fT"], 1e-12) < 5.0

    r_t5 = max(
        rdiff(dc["t5_sigma_omega_full_5x5"], d5["cpp_mc_reference"]["sigma_omega_full_5x5"]),
        rdiff(dc["t5_sigma_omega_fixed_phase"], d5["cpp_mc_reference"]["sigma_omega_fixed_phase"]),
    )
    assert r_t5 < 1.0e-6, f"T5 C++ FIM mismatch: {r_t5}"
    assert 0.94 <= dc["t5_mc_rmse_over_crlb"] <= 1.06, f"T5 MC RMSE/CRLB out of range: {dc['t5_mc_rmse_over_crlb']}"

    return {
        "T1": r_t1, "T2": r_t2, "T3": r_t3, "T5_FIM": r_t5,
        "T5_MC_ratio": dc["t5_mc_rmse_over_crlb"],
    }


def verify_manifest(root: str = ROOT) -> int:
    mpath = os.path.join(root, "manifest.json")
    with open(mpath, encoding="utf-8") as f:
        m = json.load(f)
    assert m["schema"] == "pc-manifest/1"
    assert m["problem"] == "PC-399"
    assert m["file_count"] == len(m["files"])
    actual = {}
    for dp, dns, fns in os.walk(root):
        dns[:] = sorted(d for d in dns if d not in {".git", "__pycache__", "work"})
        for fn in sorted(fns):
            if fn in {"manifest.json", "crosscheck_bin"} or fn.endswith((".pyc", ".pyo", ".o")):
                continue
            full = os.path.join(dp, fn)
            rel = os.path.relpath(full, root).replace(os.sep, "/")
            actual[rel] = sha256_file(full)
    assert set(actual.keys()) == set(m["files"].keys()), f"File set mismatch: {set(actual) ^ set(m['files'])}"
    for rel, expected_h in m["files"].items():
        assert actual[rel] == expected_h, f"SHA-256 mismatch on {rel}"
    return len(actual)


def run_tamper_tests(d1: dict, d2: dict, d3: dict, d4: dict, d5: dict, da: dict, dc: dict) -> int:
    """Execute 32 adversarial tamper tests; every single mutant MUST fail validation."""
    def mut(obj: dict, fn):
        c = copy.deepcopy(obj)
        fn(c)
        return c

    cases = [
        # T1 (6)
        ("T1_RH_sign", lambda: validate_data(mut(d1, lambda x: x["symbolic_proofs"].update({"routh_hurwitz_Delta2": "+gamma_T*omega_T**2"})), d2, d3, d4, d5, da, dc)),
        ("T1_gTB_n0_power", lambda: validate_data(mut(d1, lambda x: x["symbolic_proofs"].update({"gTB_paper_over_exact": "n_0**2"})), d2, d3, d4, d5, da, dc)),
        ("T1_inst_limit", lambda: validate_data(mut(d1, lambda x: x["symbolic_proofs"].update({"instantaneous_limit_poly": "Omega**2 + s**2 - omega_T**2"})), d2, d3, d4, d5, da, dc)),
        ("T1_beta_ratio", lambda: validate_data(mut(d1, lambda x: x["svp2019_audit"].update({"beta_ratio_svp_over_standard_EG": 1.0})), d2, d3, d4, d5, da, dc)),
        ("T1_kohn_restore", lambda: validate_data(mut(d1, lambda x: x["kohn_restoration_sweep"][-1].update({"freq_over_Omega": 0.9})), d2, d3, d4, d5, da, dc)),
        ("T1_growth_flip", lambda: validate_data(mut(d1, lambda x: x["dipole_arb_80dps"][1].update({"growth_over_Omega_arb": "-1e-10"})), d2, d3, d4, d5, da, dc)),
        # T2 (5)
        ("T2_eta_KS_neg", lambda: validate_data(d1, mut(d2, lambda x: x["cavity_EG_585nm"].update({"eta_KS_exact_585": -1e-4})), d3, d4, d5, da, dc)),
        ("T2_basis_diverge", lambda: validate_data(d1, mut(d2, lambda x: x.update({"max_conv_rel_diff_10_vs_14": 0.5})), d3, d4, d5, da, dc)),
        ("T2_dipole_unstable", lambda: validate_data(d1, mut(d2, lambda x: x["pump_width_sweep_570nm_n14"][2]["dipole"].update({"damping_s_inv": -1.0})), d3, d4, d5, da, dc)),
        ("T2_margin_small", lambda: validate_data(d1, mut(d2, lambda x: x["stability_margin"].update({"margin_570_wp6_ratio": 10.0})), d3, d4, d5, da, dc)),
        ("T2_EP_missing", lambda: validate_data(d1, mut(d2, lambda x: x["relaxation_osc_2502_14986_check"].update({"n_c_EP_Q_half": None})), d3, d4, d5, da, dc)),
        # T3 (5)
        ("T3_matrix_drop", lambda: validate_data(d1, d2, mut(d3, lambda x: x["solvent_substrate_matrix"].pop()), d4, d5, da, dc)),
        ("T3_sapphire_worse", lambda: validate_data(d1, d2, mut(d3, lambda x: x["dbr_thickness_sweep_EG"][0].update({"sapphire_fh10_pct": -50.0})), d4, d5, da, dc)),
        ("T3_dbr_invert", lambda: validate_data(d1, d2, mut(d3, lambda x: x["dbr_thickness_sweep_EG"][2].update({"sapphire_fh10_pct": -0.001})), d4, d5, da, dc)),
        ("T3_stehfest_bad", lambda: validate_data(d1, d2, mut(d3, lambda x: x["timescale_separation_buildup"][0].update({"stehfest_erf_check_rel_err": 0.1})), d4, d5, da, dc)),
        ("T3_pump_faster", lambda: validate_data(d1, d2, mut(d3, lambda x: x["timescale_separation_buildup"][0]["series"][0].update({"pump_buildup_frac": 0.99})), d4, d5, da, dc)),
        # T4 (5)
        ("T4_drop_run", lambda: validate_data(d1, d2, d3, mut(d4, lambda x: x["coupled_runs"].pop()), d5, da, dc)),
        ("T4_conv_bad", lambda: validate_data(d1, d2, d3, mut(d4, lambda x: x["convergence_check"].update({"rel_diff_200us_mid_vs_fine": 0.25})), d5, da, dc)),
        ("T4_fheat_flat", lambda: validate_data(d1, d2, d3, mut(d4, lambda x: x["fheat_bracket_EG_air_sig1e-21"][-1].update({"contrast_200us_pct": 0.0})), d5, da, dc)),
        ("T4_dT_sum_break", lambda: validate_data(d1, d2, d3, mut(d4, lambda x: [r for r in x["coupled_runs"] if r["scenario"] == "EG_air_sig1e-21" and r["substrate"] == "fused_silica"][0]["paired_snapshots"][-1].update({"dT_tot_center_K": 999.0})), d5, da, dc)),
        ("T4_unstable_mode", lambda: validate_data(d1, d2, d3, mut(d4, lambda x: [r for r in x["coupled_runs"] if r["scenario"] == "EG_air_sig1e-21_570nm" and r["substrate"] == "fused_silica"][0]["paired_snapshots"][-1].update({"is_dynamically_damped": False})), d5, da, dc)),
        # T5 (3)
        ("T5_penalty_sq", lambda: validate_data(d1, d2, d3, d4, mut(d5, lambda x: x["symbolic_proofs"].update({"ringdown_unknown_phase_penalty_sq": "1"})), da, dc)),
        ("T5_lorentz_fi", lambda: validate_data(d1, d2, d3, d4, mut(d5, lambda x: x["symbolic_proofs"].update({"lorentzian_fisher_info": "1/gamma**2"})), da, dc)),
        ("T5_phase_invert", lambda: validate_data(d1, d2, d3, d4, mut(d5, lambda x: x["ringdown_gTobs_sweep"][0].update({"sigma_omega_full_5x5_rad_s": 1.0e-30})), da, dc)),
        # Audit (3)
        ("AUD_hardcoded_verified", lambda: validate_data(d1, d2, d3, d4, d5, mut(da, lambda x: x["checked_by_calculation"][0].update({"verified": True})), dc)),
        ("AUD_flag_mismatch", lambda: validate_data(d1, d2, d3, d4, d5, mut(da, lambda x: x["checked_by_calculation"][0].update({"flagged": False})), dc)),
        ("AUD_count_mismatch", lambda: validate_data(d1, d2, d3, d4, d5, mut(da, lambda x: x.update({"flagged_count": 0})), dc)),
        # C++17 residuals (4)
        ("CPP_T1_perturb", lambda: validate_data(d1, d2, d3, d4, d5, da, mut(dc, lambda x: x.update({"t1_dipole_freq_over_Omega": x["t1_dipole_freq_over_Omega"] * 1.01})))),
        ("CPP_T2_perturb", lambda: validate_data(d1, d2, d3, d4, d5, da, mut(dc, lambda x: x.update({"t2_eta_KS_exact_585": x["t2_eta_KS_exact_585"] * 1.01})))),
        ("CPP_T3_perturb", lambda: validate_data(d1, d2, d3, d4, d5, da, mut(dc, lambda x: x.update({"t3_K_dip_EG_FS_d0_bulk": x["t3_K_dip_EG_FS_d0_bulk"] * 1.01})))),
        ("CPP_T5_MC_bias", lambda: validate_data(d1, d2, d3, d4, d5, da, mut(dc, lambda x: x.update({"t5_mc_rmse_over_crlb": 1.5})))),
    ]

    # Manifest SHA-256 tamper test (32nd test)
    def manifest_tamper() -> None:
        with tempfile.TemporaryDirectory() as td:
            copy_dir = os.path.join(td, "repo")
            shutil.copytree(ROOT, copy_dir, ignore=shutil.ignore_patterns(".git", "__pycache__", "work"))
            target = os.path.join(copy_dir, "data", "results_t1.json")
            with open(target, "ab") as f:
                f.write(b" ")
            verify_manifest(copy_dir)

    cases.append(("MANIFEST_sha256_tamper", manifest_tamper))
    assert len(cases) == 32

    for name, fn in cases:
        try:
            fn()
        except Exception:
            continue
        raise RuntimeError(f"TAMPER TEST FAILED TO REJECT: {name}")
    return len(cases)


def count_pyc() -> int:
    n = 0
    for dp, dns, fns in os.walk(ROOT):
        dns[:] = [d for d in dns if d != ".git"]
        for fn in fns:
            if fn.endswith((".pyc", ".pyo")):
                n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--skip-manifest", action="store_true")
    args = ap.parse_args()

    if args.recompute:
        for script in [
            "prove_theorem_1.py",
            "prove_theorem_2.py",
            "prove_theorem_3.py",
            "prove_theorem_4.py",
            "prove_theorem_5.py",
            "audit_literature.py",
        ]:
            run_cmd([sys.executable, "-B", os.path.join(SCRIPTS, script)])
        dc = check_cpp_crosscheck(write_out=True)
    else:
        dc = check_cpp_crosscheck(write_out=False)

    d1 = load_json("results_t1.json")
    d2 = load_json("results_t2.json")
    d3 = load_json("results_t3.json")
    d4 = load_json("results_t4.json")
    d5 = load_json("results_t5.json")
    da = load_json("audit_report.json")

    res = validate_data(d1, d2, d3, d4, d5, da, dc)
    n_tamper = run_tamper_tests(d1, d2, d3, d4, d5, da, dc)
    pyc_count = count_pyc()
    assert pyc_count == 0, f"Expected PYC_COUNT=0, got {pyc_count}"

    if not args.skip_manifest:
        n_files = verify_manifest(ROOT)
        m_msg = f"manifest={n_files} files verified"
    else:
        m_msg = "manifest=skipped"

    print(
        f"PASS PC-399 | {n_tamper}/32 tamper tests rejected | {m_msg} | PYC_COUNT={pyc_count} | "
        f"C++17 residuals: T1={res['T1']:.2e}, T2={res['T2']:.2e}, T3={res['T3']:.2e}, "
        f"T5_FIM={res['T5_FIM']:.2e}, T5_MC_ratio={res['T5_MC_ratio']:.4f}"
    )


if __name__ == "__main__":
    main()
