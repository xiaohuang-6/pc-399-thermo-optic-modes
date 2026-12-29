# PC-399 Work Log & Caught Bugs

Problem: **PC-399** (*Thermo-optic shift of collective modes in a dye-cavity photon condensate*, `PC-000399`).

Chronological engineering record (all timestamps UTC, 2026-12-29):

1. **Duplicate & challenge audit (`11:48–11:51Z`)**
   - Checked live GitHub issues/PRs on `OpenRSI-Foundation/physics-commons` (`--state all`). Found:
     - Challenge `#551` (`challenge-partly-upheld`): deduplicated `arXiv:1906.06214`, removed unrelated `arXiv:2311.10485` (*Nat. Phys.* 20, 1810, 2024), and noted `arXiv:2502.14986` (*PRL* 135, 033603, 2025) drives a uniform ~200 MHz mode rather than spatial dipole/breathing/quadrupole modes.
     - Open submission `#8844` (`needs-changes`): reviewed maintainer comments highlighting un-sourced `eta_out = 0.70`, missing `S0/S1/T1`/bleaching coupled time evolution with separate pump-lens vs condensate-core heat sources, and unpropagated single-error SNR ratios mislabeled as Cramér–Rao significance.
     - Accepted related submissions `#7590` (`PC-889`), `#9924` (`PC-1934`), `#9808` (`PC-4702`).
2. **Primary-source PDF & CC-BY-4.0 dataset acquisition (`11:50–11:56Z`)**
   - Downloaded and inspected 13 arXiv PDFs (incl. 2025–2026 preprints `2502.14986v2`, `2509.05062v1`, `2510.05917v2`, `2609.05287v1`), rendered key equation/table/figure pages to PNG via Ghostscript, and visually inspected them (incl. `1906.06214` pp. 2–4 & Supp. pp. 6–9, `1710.01706` pp. 4–6, `2203.16955` p. 9, `1410.6632` p. 6, `2510.05917` pp. 7–8, `2502.14986` p. 4, `1007.4088` p. 4, `1410.5713` p. 3).
   - Downloaded CC-BY-4.0 R6G spectral datasets Zenodo `10852936` (Schmitt, Weitz & Klaers) and `569817` (Nyman), confirming `T_eff = 300.00 K` Kennard–Stepanov scaling to 4–5 digits across 570–590 nm and detecting cuvette OD saturation in Zenodo `569817` at 2 mM / 20 mM below 565 nm.
   - Crossref API check **caught and discarded false DOI** `10.1016/0022-2313(73)90032-X` (SiC luminescence, not Dempster 1973); replaced with Crossref-verified `10.1016/0047-2670(73)80032-2`.
   - Live-fetched Crystran sapphire datasheet (`k = 27.21 W/(m K)` @ 300 K, `cp = 763 J/(kg K)` @ 293 K, `rho = 3.97 g/cc`, `dn/dT = 13.1e-6/K` @ 546 nm).
3. **Caught bugs during development & Slurm compute runs**
   - **T1 SymPy sign typo (`64139669`)**: divided paper `g_T B` by `(-gT_final) * B_exact` instead of `gT_final * B_exact` (`beta_s` declared positive); fixed.
   - **T1 Arb residual scaling (`64139913` & `64140251`)**: at `gamma_T/Omega = 1e4`, residual scaling omitted `|r|^3` and `|a2 r^2|`, and `float(flint.acb)` raised `TypeError`; fixed with `z_abs = float(abs(zc))` and full polynomial scale.
   - **T1 SVP2019 Fig. 2/3 contradiction (`12:20Z`)**: discovered that printed `D_exp = 9.16e-8 m^2/s, tau = 0.1 s, g_tilde = 1e-4` gives `D_exp*tau/l_osc^2 = 165.8`, collapsing Eq. (5) to `q0/l_osc = 1.000002` (not `1.25` in Fig. 2) and reducing shifts by `10^4x` (not `~1.8x` in Fig. 3) at `100*D_exp`; added `AUD-15`.
   - **T2 `2502.14986v2` molecule count (`12:07Z`)**: visual inspection of `2502.14986v2` p. 4 caught `M = 4.4(3)e9` (replacing initial `1e9` estimate in both Python and `crosscheck.cpp`).
   - **T2 SHB instability vs thermalized damping (`64140251`)**: at weakly thermalized 585 nm (`Gamma_abs/kappa_c = 0.94`), spatial hole burning drives negative collective-mode damping (`-219 MHz` uniform, `-167 MHz` `w_p=6 l_osc`). Added well-thermalized 570 nm (`Gamma_abs/kappa_c = 41.7`) benchmark where `w_p <= 6 l_osc` yields strictly positive damping (`+128.2 MHz` dipole, `+337.6 MHz` quadrupole, `+418.8 MHz` breathing; `4.83e8x` above passive TO anti-damping).
   - **T3 thin-DBR lateral-spreading cross-terms (`12:08Z`)**: SymPy caught exact `O(L0, d_dbr)` corrections `(1 - 3 k_f^2/k_s^2)` and `(1 - k_d^2/k_s^2)` missing from the naive series-resistance approximation.
   - **T3 Stehfest half-space film offset (`64140516`)**: `L0 = 1e-9 m` left an exact `L0/(12 k_f) = 0.24%` residual against the zero-thickness `erf` solution; reduced test thickness to `1e-12 m` and upgraded Stehfest to `M=16` at 80 dps.
   - **T4 `n2d_cur` vs `n3d_cur = n2d_cur / L0` dimensional bug (`12:21Z`)**: sanity-checking `ic_rescue_factor = 1.000` caught a missing `/ L0` in `q_cond_2d`, `kb_eff`, and `ic_rescue_factor` (underestimating condensate bulk/triplet heating by `1/L0`). Fixed cleanly, verified exact units, and added both `prompt_nonrad` and exact Jablonski `relaxed_S1_IC` energy-conservation models plus the `570 nm` scenario.
   - **T5 physical damping check (`12:28Z`)**: initial T5 target used `585 nm` (SHB-unstable) and then `570 nm` at `50/200 us` (where condensate extinguished from triplet loss). Switched T5 4-run CRLB budgets strictly to surviving (`N0/N0_0 > 0.35`), strictly damped (`gamma_d > 0`) regimes: `EG_air_sig1e-21_570nm` at `0.5, 1.0, 5.0 us` and `MeOH_air` at `50, 200 us`.
   - **Audit `AUD-13` & `AUD-14`/`AUD-15` (`64140516`)**: caught factor `10^4` unit slip in molar decadic extinction conversion (`10 * sigma_m2 * N_A / ln 10 = 115,820 M^-1 cm^-1` vs `116,000`, `0.16%`) and fixed `checks[-2]` vs `checks[-1]` overwrite of `AUD-15`.
