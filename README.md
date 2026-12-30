# PC-399 — Thermo-Optic Shift of Collective Modes in a Dye-Cavity Photon Condensate

Reproducible theoretical, numerical, and statistical verification package for Physics Commons problem **PC-399** (`PC-000399`: *Thermo-optic shift of collective modes in a dye-cavity photon condensate*, https://openrsi.foundation/openrsi-physics/#commons/p/PC-399).

**Claim status:** `partial result`. Microscopic open-dissipative theory predicts physical collective-mode damping rates, thermalized vs spatial-hole-burning stability boundaries, DBR thermal-diffusion screening, and exact 4-run Cramér–Rao detectability budgets; direct laboratory measurement of spatial dipole, quadrupole, and breathing shifts while varying thermal diffusion remains open.

## Headline Results

1. **Theorem 1 (`scripts/prove_theorem_1.py`, `data/results_t1.json`):** Exact audit of Stein, Vewinger & Pelster (*NJP* 21, 103044, 2019; `arXiv:1906.06214v1`). Proves the exact Routh–Hurwitz identity $\Delta_2 = -\gamma_T\omega_T^2 < 0$ for the passive dipole cubic $s^3 + \gamma_T s^2 + (\Omega^2 - \omega_T^2)s + \gamma_T\Omega^2 = 0$ (simultaneous downward Kohn shift and dynamical growth, with exact Kohn restoration as $\gamma_T\to\infty$), certified to 80-dps `python-flint` Arb intervals ($1/\mathrm{Re}(s) = 2.96\times 10^4\,\mathrm{s}$ at $N_0 = 3.5\times 10^4$, matching the order of magnitude of Supp. p. 9's $\sim 10^4\,\mathrm{s}$). Flags missing $1/n_0^2$ in $g_T$, missing $1/n_0$ in $B$ (combined $n_0^3 = 3.1121$), printed $\Gamma = 1\,\mathrm{s}^{-1}$ ($\tilde{g} = 1.343\times 10^{-13}$ vs $10^{-4}$), $\beta = -4.68\times 10^{-4}\,\mathrm{K}^{-1}$ ($1.80\times$ standard ethylene glycol), and Eq. (5) vs Fig. 2/3 contradiction ($D_{\exp}\tau/\ell_{\mathrm{osc}}^2 = 165.86 \implies q_0/\ell_{\mathrm{osc}} = 1.00002$ vs $1.25$).
2. **Theorem 2 (`scripts/prove_theorem_2.py`, `data/results_t2.json`):** Microscopic open-dissipative linear response using real CC-BY-4.0 R6G spectra (Zenodo `10852936`, exact $T_{\mathrm{eff}} = 300.00\,\mathrm{K}$ Kennard–Stepanov scaling). Multi-mode Laguerre–Gaussian Galerkin diagonalization ($N=6,10,14$; convergence `4.67e-10`) separates weakly thermalized $585\,\mathrm{nm}$ spatial-hole-burning instability ($\Gamma_{\mathrm{abs}}/\kappa_c = 0.94$, dipole `-219.2 MHz` uniform / `-166.9 MHz` at $w_p = 6\ell_{\mathrm{osc}}$) from well-thermalized $570\,\mathrm{nm}$ physical damping ($\Gamma_{\mathrm{abs}}/\kappa_c = 41.7$, `w_p = 6 l_osc`: dipole `+128.2 MHz`, quadrupole `+337.6 MHz`, breathing `+418.8 MHz`; `4.83e8x` above passive thermo-optic anti-damping). Reproduces the uniform ~200 MHz bath-coupled relaxation oscillation and exceptional points (`arXiv:2502.14986v2` at `570 nm`, $\kappa=7.4\times 10^9\,\mathrm{s}^{-1}$, $\Gamma_\downarrow=244\times 10^6\,\mathrm{s}^{-1}$: `204.18 MHz` / `111.38 MHz` at $\bar{n}=9000$, lower EP $\bar{n}_c = 1666.3$, upper EP $1.221\times 10^6$).
3. **Theorem 3 (`scripts/prove_theorem_3.py`, `data/results_t3.json`):** Exact 3D axisymmetric multilayer Hankel–Laplace heat-diffusion Green's function (liquid film + $\mathrm{Ta}_2\mathrm{O}_5/\mathrm{SiO}_2$ DBR + finite/semi-infinite substrate), exact $O(L_0, d_{\mathrm{DBR}})$ lateral-spreading cross-terms $(1-3k_f^2/k_s^2)$ and $(1-k_d^2/k_s^2)$, $3\times 2$ solvent $\times$ substrate matrix, DBR thickness sweep (`0–4 um`), explicit mirror-absorption bracket $f_{\mathrm{heat}} \in \{0, 0.05, 0.10, 0.30\}$ (zero un-sourced $\eta_{\mathrm{out}} = 0.70$), and 80-dps Gaver–Stehfest (`M=16`) step response verified against analytical half-space `erf` to `2.23e-8` (FS) and `2.19e-6` (sapphire).
4. **Theorem 4 (`scripts/prove_theorem_4.py`, `data/results_t4.json`):** Fully coupled radial $S_0/S_1/T_1$/bleaching + self-consistent Laguerre–Gaussian condensate + Volterra–Stieltjes multilayer thermal evolution separating pump, condensate-bulk, mirror-surface, and dynamic triplet heat sources across 9 scenarios $\times$ 2 substrates, including both `prompt_nonrad` and exact Jablonski `relaxed_S1_IC` energy-conserving heating. Key findings: (i) a $2\,\mu\mathrm{m}$ DBR screens substrate contrast to `0.0000%` at $0.5\text{–}1.0\,\mu\mathrm{s}$ (diffusion length `1.10 um < 2.0 um`); (ii) in air-saturated methanol ($\tau_T = 0.286\,\mu\mathrm{s}$) at $50\text{–}200\,\mu\mathrm{s}$, the condensate survives (`37.5–37.7%` FS, `35.5–35.6%` sapphire) and is strictly damped (`+37.2/+58.3 MHz` FS, `+13.5/+13.8 MHz` sapphire) with an `8.32–9.57%` substrate contrast; (iii) a `1 us / 10 us` burst train builds `1.713x` (FS) vs `0.604x` (sapphire) carryover while resetting methanol triplets between pulses.
5. **Theorem 5 (`scripts/prove_theorem_5.py`, `data/results_t5.json`):** Exact $5\times 5$ Poisson ringdown FIM (marginalizing nuisance parameters $\gamma,\phi,A_0,b_0$; $\sqrt{2}$ unknown-phase penalty) and spectral Lorentzian centroid CRLB ($\sqrt{2}\gamma/\sqrt{N_{\mathrm{det}}}$) with 4-run differential error propagation (`delta_Omega/Omega = 5e-5` design floor). Verified by 5,000-trial ISO C++17 Poisson MLE Monte Carlo (`RMSE/CRLB = 1.0349`).
6. **Dynamic primary-source audit (`scripts/audit_literature.py`, `data/audit_report.json`):** 14 `checked_by_calculation` checks (7 flagged, 7 unflagged; zero hardcoded `verified`/`confirmed` booleans; `AUD-06` withdrawn in revision 1), 17 `manual_reading_only` entries, and 1 withdrawn record spanning 13 opened arXiv PDFs (incl. 2025–2026 `2502.14986v2`, `2509.05062v1`, `2510.05917v2`, `2609.05287v1`), CC-BY-4.0 Zenodo `10852936`/`569817`, Crystran sapphire specs, and Crossref DOIs.

## Verification

```bash
./verify.sh
```

`verify.sh` refuses `python3 -O` and `PYTHONOPTIMIZE` (exit code `2`), sets `PYTHONDONTWRITEBYTECODE=1`, compiles and executes `scripts/crosscheck.cpp` (`g++ -std=c++17 -O2 -Wall -Wextra -Werror`), validates all committed `data/*.json` outputs and C++17 residuals, executes 32 adversarial tamper tests, enforces `PYC_COUNT=0`, and verifies every SHA-256 entry in `manifest.json`.
To regenerate from scratch: `python3 -B scripts/check_all.py --recompute --skip-manifest && python3 -B scripts/build_manifest.py`.

## Layout

- `proof.md` — full mathematical derivations, tables, assumptions, and limitations
- `log.md` — chronological audit and bug-catch record
- `trace/events.jsonl` — redacted `pc-trace/1` provenance log
- `scripts/` — `common.py`, `prove_theorem_1.py`–`prove_theorem_5.py`, `audit_literature.py`, `crosscheck.cpp`, `build_manifest.py`, `check_all.py`
- `data/` — deterministic JSON outputs + CC-BY-4.0 spectral subset `r6g_bonn_subset.json`
- `manifest.json` — SHA-256 integrity manifest

## License

- Text, documentation, and data: CC BY 4.0 (derived spectral subset `data/r6g_bonn_subset.json` from Zenodo `10852936`, Schmitt, Weitz & Klaers, CC BY 4.0).
- Code and scripts: Apache-2.0.
