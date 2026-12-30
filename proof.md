# Proof & Technical Derivation — PC-399

**Problem:** [PC-399 · Thermo-optic shift of collective modes in a dye-cavity photon condensate](https://openrsi.foundation/openrsi-physics/#commons/p/PC-399) (`PC-000399`).  
**Claim:** `partial result` (analytic theorems, coupled open-dissipative numerical predictions, multilayer heat-diffusion modeling, 4-run Cramér–Rao detectability analysis, and dynamic primary-source literature audit). Direct laboratory measurement of spatial dipole, quadrupole, and breathing shifts while varying mirror/solvent thermal diffusion remains open.

---

## 1. Theorem 1 — Audit & Exact Structure of Passive SVP 2019 (`scripts/prove_theorem_1.py`, `data/results_t1.json`)

### 1.1 Exact Paraxial Thermo-Optic Coefficients
In a planar-curved dye microcavity with cutoff wavelength $\lambda_c$, longitudinal wavevector $k_z$, and refractive index $n_0$, the paraxial cutoff energy and effective 2D photon mass are
$$E_c(n) = \hbar\omega_c = \frac{\hbar k_z c}{n}, \qquad m = \frac{\hbar\omega_c}{(c/n_0)^2} = \frac{\hbar k_z n_0}{c}, \qquad \Omega = \frac{c}{n_0}\sqrt{\frac{2}{L_0 R}}.$$
Differentiating $E_c(n)$ with respect to temperature ($\beta = dn/dT < 0$ for solvents) gives
$$g_T = \frac{dE_c}{dT} = -\frac{\beta \hbar\omega_c}{n_0} = -\frac{\beta m c^2}{n_0^3} > 0, \qquad B = \frac{E_c \Gamma_{\mathrm{heat}}}{L_0 C_v} = \frac{m c^2 \Gamma_{\mathrm{heat}}}{L_0 n_0^2 C_v}.$$
SymPy verifies that `arXiv:1906.06214v1` prints $g_T = -\beta m c^2/n_0$ (missing $1/n_0^2 = 1/2.1316$ at $n_0 = 1.46$, unlike Eq. (3) of `arXiv:1710.01706v1`) and $B = m c^2 \Gamma/(L_0 n_0 c_p\rho)$ (missing $1/n_0 = 1/1.46$), overstating $g_T B$ by $n_0^3 = 3.1121$. Additional audited discrepancies in `arXiv:1906.06214v1`:

| Item | Printed | Exact / Reference | Ratio / Note |
| --- | --- | --- | --- |
| $g_T$ index power | $1/n_0$ | $1/n_0^3$ | $n_0^2 = 2.1316\times$ |
| $B$ index power | $1/n_0$ | $1/n_0^2$ | $n_0 = 1.46\times$ |
| $\Gamma_{\mathrm{heat}}$ | $1\,\mathrm{s}^{-1}$ | $\sim 1\,\mathrm{ns}^{-1}$ needed for $\tilde{g}\sim 10^{-4}$ | $\tilde{g}(\Gamma=1) = 1.343\times 10^{-13}$ |
| $\beta$ (EG) | $-4.68\times 10^{-4}\,\mathrm{K}^{-1}$ | $-2.6\times 10^{-4}\,\mathrm{K}^{-1}$ (589 nm) | $1.80\times$ (coincides with $9/5$) |
| $D_0$ (EG) | $9.16\times 10^{-8}\,\mathrm{m}^2/\mathrm{s}$ | $1.006\times 10^{-7}\,\mathrm{m}^2/\mathrm{s}$ | $+9.84\%$ (`W/(m kg)` unit typo) |
| Eq. (5) $q_0/\ell_{\mathrm{osc}}$ | $\sim 1.25$ (Fig. 2, $N_0=3.5\times 10^4$) | $1.00002$ ($D_{\exp}\tau/\ell_{\mathrm{osc}}^2 = 165.86$) | $\tilde{g}=0.757$ needed at printed $D_{\exp}\tau$ |

Note on Supp. p. 9 timescale (`AUD-06` withdrawn in revision 1): the printed instability timescale $\sim 10^4\,\mathrm{s}$ agrees in order of magnitude with our certified dipole root below ($\mathrm{Re}(s)/\Omega = 1.425\times 10^{-16}$, giving $1/\mathrm{Re}(s) = 2.96\times 10^4\,\mathrm{s}$ at $N_0 = 3.5\times 10^4$ and $5.18\times 10^4\,\mathrm{s}$ at $N_0 = 2.0\times 10^4$); only the inline expression $10^{-6}/\Omega$ printed next to $\sim 10^4\,\mathrm{s}$ appears garbled (`4.30 us` is not the corrected physical timescale).

Also noted from visual inspection of Supp. pp. 7–8: Eq. (S8) writes $L_1^2/(4\pi^2 D_1)$ instead of lowest 2D square Dirichlet mode $\tau_\perp = L_\perp^2/(2\pi^2 D_1) = 0.203\,\mathrm{s}$ (for $L_\perp = 2\,\mathrm{mm}$), and Eqs. (S15c)/(S15f) contain derivative-order typos (`\partial_t q_i`, `\partial_t^2 s_i^2`, `q_k`).

### 1.2 Exact Passive Dipole Instability (Routh–Hurwitz Theorem)
Linearizing the conservative retarded dipole cumulant equations $\delta\ddot{x} + (\Omega^2 - \omega_T^2)\delta x = -\omega_T^2 \delta y$, $\delta\dot{y} = \gamma_T(\delta x - \delta y)$ (with $\gamma_T = 1/\tau > 0$ and $\omega_T^2 = 2\Delta T_0 G_{T\psi} g_T / [m(q_0^2 + s_0^2)] > 0$) yields
$$P_3(s) = s^3 + \gamma_T s^2 + (\Omega^2 - \omega_T^2) s + \gamma_T \Omega^2 = 0.$$
The second Hurwitz determinant is strictly negative identically:
$$\Delta_2 = a_2 a_1 - a_3 a_0 = \gamma_T(\Omega^2 - \omega_T^2) - \gamma_T\Omega^2 = -\gamma_T \omega_T^2 < 0.$$
Hence every oscillatory passive dipole branch grows exponentially ($\mathrm{Re}(s) > 0$) while shifting downward ($|\mathrm{Im}(s)| < \Omega$). SymPy proves both exact limits:
- Retarded ($\gamma_T \ll \Omega$): $\omega_d = \sqrt{\Omega^2 - \omega_T^2} + \mathcal{O}(\gamma_T^2/\Omega)$, $\mathrm{Re}(s) = +\frac{\gamma_T\omega_T^2}{2(\Omega^2 - \omega_T^2)} + \mathcal{O}(\gamma_T^3/\Omega^2)$.
- Instantaneous ($\gamma_T \to \infty$): $P_3(s)/\gamma_T \to s^2 + \Omega^2$ (exact Kohn restoration: $\omega_d \to \Omega$, $\mathrm{Re}(s) \to 0^+$). At $\omega_T/\Omega = 0.5$, $\gamma_T/\Omega = 10^4$ gives $\omega_d/\Omega = 0.9999999987$, $\mathrm{Re}(s)/\Omega = 1.25\times 10^{-5}$.

Certified 80-dps `python-flint` Arb dipole roots at $D = D_{\exp}$, $\tau = 0.1\,\mathrm{s}$, $\tilde{g} = 1.343\times 10^{-4}$ agree with ISO C++17 to `< 1e-14` (`N_0 = 3.5e4`: `freq/Omega = [0.999996621086877774 +/- 7.94e-20]`, `growth/Omega = [1.42508907650149977e-16 +/- 2.74e-34]`).

---

## 2. Theorem 2 — Microscopic Open-Dissipative Dye Response & Stability (`scripts/prove_theorem_2.py`, `data/results_t2.json`)

### 2.1 Exact Non-Equilibrium Kennard–Stepanov Damping
Using measured CC-BY-4.0 R6G spectra (Zenodo `10852936`, Schmitt, Weitz & Klaers), local regression across $\pm 2.5\,\mathrm{nm}$ confirms exact Kennard–Stepanov scaling $\partial_\omega\ln(B_{21}/B_{12}) = -\hbar/(k_B T)$ at $T_{\mathrm{eff}} = 300.00\,\mathrm{K}$ (`2.5460e-14 s` vs `2.5461e-14 s` at 585 nm). Expanding $G(\omega) - \Lambda(\omega)$ around $\omega_c$ with steady-state gain clamping $G = \Gamma_{\mathrm{abs}} + \kappa_c + \kappa_{TT}$ gives the exact non-equilibrium Kennard–Stepanov coefficient:
$$\eta_{\mathrm{KS}} = \frac{\hbar}{2}\left[\frac{\Gamma_{\mathrm{abs}}}{k_B T} - (\kappa_c + \kappa_{TT})\frac{\partial_\omega \sigma_e}{\sigma_e} + \kappa_{TT}\frac{\partial_\omega \sigma_{TT}}{\sigma_{TT}}\right].$$
Across `570–590 nm` (1.5 mM R6G in ethylene glycol, $n_0 = 1.431$, $L_0 = 1.5\,\mu\mathrm{m}$, $R = 1\,\mathrm{m}$), $\eta_{\mathrm{KS}}$ spans `9.246e-4` (`570 nm`, $\Gamma_{\mathrm{abs}} = 7.263\times 10^{10}\,\mathrm{s}^{-1}$, $Q_{\mathrm{KS}} = 540.8$) down to `3.141e-5` (`590 nm`, $Q_{\mathrm{KS}} = 15,919$), with `585 nm` yielding $\eta_{\mathrm{KS}} = 7.1027\times 10^{-5}$ (matching C++17 to machine precision). Note the crucial distinction: coherent collective-mode damping $\eta_{\mathrm{KS}}\Omega$ is $\sim 165\times$ smaller than the single-photon optical reabsorption rate $\Gamma_{\mathrm{abs}}$.

### 2.2 Multi-Mode Laguerre–Gaussian Galerkin Spectrum & SHB Boundary
Coupling the 2D paraxial field perturbations $(a_p, b_p)$ to the spatially resolved excited molecular fraction $f_p$ in the orthonormal radial Laguerre–Gaussian basis ($N_{\mathrm{modes}} = 6, 10, 14$; convergence `4.665e-10` between $N=10$ and $N=14$) yields:

| Regime ($N_0 = 10^5$, $N_{\mathrm{modes}} = 14$) | Pump $w_p/\ell_{\mathrm{osc}}$ | Dipole $\gamma/2\pi$ (MHz) | Quad. $\gamma/2\pi$ (MHz) | Breath. $\gamma/2\pi$ (MHz) | Stable? |
| --- | --- | ---: | ---: | ---: | --- |
| 585 nm ($\Gamma_{\mathrm{abs}}/\kappa_c = 0.94$) | uniform | -219.19 | -390.06 | -341.72 | No (SHB) |
| 585 nm ($\Gamma_{\mathrm{abs}}/\kappa_c = 0.94$) | 6.0 | -166.93 | -269.85 | -205.84 | No (SHB) |
| 570 nm ($\Gamma_{\mathrm{abs}}/\kappa_c = 41.7$) | uniform | -46.32 | -81.09 | -69.54 | No (SHB) |
| 570 nm ($\Gamma_{\mathrm{abs}}/\kappa_c = 41.7$) | 8.0 | +53.79 | +161.61 | +215.64 | Yes |
| 570 nm ($\Gamma_{\mathrm{abs}}/\kappa_c = 41.7$) | 6.0 | +128.22 | +337.62 | +418.82 | Yes |
| 570 nm ($\Gamma_{\mathrm{abs}}/\kappa_c = 41.7$) | 4.0 | +325.62 | +786.28 | +921.31 | Yes |

Spatial hole burning (depletion of $f_1(0)$ under the condensate core) destabilizes strictly uniform pumping and weakly thermalized $585\,\mathrm{nm}$ cavities. In the well-thermalized $570\,\mathrm{nm}$ regime with Gaussian pumping $w_p \le 8\ell_{\mathrm{osc}}$, all three spatial collective modes acquire strictly positive physical damping exceeding the worst-case passive thermo-optic anti-damping ($\sim 1.67\,\mathrm{s}^{-1}$) by **`4.83e8x`** (at $w_p = 6\ell_{\mathrm{osc}}$).

### 2.3 Connection to `arXiv:2502.14986v2` (PRL 135, 033603, 2025)
In the uniform $\ell = 0$ low-frequency sector, the exact $2\times 2$ photon–molecule Jacobian yields $\omega_0^2 = [B_{\mathrm{em}}(\bar{n}+1) + B_{\mathrm{abs}}\bar{n}]\kappa + B_{\mathrm{em}}M_e(\Gamma_\downarrow + P)/\bar{n}$ (reducing to $\omega_{\mathrm{rel}}^2 \approx (B_{\mathrm{abs}} + B_{\mathrm{em}})\kappa\bar{n}$ at large $\bar{n}$) and full damping rate $\Gamma = -\mathrm{tr}(J) = B_{\mathrm{em}}(\bar{n}+1) + B_{\mathrm{abs}}\bar{n} + B_{\mathrm{em}}M_e/\bar{n} + \Gamma_\downarrow + P$, with overdamped-to-underdamped exceptional points at $Q = \omega_0/\Gamma = 1/2$. Using the paper's quoted `570 nm` rates ($\kappa = 7.4\times 10^9\,\mathrm{s}^{-1}$, $\Gamma_\downarrow = 244\times 10^6\,\mathrm{s}^{-1}$, $M = 4.4\times 10^9$, and Bonn Zenodo `10852936` `570 nm` row $B_{\mathrm{abs}} = 491.78\,\mathrm{s}^{-1}$, $B_{\mathrm{em}} = 23,332.86\,\mathrm{s}^{-1}$ matching the paper's $492\,\mathrm{Hz}$ and $23.3\,\mathrm{kHz}$), the exact $2\times 2$ Jacobian gives at $\bar{n} = 9000$: $M_e = 9.112\times 10^7$ (paper: $\approx 9\times 10^7$), $\omega_0/2\pi = 204.18\,\mathrm{MHz}$, $\Gamma/2\pi = 111.38\,\mathrm{MHz}$ (amplitude decay $\Gamma/4\pi = 55.69\,\mathrm{MHz}$), $Q = 1.833$, and $\omega_{\mathrm{osc}}/2\pi = 196.43\,\mathrm{MHz}$. Evaluating Eqs. (3)–(4) of `arXiv:2502.14986v2` (which omit the small pump rate $P/2\pi = 0.82\,\mathrm{MHz}$ from $\Gamma$) gives $204.10\,\mathrm{MHz}$ and $110.56\,\mathrm{MHz}$ (paper: $204\,\mathrm{MHz}$ and $110\,\mathrm{MHz}$). The lower exceptional point lies at $\bar{n}_c = 1666.3$ (paper: $\approx 1700$ theory, $\approx 1790$ fit) and the upper exceptional point lies at $\bar{n}_{c,\mathrm{upper}} = 1.221\times 10^6$ (paper: $\approx 1.2\times 10^6$). This cleanly separates the ~200 MHz spatially uniform bath mode from the ~38 GHz spatial dipole/quadrupole/breathing modes (consistent with `#551`).

---

## 3. Theorem 3 — Exact 3D Multilayer Heat-Diffusion Green's Function (`scripts/prove_theorem_3.py`, `data/results_t3.json`)

Solving $\partial_t \Delta T = \nabla\cdot[D(z)\nabla\Delta T] + S$ symmetrically on liquid ($|z|<L_0/2$, $k_f$), $\mathrm{Ta}_2\mathrm{O}_5/\mathrm{SiO}_2$ DBR ($d_d$, $k_d = 1.2\,\mathrm{W/(m\,K)}$), and substrate ($k_s$, finite $L_{\mathrm{sub}}$ or semi-infinite) yields the exact film-averaged Hankel–Laplace response:
$$\widehat{G}_{\mathrm{bulk}}(k,s) = \frac{1}{L_0 k_f q_f^2}\left[1 - \frac{\tanh(q_f L_0/2)/(q_f L_0/2)}{1 + k_f q_f Z_{\mathrm{ext}}(k,s)\tanh(q_f L_0/2)}\right], \qquad \widehat{G}_{\mathrm{surf}}(k,s) = \frac{Z_{\mathrm{ext}}(k,s)}{2}\frac{\tanh(q_f L_0/2)/(q_f L_0/2)}{1 + k_f q_f Z_{\mathrm{ext}}(k,s)\tanh(q_f L_0/2)},$$
with $Z_{\mathrm{ext}}$ obtained by the exact transmission-line formula across DBR and substrate. SymPy verifies both:
- Dirichlet mirror limit ($k_s\to\infty, d_d=0$): $\widehat{G}_{\mathrm{bulk}}(k,0) = \frac{1}{L_0 k_f k^2}\bigl(1 - \frac{\tanh(kL_0/2)}{kL_0/2}\bigr)$.
- Exact thin-film + thin-DBR expansion including **lateral-spreading cross-terms**:
  $$\widehat{G}_{\mathrm{bulk}}(k,0) = \frac{1}{2 k k_s} + \frac{L_0}{12 k_f}\left(1 - 3\frac{k_f^2}{k_s^2}\right) + \frac{d_d}{2 k_d}\left(1 - \frac{k_d^2}{k_s^2}\right) + \mathcal{O}\big((L_0, d_d)^2 k\big).$$

No un-sourced $\eta_{\mathrm{out}} = 0.70$ is assumed: bulk dye non-radiative heat $(1-\Phi_f)\Gamma_{\mathrm{abs}}N_0 E_0$ (`15.31 uW` for EG) is separated from mirror-face cavity-loss absorption $f_{\mathrm{heat}}\kappa_c N_0 E_0$ (`202.55 uW` total cavity loss), swept over $f_{\mathrm{heat}}\in\{0.00, 0.05, 0.10, 0.30\}$. Static DBR thickness sweep (EG, $N_0 = 10^5$, `f_heat = 0.00 / 0.10`):

| $d_{\mathrm{DBR}}$ ($\mu\mathrm{m}$) | Fused silica (%) | Sapphire (%) | Contrast (%) |
| ---: | ---: | ---: | ---: |
| 0 | -11.740 / -25.706 | -3.042 / -3.654 | 8.697 / 22.052 |
| 1 | -12.186 / -26.955 | -5.150 / -8.696 | 7.036 / 18.258 |
| 2 | -12.478 / -27.778 | -6.982 / -13.215 | 5.497 / 14.564 |
| 3 | -12.671 / -28.327 | -8.445 / -16.932 | 4.226 / 11.395 |
| 4 | -12.802 / -28.698 | -9.562 / -19.841 | 3.240 / 8.858 |

Adding a $2\,\mu\mathrm{m}$ DBR strongly penalizes sapphire (`1 - k_d^2/k_s^2 = 0.998`) while barely altering fused silica (`0.244`), cutting static contrast by `34–37%`. Finite-substrate check ($1\,\mathrm{mm}$ vs $\infty$) differs by `1.15e-7` (FS) and `1.02e-8` (sapphire). 80-dps Gaver–Stehfest (`M=16`) matches the zero-film half-space `erf` solution to `2.23e-8` (FS) and `2.19e-6` (sapphire), demonstrating core-vs-pump timescale separation: on FS behind $2\,\mu\mathrm{m}$ DBR, `0.5 us` reaches `3.22%` (core) vs `0.80%` (pump), and `200 us` reaches `97.48%` (core) vs `39.05%` (pump).

---

## 4. Theorem 4 — Fully Coupled Time-Dependent Pulse Dynamics (`scripts/prove_theorem_4.py`, `data/results_t4.json`)

We integrate $(N_0(t), \psi_0(r,t), f_1(r,t), f_T(r,t), f_b(r,t), \Delta T_{\mathrm{pump}}(r,t), \Delta T_{\mathrm{cond}}(r,t), \Delta T_{\mathrm{mir}}(r,t))$ self-consistently using Laguerre–Gaussian eigenstates in the evolving thermal potential and Volterra–Stieltjes Hankel convolution with the exact Theorem 3 multilayer step responses (convergence from mid to fine grid: `2.97e-3` at `0.5 us`, `1.29e-3` at `200 us`). Matched pump-only references hold $P_0$ identical with $N_0 \equiv 0$. Selected results ($d_{\mathrm{DBR}} = 2\,\mu\mathrm{m}$, $f_{\mathrm{heat}} = 0.10$):

| Scenario | $t$ ($\mu\mathrm{s}$) | FS $N_0/N_{0,0}$ | Sa $N_0/N_{0,0}$ | FS $\delta\omega_d^{\mathrm{cond}}/\Omega$ (%) | Sa $\delta\omega_d^{\mathrm{cond}}/\Omega$ (%) | Contrast (%) | FS / Sa $\gamma_d/2\pi$ (MHz) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `EG_no_triplet` (585 nm) | 0.5 | 1.008 | 1.008 | -0.855 | -0.855 | 0.000 | -133.6 / -133.6 |
| `EG_no_triplet` (585 nm) | 200 | 1.308 | 1.133 | -20.243 | -11.156 | 9.087 | -71.1 / -105.1 |
| `EG_air_sig1e-21` (585 nm) | 0.5 | 0.965 | 0.965 | -0.922 | -0.922 | 0.000 | -127.9 / -127.9 |
| `EG_air_sig1e-21` (585 nm) | 200 | 0.758 | 0.650 | -29.359 | -17.556 | 11.802 | -12.6 / -51.3 |
| `EG_air_sig1e-21_relaxedIC` | 0.5 | 0.960 | 0.960 | -0.027 | -0.027 | 0.000 | -129.1 / -129.1 |
| `EG_air_sig1e-21_relaxedIC` | 200 | 0.706 | 0.620 | -20.273 | -11.562 | 8.711 | -31.6 / -61.3 |
| `EG_air_sig1e-21_570nm` | 0.5 | 0.686 | 0.686 | -6.297 | -6.297 | 0.000 | +270.0 / +270.0 |
| `EG_air_sig1e-21_570nm` | 5.0 | 0.085 | 0.086 | -14.121 | -13.911 | 0.210 | +475.2 / +474.0 |
| `EG_air_sig3.6e-21` (585 nm) | 50 | 0.000 | 0.000 | -1.836 | -0.102 | 1.735 | (extinguished) |
| `MeOH_air` (585 nm, $\tau_T=0.29\,\mu\mathrm{s}$) | 50 | 0.375 | 0.355 | -31.799 | -23.482 | 8.318 | +37.2 / +13.5 |
| `MeOH_air` (585 nm, $\tau_T=0.29\,\mu\mathrm{s}$) | 200 | 0.377 | 0.356 | -33.042 | -23.476 | 9.566 | +58.3 / +13.8 |
| `MeOH_COT_0.1us` (585 nm) | 200 | 1.034 | 0.869 | -33.652 | -21.754 | 11.898 | +12.0 / -45.8 |

**Three key physical conclusions:**
1. **DBR thermal-diffusion screening at short pulses:** For a $2\,\mu\mathrm{m}$ DBR ($D_{\mathrm{DBR}} = 6\times 10^{-7}\,\mathrm{m}^2/\mathrm{s}$), $\sqrt{4 D_{\mathrm{DBR}} t} = 1.10\,\mu\mathrm{m} < 2.0\,\mu\mathrm{m}$ at $t = 0.5\,\mu\mathrm{s}$, exponentially screening substrate contrast to `0.0000%` across every scenario.
2. **Stimulated-emission rescue of internal conversion:** At $0.5\,\mu\mathrm{s}$, `relaxed_S1_IC` (exact Jablonski energy conservation) gives `ic_rescue_factor = 0.209`, suppressing `-0.922%` (`prompt_nonrad`) down to `-0.027%`. At $200\,\mu\mathrm{s}$, dynamic triplet-absorption heating drives `8.71%` (`relaxed_S1_IC`) to `11.80%` (`prompt_nonrad`) contrast (`10.00%` to `14.37%` across $f_{\mathrm{heat}} \in [0, 0.30]$).
3. **Unquenched surviving & damped regime + burst-train proposal:** In air-saturated methanol ($\tau_T = 0.286\,\mu\mathrm{s}$), the condensate survives at $50\text{–}200\,\mu\mathrm{s}$ (`37.5–37.7%` FS, `35.5–35.6%` sapphire) with strictly positive dipole damping (`+37.2/+58.3 MHz` FS, `+13.5/+13.8 MHz` sapphire) and `8.32–9.57%` substrate contrast without chemical quenching. Furthermore, multi-pulse 3D carryover is negligible for `0.5 us / 8 ms` (`4.01e-4` FS) and `1 us / 20 ms` (`1.45e-4` FS), whereas a **`1 us / 10 us` burst train** builds `1.713x` (FS) vs `0.604x` (sapphire) carryover over 100 pulses while allowing methanol triplets to relax between pulses.

---

## 5. Theorem 5 — Exact 4-Run Poisson FIM / CRLB Budgets (`scripts/prove_theorem_5.py`, `data/results_t5.json`)

For finite-window Poisson ringdown $\mu(t) = b_0 + A_0 e^{-2\gamma t}[1 + V\cos(\omega t + \phi)]$, we invert the full $5\times 5$ Fisher information matrix over $\theta = (\omega, \gamma, \phi, A_0, b_0)$ (SymPy proves the exact $\sqrt{2}$ unknown-phase penalty: $\sigma_\omega \to \sqrt{8}\gamma/(V\sqrt{N_{\mathrm{sig}}})$). For Lorentzian spectral fitting, SymPy proves $\mathcal{I}(\omega_0) = 1/(2\gamma^2) \implies \sigma_\omega^{\mathrm{CRLB}} = \sqrt{2}\gamma/\sqrt{N_{\mathrm{det}}}$. ISO C++17 5,000-trial Poisson MLE Monte Carlo confirms empirical RMSE matches the full $5\times 5$ CRLB (`0.3115` vs `0.3010`, ratio `1.0349`).

Propagating all 4 runs plus an explicitly illustrative calibration floor $\delta\Omega/\Omega = 5\times 10^{-5}$ (`0.005%`; *design spec, not measured apparatus*) across strictly surviving, strictly damped Theorem 4 regimes (`V=0.25`, $\gamma T_{\mathrm{obs}} = 3$, $b_0/A_0 = 0.01$):

| Scenario | $t$ ($\mu\mathrm{s}$) | Contrast (%) | FS / Sa $\gamma_d/2\pi$ (MHz) | $N_{5\sigma}$ spec / ringdown | Note |
| --- | ---: | ---: | --- | --- | --- |
| `EG_air_sig1e-21_570nm` | 0.5 | 0.0000 | +270.0 / +270.0 | unresolvable / unresolvable | DBR-screened |
| `EG_air_sig1e-21_570nm` | 1.0 | 0.0000 | +304.5 / +304.5 | unresolvable / unresolvable | DBR-screened |
| `EG_air_sig1e-21_570nm` | 5.0 | 0.2101 | +475.2 / +474.0 | `9.98e3` / `6.29e5` | DBR breakout |
| `MeOH_air` | 50.0 | 8.3175 | +37.2 / +13.5 | sys.-limited ($<1$ / $2$ ph.) | Dominant: drift/jitter |
| `MeOH_air` | 200.0 | 9.5660 | +58.3 / +13.8 | sys.-limited ($<1$ / $3$ ph.) | Dominant: drift/jitter |

---

## 6. Assumptions, Limitations & Open Questions

- **Partial result:** Direct experimental observation of spatial collective-mode shifts while varying thermal diffusion remains open.
- **Photophysical brackets:** R6G triplet/bleaching constants (`tau_T`, `sigma_TT`, `phi_b`) are taken from Crossref-verified metadata and handbook/literature brackets (paywalled PDFs not opened); exact laboratory values depend on dissolved oxygen, dye concentration, and solvent purity.
- **Adiabatic wavefunction & mean-field scope:** Theorem 4 assumes quasi-steady condensate occupation and instantaneous radial eigenstates ($\Omega \gg 1/\tau_{\mathrm{th}}$), neglects thermal-photon-cloud heating and polarization splitting, and treats the DBR as a homogeneous effective layer ($k_{\mathrm{DBR}} = 1.2\,\mathrm{W/(m\,K)}$).
- **Large-shift regime:** At `-20%` to `-34%` shifts, exact Laguerre–Gaussian diagonalization remains non-perturbative, though full 2D time-dependent Gross–Pitaevskii + spatial-density thermal-cloud simulations and experimental calibration of shot-to-shot $\delta N_0/N_0$ remain valuable next steps.
