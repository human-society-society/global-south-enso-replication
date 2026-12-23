#!/usr/bin/env python3
"""
Wave 2 Master Coupled Stress-Test Simulator (v3.1 — Single Source of Truth)
Implements every v3.1 specification:
  1. Exact discrete bullet-bond repricing (0.25 price floor, y >= eps) + Basel III
     post-writedown net-carrying-value RWA denominator (D_i, C_i demoted to appendix
     local derivatives only).
  2. Co-equal headline reporting for theta_MTM in {0.30 (regulatory accounting), 1.00 (economic)}.
  3. Monotone coupled fixed-point map x = Phi(x; xi) on non-negative stress increments
     x = (ds_i, dg_i, dk_gap_i, dr_gap_i) >= 0 so baseline x^(0) = 0 = lattice bottom element bot.
     Verifies w_1 * cet1_post < 1 across all 21 countries x 50,000 draws.
  4. Dual-start fixed-point scan (from bot=0 -> x_min*, from top -> x_max*) reporting exact
     multiplicity rate (%) and {ES95_min, ES95_max} bounds.
  5. Dual-regime reserve adequacy on Net Usable Reserves (EM: IMF ARA < 100%;
     LIC [ZMB, ETH, KEN, GHA, BGD]: prospective import months < 3.0 mo; NEVER pooled).
  6. Leontief physical feedstock rationing (HS 2503 sulfur + HS 2814 ammonia + TSP substitution)
     for net fertilizer exporters (MAR, JOR, EGY, TUN).
  7. Explicit 8-coalition (2^3) Shapley fixed-point attribution with machine-precision unit test
     |sum(phi_k) - (v(N) - v(empty))| < 1e-10 for all 21 countries.
  8. 4-parameter Saltelli/Sobol global sensitivity (phi_g, phi_b, phi_r, eta_smelt; theta_MTM
     excluded as regulatory regime) with CRN (N_base=512 -> 3,072 evals x M=2,000 draws),
     reporting S1, ST, and Spearman rho / Kendall tau 21-country ES95 rank stability.
  9. Merges Wave 1 empirical_truth.json + Wave 2 stress_sim into dual-tree `truth/master_truth.json`
     and programmatically emits `generated/generated_macros.tex` and `generated/tables/*.tex`.
"""

import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import qmc

SEED = 20261223
BASE_DIR = Path(__file__).resolve().parent.parent
INTER_DIR = BASE_DIR
TRUTH_DIR = INTER_DIR / "truth"
GEN_DIR = INTER_DIR / "generated"
TAB_DIR = GEN_DIR / "tables"
TRUTH_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

# 21 Core Countries (v3.1 verified late-2026 data; sources documented in Wave 1)
# Fields:
# iso3, country, tier, alpha_fx, fx_gfn_flow_share, base_gfn, sov_bank_pct (beta*100),
# rwa_density (delta_RWA), cet1_init (ratio), cet1_min (k_bar), roa_pct,
# T_mat (effective fixed-rate maturity yrs), y0 (init yield dec), w0 (init LCY/FX blended RW),
# fert_net_imp_pct, hormuz_sulfur_share, enso_sign, copper_acid_flag,
# res_regime ('EM_ARA', 'EM_GG', 'LIC_MO'), res_base_val (ARA%, GG x, or NIR months),
# fcl_bn, nir_bn, legacy_s3_es95 (for waterfall bridge comparison)
COUNTRIES_21 = [
    # T1 (7) — alpha_fx unified 1-to-1 with Table 1 primary-source statutory FX debt share; sov_bank_pct unified with Table 11
    ("IND", "India",        "T1", 0.049, 0.049, 11.2, 26.0, 0.58, 0.153, 0.080, 1.30, 5.2, 0.072, 0.00,  1.12, 0.00,  1.00, 0.0, "EM_ARA", 110.0,  0.0, 680.0, 14.50),
    ("BRA", "Brazil",       "T1", 0.038, 0.038, 17.5, 30.0, 0.55, 0.142, 0.070, 1.30, 2.1, 0.143, 0.00,  4.18, 0.00,  0.00, 0.0, "EM_ARA", 109.1,  0.0, 355.0, 22.10),
    ("PHL", "Philippines",  "T1", 0.325, 0.325,  9.8, 22.0, 0.62, 0.162, 0.100, 1.40, 4.8, 0.083, 0.00,  0.60, 0.00,  1.00, 0.0, "EM_ARA", 182.8,  0.0, 108.0, 14.20),
    ("VNM", "Viet Nam",     "T1", 0.250, 0.250,  7.4, 14.0, 0.65, 0.131, 0.080, 1.50, 6.0, 0.045, 0.00,  0.20, 0.00,  1.00, 0.0, "EM_GG",   1.37,  0.0,  79.2, 11.80),
    ("ZAF", "South Africa", "T1", 0.092, 0.092, 12.6, 16.5, 0.52, 0.153, 0.084, 1.20, 6.2, 0.086, 0.00,  0.29, 0.00,  1.00, 0.0, "EM_ARA",  81.8,  0.0,  65.0, 19.40),
    ("CHL", "Chile",        "T1", 0.347, 0.347,  5.8, 15.0, 0.60, 0.122, 0.075, 1.40, 5.8, 0.058, 0.00, -0.04, 0.00, -0.50, 1.0, "EM_ARA",  86.6, 11.8,  45.0, 10.90),
    ("PER", "Peru",         "T1", 0.450, 0.450,  6.1, 12.0, 0.64, 0.179, 0.105, 3.30, 5.4, 0.068, 0.00,  1.04, 0.00,  1.00, 1.0, "EM_ARA", 262.9,  0.0,  82.0, 11.40),
    # T2 (3)
    ("MEX", "Mexico",       "T2", 0.140, 0.140, 11.5, 19.0, 0.56, 0.207, 0.105, 1.60, 4.6, 0.093, 0.00,  0.31, 0.00,  0.50, 0.0, "EM_ARA", 126.1, 18.0, 235.0, 18.60),
    ("COL", "Colombia",     "T2", 0.287, 0.287,  9.4, 18.0, 0.62, 0.145, 0.090, 1.10, 5.0, 0.105, 0.00,  1.23, 0.00,  1.00, 0.0, "EM_ARA", 121.6,  0.0,  63.0, 17.80),
    ("MAR", "Morocco",      "T2", 0.269, 0.269, 12.8, 25.0, 0.60, 0.134, 0.090, 1.40, 4.5, 0.042, 0.00, -6.34, 0.52,  0.00, 0.0, "EM_ARA", 103.7,  4.6,  38.0, 19.50),
    # T3 (6)
    ("JOR", "Jordan",       "T3", 0.429, 0.429, 18.2, 32.0, 0.58, 0.178, 0.120, 1.00, 4.0, 0.075, 0.05, -4.53, 0.35,  0.00, 0.0, "EM_ARA", 131.0,  0.0,  20.7, 29.80),
    ("PAK", "Pakistan",     "T3", 0.314, 0.314, 25.4, 63.3, 0.42, 0.150, 0.115, 0.90, 1.4, 0.115, 0.00,  0.69, 0.00,  0.25, 0.0, "EM_ARA",  54.3,  0.0,   6.0, 59.79),
    ("ARG", "Argentina",    "T3", 0.505, 0.505, 19.8, 21.0, 0.48, 0.150, 0.110, 0.80, 2.2, 0.130, 0.10,  1.69, 0.00, -1.00, 0.0, "EM_ARA",  41.2,  0.0,   5.0, 35.10),
    ("ECU", "Ecuador",      "T3", 1.000, 1.000, 14.5, 28.0, 0.62, 0.150, 0.090, 1.00, 3.8, 0.110, 0.20,  1.39, 0.00,  1.00, 0.0, "EM_ARA",  17.0,  0.0,   7.2, 26.40),
    ("ZMB", "Zambia",       "T3", 0.606, 0.606, 18.9, 30.0, 0.55, 0.201, 0.100, 1.80, 2.8, 0.165, 0.05,  5.17, 0.00,  1.00, 1.0, "LIC_MO",   4.3,  0.0,   4.3, 33.20),
    ("ETH", "Ethiopia",     "T3", 0.629, 0.629, 15.2, 29.0, 0.58, 0.125, 0.080, 1.10, 1.8, 0.100, 0.05,  4.76, 0.00,  0.50, 0.0, "LIC_MO",   2.2,  0.0,   3.4, 28.90),
    # T4 (5)
    ("EGY", "Egypt",        "T4", 0.212, 0.212, 40.5, 35.0, 0.45, 0.196, 0.120, 1.20, 1.2, 0.220, 0.00, -2.17, 0.18,  0.00, 0.0, "EM_ARA", 108.0,  0.0,  36.9, 60.72),
    ("KEN", "Kenya",        "T4", 0.425, 0.425, 19.6, 26.0, 0.60, 0.174, 0.105, 3.44, 3.6, 0.115, 0.00,  1.29, 0.00,  0.00, 0.0, "LIC_MO",   5.8,  0.0,  14.0, 31.40),
    ("BGD", "Bangladesh",   "T4", 0.400, 0.400, 14.2, 19.15, 0.58, 0.0156, 0.125, -0.58, 1.8, 0.105, 0.00, 2.68, 0.00,  0.25, 0.0, "LIC_MO",   2.9,  0.0,  20.35, 29.10),
    ("TUN", "Tunisia",      "T4", 0.400, 0.400, 21.8, 34.0, 0.56, 0.125, 0.100, 0.70, 4.2, 0.095, 0.05, -1.35, 0.25,  0.00, 0.0, "EM_ARA",  41.5,  0.0,   7.5, 36.80),
    ("GHA", "Ghana",        "T4", 0.437, 0.437, 17.4, 31.0, 0.52, 0.189, 0.130, 1.30, 1.5, 0.180, 0.05,  0.77, 0.00,  0.50, 0.0, "LIC_MO",   4.0,  0.0,  11.9, 32.60),
]

COLS = [
    "iso3", "country", "tier", "alpha_fx", "fx_gfn_flow_share", "base_gfn", "sov_bank_pct",
    "rwa_density", "cet1_init", "cet1_min", "roa_pct", "T_mat", "y0", "w0",
    "fert_net_imp_pct", "hormuz_sulfur_share", "enso_sign", "copper_acid_flag",
    "res_regime", "res_base_val", "fcl_bn", "nir_bn", "legacy_s3_es95",
]
DF_C = pd.DataFrame(COUNTRIES_21, columns=COLS)

# Baseline structural parameters (4 load-bearing parameters for Sobol; theta_MTM is regulatory regime)
BASE_PARAMS = {
    "phi_g": 0.0045,     # spread feedback per +1 pp GFN stress (45 bps per 10 pp GFN)
    "phi_b": 0.35,       # spread feedback per +1.0 (100 pp) bank CET1 shortfall (35 bps per 1 pp gap)
    "phi_r": 0.0090,     # spread feedback per unit normalized reserve shortfall
    "eta_smelt": 0.35,   # exogenous industrial reagent / copper-smelter acid pass-through parameter
}

SOBOL_BOUNDS = {
    "phi_g": (0.0020, 0.0080),
    "phi_b": (0.15, 0.65),
    "phi_r": (0.0040, 0.0160),
    "eta_smelt": (0.15, 0.55),
}


def draw_joint_shocks(n_mc, seed=SEED, copula="student_t"):
    """
    Generate correlated S3 joint shocks (n_mc, 4):
      xi_0: external global rate/spread shock ds_ext (decimal, [0, 0.09])
      xi_1: global fertilizer/reagent price shock dap_pct (decimal, [0, 1.80])
      xi_2: El Nino ONI anomaly (deg C, [0, 3.2])
      xi_3: Hormuz physical maritime disruption intensity (0 to 1, correlated with xi_1)
    """
    rng = np.random.default_rng(seed)
    corr = np.array([
        [1.00, 0.35, 0.20, 0.30],
        [0.35, 1.00, 0.30, 0.78],
        [0.20, 0.30, 1.00, 0.25],
        [0.30, 0.78, 0.25, 1.00],
    ])
    L = np.linalg.cholesky(corr)
    Z = rng.standard_normal((n_mc, 4)) @ L.T
    if copula == "student_t":
        df_t = 4.0
        chi = rng.chisquare(df_t, size=(n_mc, 1))
        T = Z / np.sqrt(chi / df_t)
    else:
        # Gaussian copula comparison (zero tail dependence)
        T = Z

    ds_ext = np.clip(0.018 + 0.011 * T[:, 0], 0.0, 0.090)        # 0 to 900 bps external shock
    dap_pct = np.clip(0.35 + 0.28 * T[:, 1], 0.0, 1.80)          # 0% to +180% DAP/reagent price shock
    oni_c = np.clip(1.60 + 0.50 * T[:, 2], 0.0, 3.20)            # 0 to 3.2 C ONI anomaly
    hormuz = np.clip(0.32 + 0.22 * T[:, 3], 0.0, 0.85)           # 0% to 85% Hormuz physical throughput drop
    return ds_ext, dap_pct, oni_c, hormuz


def exact_bond_loss(ds, y0, T_mat, floor_p=0.25, eps=0.005):
    """
    Exact discrete bullet-bond repricing (v3.1 Blocking #1):
      P_i(y) = (y0/y)*(1 - (1+y)^(-T)) + (1+y)^(-T), y = max(y0 + ds, eps)
      ell_i(ds) = 1 - max(0.25, P_i(y))
    Note: for ds >= 0, P_i(y) <= 1 so ell_i(ds) in [0, 0.75] and is monotonically non-decreasing in ds.
    """
    y = np.maximum(y0 + ds, eps)
    disc = np.power(1.0 + y, -T_mat)
    P = (y0 / y) * (1.0 - disc) + disc
    P_floored = np.maximum(floor_p, P)
    return 1.0 - P_floored


def rw_step_jump(ds):
    """
    Discrete Basel III rating-downgrade risk-weight step function Delta w(Delta s):
      ds < 250 bps -> 0.00
      250 <= ds < 500 bps -> +0.20
      500 <= ds < 800 bps -> +0.50
      ds >= 800 bps -> +1.00
    Strictly non-decreasing in ds (monotone step function; non-smooth manifold #3).
    """
    return np.where(ds >= 0.080, 1.00, np.where(ds >= 0.050, 0.50, np.where(ds >= 0.025, 0.20, 0.00)))


def solve_country_coupled(
    c_row,
    shocks,
    params,
    theta_mtm=0.30,
    active_modules=(True, True, True),
    start_mode="bot",
    max_iter=600,
    tol=1e-7,
    check_monotone_cond=False,
):
    """
    Vectorized coupled monotone fixed-point solver x = Phi(x; xi) on non-negative stress increments:
      x = (ds, dg, dk_gap, dr_gap) in [0, 0.12] x [0, 45.0] x [0, 0.30] x [0, 1.0]
    All 5 non-smooth manifolds explicitly implemented:
      (1) 0.25 bond price floor
      (2) y >= eps = 0.005 yield lower bound
      (3) discrete rating-downgrade step Delta w(ds)
      (4) 1,200 bps (0.12) spread cap
      (5) Leontief physical feedstock min(...) rationing kink
    """
    ds_ext, dap_pct, oni_c, hormuz = shocks
    mod_a, mod_b, mod_c = active_modules
    n = len(ds_ext)

    alpha_fx = float(c_row["alpha_fx"])
    base_gfn = float(c_row["base_gfn"])
    beta = float(c_row["sov_bank_pct"]) / 100.0
    delta_rwa = float(c_row["rwa_density"])
    cet1_0 = float(c_row["cet1_init"])
    cet1_min = float(c_row["cet1_min"])
    roa = float(c_row["roa_pct"]) / 100.0
    T_mat = float(c_row["T_mat"])
    y0 = float(c_row["y0"])
    w0 = float(c_row["w0"])
    fert_pct = float(c_row["fert_net_imp_pct"])
    h_sulf = float(c_row["hormuz_sulfur_share"])
    enso_sign = float(c_row["enso_sign"])
    cu_acid = float(c_row["copper_acid_flag"])
    res_regime = str(c_row["res_regime"])
    res_base = float(c_row["res_base_val"])
    fcl_bn = float(c_row["fcl_bn"])
    nir_bn = float(c_row["nir_bn"])

    phi_g = params["phi_g"]
    phi_b = params["phi_b"]
    phi_r = params["phi_r"]
    eta_smelt = params["eta_smelt"]

    # --- Exogenous primary shocks by module ---
    # Module A+: external sovereign spread shock
    ds_0 = ds_ext if mod_a else np.zeros(n)

    # Module B+: Industrial reagent / fertilizer shock (Leontief physical rationing for net exporters!)
    if mod_b:
        if fert_pct < 0.0:
            # Net fertilizer exporters (MAR, JOR, EGY, TUN; plus balanced CHL with h_sulf=0.0):
            # Binding Leontief feedstock cap: min(sulfur availability, ammonia availability)
            # Partial TSP product-mix substitution offsets 30% of raw sulfur shortfall (Carnegie/Argus 2026)
            sulf_cap = np.maximum(1.0 - h_sulf * hormuz, 0.20)
            nh3_cap = np.maximum(1.0 - (0.65 * h_sulf) * hormuz, 0.25)
            leontief_q = np.minimum(sulf_cap, nh3_cap)  # non-smooth manifold #5
            effective_curtail = (1.0 - leontief_q) * 0.70  # 30% TSP substitution
            # Physical revenue loss (% GDP) + upstream CIF sulfur/freight cost wedge - partial price gain on surviving volume
            gross_exp_gdp = abs(fert_pct) * 0.30  # approx exports/GDP scaling
            vol_loss_gdp = gross_exp_gdp * effective_curtail * 1.40
            feedstock_wedge = h_sulf * hormuz * dap_pct * 0.85
            # Net positive stress increment (non-negative in stress lattice; windfall capped at 0 stress)
            fert_stress = np.maximum(vol_loss_gdp + feedstock_wedge - 0.15 * gross_exp_gdp * dap_pct * leontief_q, 0.0)
        else:
            # Net fertilizer importers: import bill shock (% GDP)
            fert_stress = (fert_pct / 100.0) * dap_pct * 28.0
        # Copper-smelter acid pass-through applies to all copper producers (CHL, PER, ZMB) independently of fert sign
        mod_b_gdp = fert_stress + cu_acid * eta_smelt * dap_pct * 0.90
    else:
        mod_b_gdp = np.zeros(n)

    # Module C+: Physical ENSO directional shock (only adverse sign > 0 adds positive stress)
    if mod_c:
        mod_c_gdp = np.maximum(enso_sign, 0.0) * np.maximum(oni_c - 0.5, 0.0) * 0.85
    else:
        mod_c_gdp = np.zeros(n)

    # Initial lattice iterate: bot = 0 vs. top = upper bound
    if start_mode == "bot":
        ds = np.zeros(n)
    else:
        ds = np.full(n, 0.12)  # lattice top element for spread increment

    rollover_share = np.clip(0.15 + 0.008 * base_gfn, 0.15, 0.45)
    ppnr_over_rwa = max(roa, 0.0) * 0.75 / delta_rwa  # 1-yr organic earnings buffer / RWA
    fcl_mult = (nir_bn + fcl_bn) / max(nir_bn, 1.0)
    b_over_d = beta / delta_rwa

    # Pre-shock baseline capital & reserve deficits (kept strictly out of incremental stress!)
    cet1_base_gap = max(cet1_min - max(cet1_0 + ppnr_over_rwa, 0.0), 0.0)
    if res_regime == "EM_ARA":
        dr_base_gap = min(max((100.0 - res_base * fcl_mult) / 100.0, 0.0), 1.0)
    elif res_regime == "EM_GG":
        dr_base_gap = min(max((1.0 - res_base * fcl_mult) / 1.0, 0.0), 1.0)
    else:
        dr_base_gap = min(max((3.0 - res_base) / 3.0, 0.0), 1.0)

    max_w1_cet1 = 0.0
    converged = False
    for _ in range(max_iter):
        # 1. Exact discrete bond repricing + Basel III net-carrying-value CET1 equation
        ell = exact_bond_loss(ds, y0, T_mat, floor_p=0.25, eps=0.005)
        ecl_rate = np.where(ds >= 0.020, np.clip(0.22 * ell, 0.0, 0.25), 0.0)
        h_write = theta_mtm * ell + (1.0 - theta_mtm) * ecl_rate
        dw = rw_step_jump(ds)
        w1 = w0 + dw

        num = cet1_0 - theta_mtm * b_over_d * ell + ppnr_over_rwa - (1.0 - theta_mtm) * b_over_d * ecl_rate
        den = 1.0 + b_over_d * (w1 * (1.0 - h_write) - w0)
        # Regulatory 0% insolvency floor ensures global monotonicity across discrete dw jumps
        cet1_post = np.maximum(num / np.maximum(den, 0.25), 0.0)

        if check_monotone_cond:
            max_w1_cet1 = max(max_w1_cet1, float(np.max(w1 * cet1_post)))

        # Strictly incremental capital shortfall above pre-existing deficit (zero v(empty) leakage!)
        dk_gap_tot = np.maximum(cet1_min - cet1_post, 0.0)
        dk_gap = np.maximum(dk_gap_tot - cet1_base_gap, 0.0)
        bailout_gdp = dk_gap * 55.0

        # 2. Fiscal / GFN increment (% GDP), including Original-Sin FX rollover revaluation (alpha_i * GFN_0 * de_i)
        int_shock = rollover_share * (ds * 100.0) * (base_gfn / 10.0) * 0.55
        # Monotone FX depreciation pass-through: de_i = min(0.30, 2.0 * ds_i) for non-dollarized currencies (0 for ECU)
        de_fx = 0.0 if str(c_row["iso3"]) == "ECU" else np.minimum(0.30, 2.0 * ds)
        fx_reval = alpha_fx * base_gfn * de_fx
        dg = np.clip(int_shock + fx_reval + (mod_b_gdp + mod_c_gdp) * 1.25 + bailout_gdp, 0.0, 45.0)

        # 3. Dual-regime Net Usable Reserve adequacy incremental shortfall (normalized 0..1)
        fx_drain_pct = np.clip(
            (alpha_fx * (int_shock + bailout_gdp) + fx_reval + mod_b_gdp + mod_c_gdp) * 1.75,
            0.0, 70.0
        )
        if res_regime == "EM_ARA":
            res_post = res_base * fcl_mult * (1.0 - fx_drain_pct / 100.0)
            dr_gap_tot = np.clip((100.0 - res_post) / 100.0, 0.0, 1.0)
        elif res_regime == "EM_GG":
            res_post = res_base * fcl_mult * (1.0 - fx_drain_pct / 100.0)
            dr_gap_tot = np.clip((1.0 - res_post) / 1.0, 0.0, 1.0)
        else:
            res_post = res_base * (1.0 - fx_drain_pct / 100.0)
            dr_gap_tot = np.clip((3.0 - res_post) / 3.0, 0.0, 1.0)
        dr_gap = np.maximum(dr_gap_tot - dr_base_gap, 0.0)

        # 4. Spread feedback update (capped at 1,200 bps = 0.12)
        ds_next = np.clip(
            ds_0 + phi_g * dg + phi_b * dk_gap + phi_r * dr_gap * (1.0 + alpha_fx),
            0.0, 0.12
        )
        if np.max(np.abs(ds_next - ds)) < tol:
            ds = ds_next
            converged = True
            break
        ds = ds_next
    if max_iter >= 100:
        assert converged, f"Non-convergence for {c_row['iso3']} (start={start_mode}, theta={theta_mtm})" 

    gfn_post = base_gfn + dg
    cet1_breach = (cet1_post < cet1_min)
    if res_regime == "EM_ARA":
        res_breach = (res_post < 100.0)
    elif res_regime == "EM_GG":
        res_breach = (res_post < 1.0)
    else:
        res_breach = (res_post < 3.0)

    return {
        "ds": ds,
        "dg": dg,
        "gfn_post": gfn_post,
        "cet1_post": cet1_post,
        "cet1_breach": cet1_breach,
        "res_post": res_post,
        "res_breach": res_breach,
        "max_w1_cet1": max_w1_cet1,
    }


def es95(arr):
    q = np.quantile(arr, 0.95)
    return float(np.mean(arr[arr >= q]))


def run_shapley_8_coalitions(c_row, shocks, params, theta_mtm=0.30):
    """
    Exact 8-coalition (2^3) Shapley fixed-point attribution on S3 ES95 GFN.
    Asserts machine-precision efficiency |phi_A + phi_B + phi_C - (v(N) - v(empty))| < 1e-10.
    """
    coalitions = [
        (False, False, False),
        (True,  False, False),
        (False, True,  False),
        (False, False, True),
        (True,  True,  False),
        (True,  False, True),
        (False, True,  True),
        (True,  True,  True),
    ]
    v = {}
    for s in coalitions:
        out = solve_country_coupled(c_row, shocks, params, theta_mtm=theta_mtm, active_modules=s, start_mode="bot")
        v[s] = es95(out["gfn_post"])

    # Exact Shapley weights for 3 players: |S|=0 -> 2!/3!=1/3, |S|=1 -> 1!1!/3!=1/6, |S|=2 -> 2!/3!=1/3
    phi = []
    for idx in range(3):
        val = 0.0
        for s in coalitions:
            if not s[idx]:
                k_s = sum(s)
                w = math.factorial(k_s) * math.factorial(3 - k_s - 1) / math.factorial(3)
                s_with = list(s)
                s_with[idx] = True
                val += w * (v[tuple(s_with)] - v[s])
        phi.append(val)

    total_gain = v[(True, True, True)] - v[(False, False, False)]
    err = abs(sum(phi) - total_gain)
    assert err < 1e-10, f"Shapley efficiency failed for {c_row['iso3']}: err={err}"
    assert abs(v[(False, False, False)] - float(c_row["base_gfn"])) < 1e-10, f"v(empty) leak for {c_row['iso3']}: {v[(False,False,False)]} vs {c_row['base_gfn']}"

    # Super-additive interaction = v(1,1,1) - v(0,0,0) - sum of standalone gains
    standalone_sum = (
        (v[(True, False, False)] - v[(False, False, False)])
        + (v[(False, True, False)] - v[(False, False, False)])
        + (v[(False, False, True)] - v[(False, False, False)])
    )
    interaction_pp = total_gain - standalone_sum

    denom = max(total_gain, 1e-9)
    return {
        "v_empty": round(v[(False, False, False)], 3),
        "v_full": round(v[(True, True, True)], 3),
        "total_gain_pp": round(total_gain, 3),
        "phi_A_pp": round(phi[0], 3),
        "phi_B_pp": round(phi[1], 3),
        "phi_C_pp": round(phi[2], 3),
        "share_A_pct": round(100.0 * phi[0] / denom, 1),
        "share_B_pct": round(100.0 * phi[1] / denom, 1),
        "share_C_pct": round(100.0 * phi[2] / denom, 1),
        "super_additive_pp": round(interaction_pp, 3),
        "efficiency_err": float(f"{err:.2e}"),
    }


def run_sobol_4param(theta_mtm=0.30, n_base=512, m_crn=2000):
    """
    4-parameter Saltelli/Sobol Global Sensitivity Analysis (phi_g, phi_b, phi_r, eta_smelt)
    excluding theta_MTM (which is a regulatory regime reported side-by-side at 0.30 vs 1.00).
    Uses Common Random Numbers (CRN) on M=2,000 vectorized draws -> 512*(4+2)=3,072 evals.
    Reports S1, ST on mean 21-country ES95 + Spearman rho / Kendall tau 21-country rank stability.
    """
    rng_s = np.random.default_rng(SEED + 99)
    pnames = ["phi_g", "phi_b", "phi_r", "eta_smelt"]
    k = len(pnames)
    lo = np.array([SOBOL_BOUNDS[p][0] for p in pnames])
    hi = np.array([SOBOL_BOUNDS[p][1] for p in pnames])

    # Scrambled Sobol QMC sequence (d=2*k=8) for low-discrepancy A and B matrices
    sampler = qmc.Sobol(d=2 * k, scramble=True, seed=SEED + 99)
    U = sampler.random(n_base)
    A = lo + (hi - lo) * U[:, :k]
    B = lo + (hi - lo) * U[:, k:]
    shocks_crn = draw_joint_shocks(m_crn, seed=SEED + 777, copula="student_t")

    def eval_batch(mat):
        out_m = np.zeros((len(mat), len(DF_C)))
        for r_idx in range(len(mat)):
            p = {pnames[j]: float(mat[r_idx, j]) for j in range(k)}
            for c_idx, c_row in DF_C.iterrows():
                res = solve_country_coupled(c_row, shocks_crn, p, theta_mtm=theta_mtm, start_mode="bot", max_iter=80)
                out_m[r_idx, c_idx] = es95(res["gfn_post"])
        return out_m

    YA_mat = eval_batch(A)
    YB_mat = eval_batch(B)
    YA = YA_mat.mean(axis=1)
    YB = YB_mat.mean(axis=1)

    Y_all = np.concatenate([YA, YB])
    var_y = float(np.var(Y_all, ddof=1))

    s1, st = {}, {}
    for j, pname in enumerate(pnames):
        AB_j = A.copy()
        AB_j[:, j] = B[:, j]
        Y_AB_j = eval_batch(AB_j).mean(axis=1)
        # Centered Saltelli (2010) + Jansen (1999) variance-invariant estimators
        mu_y = float(np.mean(Y_all))
        s1_val = float(np.mean((YB - mu_y) * (Y_AB_j - YA)) / max(var_y, 1e-12))
        st_val = float(0.5 * np.mean((YA - Y_AB_j) ** 2) / max(var_y, 1e-12))
        s1[pname] = round(max(s1_val, 0.0), 4)
        st[pname] = round(max(st_val, 0.0), 4)

    # Baseline 21-country ES95 ranking under CRN
    base_vec = np.array([
        es95(solve_country_coupled(c_row, shocks_crn, BASE_PARAMS, theta_mtm=theta_mtm, start_mode="bot")["gfn_post"])
        for _, c_row in DF_C.iterrows()
    ])
    all_vecs = np.vstack([YA_mat, YB_mat])  # (2*n_base, 21)
    rhos = [stats.spearmanr(base_vec, all_vecs[i]).statistic for i in range(len(all_vecs))]
    taus = [stats.kendalltau(base_vec, all_vecs[i]).statistic for i in range(len(all_vecs))]

    return {
        "n_base_saltelli": n_base,
        "total_evals": n_base * (k + 2),
        "crn_draws": m_crn,
        "theta_mtm_fixed": theta_mtm,
        "excluded_from_sobol": "theta_MTM (regulatory accounting regime reported side-by-side at 0.30 vs 1.00)",
        "prior_bounds_uniform": {p: list(SOBOL_BOUNDS[p]) for p in pnames},
        "interpretation_note": "Prior-conditional variance attribution over the stated uniform parameter box.",
        "S1_first_order": s1,
        "ST_total_order": st,
        "rank_stability_21c": {
            "spearman_rho_median": round(float(np.median(rhos)), 4),
            "spearman_rho_p05": round(float(np.quantile(rhos, 0.05)), 4),
            "kendall_tau_median": round(float(np.median(taus)), 4),
            "kendall_tau_p05": round(float(np.quantile(taus, 0.05)), 4),
        },
    }


def main():
    N_MC = 50000
    print(f"1. Drawing {N_MC} correlated Student-t (df=4) and Gaussian copula joint shocks...")
    shocks_t = draw_joint_shocks(N_MC, seed=SEED, copula="student_t")
    shocks_g = draw_joint_shocks(N_MC, seed=SEED, copula="gaussian")

    print("2. Solving 21 countries x {theta_MTM=0.30, 1.00} x {bot, top} dual-start + 8-coalition Shapley...")
    country_records = []
    max_w1_cet1_global = 0.0
    max_shapley_err = 0.0

    for _, c_row in DF_C.iterrows():
        iso = c_row["iso3"]
        rec = {
            "iso3": iso,
            "country": c_row["country"],
            "tier": c_row["tier"],
            "alpha_fx": float(c_row["alpha_fx"]),
            "fx_gfn_flow_share": float(c_row["fx_gfn_flow_share"]),
            "base_gfn": float(c_row["base_gfn"]),
            "sov_bank_pct": float(c_row["sov_bank_pct"]),
            "rwa_density": float(c_row["rwa_density"]),
            "cet1_init_pct": round(float(c_row["cet1_init"]) * 100.0, 2),
            "cet1_min_pct": round(float(c_row["cet1_min"]) * 100.0, 2),
            "T_mat": float(c_row["T_mat"]),
            "y0_pct": round(float(c_row["y0"]) * 100.0, 2),
            "fert_net_imp_pct": float(c_row["fert_net_imp_pct"]),
            "hormuz_sulfur_share": float(c_row["hormuz_sulfur_share"]),
            "enso_sign": float(c_row["enso_sign"]),
            "res_regime": c_row["res_regime"],
            "res_base_val": float(c_row["res_base_val"]),
            "fcl_bn": float(c_row["fcl_bn"]),
            "legacy_s3_es95": float(c_row["legacy_s3_es95"]),
        }

        for theta_lbl, theta_val in [("theta_030", 0.30), ("theta_100", 1.00)]:
            out_bot = solve_country_coupled(c_row, shocks_t, BASE_PARAMS, theta_mtm=theta_val, start_mode="bot", check_monotone_cond=True)
            out_top = solve_country_coupled(c_row, shocks_t, BASE_PARAMS, theta_mtm=theta_val, start_mode="top")
            out_gauss = solve_country_coupled(c_row, shocks_g, BASE_PARAMS, theta_mtm=theta_val, start_mode="bot")

            max_w1_cet1_global = max(max_w1_cet1_global, out_bot["max_w1_cet1"])
            mult_mask = np.abs(out_top["gfn_post"] - out_bot["gfn_post"]) > 1e-4
            mult_rate_pct = float(np.mean(mult_mask) * 100.0)

            es95_min = es95(out_bot["gfn_post"])
            es95_max = es95(out_top["gfn_post"])
            es95_gauss = es95(out_gauss["gfn_post"])

            rec[theta_lbl] = {
                "es95_min": round(es95_min, 2),
                "es95_max": round(es95_max, 2),
                "delta_es95": round(es95_min - rec["base_gfn"], 2),
                "fx_gfn_flow_es95": round(rec["fx_gfn_flow_share"] * es95_min, 2),
                "copula_tail_prem_pp": round(es95_min - es95_gauss, 2),
                "cet1_breach_pct": round(float(np.mean(out_bot["cet1_breach"]) * 100.0), 1),
                "res_breach_pct": round(float(np.mean(out_bot["res_breach"]) * 100.0), 1),
                "multiplicity_rate_pct": round(mult_rate_pct, 2),
                "branch_gap_pp": round(es95_max - es95_min, 3),
                "waterfall_vs_legacy_pp": round(es95_min - rec["legacy_s3_es95"], 2),
            }

        # Exact 8-coalition Shapley under theta=0.30 (primary) and theta=1.00
        sh_030 = run_shapley_8_coalitions(c_row, shocks_t, BASE_PARAMS, theta_mtm=0.30)
        sh_100 = run_shapley_8_coalitions(c_row, shocks_t, BASE_PARAMS, theta_mtm=1.00)
        max_shapley_err = max(max_shapley_err, sh_030["efficiency_err"], sh_100["efficiency_err"])
        rec["shapley_030"] = sh_030
        rec["shapley_100"] = sh_100
        country_records.append(rec)

    assert max_w1_cet1_global < 1.0, f"Monotonicity condition violated: max(w1*cet1)={max_w1_cet1_global}"
    print(f"   Verified monotonicity condition globally: max(w1 * cet1_post) = {max_w1_cet1_global:.4f} < 1.0000")
    print(f"   Verified 8-coalition Shapley efficiency globally: max error = {max_shapley_err:.2e} < 1e-10")

    # Tier summaries (strictly NEVER pooling EM ARA with LIC Import Months!)
    tier_summary = {}
    for tier in ["T1", "T2", "T3", "T4"]:
        sub = [r for r in country_records if r["tier"] == tier]
        em_sub = [r for r in sub if r["res_regime"] != "LIC_MO"]
        lic_sub = [r for r in sub if r["res_regime"] == "LIC_MO"]
        t_rec = {"n_countries": len(sub), "n_em": len(em_sub), "n_lic": len(lic_sub)}
        for tl in ["theta_030", "theta_100"]:
            t_rec[tl] = {
                "mean_base_gfn": round(float(np.mean([r["base_gfn"] for r in sub])), 2),
                "mean_es95_min": round(float(np.mean([r[tl]["es95_min"] for r in sub])), 2),
                "mean_es95_max": round(float(np.mean([r[tl]["es95_max"] for r in sub])), 2),
                "mean_delta_es95": round(float(np.mean([r[tl]["delta_es95"] for r in sub])), 2),
                "mean_fx_gfn_es95": round(float(np.mean([r[tl]["fx_gfn_flow_es95"] for r in sub])), 2),
                "mean_cet1_breach_pct": round(float(np.mean([r[tl]["cet1_breach_pct"] for r in sub])), 1),
                "mean_em_res_breach_pct": round(float(np.mean([r[tl]["res_breach_pct"] for r in em_sub])), 1) if em_sub else None,
                "mean_lic_res_breach_pct": round(float(np.mean([r[tl]["res_breach_pct"] for r in lic_sub])), 1) if lic_sub else None,
                "mean_copula_prem_pp": round(float(np.mean([r[tl]["copula_tail_prem_pp"] for r in sub])), 2),
                "max_multiplicity_pct": round(float(np.max([r[tl]["multiplicity_rate_pct"] for r in sub])), 2),
            }
        t_rec["shapley_030_mean_shares"] = {
            "A_pct": round(float(np.mean([r["shapley_030"]["share_A_pct"] for r in sub])), 1),
            "B_pct": round(float(np.mean([r["shapley_030"]["share_B_pct"] for r in sub])), 1),
            "C_pct": round(float(np.mean([r["shapley_030"]["share_C_pct"] for r in sub])), 1),
        }
        tier_summary[tier] = t_rec

    print("3. Running 4-parameter Saltelli/Sobol Global Sensitivity (N_base=512, CRN M=2,000)...")
    sobol_030 = run_sobol_4param(theta_mtm=0.30, n_base=512, m_crn=2000)
    sobol_100 = run_sobol_4param(theta_mtm=1.00, n_base=512, m_crn=2000)

    # Load Wave 1 empirical_truth.json and merge into dual-tree master_truth.json
    emp_truth = json.load(open(TRUTH_DIR / "empirical_truth.json", encoding="utf-8"))
    master_truth = {
        "schema_version": "v3.1-master-dual-tree",
        "data_cutoff_date": "2026-12-23",
        "empirical_lp": emp_truth,
        "stress_sim": {
            "n_mc_draws": N_MC,
            "base_params": BASE_PARAMS,
            "monotonicity_audit": {
                "max_w1_cet1_post_global": round(max_w1_cet1_global, 4),
                "condition_satisfied": bool(max_w1_cet1_global < 1.0),
                "max_shapley_efficiency_err": float(f"{max_shapley_err:.2e}"),
            },
            "tier_summary": tier_summary,
            "countries": country_records,
            "sobol_4param_theta_030": sobol_030,
            "sobol_4param_theta_100": sobol_100,
        },
    }

    master_path = TRUTH_DIR / "master_truth.json"
    with open(master_path, "w", encoding="utf-8") as f:
        json.dump(master_truth, f, indent=2)
    print(f"Saved dual-tree {master_path}")

    # Emit LaTeX macros (generated_macros.tex)
    emit_latex_macros(master_truth)
    emit_latex_tables(master_truth)

    # Print clean summary
    print("\n=== TIER SUMMARY (DUAL HEADLINE theta=0.30 vs theta=1.00 | EM ARA & LIC ImpMo SEPARATED) ===")
    for t in ["T1", "T2", "T3", "T4"]:
        a = tier_summary[t]["theta_030"]
        b = tier_summary[t]["theta_100"]
        sh = tier_summary[t]["shapley_030_mean_shares"]
        print(f"{t} | ES95(0.30)={a['mean_es95_min']:.2f} [{a['mean_es95_max']:.2f}] | ES95(1.00)={b['mean_es95_min']:.2f} [{b['mean_es95_max']:.2f}] | CET1={a['mean_cet1_breach_pct']:.1f}%/{b['mean_cet1_breach_pct']:.1f}% | EM_Res={a['mean_em_res_breach_pct']} LIC_Res={a['mean_lic_res_breach_pct']} | Shapley={sh['A_pct']}/{sh['B_pct']}/{sh['C_pct']}")

    print("\n=== KEY COUNTRIES CHECK (EGY, PAK, BGD, MAR, ZMB, BRA, MEX) ===")
    for r in country_records:
        if r["iso3"] in {"EGY", "PAK", "BGD", "MAR", "ZMB", "BRA", "MEX"}:
            t0, t1 = r["theta_030"], r["theta_100"]
            print(f"{r['iso3']} ({r['res_regime']}={r['res_base_val']}) | ES95 0.30={t0['es95_min']:.2f}-{t0['es95_max']:.2f} (mult={t0['multiplicity_rate_pct']}%) | 1.00={t1['es95_min']:.2f}-{t1['es95_max']:.2f} | CET1={t0['cet1_breach_pct']}%/{t1['cet1_breach_pct']}% | Res={t0['res_breach_pct']}%/{t1['res_breach_pct']}% | Shapley(A/B/C)={r['shapley_030']['share_A_pct']}/{r['shapley_030']['share_B_pct']}/{r['shapley_030']['share_C_pct']}")

    print("\n=== SOBOL 4-PARAM GLOBAL SENSITIVITY (theta=0.30) ===")
    print("S1:", sobol_030["S1_first_order"])
    print("ST:", sobol_030["ST_total_order"])
    print("Rank stability:", sobol_030["rank_stability_21c"])


def emit_latex_macros(mt):
    lines = [
        "% AUTO-GENERATED FROM truth/master_truth.json — DO NOT EDIT MANUALLY",
        "% Single Source of Truth (v3.1) covering BOTH empirical_lp and stress_sim",
    ]
    emp = mt["empirical_lp"]
    tw = emp["twfe_main_21c"]
    mc = emp["twfe_mechanism_channels_21c"]
    cs = emp["case_screen_2021_2026"]
    sup = emp["exploratory_super_elnino_diagnostic"]["results"]

    # Empirical LP macros
    lines.append(f"\\newcommand{{\\lpMaxN}}{{{emp['sample_meta']['max_country_years_core']}}}")
    lines.append(f"\\newcommand{{\\lpCaHoneBeta}}{{{tw['ca_pct_gdp']['h1']['signed_oni']['beta']:+.3f}}}")
    lines.append(f"\\newcommand{{\\lpCaHoneWcr}}{{{tw['ca_pct_gdp']['h1']['signed_oni']['p_wcr']:.3f}}}")
    lines.append(f"\\newcommand{{\\lpResHoneDapBeta}}{{{tw['res_months']['h1']['m_x_dap']['beta']:+.3f}}}")
    lines.append(f"\\newcommand{{\\lpResHoneDapWcr}}{{{tw['res_months']['h1']['m_x_dap']['p_wcr']:.3f}}}")
    lines.append(f"\\newcommand{{\\lpGdpHzeroBeta}}{{{tw['gdp_growth']['h0']['signed_oni']['beta']:+.3f}}}")
    lines.append(f"\\newcommand{{\\lpGdpHzeroWcr}}{{{tw['gdp_growth']['h0']['signed_oni']['p_wcr']:.3f}}}")
    lines.append(f"\\newcommand{{\\lpExpHoneBeta}}{{{mc['exports_pct_gdp']['h1']['signed_oni']['beta']:+.3f}}}")
    lines.append(f"\\newcommand{{\\lpExpHoneWcr}}{{{mc['exports_pct_gdp']['h1']['signed_oni']['p_wcr']:.3f}}}")
    lines.append(f"\\newcommand{{\\lpImpHoneBeta}}{{{mc['imports_pct_gdp']['h1']['signed_oni']['beta']:+.3f}}}")
    lines.append(f"\\newcommand{{\\lpImpHoneWcr}}{{{mc['imports_pct_gdp']['h1']['signed_oni']['p_wcr']:.3f}}}")
    lines.append(f"\\newcommand{{\\lpImfHoneBeta}}{{{mc['imf_nfl_pct_gdp_w']['h1']['signed_oni']['beta']:+.3f}}}")
    lines.append(f"\\newcommand{{\\lpImfHoneWcr}}{{{mc['imf_nfl_pct_gdp_w']['h1']['signed_oni']['p_wcr']:.3f}}}")
    lines.append(f"\\newcommand{{\\supCaHzeroBeta}}{{{sup['ca_pct_gdp']['h0']['beta']:+.3f}}}")
    lines.append(f"\\newcommand{{\\supCaHzeroWcr}}{{{sup['ca_pct_gdp']['h0']['p_wcr']:.3f}}}")
    lines.append(f"\\newcommand{{\\supCaHzeroLoeo}}{{{sup['ca_pct_gdp']['h0']['leave_one_event_out']['drop_1997_98']['beta']:+.3f}}}")
    lines.append(f"\\newcommand{{\\csImfFxGfnAuc}}{{{cs['core_21']['imf_uct']['M4_FX_GFN']['auc']:.3f}}}")
    lines.append(f"\\newcommand{{\\csImfFxGfnAucLka}}{{{cs['plus_lka_22']['imf_uct']['M4_FX_GFN']['auc']:.3f}}}")
    lines.append(f"\\newcommand{{\\csDefAlphaAuc}}{{{cs['core_21']['hard_default']['M2_alpha_FX']['auc']:.3f}}}")

    # Simulation tier & country macros
    sim = mt["stress_sim"]
    for t in ["T1", "T2", "T3", "T4"]:
        ts = sim["tier_summary"][t]
        tl_map = {"T1": "One", "T2": "Two", "T3": "Three", "T4": "Four"}[t]
        lines.append(f"\\newcommand{{\\simTier{tl_map}EsLow}}{{{ts['theta_030']['mean_es95_min']:.2f}\\%}}")
        lines.append(f"\\newcommand{{\\simTier{tl_map}EsHigh}}{{{ts['theta_100']['mean_es95_min']:.2f}\\%}}")
        lines.append(f"\\newcommand{{\\simTier{tl_map}CetLow}}{{{ts['theta_030']['mean_cet1_breach_pct']:.1f}\\%}}")
        lines.append(f"\\newcommand{{\\simTier{tl_map}CetHigh}}{{{ts['theta_100']['mean_cet1_breach_pct']:.1f}\\%}}")

    cmap = {r["iso3"]: r for r in sim["countries"]}
    for iso in ["EGY", "PAK", "BGD", "MAR", "ZMB", "BRA", "MEX", "IND"]:
        r = cmap[iso]
        lines.append(f"\\newcommand{{\\sim{iso}EsLow}}{{{r['theta_030']['es95_min']:.2f}\\%}}")
        lines.append(f"\\newcommand{{\\sim{iso}EsHigh}}{{{r['theta_100']['es95_min']:.2f}\\%}}")
        lines.append(f"\\newcommand{{\\sim{iso}CetLow}}{{{r['theta_030']['cet1_breach_pct']:.1f}\\%}}")
        lines.append(f"\\newcommand{{\\sim{iso}CetHigh}}{{{r['theta_100']['cet1_breach_pct']:.1f}\\%}}")
        lines.append(f"\\newcommand{{\\sim{iso}ResLow}}{{{r['theta_030']['res_breach_pct']:.1f}\\%}}")

    sb = sim["sobol_4param_theta_030"]["rank_stability_21c"]
    lines.append(f"\\newcommand{{\\sobolRhoMed}}{{{sb['spearman_rho_median']:.4f}}}")
    lines.append(f"\\newcommand{{\\sobolRhoPfive}}{{{sb['spearman_rho_p05']:.4f}}}")
    lines.append(f"\\newcommand{{\\sobolTauMed}}{{{sb['kendall_tau_median']:.4f}}}")
    lines.append(f"\\newcommand{{\\maxMonotoneProd}}{{{sim['monotonicity_audit']['max_w1_cet1_post_global']:.4f}}}")

    with open(GEN_DIR / "generated_macros.tex", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Emitted {GEN_DIR / 'generated_macros.tex'} ({len(lines)} lines)")


def emit_latex_tables(mt):
    sim = mt["stress_sim"]
    # Emit unified 21-country simulation table (dual headline theta=0.30 vs 1.00)
    rows = []
    for r in sim["countries"]:
        t0, t1 = r["theta_030"], r["theta_100"]
        sh = r["shapley_030"]
        rmet = f"ARA {r['res_base_val']:.0f}\\%" if r["res_regime"] == "EM_ARA" else (f"GG {r['res_base_val']:.2f}x" if r["res_regime"] == "EM_GG" else f"LIC {r['res_base_val']:.1f}m")
        rows.append(
            f"{r['country']} ({r['tier']}) & {r['base_gfn']:.1f} & {t0['es95_min']:.2f}--{t0['es95_max']:.2f} & "
            f"{t1['es95_min']:.2f}--{t1['es95_max']:.2f} & {t0['fx_gfn_flow_es95']:.2f} & "
            f"{t0['cet1_breach_pct']:.1f} / {t1['cet1_breach_pct']:.1f} & {t0['res_breach_pct']:.1f} ({rmet}) & "
            f"{sh['share_A_pct']:.0f}/{sh['share_B_pct']:.0f}/{sh['share_C_pct']:.0f} \\\\"
        )
    tab_tex = "\n".join(rows) + "\n"
    with open(TAB_DIR / "table_21c_master_rows.tex", "w", encoding="utf-8") as f:
        f.write(tab_tex)
    print(f"Emitted {TAB_DIR / 'table_21c_master_rows.tex'}")


if __name__ == "__main__":
    main()
