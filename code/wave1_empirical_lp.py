#!/usr/bin/env python3
"""
Wave 1 Master Empirical Script (v3.1 — Post-Audit Patched)
Produces frozen `truth/empirical_truth.json` for the Global South ENSO /
Sovereign Buffers / Industrial Reagent Chokepoints paper.

All 4 Wave 1 Audit Blocking Fixes implemented:
  1. Same-sample (2006-2024) no-ToT baseline paired side-by-side with `twfe_with_tot_21c`
     so readers separate ToT confounding from WDI `dlog_tot` 1991-2005 missingness.
  2. Valid event-window restricted wild residual sign-flip test (`wbri_event_p`) holding X
     fixed, flipping restricted residuals e_r across the k Super El Nino event years,
     computing studentized CR1 t-stats, and reporting exact `min_attainable_p = 2 / 2^k`.
  3. Zero look-ahead standardization: `fert_intens_l5` standardized strictly on pre-sample
     (<=1990) mean/std; `dap_resid` & winsorization computed strictly within each estimation
     sample (so `pre_2022_1991_2021` has zero 2022-2024 leakage).
  4. Externalized 2021-2026 case-screen provenance loaded from `truth/case_screen_2021_2026_sources.csv`,
     uniform B=1999 WCR everywhere, dead `mannwhitneyu` call removed, `EPV <= 5` wording fixed.
"""

import json
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

SEED = 20261223
RNG = np.random.default_rng(SEED)

BASE_DIR = Path(__file__).resolve().parent.parent
INTER_DIR = BASE_DIR
TRUTH_DIR = INTER_DIR / "truth"
TRUTH_DIR.mkdir(parents=True, exist_ok=True)

CORE_21 = [
    "IND", "BRA", "PHL", "VNM", "ZAF", "CHL", "PER",  # T1
    "MEX", "COL", "MAR",                              # T2
    "JOR", "PAK", "ARG", "ECU", "ZMB", "ETH",         # T3
    "EGY", "KEN", "BGD", "TUN", "GHA",                # T4
]
CORE_22_LKA = CORE_21 + ["LKA"]

FERT_NET_IMP_PCT = {
    "IND": 1.12, "BRA": 4.18, "PHL": 0.60, "VNM": 0.20, "ZAF": 0.29, "CHL": -0.04, "PER": 1.04,
    "MEX": 0.31, "COL": 1.23, "MAR": -6.34,
    "JOR": -4.53, "PAK": 0.69, "ARG": 1.69, "ECU": 1.39, "ZMB": 5.17, "ETH": 4.76,
    "EGY": -2.17, "KEN": 1.29, "BGD": 2.68, "TUN": -1.35, "GHA": 0.77,
    "LKA": 1.45,
}

ENSO_SIGN = {
    "IND": 1.0, "BRA": 0.0, "PHL": 1.0, "VNM": 1.0, "ZAF": 1.0, "CHL": -0.5, "PER": 1.0,
    "MEX": 0.5, "COL": 1.0, "MAR": 0.0,
    "JOR": 0.0, "PAK": 0.25, "ARG": -1.0, "ECU": 1.0, "ZMB": 1.0, "ETH": 0.5,
    "EGY": 0.0, "KEN": 0.0, "BGD": 0.25, "TUN": 0.0, "GHA": 0.5,
    "LKA": 0.5,
}

COPPER_EXP = {"CHL": 1.0, "PER": 1.0, "ZMB": 1.0}
OIL_EXP = {"COL": 1.0, "ECU": 1.0, "BRA": 0.5, "MEX": 0.5}


def build_design_matrix(df_sub, y_col, x_cols, fe_country=True, fe_year=True):
    cols_needed = [y_col, "iso3", "year"] + x_cols
    sub = df_sub.dropna(subset=cols_needed).copy()
    y = sub[y_col].values.astype(float)
    X_parts = [np.ones((len(sub), 1)), sub[x_cols].values.astype(float)]
    col_names = ["const"] + list(x_cols)

    if fe_country:
        c_dum = pd.get_dummies(sub["iso3"], prefix="c", drop_first=True, dtype=float)
        X_parts.append(c_dum.values)
        col_names.extend(c_dum.columns.tolist())
    if fe_year:
        y_dum = pd.get_dummies(sub["year"], prefix="y", drop_first=True, dtype=float)
        X_parts.append(y_dum.values)
        col_names.extend(y_dum.columns.tolist())

    X = np.hstack(X_parts)
    return sub, y, X, col_names


def ols_cluster_and_dk(sub, y, X, col_names, target_cols, max_lag=2):
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    n, k = X.shape

    clusters = sub["iso3"].values
    uniq_c = np.unique(clusters)
    G = len(uniq_c)
    meat_cr = np.zeros((k, k))
    for g in uniq_c:
        idx = clusters == g
        sg = X[idx].T @ resid[idx]
        meat_cr += np.outer(sg, sg)
    dof_cr = (G / (G - 1.0)) * ((n - 1.0) / max(n - k, 1))
    V_cr = dof_cr * (XtX_inv @ meat_cr @ XtX_inv)
    se_cr = np.sqrt(np.maximum(np.diag(V_cr), 1e-18))

    years = sub["year"].values
    uniq_t = np.sort(np.unique(years))
    T = len(uniq_t)
    h_t = np.zeros((T, k))
    for ti, yr in enumerate(uniq_t):
        idx = years == yr
        h_t[ti] = X[idx].T @ resid[idx]
    S_dk = h_t.T @ h_t
    for L in range(1, min(max_lag, T - 1) + 1):
        w = 1.0 - L / (max_lag + 1.0)
        Gamma_L = h_t[L:].T @ h_t[:-L]
        S_dk += w * (Gamma_L + Gamma_L.T)
    V_dk = (T / max(T - 1.0, 1.0)) * (XtX_inv @ S_dk @ XtX_inv)
    se_dk = np.sqrt(np.maximum(np.diag(V_dk), 1e-18))

    out = {"n_obs": int(n), "n_clusters": int(G), "n_years": int(T)}
    for tc in target_cols:
        j = col_names.index(tc)
        t_cr = beta[j] / se_cr[j]
        p_cr = float(2.0 * stats.t.sf(abs(t_cr), df=max(G - 1, 1)))
        t_dk = beta[j] / se_dk[j]
        p_dk = float(2.0 * stats.t.sf(abs(t_dk), df=max(T - 1, 1)))
        out[tc] = {
            "beta": float(beta[j]),
            "se_cr": float(se_cr[j]),
            "t_cr": float(t_cr),
            "p_cr": p_cr,
            "se_dk": float(se_dk[j]),
            "t_dk": float(t_dk),
            "p_dk": p_dk,
        }
    return out, XtX_inv, beta, resid


def wild_cluster_bootstrap_t(sub, y, X, col_names, target_col, B=1999, rng=None):
    """Restricted Wild Cluster Bootstrap-t (WCR, Rademacher weights) per MacKinnon et al. (2023)."""
    if rng is None:
        rng = np.random.default_rng(SEED)
    j = col_names.index(target_col)
    n, k = X.shape
    clusters = sub["iso3"].values
    uniq_c, inv_idx = np.unique(clusters, return_inverse=True)
    G = len(uniq_c)

    XtX_inv = np.linalg.pinv(X.T @ X)
    beta_u = XtX_inv @ (X.T @ y)
    e_u = y - X @ beta_u
    dof = (G / (G - 1.0)) * ((n - 1.0) / max(n - k, 1))

    q_j = XtX_inv[j, :]
    z_j = X @ q_j
    s_obs = np.bincount(inv_idx, weights=z_j * e_u, minlength=G)
    se_obs = np.sqrt(max(dof * np.sum(s_obs ** 2), 1e-18))
    t_obs = float(beta_u[j] / se_obs)

    X_r = np.delete(X, j, axis=1)
    beta_r = np.linalg.pinv(X_r.T @ X_r) @ (X_r.T @ y)
    e_r = y - X_r @ beta_r

    M_X = np.eye(n) - X @ XtX_inv @ X.T
    V_c = rng.choice([-1.0, 1.0], size=(B, G))
    V_obs = V_c[:, inv_idx]
    E_star_raw = V_obs * e_r[None, :]
    E_star = E_star_raw @ M_X.T
    beta_star = E_star_raw @ z_j

    C_mat = np.zeros((n, G))
    C_mat[np.arange(n), inv_idx] = 1.0
    S_star = (E_star * z_j[None, :]) @ C_mat
    se_star = np.sqrt(np.maximum(dof * np.sum(S_star ** 2, axis=1), 1e-18))
    t_star = beta_star / se_star

    p_wcr = float((1.0 + np.sum(np.abs(t_star) >= abs(t_obs))) / (B + 1.0))
    return p_wcr, t_obs


def wbri_event_p(sub, y, X, col_names, target_col, event_years):
    """
    Valid Event-Window Restricted Wild Residual Sign-Flip Test (studentized CR1 t-stats):
    Holds X fixed, imposes H0: beta_j = 0 to obtain restricted residuals e_r, and enumerates
    all 2^k sign flips applied to e_r across the k Super El Nino event years (leaving non-event
    years unflipped at +1). Reports exact studentized p-value and theoretical minimum attainable
    p-value (2 / 2^k).
    """
    j = col_names.index(target_col)
    n, k_cols = X.shape
    clusters = sub["iso3"].values
    uniq_c, inv_idx = np.unique(clusters, return_inverse=True)
    G = len(uniq_c)
    dof = (G / (G - 1.0)) * ((n - 1.0) / max(n - k_cols, 1))

    XtX_inv = np.linalg.pinv(X.T @ X)
    beta_u = XtX_inv @ (X.T @ y)
    e_u = y - X @ beta_u
    z_j = X @ XtX_inv[j, :]
    s_obs = np.bincount(inv_idx, weights=z_j * e_u, minlength=G)
    t_obs = float(beta_u[j] / np.sqrt(max(dof * np.sum(s_obs ** 2), 1e-18)))

    k = len(event_years)
    min_p = float(2.0 / (2 ** k)) if k > 0 else 1.0
    if k == 0:
        return {"k_events": 0, "min_attainable_p": 1.0, "p_wbri_event": 1.0}

    X_r = np.delete(X, j, axis=1)
    beta_r = np.linalg.pinv(X_r.T @ X_r) @ (X_r.T @ y)
    e_r = y - X_r @ beta_r
    M_X = np.eye(n) - X @ XtX_inv @ X.T
    years_arr = sub["year"].values

    t_stars = []
    for signs in product([-1.0, 1.0], repeat=k):
        v = np.ones(n)
        for yr, sgn in zip(event_years, signs):
            v[years_arr == yr] = sgn
        e_raw = v * e_r
        b_star = float(z_j @ e_raw)
        e_star = M_X @ e_raw
        s_star = np.bincount(inv_idx, weights=z_j * e_star, minlength=G)
        se_star = np.sqrt(max(dof * np.sum(s_star ** 2), 1e-18))
        t_stars.append(b_star / se_star)

    t_stars = np.array(t_stars)
    p_wbri = float(np.mean(np.abs(t_stars) >= abs(t_obs) - 1e-12))
    return {
        "k_events": int(k),
        "event_years": [int(yr) for yr in event_years],
        "min_attainable_p": round(min_p, 4),
        "p_wbri_event": round(p_wbri, 4),
    }


def prepare_panel(df_raw, iso_list, year_start=1991, year_end=2024):
    """
    Prepares panel strictly within [year_start, year_end] (with 1989-1990 pre-sample lags)
    so DAP purging, winsorization, and pre-1991 fertilizer standardization have ZERO look-ahead leakage.
    """
    df = df_raw[(df_raw["iso3"].isin(iso_list)) & (df_raw["year"] <= year_end)].copy()
    df = df.sort_values(["iso3", "year"]).reset_index(drop=True)

    df["fert_imp_pct"] = df["iso3"].map(FERT_NET_IMP_PCT)
    df["enso_sign"] = df["iso3"].map(ENSO_SIGN)
    df["is_cu_exp"] = df["iso3"].map(lambda x: COPPER_EXP.get(x, 0.0))
    df["is_oil_exp"] = df["iso3"].map(lambda x: OIL_EXP.get(x, 0.0))

    # Kilian-purged DAP residual strictly within [year_start, year_end]
    yrs = df[["year", "dlog_dap", "d_igrea", "dlog_oil"]].drop_duplicates().sort_values("year")
    yrs_est = yrs[(yrs["year"] >= year_start) & (yrs["year"] <= year_end)].dropna(
        subset=["dlog_dap", "d_igrea", "dlog_oil"]
    ).copy()
    m_full = sm.OLS(yrs_est["dlog_dap"], sm.add_constant(yrs_est[["d_igrea", "dlog_oil"]])).fit()
    m_igrea = sm.OLS(yrs_est["dlog_dap"], sm.add_constant(yrs_est[["d_igrea"]])).fit()
    yrs_est["dap_resid"] = m_full.resid
    yrs_est["dap_resid_igrea"] = m_igrea.resid
    df = df.merge(yrs_est[["year", "dap_resid", "dap_resid_igrea"]], on="year", how="left")

    # Log FX depreciation & winsorization strictly within [year_start, year_end]
    df["dlog_fx"] = df.groupby("iso3")["fx_lcu_usd"].transform(lambda s: np.log(s).diff() * 100.0)
    in_win = (df["year"] >= year_start) & (df["year"] <= year_end)
    for col in ["cpi_infl", "dlog_fx", "imf_nfl_pct_gdp"]:
        p1, p99 = df.loc[in_win, col].quantile(0.01), df.loc[in_win, col].quantile(0.99)
        df[col + "_w"] = df[col].clip(p1, p99)

    # Strictly pre-sample (<=1990) standardized 5-year lagged WDI fertilizer usage intensity
    df["log_fert_kg_ha"] = np.log1p(df["fert_kg_ha"].clip(lower=0))
    df["fert_intens_l5"] = df.groupby("iso3")["log_fert_kg_ha"].shift(5)
    pre91 = df[df["year"] <= 1990]["log_fert_kg_ha"]
    pre91_by_c = df[df["year"] <= 1990].groupby("iso3")["log_fert_kg_ha"].mean()
    df["fert_intens_l5"] = df["fert_intens_l5"].fillna(df["iso3"].map(pre91_by_c))
    mu_pre, sd_pre = float(pre91.mean()), float(pre91.std())
    df["fert_intens_z"] = (df["fert_intens_l5"] - mu_pre) / sd_pre

    df["signed_oni"] = df["enso_sign"] * df["oni_djf_pos"]
    df["super_oni"] = (df["oni_djf_pos"] >= 1.5).astype(float)
    df["signed_super_oni"] = df["enso_sign"] * df["super_oni"]

    df["fert_std"] = df["fert_imp_pct"].clip(-5, 5)
    df["m_x_dap"] = df["fert_std"] * df["dap_resid"]
    df["m_wdi_x_dap"] = df["fert_intens_z"] * df["dap_resid"]
    df["signed_int"] = df["signed_oni"] * df["m_x_dap"]
    df["signed_int_wdi"] = df["signed_oni"] * df["m_wdi_x_dap"]
    df["super_int"] = df["signed_super_oni"] * df["m_x_dap"]
    df["cu_x_p"] = df["is_cu_exp"] * df["dlog_copper"]
    df["oil_x_p"] = df["is_oil_exp"] * df["dlog_oil"]

    for col in ["res_months", "ca_pct_gdp", "dlog_fx_w", "gdp_growth", "cpi_infl_w",
                "exports_pct_gdp", "imports_pct_gdp", "imf_nfl_pct_gdp_w"]:
        df[f"{col}_l1"] = df.groupby("iso3")[col].shift(1)
        for h in [0, 1]:
            df[f"{col}_f{h}"] = df.groupby("iso3")[col].shift(-h)
            df[f"{col}_chg{h}"] = df[f"{col}_f{h}"] - df[f"{col}_l1"]

    df_est = df[(df["year"] >= year_start) & (df["year"] <= year_end)].copy()
    meta = {
        "dap_purge_r2_igrea_only": round(float(m_igrea.rsquared), 4),
        "dap_purge_r2_igrea_oil": round(float(m_full.rsquared), 4),
        "pre91_fert_mu": round(mu_pre, 4),
        "pre91_fert_sd": round(sd_pre, 4),
    }
    return df_est, meta


def run_twfe_suite(df_est, outcomes, x_base, target_cols, B=1999):
    res = {}
    for key, col, ytype, label in outcomes:
        res[key] = {}
        for h in [0, 1]:
            ycol = f"{col}_f{h}" if ytype == "level" else f"{col}_chg{h}"
            xcols = x_base + [f"{col}_l1"]
            sub, y, X, cnames = build_design_matrix(df_est, ycol, xcols, fe_country=True, fe_year=True)
            est, _, _, _ = ols_cluster_and_dk(sub, y, X, cnames, target_cols)
            for tc in target_cols:
                p_wcr, _ = wild_cluster_bootstrap_t(sub, y, X, cnames, tc, B=B, rng=RNG)
                est[tc]["p_wcr"] = round(p_wcr, 4)
            rec = {"n_obs": est["n_obs"], "n_clusters": est["n_clusters"], "n_years": est["n_years"]}
            for tc in target_cols:
                d = est[tc]
                rec[tc] = {
                    "beta": round(d["beta"], 3),
                    "se_cr": round(d["se_cr"], 3),
                    "p_cr": round(d["p_cr"], 4),
                    "p_wcr": d["p_wcr"],
                    "se_dk": round(d["se_dk"], 3),
                    "p_dk": round(d["p_dk"], 4),
                }
            res[key][f"h{h}"] = rec
    return res


def auc_score(y_true, scores):
    """Exact ROC AUC with tie handling."""
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    comp = (pos[:, None] > neg[None, :]).astype(float) + 0.5 * (pos[:, None] == neg[None, :]).astype(float)
    return float(comp.mean())


def run_case_screen_2021_2026():
    """Loads externalized provenance CSV and runs Descriptive Risk Ranking / Case Screen."""
    csv_path = TRUTH_DIR / "case_screen_2021_2026_sources.csv"
    df_cs = pd.read_csv(csv_path)
    df_cs["fx_gfn_2021"] = df_cs["gfn_2021_pct_gdp"] * df_cs["alpha_2021_fx_share"]

    out = {
        "provenance_file": "truth/case_screen_2021_2026_sources.csv",
        "note": "Descriptive Risk Ranking / Case Screen only (EPV <= 5 across hard_default [1.0-2.0] and 3-var imf_uct [3.33-3.67]; NOT a formal statistical model-selection test).",
    }
    for sample_name, sub_df in [("core_21", df_cs[df_cs["iso3"] != "LKA"]), ("plus_lka_22", df_cs)]:
        out[sample_name] = {}
        for outcome_col in ["hard_default_22_26", "imf_uct_22_26"]:
            y = sub_df[outcome_col].values.astype(int)
            n_pos = int(y.sum())
            n_tot = len(y)
            scores_map = {
                "M1_GFN": sub_df["gfn_2021_pct_gdp"].values,
                "M2_alpha_FX": sub_df["alpha_2021_fx_share"].values,
                "M4_FX_GFN": sub_df["fx_gfn_2021"].values,
            }

            def loocv_linear_auc(X_mat, y_vec):
                preds = np.zeros(len(y_vec))
                for i in range(len(y_vec)):
                    tr = np.arange(len(y_vec)) != i
                    X_tr = sm.add_constant(X_mat[tr], has_constant="add")
                    X_te = np.concatenate([[1.0], X_mat[i]])
                    b = np.linalg.pinv(X_tr.T @ X_tr) @ (X_tr.T @ y_vec[tr])
                    preds[i] = float(X_te @ b)
                return auc_score(y_vec, preds)

            rec = {
                "n_total": n_tot,
                "n_events": n_pos,
                "epv_2var": round(n_pos / 2.0, 2),
                "epv_3var": round(n_pos / 3.0, 2),
            }
            for mname, sc in scores_map.items():
                obs_auc = auc_score(y, sc)
                loo_aucs = [auc_score(np.delete(y, i), np.delete(sc, i)) for i in range(n_tot)]
                B_perm = 4999
                ge = sum(1 for _ in range(B_perm) if auc_score(RNG.permutation(y), sc) >= obs_auc - 1e-12)
                p_perm = (1.0 + ge) / (B_perm + 1.0)
                rec[mname] = {
                    "auc": round(obs_auc, 3),
                    "loo_auc_min": round(float(np.nanmin(loo_aucs)), 3),
                    "loo_auc_max": round(float(np.nanmax(loo_aucs)), 3),
                    "p_perm": round(p_perm, 4),
                }
            X_m3 = sub_df[["gfn_2021_pct_gdp", "alpha_2021_fx_share"]].values
            X_m5 = sub_df[["gfn_2021_pct_gdp", "alpha_2021_fx_share", "fx_gfn_2021"]].values
            rec["M3_GFN_plus_alpha_loocv"] = {"loocv_auc": round(loocv_linear_auc(X_m3, y), 3)}
            rec["M5_nested_full_loocv"] = {"loocv_auc": round(loocv_linear_auc(X_m5, y), 3)}
            out[sample_name][outcome_col.replace("_22_26", "")] = rec
    return out


def main():
    df_raw = pd.read_csv(INTER_DIR / "wave1_panel_enriched.csv")
    df21_91_24, meta21 = prepare_panel(df_raw, CORE_21, 1991, 2024)
    df21_06_24, _ = prepare_panel(df_raw, CORE_21, 2006, 2024)  # same-sample baseline for dlog_tot
    df21_91_21, _ = prepare_panel(df_raw, CORE_21, 1991, 2021)  # strictly zero 2022-2024 leakage
    df21_97_24, _ = prepare_panel(df_raw, CORE_21, 1997, 2024)
    df22_91_24, _ = prepare_panel(df_raw, CORE_22_LKA, 1991, 2024)

    core_outcomes = [
        ("res_months", "res_months", "chg", "FX Reserves (mo)"),
        ("ca_pct_gdp", "ca_pct_gdp", "chg", "Current Account (% GDP)"),
        ("dlog_fx_w", "dlog_fx_w", "level", "FX Deprec. (%, wins.)"),
        ("gdp_growth", "gdp_growth", "level", "Real GDP Growth (pp)"),
        ("cpi_infl_w", "cpi_infl_w", "level", "CPI Inflation (pp, wins.)"),
    ]
    mech_outcomes = [
        ("exports_pct_gdp", "exports_pct_gdp", "chg", "Exports (% GDP, chg)"),
        ("imports_pct_gdp", "imports_pct_gdp", "chg", "Imports (% GDP, chg)"),
        ("imf_nfl_pct_gdp_w", "imf_nfl_pct_gdp_w", "level", "IMF Net Flows (% GDP)"),
    ]

    print("1. Primary TWFE LP (21c, 1991-2024, B=1999 WCR + DK)...")
    twfe_main = run_twfe_suite(
        df21_91_24, core_outcomes,
        ["signed_oni", "m_x_dap", "signed_int", "cu_x_p", "oil_x_p"],
        ["signed_oni", "m_x_dap", "signed_int"], B=1999
    )

    print("2. Same-Sample 2006-2024 No-ToT vs. With-ToT Comparison (B=1999)...")
    twfe_06_24_notot = run_twfe_suite(
        df21_06_24, core_outcomes,
        ["signed_oni", "m_x_dap", "signed_int", "cu_x_p", "oil_x_p"],
        ["signed_oni", "m_x_dap", "signed_int"], B=1999
    )
    twfe_06_24_tot = run_twfe_suite(
        df21_06_24, core_outcomes,
        ["signed_oni", "m_x_dap", "signed_int", "cu_x_p", "oil_x_p", "dlog_tot"],
        ["signed_oni", "m_x_dap", "signed_int"], B=1999
    )

    print("3. Mechanism-Channel LHS LPs (Exports, Imports, IMF Net Flows; B=1999)...")
    twfe_mech = run_twfe_suite(
        df21_91_24, mech_outcomes,
        ["signed_oni", "m_x_dap", "signed_int", "cu_x_p", "oil_x_p"],
        ["signed_oni", "m_x_dap", "signed_int"], B=1999
    )

    print("4. Pre-1991 Standardized WDI Lagged Fertilizer Intensity (B=1999)...")
    twfe_wdi = run_twfe_suite(
        df21_91_24, core_outcomes[:2],
        ["signed_oni", "m_wdi_x_dap", "signed_int_wdi", "cu_x_p", "oil_x_p"],
        ["signed_oni", "m_wdi_x_dap", "signed_int_wdi"], B=1999
    )

    print("5. Rolling Cutoffs (1991-2021 zero-leakage, 1997-2024) & +LKA (B=1999)...")
    twfe_pre22 = run_twfe_suite(
        df21_91_21, core_outcomes[:2],
        ["signed_oni", "m_x_dap", "signed_int", "cu_x_p", "oil_x_p"],
        ["signed_oni", "m_x_dap", "signed_int"], B=1999
    )
    twfe_97_24 = run_twfe_suite(
        df21_97_24, core_outcomes[:2],
        ["signed_oni", "m_x_dap", "signed_int", "cu_x_p", "oil_x_p"],
        ["signed_oni", "m_x_dap", "signed_int"], B=1999
    )
    twfe_plus_lka = run_twfe_suite(
        df22_91_24, core_outcomes[:2],
        ["signed_oni", "m_x_dap", "signed_int", "cu_x_p", "oil_x_p"],
        ["signed_oni", "m_x_dap", "signed_int"], B=1999
    )

    print("6. Exploratory SupE Triple Diagnostic (valid studentized residual sign-flip WBRI)...")
    super_yrs = sorted(df21_91_24.loc[df21_91_24["super_oni"] == 1.0, "year"].unique().tolist())
    sup_diag = {
        "status": "EXPLORATORY DIAGNOSTIC ONLY (demoted from primary evidence)",
        "super_elnino_years": [int(y) for y in super_yrs],
        "results": {},
    }
    for key, col, ytype, label in core_outcomes[:2]:
        sup_diag["results"][key] = {}
        for h in [0, 1]:
            ycol = f"{col}_f{h}" if ytype == "level" else f"{col}_chg{h}"
            xcols = ["signed_super_oni", "m_x_dap", "super_int", "cu_x_p", "oil_x_p", f"{col}_l1"]
            sub, y, X, cnames = build_design_matrix(df21_91_24, ycol, xcols)
            est, _, _, _ = ols_cluster_and_dk(sub, y, X, cnames, ["super_int"])
            p_wcr, _ = wild_cluster_bootstrap_t(sub, y, X, cnames, "super_int", B=1999, rng=RNG)
            wbri = wbri_event_p(sub, y, X, cnames, "super_int", [yr for yr in super_yrs if yr in sub["year"].values])
            loeo = {}
            for ev_name, drop_yrs in [("drop_1997_98", [1997, 1998]), ("drop_2015_16", [2015, 2016]), ("drop_2023_24", [2023, 2024])]:
                sub_ev, y_ev, X_ev, cn_ev = build_design_matrix(df21_91_24[~df21_91_24["year"].isin(drop_yrs)], ycol, xcols)
                est_ev, _, _, _ = ols_cluster_and_dk(sub_ev, y_ev, X_ev, cn_ev, ["super_int"])
                loeo[ev_name] = {
                    "beta": round(est_ev["super_int"]["beta"], 3),
                    "p_cr": round(est_ev["super_int"]["p_cr"], 4),
                    "n_obs": est_ev["n_obs"],
                }
            sup_diag["results"][key][f"h{h}"] = {
                "n_obs": est["n_obs"],
                "beta": round(est["super_int"]["beta"], 3),
                "se_cr": round(est["super_int"]["se_cr"], 3),
                "p_cr": round(est["super_int"]["p_cr"], 4),
                "p_wcr": round(p_wcr, 4),
                "p_dk": round(est["super_int"]["p_dk"], 4),
                "wbri_event_studentized": wbri,
                "leave_one_event_out": loeo,
            }

    print("7. 2021 -> 2022-2026 Case Screen / Descriptive Risk Ranking (externalized CSV)...")
    case_screen = run_case_screen_2021_2026()

    truth = {
        "schema_version": "v3.1-audited",
        "data_cutoff_date": "2026-12-23",
        "sample_meta": {
            "n_countries_core": 21,
            "core_countries": CORE_21,
            "sensitivity_country": "LKA",
            "years": "1991-2024",
            "max_country_years_core": 714,
            "max_country_years_plus_lka": 748,
            "winsorized_outcomes": ["dlog_fx_w", "cpi_infl_w", "imf_nfl_pct_gdp_w"],
            "unwinsorized_outcomes": ["res_months", "ca_pct_gdp", "gdp_growth", "exports_pct_gdp", "imports_pct_gdp"],
            "wcr_bootstrap_reps": 1999,
            "imf_nfl_missing_country": "CHL (0/34 obs -> 20 clusters)",
            "wdi_fert_pre91_missing_country": "ETH (0/2 pre-1991 obs -> N=695/673)",
            **meta21,
        },
        "twfe_main_21c": twfe_main,
        "twfe_2006_2024_tot_comparison": {
            "note": "WDI dlog_tot is non-null only from 2006 onward (399/378 obs). Both columns use the exact same 2006-2024 sample to separate ToT confounding from 1991-2005 sample attrition.",
            "same_sample_no_tot": twfe_06_24_notot,
            "same_sample_with_tot": twfe_06_24_tot,
        },
        "twfe_mechanism_channels_21c": twfe_mech,
        "twfe_wdi_lagged_fert_21c": {
            "note": "Uses 5-yr lagged WDI fert_kg_ha standardized strictly on pre-1991 (<=1990) stats. Conceptually measures agricultural usage intensity (positive for all countries) rather than HS 31 net trade balance (negative for exporters MAR/JOR/EGY/TUN), which explains sign divergence on net exporters.",
            "results": twfe_wdi,
        },
        "robustness_rolling_cutoffs": {
            "pre_2022_1991_2021_zero_leak": twfe_pre22,
            "hs_era_1997_2024": twfe_97_24,
            "plus_lka_22c_1991_2024": twfe_plus_lka,
        },
        "exploratory_super_elnino_diagnostic": sup_diag,
        "case_screen_2021_2026": case_screen,
    }

    out_path = TRUTH_DIR / "empirical_truth.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(truth, f, indent=2)
    print(f"\nSaved audited {out_path}")

    print("\n=== SAME-SAMPLE 2006-2024 NO-ToT vs WITH-ToT CHECK ===")
    for k in ["res_months", "ca_pct_gdp"]:
        for h in ["h0", "h1"]:
            a = twfe_06_24_notot[k][h]
            b = twfe_06_24_tot[k][h]
            print(f"{k:12s} {h} (N={a['n_obs']} vs {b['n_obs']}) | NoToT sONI={a['signed_oni']['beta']:+.3f} mDAP={a['m_x_dap']['beta']:+.3f} | WithToT sONI={b['signed_oni']['beta']:+.3f} mDAP={b['m_x_dap']['beta']:+.3f}")

    print("\n=== VALID STUDENTIZED WBRI ON SupE TRIPLE ===")
    for k in ["res_months", "ca_pct_gdp"]:
        for h in ["h0", "h1"]:
            r = sup_diag["results"][k][h]
            print(f"SupE {k:11s} {h} | beta={r['beta']:+.3f} | WCR={r['p_wcr']:.3f} | WBRI_studentized={r['wbri_event_studentized']}")


if __name__ == "__main__":
    main()
