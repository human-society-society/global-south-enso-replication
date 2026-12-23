#!/usr/bin/env python3
"""Wave 9: Regenerate ALL 8 Publication-Grade Figures (100% Caption-Matched Single Source of Truth)."""
import json, math, itertools, re
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import wave2_master_simulator as sim

BASE_DIR = Path(__file__).resolve().parent.parent
INTER_DIR = BASE_DIR
FIG_DIR = INTER_DIR / "generated" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
})

TIER_COLORS = {"T1": "#1F77B4", "T2": "#2CA02C", "T3": "#FF7F0E", "T4": "#D62728"}
TEAL = "#0B5D69"
NAVY = "#1B365D"
CRIMSON = "#B22222"
AMBER = "#D97706"
SLATE = "#64748B"

def save_fig(fig, stem):
    fig.savefig(FIG_DIR / f"{stem}.pdf", format="pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=220, bbox_inches="tight")
    fig.savefig(INTER_DIR / f"{stem}.pdf", format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.pdf (+ .png)")

with open(INTER_DIR / "truth" / "master_truth.json") as f:
    mt = json.load(f)
with open(INTER_DIR / "truth" / "wave9_aux.json") as f:
    aux = json.load(f)

countries = mt["stress_sim"]["countries"]
tier_sum = mt["stress_sim"]["tier_summary"]
sb = mt["stress_sim"]["sobol_4param_theta_030"]

# ==============================================================================
# FIGURE 1 (§3): Fig4_SuperAdditive_Coupling_and_Smelter_Bifurcation
# Panel A: Pakistan coupled Delta-GFN response surface (ds_ext x ONI)
# Panel B: Copper smelter cash-margin bifurcation (TC/RC vs byproduct acid price)
# ==============================================================================
def make_fig1():
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.85))
    # Panel A: Pakistan response surface directly from solve_country_coupled
    pak_row = sim.DF_C[sim.DF_C["iso3"] == "PAK"].iloc[0]
    ds_grid = np.linspace(0.0, 0.070, 55)  # 0 to 700 bps
    oni_grid = np.linspace(0.0, 3.0, 45)   # 0 to 3.0 C
    DS, ONI = np.meshgrid(ds_grid, oni_grid)
    n_pts = DS.size
    sh = (DS.ravel(), np.full(n_pts, 0.45), ONI.ravel(), np.full(n_pts, 0.35))
    out = sim.solve_country_coupled(pak_row, sh, sim.BASE_PARAMS, theta_mtm=0.30, start_mode="bot")
    DG = out["dg"].reshape(DS.shape)

    cf = axes[0].contourf(DS * 10000, ONI, DG, levels=16, cmap="YlOrRd")
    cs = axes[0].contour(DS * 10000, ONI, DG, levels=[4, 8, 12, 16], colors="black", linewidths=0.7, alpha=0.7)
    axes[0].clabel(cs, fmt="%.0f pp", fontsize=7, inline=True)
    axes[0].axvline(250, color=NAVY, linestyle="--", linewidth=0.9, alpha=0.8)
    axes[0].text(275, 2.65, "250 bps RW\nStep Trigger", fontsize=7.2, color="white", fontweight="bold", bbox=dict(boxstyle="round,pad=0.2", fc=NAVY, alpha=0.85, ec="none"))
    cbar = fig.colorbar(cf, ax=axes[0], pad=0.02)
    cbar.set_label(r"$\Delta\mathrm{GFN}$ (% GDP)", fontsize=8)
    axes[0].set_xlabel(r"External Spread Shock $\Delta s^{\mathrm{ext}}$ (bps)")
    axes[0].set_ylabel("El Niño ONI Anomaly (°C)")
    axes[0].set_title(r"A. Pakistan Coupled $\Delta\mathrm{GFN}$ Surface ($\beta=63.3\%$, $\alpha=31.4\%$)")

    # Panel B: Copper Smelter Cash-Margin Bifurcation (Remark 2)
    # Pi_m = TC/RC + 3.0 * p_acid - c_tilde; median custom smelter c_tilde = $450/t Cu, 15th-pct = $650/t Cu
    p_acid = np.linspace(0, 260, 200)
    lam = 3.0
    c_med = 450.0  # median smelter break-even at TC/RC = -200 -> p_acid = 216.7, at TC/RC = 0 -> p_acid = 150
    pi_bm = 0.0 + lam * p_acid - c_med
    pi_spot = -200.0 + lam * p_acid - c_med

    axes[1].axhline(0, color="black", linewidth=1.0, linestyle="-")
    axes[1].axhspan(-550, 0, color="#FEE2E2", alpha=0.45, label="Negative Cash Margin Zone")
    axes[1].plot(p_acid, pi_bm, color=TEAL, linewidth=2.0, label="2026 Benchmark TC/RC ($0/t)")
    axes[1].plot(p_acid, pi_spot, color=CRIMSON, linewidth=2.0, linestyle="--", label="Late-2026 Spot TC/RC (-$200/t)")
    axes[1].scatter([150.0, 216.7], [0.0, 0.0], color=[TEAL, CRIMSON], s=42, zorder=5)
    axes[1].annotate("50% Cash-Loss\nThreshold ($150/t)", xy=(150, 0), xytext=(82, 145),
                     arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.9), fontsize=7.3, color=TEAL, fontweight="bold")
    axes[1].annotate("Spot Break-Even\n($217/t)", xy=(216.7, 0), xytext=(255, -270), bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="none", alpha=0.92),
                     arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=0.9), fontsize=7.3, color=CRIMSON, fontweight="bold")
    axes[1].axvline(165, color=AMBER, linestyle=":", linewidth=1.2, label="Sulfur-Burner Parity ($165/t)")
    axes[1].set_xlim(0, 260)
    axes[1].set_ylim(-500, 360)
    axes[1].set_xlabel(r"Byproduct Sulfuric Acid Price $p_{\mathrm{acid}}$ (\$/t $\mathrm{H_2SO_4}$)")
    axes[1].set_ylabel(r"Median Smelter Cash Margin $\Pi_m$ (\$/t Cu)")
    axes[1].set_title(r"B. Copper Smelter Cash-Margin Bifurcation ($\lambda_{\mathrm{acid}}=3.0$)")
    axes[1].legend(loc="lower right", frameon=True, framealpha=0.9)
    axes[1].grid(alpha=0.2)

    plt.tight_layout(w_pad=2.2)
    save_fig(fig, "Fig4_SuperAdditive_Coupling_and_Smelter_Bifurcation")

# ==============================================================================
# FIGURE 2 (§4): Fig1_Econometric_Rigour_N21
# Panel A: LOO jackknife stability of beta_alpha across all 21 economies
# Panel B: Shapley-Owen R2 decomposition (k=5 full-coverage OLS)
# ==============================================================================
def make_fig2():
    with open(INTER_DIR / "Global_South_ENSO_DoubleBlind_Paper.tex") as f:
        tex = f.read()
    m1 = re.search(r"\\label\{tab:sample_tiers\}.*?\\bottomrule", tex, re.DOTALL).group(0)
    rows1 = []
    for line in m1.splitlines():
        if "& T" in line:
            p = [x.strip() for x in line.split("&")]
            rows1.append((p[0], p[1], float(p[2]), float(p[3]), float(p[4]), float(p[6]), float(p[7])))
    m2 = re.search(r"\\label\{tab:exposure_matrix\}.*?\\bottomrule", tex, re.DOTALL).group(0)
    eng_map = {}
    for line in m2.splitlines():
        if "& T" in line:
            p = [x.strip() for x in line.split("&")]
            nm = p[0].replace("$^*$", "")
            eng_map[nm] = float(p[4].replace("\\%", "").replace("%", "").replace("+", ""))

    df = pd.DataFrame(rows1, columns=["Country", "Tier", "Rating", "Debt", "Alpha", "Food", "Hydro"])
    df["NetEng"] = df["Country"].map(eng_map)

    # Panel A: LOO jackknife on k=2 OLS (Rating ~ Alpha + Debt)
    X2 = sm.add_constant(df[["Alpha", "Debt"]])
    y = df["Rating"]
    full_m = sm.OLS(y, X2).fit()
    full_b = float(full_m.params["Alpha"])
    infl = full_m.get_influence()
    df["LOO_b"] = [float(sm.OLS(y.drop(index=i), X2.drop(index=i)).fit().params["Alpha"]) for i in range(len(df))]
    df["Flag"] = (np.abs(infl.dfbetas[:, 1]) > 0.436) | (infl.cooks_distance[0] > 0.190)
    df_s = df.sort_values("LOO_b")

    # Panel B: Exact k=5 Shapley-Owen R2 on all 21 economies
    covs = ["Alpha", "Debt", "Food", "Hydro", "NetEng"]
    labels_pretty = {
        "Alpha": r"FX Debt Share ($\alpha_i$)",
        "Debt": "Public Debt / GDP",
        "Food": "CPI Food Weight",
        "NetEng": "Net Energy Imports",
        "Hydro": "Hydropower Share",
    }
    r2_cache = {(): 0.0}
    for k in range(1, len(covs) + 1):
        for comb in itertools.combinations(covs, k):
            r2_cache[comb] = float(sm.OLS(y, sm.add_constant(df[list(comb)])).fit().rsquared)
    r2_tot = r2_cache[tuple(covs)]
    sh = {}
    n_c = len(covs)
    for c in covs:
        val = 0.0
        others = [x for x in covs if x != c]
        for k in range(len(others) + 1):
            w = math.factorial(k) * math.factorial(n_c - k - 1) / math.factorial(n_c)
            for comb in itertools.combinations(others, k):
                k1 = tuple(x for x in covs if x in comb)
                k2 = tuple(x for x in covs if x in (comb + (c,)))
                val += w * (r2_cache[k2] - r2_cache[k1])
        sh[c] = val
    sh_items = sorted(sh.items(), key=lambda x: x[1], reverse=True)
    print(f"Fig 2 exact k=5 Shapley-Owen R2 = {r2_tot:.4f}:", {k: f"{v/r2_tot*100:.1f}%" for k, v in sh_items})

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1))
    # Plot Panel A
    colors_a = [CRIMSON if fl else TEAL for fl in df_s["Flag"]]
    ypos = np.arange(len(df_s))
    axes[0].barh(ypos, df_s["LOO_b"], color=colors_a, alpha=0.88, height=0.7)
    axes[0].axvline(full_b, color=NAVY, linestyle="--", linewidth=1.2, label=rf"Full-Sample $\hat{{\beta}}_\alpha={full_b:.4f}$")
    axes[0].axvline(0, color="black", linewidth=0.8)
    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels(df_s["Country"], fontsize=7.3)
    axes[0].set_xlabel(r"Leave-One-Out $\hat{\beta}_\alpha$ (Notches per +1 pp FX Debt)")
    axes[0].set_title(r"A. Leave-One-Out Jackknife Stability of $\hat{\beta}_\alpha$ ($N=21$)")
    handles_a = [
        Patch(color=TEAL, label="Standard Influence"),
        Patch(color=CRIMSON, label="|DFBETA|>0.436 or Cook's D>0.190"),
    ]
    axes[0].set_xlim(-0.145, 0.0)
    axes[0].legend(handles=handles_a, loc="upper left", frameon=True, framealpha=0.95, fontsize=6.6)
    axes[0].grid(axis="x", alpha=0.25)

    # Plot Panel B
    names_b = [labels_pretty[k] for k, _ in sh_items]
    pcts_b = [v / r2_tot * 100.0 for _, v in sh_items]
    cols_b = [NAVY, AMBER, TEAL, SLATE, "#94A3B8"]
    y_b = np.arange(len(names_b))
    bars = axes[1].barh(y_b, pcts_b, color=cols_b, alpha=0.9, height=0.6)
    axes[1].invert_yaxis()
    for b, p_val, (_, raw_v) in zip(bars, pcts_b, sh_items):
        axes[1].text(p_val + 1.0, b.get_y() + b.get_height()/2, f"{p_val:.1f}% (R²={raw_v:.3f})", va="center", fontsize=7.6)
    axes[1].set_xlim(0, max(pcts_b) + 22)
    axes[1].set_yticks(y_b)
    axes[1].set_yticklabels(names_b, fontsize=8.0)
    axes[1].set_xlabel("Share of Explained Rating Variance (%)")
    axes[1].set_title(rf"B. Shapley–Owen $R^2$ Decomposition (Total $R^2={r2_tot:.4f}$)")
    axes[1].grid(axis="x", alpha=0.25)

    plt.tight_layout(w_pad=2.4)
    save_fig(fig, "Fig1_Econometric_Rigour_N21")
    return r2_tot, {k: round(v / r2_tot * 100.0, 1) for k, v in sh_items}

# ==============================================================================
# FIGURE 4 (§5.4): Fig5_BankNexus_and_Spreads_Late2026
# Panel A: Bank sovereign claims (% assets) vs WB benchmarks (Table 11 exact)
# Panel B: Late-2026 5Y CDS / EMBI spreads (Table 11 exact)
# ==============================================================================
def make_fig4():
    nexus_data = [
        ("Pakistan (T3)", 63.3, "T3", None),
        ("Egypt (T4)", 35.0, "T4", None),
        ("Ghana (T4)", 31.0, "T4", None),
        ("Brazil (T1)", 30.0, "T1", None),
        ("Kenya (T4)", 26.0, "T4", None),
        ("Bangladesh (T4)", 19.15, "T4", None),
        ("Argentina (T3)", 18.0, "T3", 3.0),  # 15-21% 4-bank Q3 2026 sample
        ("South Africa (T1)", 16.5, "T1", None),
    ]
    spread_data = [
        ("Argentina (T3)†", 625.0, "T3", 30.0),  # 595-655 EMBI
        ("Pakistan (T3)", 505.9, "T3", None),
        ("Egypt (T4)", 347.7, "T4", 5.5),        # 342.2-353.1
        ("Colombia (T2)", 149.2, "T2", None),
        ("Brazil (T1)", 141.6, "T1", None),
        ("South Africa (T1)", 141.3, "T1", None),
        ("Mexico (T2)", 98.3, "T2", None),
        ("India (T1)", 87.7, "T1", None),
        ("Chile (T1)", 67.0, "T1", None),
        ("Philippines (T1)", 57.4, "T1", None),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
    # Panel A
    y_a = np.arange(len(nexus_data))
    vals_a = [x[1] for x in nexus_data]
    cols_a = [TIER_COLORS[x[2]] for x in nexus_data]
    bars_a = axes[0].barh(y_a, vals_a, color=cols_a, alpha=0.88, height=0.62)
    for idx, (_, v, _, err) in enumerate(nexus_data):
        if err:
            axes[0].errorbar(v, idx, xerr=err, fmt="none", ecolor="black", capsize=3, lw=1.1)
            axes[0].text(v + err + 1.2, idx, "15–21%", va="center", fontsize=7.5, zorder=6, bbox=dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.92))
        else:
            axes[0].text(v + 1.0, idx, f"{v:.1f}%", va="center", fontsize=7.5, zorder=6, bbox=dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.92))
    axes[0].axvline(15.0, color=SLATE, linestyle="--", linewidth=1.1, label="WB EMDE Median (15%)")
    axes[0].axvline(28.0, color=CRIMSON, linestyle=":", linewidth=1.3, label="WB Top Decile (28%)")
    axes[0].invert_yaxis()
    axes[0].set_yticks(y_a)
    axes[0].set_yticklabels([x[0] for x in nexus_data], fontsize=7.8)
    axes[0].set_xlim(0, 74)
    axes[0].set_xlabel("Sovereign Claims (% of Total Banking-Sector Assets)")
    axes[0].set_title("A. Sovereign–Bank Exposure vs. World Bank Benchmarks")
    axes[0].legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.2)
    axes[0].grid(axis="x", alpha=0.22)

    # Panel B
    y_b = np.arange(len(spread_data))
    vals_b = [x[1] for x in spread_data]
    cols_b = [TIER_COLORS[x[2]] for x in spread_data]
    axes[1].barh(y_b, vals_b, color=cols_b, alpha=0.88, height=0.65)
    for idx, (_, v, _, err) in enumerate(spread_data):
        if err:
            axes[1].errorbar(v, idx, xerr=err, fmt="none", ecolor="black", capsize=3, lw=1.0)
            lbl = "595–655" if v > 600 else "342–353"
            axes[1].text(v + err + 10, idx, lbl, va="center", fontsize=7.4)
        else:
            axes[1].text(v + 10, idx, f"{v:.1f}", va="center", fontsize=7.4)
    axes[1].axhline(2.5, color="black", linestyle="--", linewidth=0.8, alpha=0.6)
    axes[1].text(485, 2.25, "T3/T4 (342–655 bps)", fontsize=7.3, fontweight="bold", color=CRIMSON)
    axes[1].text(410, 2.95, "T1/T2 (57–149 bps)", fontsize=7.3, fontweight="bold", color=NAVY)
    axes[1].invert_yaxis()
    axes[1].set_yticks(y_b)
    axes[1].set_yticklabels([x[0] for x in spread_data], fontsize=7.8)
    axes[1].set_xlim(0, 740)
    axes[1].set_xlabel("Late-2026 Sovereign Risk Spread (5Y CDS / †EMBI, bps)")
    axes[1].set_title("B. Late-2026 Sovereign Market Risk Spreads by Tier")
    axes[1].grid(axis="x", alpha=0.22)

    plt.tight_layout(w_pad=2.4)
    save_fig(fig, "Fig5_BankNexus_and_Spreads_Late2026")

# ==============================================================================
# FIGURE 5 (§6): Fig6_Sulfur_Shock_and_Copper_Siphon
# Panel A: Elemental sulfur benchmark trajectory (2025 -> Jun-Aug 2026 -> Dec 2026)
# Panel B: Dec 2026 global copper exchange warehouse concentration
# ==============================================================================
def make_fig5():
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.85))
    # Panel A: Sulfur benchmark trajectory
    dates = ["Jul 25", "Nov 25", "Feb 26\n(Hormuz)", "Jun 26\n(Peak)", "Aug 26", "Oct 26", "Dec 26"]
    x = np.arange(len(dates))
    qsp = [258, 310, 440, 820, 890, 710, 570]
    indo = [295, 355, 510, 1275, 1080, 760, 510]

    axes[0].plot(x, indo, marker="o", color=CRIMSON, linewidth=2.1, label="CFR Indonesia Granular ($/t)")
    axes[0].plot(x, qsp, marker="s", color=TEAL, linewidth=2.1, label="Qatar QSP FOB ($/t)")
    axes[0].axvline(2, color=AMBER, linestyle="--", linewidth=1.1, alpha=0.85)
    axes[0].annotate("Feb 28 Hormuz\nDisruption", xy=(2, 920), xytext=(0.15, 920), arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.0), fontsize=7.2, color=AMBER, fontweight="bold")
    axes[0].annotate("$1,275/t Peak", xy=(3, 1275), xytext=(3.35, 1245), fontsize=7.4, color=CRIMSON, fontweight="bold")
    axes[0].annotate("$890/t QSP", xy=(4, 890), xytext=(3.15, 730), arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.8), fontsize=7.3, color=TEAL, fontweight="bold")
    axes[0].annotate("$570 QSP /\n$510 Indo", xy=(6, 540), xytext=(4.85, 340),
                     arrowprops=dict(arrowstyle="->", color="black", lw=0.8), fontsize=7.2)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(dates, fontsize=7.4)
    axes[0].set_ylim(150, 1400)
    axes[0].set_ylabel("Elemental Sulfur Price ($/tonne)")
    axes[0].set_title("A. 2025–2026 Elemental Sulfur Benchmark Trajectory")
    axes[0].legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.3)
    axes[0].grid(alpha=0.22)

    # Panel B: Global Copper Exchange Inventory Concentration (Dec 2026)
    cats = ["U.S. Warehouses\n(COMEX + U.S. LME)", "SHFE\n(China)", "Rest-of-World LME\n(10 Asia/EU Ports)", "Other / Cancelled\nWarrants"]
    vals = [1030.0, 40.1, 21.0, 23.6]  # 1030 / 1114.7 = 92.4%
    cols = [CRIMSON, AMBER, TEAL, SLATE]
    y_p = np.arange(len(cats))
    axes[1].barh(y_p, vals, color=cols, alpha=0.9, height=0.58)
    axes[1].invert_yaxis()
    for idx, v in enumerate(vals):
        pct = v / sum(vals) * 100.0
        axes[1].text(v + 18, idx, f"{v:,.1f} kt ({pct:.1f}%)", va="center", fontsize=7.8,
                     fontweight="bold" if idx == 0 else "normal")
    axes[1].set_xlim(0, 1290)
    axes[1].set_yticks(y_p)
    axes[1].set_yticklabels(cats, fontsize=7.8)
    axes[1].set_xlabel("Refined Copper Exchange Inventory (kt, Mid-Dec 2026)")
    axes[1].set_title("B. Dec 2026 Refined Copper Exchange Inventory Concentration")
    axes[1].grid(axis="x", alpha=0.22)

    plt.tight_layout(w_pad=2.4)
    save_fig(fig, "Fig6_Sulfur_Shock_and_Copper_Siphon")

# ==============================================================================
# FIGURE 6 (§7.6): Fig7_Historical_Replay_and_International_Benchmarks
# Panel A: Tier-mean incremental Delta-GFN across 5 historical regimes vs Late-2026 ES95
# Panel B: 21 Global South economies in (alpha_i, beta_i) space vs international benchmarks
# ==============================================================================
def make_fig6():
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.15))
    # Panel A: Historical Replay vs Late-2026 Joint Stress
    tiers = ["T1", "T2", "T3", "T4"]
    x = np.arange(len(tiers))
    hist_82 = [aux["tier_hist_means"][t][0] for t in tiers]
    hist_22 = [aux["tier_hist_means"][t][4] for t in tiers]
    es30_inc = []
    es100_inc = []
    for t in tiers:
        cs = [c for c in countries if c["tier"] == t]
        es30_inc.append(float(np.mean([c["theta_030"]["delta_es95"] for c in cs])))
        es100_inc.append(float(np.mean([c["theta_100"]["delta_es95"] for c in cs])))

    w = 0.20
    axes[0].bar(x - 1.5*w, hist_82, width=w, color=SLATE, label="1982--83 Peak Replay")
    axes[0].bar(x - 0.5*w, hist_22, width=w, color=AMBER, label="2022--24 Hybrid Replay")
    axes[0].bar(x + 0.5*w, es30_inc, width=w, color=TEAL, label=r"Late-2026 $\Delta\mathrm{ES}_{0.95}$ ($\theta=0.30$)")
    axes[0].bar(x + 1.5*w, es100_inc, width=w, color=CRIMSON, label=r"Late-2026 $\Delta\mathrm{ES}_{0.95}$ ($\theta=1.00$)")
    for i in range(len(tiers)):
        axes[0].text(x[i] + 1.5*w, es100_inc[i] + 0.18, f"+{es100_inc[i]:.1f}", ha="center", fontsize=7.0, color=CRIMSON, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Tier 1\n(Self-Ins.)", "Tier 2\n(Hybrid)", "Tier 3\n(IMF-Put)", "Tier 4\n(Unanch.)"], fontsize=7.8)
    axes[0].set_ylabel(r"Tier-Mean Incremental $\Delta\mathrm{GFN}$ (% GDP)")
    axes[0].set_ylim(0, max(es100_inc) + 2.2)
    axes[0].set_title(r"A. Historical Counterfactuals vs. Late-2026 Tail $\Delta\mathrm{GFN}$")
    axes[0].legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.0)
    axes[0].grid(axis="y", alpha=0.22)

    # Panel B: 21 Global South economies in (alpha_i, beta_i) space vs benchmarks
    for t in tiers:
        sub = [c for c in countries if c["tier"] == t]
        axes[1].scatter([c["alpha_fx"]*100 for c in sub], [c["sov_bank_pct"] for c in sub],
                        color=TIER_COLORS[t], s=44, alpha=0.9, label=f"2026 {t}", zorder=4, edgecolors="white", lw=0.4)
    # Benchmarks
    axes[1].scatter([2.0], [3.5], marker="s", s=65, color="black", zorder=5)
    axes[1].text(4.5, 4.0, "OECD / G7", fontsize=7.2, fontweight="bold")
    axes[1].scatter([52.0], [29.0], marker="D", s=65, color="purple", zorder=5)
    axes[1].annotate("2022 Sri Lanka\n(Default)", xy=(52.0, 29.0), xytext=(45.0, 44.5), arrowprops=dict(arrowstyle="->", color="purple", lw=1.0), fontsize=7.1, color="purple", fontweight="bold")

    # Clean non-overlapping country annotations for key economies
    ann_offsets = {
        "PAK": (2.5, -1.0), "EGY": (2.5, 1.5), "TUN": (-11, 1.5), "JOR": (2.5, 2.0),
        "BRA": (2.5, 1.5), "ECU": (-12, 2.5), "ZMB": (1.5, 2.5), "ETH": (2.5, 0.5),
        "ARG": (2.5, -2.5), "GHA": (2.5, -2.0), "IND": (2.5, -3.5), "PER": (2.5, -2.5),
    }
    for c in countries:
        iso = c["iso3"]
        if iso in ann_offsets:
            dx, dy = ann_offsets[iso]
            axes[1].text(c["alpha_fx"]*100 + dx, c["sov_bank_pct"] + dy, iso, fontsize=6.9, color="#1E293B")

    axes[1].axhline(25.0, color=CRIMSON, linestyle="--", linewidth=1.0, alpha=0.75)
    axes[1].text(63, 21.2, "25% Bank-Exposure Benchmark", fontsize=6.9, color=CRIMSON)
    axes[1].set_xlim(-2, 106)
    axes[1].set_ylim(0, 70)
    axes[1].set_xlabel(r"FX Public Debt Share $\alpha_i$ (%)")
    axes[1].set_ylabel(r"Bank Sovereign Exposure $\beta_i$ (% Assets)")
    axes[1].set_title(r"B. Global South $(\alpha_i, \beta_i)$ Positioning vs. Benchmarks")
    axes[1].legend(loc="upper right", ncol=2, frameon=True, framealpha=0.94, fontsize=6.9)
    axes[1].grid(alpha=0.22)

    plt.tight_layout(w_pad=2.2)
    save_fig(fig, "Fig7_Historical_Replay_and_International_Benchmarks")

# ==============================================================================
# FIGURE 7 (§10.2): Fig2_StressTest_GFN_TailRisk_21Countries
# ==============================================================================
def make_fig7():
    cs = sorted(countries, key=lambda c: c["theta_030"]["es95_min"])
    y = np.arange(len(cs))
    es30 = [c["theta_030"]["es95_min"] for c in cs]
    es100 = [c["theta_100"]["es95_min"] for c in cs]
    base = [c["base_gfn"] for c in cs]
    cols = [TIER_COLORS[c["tier"]] for c in cs]

    fig, ax = plt.subplots(figsize=(9.6, 5.2))
    ax.barh(y - 0.18, es30, height=0.36, color=cols, alpha=0.9, label=r"$\mathrm{ES}_{0.95}$ ($\theta_{\mathrm{MTM}}=0.30$, Reg.)")
    ax.barh(y + 0.18, es100, height=0.36, color=cols, alpha=0.45, edgecolor=cols, hatch="//", label=r"$\mathrm{ES}_{0.95}$ ($\theta_{\mathrm{MTM}}=1.00$, MTM)")
    ax.scatter(base, y, color="black", s=16, zorder=5, label="Baseline GFN (% GDP)")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{c['country']} ({c['tier']})" for c in cs], fontsize=7.6)
    ax.set_xlabel("Gross Financing Need Tail Expected Shortfall (% GDP)")
    ax.set_title("21-Country Coupled Joint-Stress Tail Risk (Exact Repricing + FX Revaluation + Basel III Net RWA)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=7.6)
    ax.grid(axis="x", alpha=0.22)
    plt.tight_layout()
    save_fig(fig, "Fig2_StressTest_GFN_TailRisk_21Countries")

# ==============================================================================
# FIGURE 8 (§10.2): Fig3_Sobol_Variance_Decomposition_Tiers
# ==============================================================================
def make_fig8():
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.85))
    tiers = ["T1", "T2", "T3", "T4"]
    x = np.arange(len(tiers))
    a_s = [tier_sum[t]["shapley_030_mean_shares"]["A_pct"] for t in tiers]
    b_s = [tier_sum[t]["shapley_030_mean_shares"]["B_pct"] for t in tiers]
    c_s = [tier_sum[t]["shapley_030_mean_shares"]["C_pct"] for t in tiers]

    axes[0].bar(x, a_s, color=NAVY, width=0.55, label="Module A+ (Sov–Bank & FX)")
    axes[0].bar(x, b_s, bottom=a_s, color=AMBER, width=0.55, label="Module B+ (Sulfur/Fert./Acid)")
    axes[0].bar(x, c_s, bottom=np.array(a_s)+np.array(b_s), color=TEAL, width=0.55, label="Module C+ (El Niño)")
    for i in range(4):
        if a_s[i] > 10:
            axes[0].text(i, a_s[i]/2, f"{a_s[i]:.1f}%", ha="center", va="center", color="white", fontsize=7.5, fontweight="bold")
        if b_s[i] >= 6.0:
            axes[0].text(i, a_s[i] + b_s[i]/2, f"{b_s[i]:.1f}%", ha="center", va="center", color="white", fontsize=7.5, fontweight="bold")
        if c_s[i] >= 5.0:
            axes[0].text(i, a_s[i] + b_s[i] + c_s[i]/2, f"{c_s[i]:.1f}%", ha="center", va="center", color="white", fontsize=7.5, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Tier 1", "Tier 2", "Tier 3", "Tier 4"])
    axes[0].set_ylim(0, 126)
    axes[0].set_ylabel("8-Coalition Shapley Share (%)")
    axes[0].set_title("A. Tier-Level 8-Coalition Shapley Attribution")
    axes[0].legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95, fontsize=6.6)

    params = ["phi_g", "phi_b", "eta_smelt", "phi_r"]
    p_lbls = [r"$\phi_g$ (GFN)", r"$\phi_b$ (CET1)", r"$\eta_{\mathrm{smelt}}$ (Acid)", r"$\phi_r$ (Res.)"]
    s1 = [sb["S1_first_order"][p] for p in params]
    st = [sb["ST_total_order"][p] for p in params]
    xp = np.arange(len(params))
    axes[1].bar(xp - 0.18, s1, width=0.35, color=TEAL, label=r"First-Order $S_1$")
    axes[1].bar(xp + 0.18, st, width=0.35, color=CRIMSON, alpha=0.85, label=r"Total-Order $S_T$")
    for i, (v1, vt) in enumerate(zip(s1, st)):
        axes[1].text(i + 0.18, vt + 0.02, f"{vt:.3f}", ha="center", fontsize=7.3)
    axes[1].set_xticks(xp)
    axes[1].set_xticklabels(p_lbls)
    axes[1].set_ylim(0, 1.12)
    axes[1].set_ylabel("Sobol Variance Share")
    rho_med = sb["rank_stability_21c"]["spearman_rho_median"]
    axes[1].set_title(rf"B. 4-Param Sobol ($\rho_{{\mathrm{{med}}}}={rho_med:.4f}$)")
    axes[1].legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.3)
    axes[1].grid(axis="y", alpha=0.22)

    plt.tight_layout(w_pad=2.2)
    save_fig(fig, "Fig3_Sobol_Variance_Decomposition_Tiers")

if __name__ == "__main__":
    make_fig1()
    r2_tot, sh_pcts = make_fig2()
    make_fig4()
    make_fig5()
    make_fig6()
    make_fig7()
    make_fig8()
    print("ALL 7 REGENERATED FIGURES COMPLETE (+ Fig8_Historical_LP_1990_2024 already verified).")
