# Anonymized Replication Package
## Multi-Channel Compound Sovereign Risk in the Global South (2027–2028)

This anonymized archive provides all code, harmonized datasets, and ground-truth JSON outputs required to reproduce the empirical regressions, coupled fixed-point stress tests, Shapley–Owen decompositions, Saltelli/Sobol sensitivity indices, policy counterfactuals, and vector figures. The manuscript source is not included in this repository.

### Archive Contents
- `code/wave1_empirical_lp.py` — 1990–2024 historical local projections (DK TWFE + Restricted Wild Cluster Bootstrap-t, `B = 1,999`) and cross-sectional diagnostic checks.
- `code/wave2_master_simulator.py` — Coupled 4-variable monotone fixed-point stress-test engine (`N_MC = 50,000`, seed `20261223`, Gauss–Seidel from lattice endpoints `0` and `top`, `max_iter = 600`, tolerance `1e-7`), 8-coalition Shapley attribution, and 4-parameter Saltelli/Sobol sensitivity analysis.
- `code/wave9_generate_all_figures.py` — Vector figure generator producing Figures 1, 2, 4, 5, 6, 7, and 8 directly from `truth/*.json` and `truth/case_screen_2021_2026_sources.csv`. Figure 2 additionally reads the manuscript (see *Figure 2 dependency* below).
- `truth/master_truth.json` — Complete 21-country coupled simulation output (`theta_MTM = 0.30` and `1.00`), monotonicity audit bounds, tier summaries, Shapley shares, and Sobol indices.
- `truth/empirical_truth.json` — Historical local projection estimates, WCR bootstrap p-values, and cross-sectional econometric outputs.
- `truth/wave9_aux.json` — Policy counterfactual deltas (P1a/P1b, P2a/P2b, P3a/P3b) and historical scenario replays.
- `truth/case_screen_2021_2026_sources.csv` — 2021–2026 sovereign distress case-screening dataset (IMF UCT and hard-default episodes).
- `wave1_panel_enriched.csv` — Harmonized 21-country, 1989–2024 macroeconomic and climate panel feeding `code/wave1_empirical_lp.py`.

### Figure 2 dependency
`code/wave9_generate_all_figures.py` opens `Global_South_ENSO_DoubleBlind_Paper.tex` at the archive root and regex-extracts the Table 1 & Table 20 cross-sectional vectors for Figure 2 (Panel B, Shapley–Owen R² decomposition). That manuscript is withheld from this repository, so `make_fig2()` raises `FileNotFoundError` and Figures 4–8 are not reached because the script runs the figure functions sequentially. To regenerate the full figure set, place a copy of the manuscript at the archive root under the expected filename and re-run. Figures 1 and the remaining panels read only from `truth/`.

### Requirements
- Python 3.10+
- `numpy`, `scipy`, `pandas`, `matplotlib`, `statsmodels`

### Quick Reproduction (from archive root)
```bash
python3 code/wave2_master_simulator.py
python3 code/wave1_empirical_lp.py
python3 code/wave9_generate_all_figures.py   # needs the manuscript at archive root, see above
```
All paths resolve automatically relative to the archive root (`Path(__file__).resolve().parent.parent`).
