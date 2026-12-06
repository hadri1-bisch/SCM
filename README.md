# DCE Analysis — Second-Hand vs. Fast Fashion

Discrete Choice Experiment (DCE) examining clothing consumption preferences among young adults (18–34 years old) between second-hand sweaters and new fast-fashion sweaters.  
End-to-end pipeline: Tally survey cleaning → D-efficient experimental design → data formatting → econometric modeling (Biogeme: MNL, Panel Logit, Interactions) → Willingness to Pay (WTP) estimation and *what-if* market share simulations.

---

## 📁 Project Structure

```text
final_analysis/
├── data/
│   ├── raw/              → raw Tally export (never modified)
│   ├── design/           → pre-test priors + DCE design aligned with Tally
│   └── proccessed/       → cleaned data formatted for Biogeme
├── src/                  → pipeline scripts, to be executed IN ORDER
├── notebooks/            → presentation notebooks (sample composition, model evaluation)
├── results/              → model outputs (coefficients, fit stats, CV, WTP, plots)
├── biogeme_outputs/      → Biogeme reports (.html, .yaml) generated automatically
└── README.md             → this file
```

---

## 🔢 Pipeline — Execution Order

All Python scripts must be run from the `final_analysis/` root directory (not from `src/`).

| # | Script / Notebook | Input | Main Output |
|---|-------------------|-------|-------------|
| 1 | `src/01_clean_responses.py` | `data/raw/*.csv` (Tally export) | `data/proccessed/choices_long.csv`, `respondents_demographics.csv` |
| 2 | `src/02_build_design.py` | `data/design/mes_priors_estimes.csv` | `data/design/design_dce_numeric.csv`, `design_dce_lisible.csv` *(do not re-run on macOS, see warning below)* |
| 3 | `src/03_prepare_data.py` | outputs from 1 + 2 | `data/proccessed/biogeme_data.csv` |
| 3b | `src/03b_export_demographics.py` | outputs from 1 + 3 | `data/proccessed/demographics_for_interactions.csv` |
| 4 | `src/04_model_basic_MNL.py` | `biogeme_data.csv` | `results/model_basic_*.csv` + reports in `biogeme_outputs/` |
| 5 | `src/05_cross_validation.py` | `biogeme_data.csv` | `results/cross_validation_*.csv` + reports in `biogeme_outputs/` |
| 6 | `src/06_summary_analysis.ipynb` | `demographics_for_interactions.csv` | `data/proccessed/demographics_for_interactions_clean.csv`, `results/sample_composition_plots.png`, `results/correlation_matrix.png` |
| 7 | `src/07_model_panel_logit.py` | `biogeme_data.csv` | `results/model_panel_*.csv` + reports in `biogeme_outputs/` |
| 8 | `src/08_model_interactions.py` | `biogeme_data.csv` + `demographics_for_interactions_clean.csv` | `results/model_interactions_*.csv` + reports in `biogeme_outputs/` |
| 9 | `src/09_wtp_and_simulations.py` | CSV outputs from 4, 7, 8 + cleaned data | WTP tables, *what-if* simulations, and plots in `results/` |

**What each step does:**
- **01**: Cleans the raw Tally export (133 raw responses → 27 incomplete/screened-out submissions removed, 0 duplicates, 9 failed attention checks at task 8/13 → **97 valid respondents**, **1,164 choice observations** excluding the trap question).
- **02**: Reconstructs the D-efficient design for the 12 core choice tasks + trap question (D-error = 0.1914, utility balance = 81.8%).
- **03**: Merges cleaned choices with the experimental design and recodes variables into Biogeme format (`CHOICE`, `AV_1`, `AV_2`, numeric `ID`).
- **03b**: Exports sociodemographic and attitudinal variables linked to each respondent `ID`.
- **04**: Estimates the baseline Multinomial Logit model (flat MNL, non-panel).
- **05**: Runs 5-fold cross-validation partitioned **by respondent** (not by observation) to respect the panel structure (12 tasks/respondent) and evaluate parameter stability.
- **06**: Performs descriptive sample analysis, standardizes attitudinal variables, and generates figures (`sample_composition_plots.png`, `correlation_matrix.png`).
- **07**: Estimates the **Panel Logit** model with an individual-level random effect (`SIGMA_SM`) on `ASC_SM` to account for intra-respondent correlation.
- **08**: Estimates the **Panel Logit with Interactions** (sociodemographics and psychosocial attitudes, including environmental impact consideration at purchase and need for uniqueness).
- **09**: Computes comparative Willingness to Pay (WTP) values and simulates market shares (*what-if* scenarios via Monte Carlo integration and sample enumeration over the 97 respondents).

---

## 📊 Summary of Estimated Models

Final sample: **97 respondents** | **1,164 choice observations**.

| Model | Script | $\rho^2$ | Improvement (LRT) |
|-------|--------|----------|-------------------|
| Baseline MNL | `04_model_basic_MNL.py` | `0.196` | — |
| Panel Logit (`SIGMA_SM`) | `07_model_panel_logit.py` | `0.266` | `112.64` vs. MNL |
| Panel Logit + Interactions | `08_model_interactions.py` | `0.320` | `87.83