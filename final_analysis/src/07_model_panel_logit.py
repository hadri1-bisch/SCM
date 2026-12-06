"""
07_model_panel_logit.py
Modèle Panel Logit (Random-Intercept / Error Component sur ASC_SM)
pour tenir compte de la corrélation intra-répondant (12 choix / individu).
Entrée : data/proccessed/biogeme_data.csv
Sortie : results/model_panel_*.csv + rapports dans biogeme_outputs/
"""

import numpy as np
import pandas as pd
from scipy.stats import chi2
import biogeme.database as db
import biogeme.biogeme as bio
from biogeme.expressions import (
    Beta,
    Variable,
    Draws,
    MonteCarlo,
    PanelLikelihoodTrajectory,
    log,
)
from biogeme.models import logit
from biogeme.results_processing import get_pandas_estimated_parameters
from pathlib import Path

OUTPUT_DIR = Path("biogeme_outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ITER_DIR = Path(f"__{OUTPUT_DIR.name}")
ITER_DIR.mkdir(parents=True, exist_ok=True)

PROC_DIR = Path("data/proccessed")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

N_DRAWS = 2000  # Nombre de tirages Monte Carlo par individu

# ------------------------------------------------------------------
# 1. CHARGEMENT ET DÉCLARATION PANEL
# ------------------------------------------------------------------
df_biogeme = pd.read_csv(PROC_DIR / "biogeme_data.csv")
df_biogeme_numeric = (
    df_biogeme.drop(columns=["respondent_id"])
    .sort_values(["ID", "situation"])
    .reset_index(drop=True)
)

n_obs = len(df_biogeme_numeric)
n_resp = df_biogeme_numeric["ID"].nunique()
print(f"{n_obs} observations, {n_resp} répondants (structure panel)")

database = db.Database("DCE_SCM_panel", df_biogeme_numeric)
database.panel("ID")

CHOICE = Variable("CHOICE")
AV_1 = Variable("AV_1")
AV_2 = Variable("AV_2")
Prix_SM = Variable("Prix_SM")
Qualite_SM = Variable("Qualite_SM")
Unicite_SM = Variable("Unicite_SM")
Retours_SM = Variable("Retours_SM")
Prix_neuf = Variable("Prix_neuf")
Unicite_neuf = Variable("Unicite_neuf")
Retours_neuf = Variable("Retours_neuf")

# ------------------------------------------------------------------
# 2. PARAMÈTRES (avec effet aléatoire individuel sur ASC_SM)
# ------------------------------------------------------------------
asc_sm = Beta("ASC_SM", -1.38, None, None, 0)
sigma_sm = Beta("SIGMA_SM", 1.0, None, None, 0)
asc_sm_rnd = asc_sm + sigma_sm * Draws("ASC_SM_RND", "NORMAL")

beta_prix = Beta("B_PRIX", -0.04, None, None, 0)
beta_qualite = Beta("B_QUALITE", 1.0, None, None, 0)
beta_unicite = Beta("B_UNICITE", 0.54, None, None, 0)
beta_retours_sm = Beta("B_RETOURS_SM", 0.0, None, None, 0)
beta_retours_neuf = Beta("B_RETOURS_NEUF", 0.42, None, None, 0)

# ------------------------------------------------------------------
# 3. FONCTIONS D'UTILITÉ ET VRAISEMBLANCE PANEL
# ------------------------------------------------------------------
V1 = (
    asc_sm_rnd
    + beta_prix * Prix_SM
    + beta_qualite * (Qualite_SM == 2)
    + beta_unicite * (Unicite_SM == 2)
    + beta_retours_sm * (Retours_SM == 2)
)

V2 = (
    beta_prix * Prix_neuf
    + beta_unicite * (Unicite_neuf == 2)
    + beta_retours_neuf * (Retours_neuf == 2)
)

V = {1: V1, 2: V2}
av = {1: AV_1, 2: AV_2}

prob = logit(V, av, CHOICE)
panel_prob = PanelLikelihoodTrajectory(prob)
logprob = log(MonteCarlo(panel_prob))

# ------------------------------------------------------------------
# 4. ESTIMATION
# ------------------------------------------------------------------
biogeme = bio.BIOGEME(database, logprob, number_of_draws=N_DRAWS)
biogeme.model_name = str(OUTPUT_DIR / "model_panel_logit")

iter_file = ITER_DIR / "model_panel_logit.iter"
if iter_file.exists():
    iter_file.unlink()

print(f"Estimation Panel Logit en cours ({N_DRAWS} tirages)...")
results = biogeme.estimate()

# ------------------------------------------------------------------
# 5. RÉSULTATS ET COMPARAISON AVEC LE MNL DE BASE
# ------------------------------------------------------------------
betas_dict = get_pandas_estimated_parameters(estimation_results=results)

pd.set_option("display.max_columns", None)
for key, df_part in betas_dict.items():
    print(f"\n--- {key} ---")
    print(df_part)
    safe_key = key.replace(" ", "_").lower()
    df_part.to_csv(RESULTS_DIR / f"model_panel_{safe_key}.csv")

# Statistiques globales & Likelihood Ratio Test vs MNL plat
mnl_stats = pd.read_csv(RESULTS_DIR / "model_basic_general_statistics.csv", index_col=0)["value"]
ll_mnl = float(mnl_stats["Final log likelihood"])
k_mnl = int(float(mnl_stats["Number of estimated parameters"]))
aic_mnl = float(mnl_stats["Akaike Information Criterion"])
bic_mnl = float(mnl_stats["Bayesian Information Criterion"])

ll_null = n_obs * np.log(0.5)
ll_panel = float(results.final_log_likelihood)
k_panel = int(results.number_of_free_parameters)
df_diff = k_panel - k_mnl

rho2 = 1.0 - (ll_panel / ll_null)
rho2_bar = 1.0 - ((ll_panel - k_panel) / ll_null)
aic = 2 * k_panel - 2 * ll_panel
bic = k_panel * np.log(n_obs) - 2 * ll_panel

lrt_stat = 2 * (ll_panel - ll_mnl)
lrt_pval = 1.0 - chi2.cdf(lrt_stat, df=df_diff)

print("\n--- QUALITÉ D'AJUSTEMENT & COMPARAISON MNL ---")
print(f"Null Log-Likelihood   : {ll_null:.4f}")
print(f"Final LL (MNL base)   : {ll_mnl:.4f} (k = {k_mnl})")
print(f"Final LL (Panel Logit): {ll_panel:.4f} (k = {k_panel})")
print(f"Rho-square            : {rho2:.4f}")
print(f"Rho-square-bar        : {rho2_bar:.4f}")
print(f"AIC                   : {aic:.2f} (vs {aic_mnl:.2f} pour MNL)")
print(f"BIC                   : {bic:.2f} (vs {bic_mnl:.2f} pour MNL)")
print(f"LRT vs MNL ({df_diff} ddl)    : {lrt_stat:.2f} (p-value = {lrt_pval:.4e})")

summary_stats = pd.Series(
    {
        "n_observations": n_obs,
        "n_respondents": n_resp,
        "n_draws": N_DRAWS,
        "n_parameters": k_panel,
        "null_log_likelihood": ll_null,
        "final_log_likelihood": ll_panel,
        "rho_square": rho2,
        "rho_square_bar": rho2_bar,
        "aic": aic,
        "bic": bic,
        "lrt_vs_mnl": lrt_stat,
        "lrt_pvalue": lrt_pval,
    }
)
summary_stats.to_csv(RESULTS_DIR / "model_panel_general_statistics.csv", header=["value"])
print(f"\nRésultats sauvegardés dans {RESULTS_DIR.resolve()}")
