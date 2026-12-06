"""
08_model_interactions.py
Modèle Panel Logit avec interactions socio-démographiques et attitudinales
sur ASC_SM, B_PRIX et B_UNICITE.
Entrées :
    data/proccessed/biogeme_data.csv
    data/proccessed/demographics_for_interactions_clean.csv
Sortie :
    results/model_interactions_*.csv + rapports dans biogeme_outputs/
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

N_DRAWS = 2000

# ------------------------------------------------------------------
# 1. CHARGEMENT ET FUSION DES VARIABLES INDIVIDUELLES
# ------------------------------------------------------------------
df_choices = pd.read_csv(PROC_DIR / "biogeme_data.csv")
df_demo = pd.read_csv(PROC_DIR / "demographics_for_interactions_clean.csv")

# Création des variables binaires / centrées propres pour Biogeme
df_demo["femme_bin"] = (df_demo["genre"].astype(str).str.strip() == "Femme").astype(int)
df_demo["etudiant_bin"] = (df_demo["statut"].astype(str).str.strip() == "Étudiant(e)").astype(int)

# Standardisation des deux variables écologiques au cas où le CSV n'aurait que les 3 premières
for col in [
    "attitude_ecologie",
    "attitude_impact_env",
    "attitude_effort_conso",
    "attitude_style_identite",
    "attitude_recherche_unicite",
]:
    std_col = f"{col}_std"
    if std_col not in df_demo.columns:
        df_demo[col] = pd.to_numeric(df_demo[col], errors="coerce")
        df_demo[std_col] = (df_demo[col] - df_demo[col].mean()) / df_demo[col].std()

# Revenu centré-réduit pour faciliter la convergence numérique
df_demo["revenu_std"] = (df_demo["revenu_num"] - df_demo["revenu_num"].mean()) / df_demo["revenu_num"].std()

keep_demo_cols = [
    "ID",
    "sm_12m_bin",
    "femme_bin",
    "etudiant_bin",
    "revenu_std",
    "attitude_ecologie_std",
    "attitude_impact_env_std",
    "attitude_effort_conso_std",
    "attitude_style_identite_std",
    "attitude_recherche_unicite_std",
]

df_merged = df_choices.merge(df_demo[keep_demo_cols], on="ID", how="left", validate="many_to_one")
df_numeric = (
    df_merged.drop(columns=["respondent_id"])
    .sort_values(["ID", "situation"])
    .reset_index(drop=True)
)

n_obs = len(df_numeric)
n_resp = df_numeric["ID"].nunique()
print(f"{n_obs} observations, {n_resp} répondants fusionnés avec variables individuelles")

database = db.Database("DCE_SCM_interactions", df_numeric)
database.panel("ID")

# Variables DCE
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

# Variables individuelles
SM_12M = Variable("sm_12m_bin")
FEMME = Variable("femme_bin")
ETUDIANT = Variable("etudiant_bin")
REVENU_STD = Variable("revenu_std")
ATT_ECOLO = Variable("attitude_ecologie_std")
ATT_IMPACT = Variable("attitude_impact_env_std")
ATT_EFFORT = Variable("attitude_effort_conso_std")
ATT_UNICITE = Variable("attitude_recherche_unicite_std")

# ------------------------------------------------------------------
# 2. PARAMÈTRES DE BASE + TERMES D'INTERACTION
# ------------------------------------------------------------------
asc_sm = Beta("ASC_SM", -1.78, None, None, 0)
sigma_sm = Beta("SIGMA_SM", 1.29, None, None, 0)
asc_sm_rnd = asc_sm + sigma_sm * Draws("ASC_SM_RND", "NORMAL")

beta_prix = Beta("B_PRIX", -0.052, None, None, 0)
beta_qualite = Beta("B_QUALITE", 1.27, None, None, 0)
beta_unicite = Beta("B_UNICITE", 0.69, None, None, 0)
beta_retours_sm = Beta("B_RETOURS_SM", 0.0, None, None, 0)
beta_retours_neuf = Beta("B_RETOURS_NEUF", 0.54, None, None, 0)

# Interactions sur l'attrait de base pour la seconde main (ASC_SM)
b_asc_sm12m = Beta("B_ASC_x_SM12M", 0.0, None, None, 0)
b_asc_femme = Beta("B_ASC_x_FEMME", 0.0, None, None, 0)
b_asc_ecolo = Beta("B_ASC_x_ECOLO", 0.0, None, None, 0)
b_asc_impact = Beta("B_ASC_x_IMPACT_ENV", 0.0, None, None, 0)
b_asc_effort = Beta("B_ASC_x_EFFORT_CONSO", 0.0, None, None, 0)

# Interactions sur la sensibilité au prix (B_PRIX)
b_prix_etudiant = Beta("B_PRIX_x_ETUDIANT", 0.0, None, None, 0)
b_prix_revenu = Beta("B_PRIX_x_REVENU", 0.0, None, None, 0)

# Interaction sur la valorisation de l'unicité (B_UNICITE)
b_unic_att = Beta("B_UNICITE_x_ATT_UNICITE", 0.0, None, None, 0)

# ------------------------------------------------------------------
# 3. FONCTIONS D'UTILITÉ AVEC INTERACTIONS
# ------------------------------------------------------------------
asc_sm_ind = (
    asc_sm_rnd
    + b_asc_sm12m * SM_12M
    + b_asc_femme * FEMME
    + b_asc_ecolo * ATT_ECOLO
    + b_asc_impact * ATT_IMPACT
    + b_asc_effort * ATT_EFFORT
)

beta_prix_ind = beta_prix + b_prix_etudiant * ETUDIANT + b_prix_revenu * REVENU_STD
beta_unicite_ind = beta_unicite + b_unic_att * ATT_UNICITE

V1 = (
    asc_sm_ind
    + beta_prix_ind * Prix_SM
    + beta_qualite * (Qualite_SM == 2)
    + beta_unicite_ind * (Unicite_SM == 2)
    + beta_retours_sm * (Retours_SM == 2)
)

V2 = (
    beta_prix_ind * Prix_neuf
    + beta_unicite_ind * (Unicite_neuf == 2)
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
biogeme.model_name = str(OUTPUT_DIR / "model_panel_interactions")

iter_file = ITER_DIR / "model_panel_interactions.iter"
if iter_file.exists():
    iter_file.unlink()

print(f"Estimation Panel Logit avec interactions ({N_DRAWS} tirages)...")
results = biogeme.estimate()

# ------------------------------------------------------------------
# 5. RÉSULTATS & TEST LRT VS PANEL DE BASE
# ------------------------------------------------------------------
betas_dict = get_pandas_estimated_parameters(estimation_results=results)

pd.set_option("display.max_columns", None)
for key, df_part in betas_dict.items():
    print(f"\n--- {key} ---")
    print(df_part)
    safe_key = key.replace(" ", "_").lower()
    df_part.to_csv(RESULTS_DIR / f"model_interactions_{safe_key}.csv")

panel_stats = pd.read_csv(RESULTS_DIR / "model_panel_general_statistics.csv", index_col=0)["value"]
ll_panel_base = float(panel_stats["final_log_likelihood"])
k_panel_base = int(panel_stats["n_parameters"])
aic_panel_base = float(panel_stats["aic"])
bic_panel_base = float(panel_stats["bic"])

ll_null = n_obs * np.log(0.5)
ll_inter = float(results.final_log_likelihood)
k_inter = int(results.number_of_free_parameters)
df_diff = k_inter - k_panel_base

rho2 = 1.0 - (ll_inter / ll_null)
rho2_bar = 1.0 - ((ll_inter - k_inter) / ll_null)
aic = 2 * k_inter - 2 * ll_inter
bic = k_inter * np.log(n_obs) - 2 * ll_inter

lrt_stat = 2 * (ll_inter - ll_panel_base)
lrt_pval = 1.0 - chi2.cdf(lrt_stat, df=df_diff)

print("\n--- QUALITÉ D'AJUSTEMENT & COMPARAISON PANEL DE BASE ---")
print(f"Null Log-Likelihood          : {ll_null:.4f}")
print(f"Final LL (Panel base)        : {ll_panel_base:.4f} (k = {k_panel_base})")
print(f"Final LL (Panel Interactions): {ll_inter:.4f} (k = {k_inter})")
print(f"Rho-square                   : {rho2:.4f}")
print(f"Rho-square-bar               : {rho2_bar:.4f}")
print(f"AIC                          : {aic:.2f} (vs {aic_panel_base:.2f} pour Panel base)")
print(f"BIC                          : {bic:.2f} (vs {bic_panel_base:.2f} pour Panel base)")
print(f"LRT vs Panel base ({df_diff} ddl)    : {lrt_stat:.2f} (p-value = {lrt_pval:.4e})")

summary_stats = pd.Series(
    {
        "n_observations": n_obs,
        "n_respondents": n_resp,
        "n_draws": N_DRAWS,
        "n_parameters": k_inter,
        "null_log_likelihood": ll_null,
        "final_log_likelihood": ll_inter,
        "rho_square": rho2,
        "rho_square_bar": rho2_bar,
        "aic": aic,
        "bic": bic,
        "lrt_vs_panel_base": lrt_stat,
        "lrt_pvalue": lrt_pval,
    }
)
summary_stats.to_csv(RESULTS_DIR / "model_interactions_general_statistics.csv", header=["value"])
print(f"\nRésultats sauvegardés dans {RESULTS_DIR.resolve()}")
