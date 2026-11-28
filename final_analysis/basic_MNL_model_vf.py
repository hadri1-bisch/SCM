"""
model_basic.py
Modèle MNL basique (plat, sans structure panel) — étape de validation
avant de passer au modèle panel.
Entrée : data/proccessed/biogeme_data.csv
Sortie : results/model_basic_estimates.csv
"""

import pandas as pd
import biogeme.database as db
import biogeme.biogeme as bio
from biogeme.expressions import Beta, Variable
from biogeme.models import loglogit
from pathlib import Path

PROC_DIR = Path("data/proccessed")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------
# 1. CHARGEMENT DES DONNÉES DÉJÀ PRÉPARÉES
# ------------------------------------------------------------------
df_biogeme = pd.read_csv(PROC_DIR / "biogeme_data.csv")
print(df_biogeme.head())
print(f"\n{len(df_biogeme)} observations, {df_biogeme['ID'].nunique()} répondants")

# ------------------------------------------------------------------
# 2. BASE DE DONNÉES BIOGEME
# ------------------------------------------------------------------
df_biogeme_numeric = df_biogeme.drop(columns=["respondent_id"])
database = db.Database("DCE_SCM_basic", df_biogeme_numeric)


CHOICE = Variable('CHOICE')
AV_1 = Variable('AV_1')
AV_2 = Variable('AV_2')
Prix_SM = Variable('Prix_SM')
Qualite_SM = Variable('Qualite_SM')
Unicite_SM = Variable('Unicite_SM')
Retours_SM = Variable('Retours_SM')
Prix_neuf = Variable('Prix_neuf')
Unicite_neuf = Variable('Unicite_neuf')
Retours_neuf = Variable('Retours_neuf')

# ------------------------------------------------------------------
# 3. BETAS À ESTIMER (priors à 0, comme pour le pré-test)
# ------------------------------------------------------------------
asc_sm = Beta('ASC_SM', 0, None, None, 0)
beta_prix = Beta('B_PRIX', 0, None, None, 0)
beta_qualite = Beta('B_QUALITE', 0, None, None, 0)
beta_unicite = Beta('B_UNICITE', 0, None, None, 0)
beta_retours_sm = Beta('B_RETOURS_SM', 0, None, None, 0)
beta_retours_neuf = Beta('B_RETOURS_NEUF', 0, None, None, 0)

# ------------------------------------------------------------------
# 4. FONCTIONS D'UTILITÉ (identiques à build_design.py / pré-test)
# ------------------------------------------------------------------
V1 = (asc_sm
      + beta_prix * Prix_SM
      + beta_qualite * (Qualite_SM == 2)
      + beta_unicite * (Unicite_SM == 2)
      + beta_retours_sm * (Retours_SM == 2))

V2 = (beta_prix * Prix_neuf
      + beta_unicite * (Unicite_neuf == 2)
      + beta_retours_neuf * (Retours_neuf == 2))

V = {1: V1, 2: V2}
av = {1: AV_1, 2: AV_2}

# ------------------------------------------------------------------
# 5. ESTIMATION (MNL plat — pas encore panel)
# ------------------------------------------------------------------
logprob = loglogit(V, av, CHOICE)
biogeme = bio.BIOGEME(database, logprob)
biogeme.modelName = "model_basic_MNL"
results = biogeme.estimate()

# ------------------------------------------------------------------
# 6. RÉSULTATS (API Biogeme récente)
# ------------------------------------------------------------------
from biogeme.results_processing import get_pandas_estimated_parameters

biogeme.model_name = "model_basic_MNL"

betas_dict = get_pandas_estimated_parameters(estimation_results=results)

print("Clés disponibles dans le résultat :", list(betas_dict.keys()))

# On affiche chaque DataFrame contenu dans le dict
pd.set_option('display.max_columns', None)
for key, df_part in betas_dict.items():
    print(f"\n--- {key} ---")
    print(df_part)

# On sauvegarde le/les DataFrame(s) trouvé(s)
for key, df_part in betas_dict.items():
    safe_key = key.replace(" ", "_").lower()
    df_part.to_csv(RESULTS_DIR / f"model_basic_{safe_key}.csv")

print("\nIndicateurs de qualité d'ajustement :")
print(results.print_general_statistics())

print(f"\nRésultats sauvegardés dans {RESULTS_DIR.resolve()}")