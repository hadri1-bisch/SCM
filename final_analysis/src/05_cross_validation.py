"""
05_cross_validation.py
5-fold cross-validation au niveau du répondant (pas de l'observation),
pour respecter la structure panel des données DCE.
Entrée : data/proccessed/biogeme_data.csv
Sortie : results/cross_validation_results.csv
"""

import numpy as np
import pandas as pd
import biogeme.database as db
import biogeme.biogeme as bio
from biogeme.expressions import Beta, Variable
from biogeme.models import loglogit
from pathlib import Path

PROC_DIR = Path("data/proccessed")
RESULTS_DIR = Path("results")
OUTPUT_DIR = Path("biogeme_outputs")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Même correctif que pour 04 : le dossier "__<OUTPUT_DIR>" doit exister
# pour que les fichiers .iter générés pendant l'estimation ne plantent pas
ITER_DIR = Path(f"__{OUTPUT_DIR.name}")
ITER_DIR.mkdir(parents=True, exist_ok=True)

K_FOLDS = 5
SEED = 42

# ------------------------------------------------------------------
# 1. CHARGEMENT
# ------------------------------------------------------------------
df_full = pd.read_csv(PROC_DIR / "biogeme_data.csv").drop(columns=["respondent_id"])
all_ids = df_full["ID"].unique()
print(f"{len(df_full)} observations, {len(all_ids)} répondants")

# ------------------------------------------------------------------
# 2. DÉCOUPAGE EN 5 GROUPES DE RÉPONDANTS
# ------------------------------------------------------------------
rng = np.random.default_rng(SEED)
shuffled_ids = rng.permutation(all_ids)
folds = np.array_split(shuffled_ids, K_FOLDS)

# ------------------------------------------------------------------
# 3. FONCTION D'ESTIMATION (réutilisée à chaque fold)
# ------------------------------------------------------------------
def build_utility_expressions():
    asc_sm = Beta('ASC_SM', 0, None, None, 0)
    beta_prix = Beta('B_PRIX', 0, None, None, 0)
    beta_qualite = Beta('B_QUALITE', 0, None, None, 0)
    beta_unicite = Beta('B_UNICITE', 0, None, None, 0)
    beta_retours_sm = Beta('B_RETOURS_SM', 0, None, None, 0)
    beta_retours_neuf = Beta('B_RETOURS_NEUF', 0, None, None, 0)

    Prix_SM = Variable('Prix_SM')
    Qualite_SM = Variable('Qualite_SM')
    Unicite_SM = Variable('Unicite_SM')
    Retours_SM = Variable('Retours_SM')
    Prix_neuf = Variable('Prix_neuf')
    Unicite_neuf = Variable('Unicite_neuf')
    Retours_neuf = Variable('Retours_neuf')

    V1 = (asc_sm + beta_prix * Prix_SM
          + beta_qualite * (Qualite_SM == 2)
          + beta_unicite * (Unicite_SM == 2)
          + beta_retours_sm * (Retours_SM == 2))
    V2 = (beta_prix * Prix_neuf
          + beta_unicite * (Unicite_neuf == 2)
          + beta_retours_neuf * (Retours_neuf == 2))
    return {1: V1, 2: V2}


# ------------------------------------------------------------------
# 4. BOUCLE DE CROSS-VALIDATION
# ------------------------------------------------------------------

fold_results = []
fold_betas_list = []

for k in range(K_FOLDS):
    test_ids = folds[k]
    train_ids = np.concatenate([folds[j] for j in range(K_FOLDS) if j != k])

    df_train = df_full[df_full["ID"].isin(train_ids)].copy()
    df_test = df_full[df_full["ID"].isin(test_ids)].copy()

    print(f"\n=== Fold {k+1}/{K_FOLDS} : train={df_train['ID'].nunique()} répondants "
          f"({len(df_train)} obs), test={df_test['ID'].nunique()} répondants ({len(df_test)} obs) ===")

    # ---- Entraînement sur le train ----
    database_train = db.Database(f"train_fold{k}", df_train)
    CHOICE = Variable('CHOICE')
    AV_1 = Variable('AV_1')
    AV_2 = Variable('AV_2')
    av = {1: AV_1, 2: AV_2}

    V_train = build_utility_expressions()
    logprob_train = loglogit(V_train, av, CHOICE)
    biogeme_train = bio.BIOGEME(database_train, logprob_train)
    biogeme_train.calculate_null_loglikelihood(av)
    biogeme_train.model_name = str(OUTPUT_DIR / f"cv_fold{k}_train")

    iter_file = ITER_DIR / f"cv_fold{k}_train.iter"
    if iter_file.exists():
        iter_file.unlink()

    results_train = biogeme_train.estimate()

    beta_values = results_train.get_beta_values()
    train_loglike = results_train.final_log_likelihood
    train_aic = results_train.akaike_information_criterion
    train_bic = results_train.bayesian_information_criterion
    train_rho_square = results_train.rho_square_null
    train_rho_bar_square = results_train.rho_bar_square_null

    # Sauvegarde des bêtas de ce fold pour analyse de stabilité
    beta_values_with_fold = {"fold": k + 1, **beta_values}
    fold_betas_list.append(beta_values_with_fold)

    # ---- Évaluation sur le test (bêtas fixés aux valeurs estimées) ----
    database_test = db.Database(f"test_fold{k}", df_test)

    asc_sm = Beta('ASC_SM', beta_values['ASC_SM'], None, None, 1)
    beta_prix = Beta('B_PRIX', beta_values['B_PRIX'], None, None, 1)
    beta_qualite = Beta('B_QUALITE', beta_values['B_QUALITE'], None, None, 1)
    beta_unicite = Beta('B_UNICITE', beta_values['B_UNICITE'], None, None, 1)
    beta_retours_sm = Beta('B_RETOURS_SM', beta_values['B_RETOURS_SM'], None, None, 1)
    beta_retours_neuf = Beta('B_RETOURS_NEUF', beta_values['B_RETOURS_NEUF'], None, None, 1)

    Prix_SM = Variable('Prix_SM')
    Qualite_SM = Variable('Qualite_SM')
    Unicite_SM = Variable('Unicite_SM')
    Retours_SM = Variable('Retours_SM')
    Prix_neuf = Variable('Prix_neuf')
    Unicite_neuf = Variable('Unicite_neuf')
    Retours_neuf = Variable('Retours_neuf')

    V1_test = (asc_sm + beta_prix * Prix_SM
               + beta_qualite * (Qualite_SM == 2)
               + beta_unicite * (Unicite_SM == 2)
               + beta_retours_sm * (Retours_SM == 2))
    V2_test = (beta_prix * Prix_neuf
               + beta_unicite * (Unicite_neuf == 2)
               + beta_retours_neuf * (Retours_neuf == 2))
    V_test = {1: V1_test, 2: V2_test}

    logprob_test = loglogit(V_test, av, CHOICE)
    biogeme_test = bio.BIOGEME(database_test, logprob_test)
    biogeme_test.model_name = str(OUTPUT_DIR / f"cv_fold{k}_test")

    simulated = biogeme_test.simulate(the_beta_values=beta_values)
    test_loglike = simulated.iloc[:, 0].sum()

    n_test_obs = len(df_test)
    fold_results.append({
        "fold": k + 1,
        "n_train_respondents": df_train["ID"].nunique(),
        "n_test_respondents": df_test["ID"].nunique(),
        "n_test_obs": n_test_obs,
        "train_loglike": train_loglike,
        "train_aic": train_aic,
        "train_bic": train_bic,
        "train_rho_square": train_rho_square,
        "train_rho_bar_square": train_rho_bar_square,
        "test_loglike": test_loglike,
        "test_loglike_per_obs": test_loglike / n_test_obs,
    })
    print(f"Log-vraisemblance test (fold {k+1}) : {test_loglike:.2f} "
          f"({test_loglike/n_test_obs:.4f} / observation)")
# ------------------------------------------------------------------
# 5. RÉSUMÉ
# ------------------------------------------------------------------
cv_df = pd.DataFrame(fold_results)
print("\n--- RÉSUMÉ CROSS-VALIDATION (5 folds, par répondant) ---")
print(cv_df)
print(f"\nMoyenne log-vraisemblance test / observation : {cv_df['test_loglike_per_obs'].mean():.4f}")
print(f"Écart-type : {cv_df['test_loglike_per_obs'].std():.4f}")

cv_df.to_csv(RESULTS_DIR / "cross_validation_results.csv", index=False)
print(f"\nRésultats sauvegardés dans {RESULTS_DIR.resolve()}")


# ------------------------------------------------------------------
# 6. STABILITÉ DES BÊTAS ENTRE FOLDS
# ------------------------------------------------------------------
betas_cv_df = pd.DataFrame(fold_betas_list).set_index("fold")
print("\n--- BÊTAS ESTIMÉS PAR FOLD (test de stabilité) ---")
print(betas_cv_df)

print("\n--- Moyenne et écart-type entre folds ---")
stability_summary = betas_cv_df.agg(["mean", "std", "min", "max"])
print(stability_summary)

betas_cv_df.to_csv(RESULTS_DIR / "cross_validation_betas_per_fold.csv")
stability_summary.to_csv(RESULTS_DIR / "cross_validation_betas_stability.csv")
print(f"\nStabilité des bêtas sauvegardée dans {RESULTS_DIR.resolve()}")

