"""
clean_responses.py
Nettoyage des réponses brutes Tally (DCE seconde main vs neuf).
Entrée : data/raw/Étude sur les choix....csv
Sortie : data/proccessed/choices_long.csv (format long, prêt pour fusion avec le design)
         data/proccessed/respondents_demographics.csv (1 ligne par répondant retenu)
"""

import pandas as pd
from pathlib import Path

# ------------------------------------------------------------------
# 0. CHEMINS (adapte si besoin à ton arborescence)
# ------------------------------------------------------------------
RAW_PATH = Path("data/raw/Étude sur les choix de consommation _ La mode de seconde main face à la Fast Fashion._Submissions_2026-11-28.csv")   # <-- vérifie le nom exact du fichier
OUT_DIR = Path("data/proccessed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_SITUATIONS = 13
TRAP_QUESTION = 8          # question piège = Situation 8 sur 13
TRAP_CORRECT_ANSWER = "Neuf"

# ------------------------------------------------------------------
# 1. CHARGEMENT
# ------------------------------------------------------------------
df = pd.read_csv(RAW_PATH, dtype=str)
print(f"[1] Lignes brutes chargées : {len(df)}")

# ------------------------------------------------------------------
# 2. RENOMMAGE DES COLONNES
# ------------------------------------------------------------------
situation_cols_raw = [f"Situation {i} sur 13 : quel pull choisiriez-vous ?" for i in range(1, N_SITUATIONS + 1)]
situation_cols_new = [f"situation_{i}" for i in range(1, N_SITUATIONS + 1)]

rename_map = {
    "Submission ID": "submission_id",
    "Respondent ID": "respondent_id",
    "Submitted at": "submitted_at",
    "Quel âge avez-vous ?": "age",
    "À quel genre vous identifiez-vous ?": "genre",
    "Où résidez-vous principalement ?": "region",
    "Actuellement, vous êtes... ?": "statut",
    "Achetez-vous vous-même vos vêtements ?": "achete_lui_meme",
    "À quelle fréquence achetez-vous de nouveaux vêtements (neufs ou d'occasion) ?": "frequence_achat",
    "De combien d'argent disposez-vous chaque mois après vos dépenses fixes (loyer, assurances, transports) ?": "revenu_disponible",
    "Combien dépensez vous en moyenne par mois pour vos vêtements ?": "depense_vetements",
    "Avez-vous acheté des vêtements de seconde main au cours des 12 derniers mois ?": "a_achete_sm_12m",
    "Je suis préoccupé(e) par l’écologie en général.": "attitude_ecologie",
    "Je prends en compte l’impact environnemental quand j’achète des vêtements.": "attitude_impact_env",
    "Je suis prêt(e) à faire des efforts pour réduire ma consommation de vêtements neufs.": "attitude_effort_conso",
    "Mon style vestimentaire est un moyen d’exprimer ma personnalité.": "attitude_style_identite",
    "Je recherche des pièces originales ou introuvables en magasin classique.": "attitude_recherche_unicite",
}
rename_map.update(dict(zip(situation_cols_raw, situation_cols_new)))

df = df.rename(columns=rename_map)

# On garde uniquement les colonnes utiles à ce stade
keep_cols = ["submission_id", "respondent_id", "submitted_at", "age", "genre", "region",
             "statut", "achete_lui_meme", "frequence_achat", "revenu_disponible",
             "depense_vetements", "a_achete_sm_12m",
             "attitude_ecologie", "attitude_impact_env", "attitude_effort_conso",
             "attitude_style_identite", "attitude_recherche_unicite"] + situation_cols_new
df = df[keep_cols]

# ------------------------------------------------------------------
# 3. NORMALISATION DES RÉPONSES DE CHOIX
# ------------------------------------------------------------------
def normalize_choice(x):
    if pd.isna(x):
        return pd.NA
    x = x.strip()
    if x.lower().startswith("seconde"):
        return "Seconde_main"
    if x.lower().startswith("neuf"):
        return "Neuf"
    return pd.NA  # valeur inattendue

for col in situation_cols_new:
    df[col] = df[col].apply(normalize_choice)

# ------------------------------------------------------------------
# 4. SUPPRESSION DES ABANDONS (aucune situation répondue)
# ------------------------------------------------------------------
df["n_reponses_dce"] = df[situation_cols_new].notna().sum(axis=1)
n_avant = len(df)
df = df[df["n_reponses_dce"] > 0].copy()
print(f"[2] Abandons exclus : {n_avant - len(df)} -> reste {len(df)}")

# ------------------------------------------------------------------
# 5. DÉDUPLICATION PAR respondent_id
#    On garde la soumission la plus complète, puis la plus récente
# ------------------------------------------------------------------
df["submitted_at"] = pd.to_datetime(df["submitted_at"])
df = df.sort_values(["respondent_id", "n_reponses_dce", "submitted_at"],
                     ascending=[True, False, False])
n_avant = len(df)
df = df.drop_duplicates(subset="respondent_id", keep="first").copy()
print(f"[3] Doublons de respondent_id supprimés : {n_avant - len(df)} -> reste {len(df)}")

# ------------------------------------------------------------------
# 6. EXCLUSION DES RÉPONDANTS INCOMPLETS (pas les 13 situations)
#    -> à discuter : garde-t-on les réponses partielles pour les
#       situations répondues, ou on exige les 13 ?
#    Pour l'instant : on exige une réponse complète aux 13 situations.
# ------------------------------------------------------------------
n_avant = len(df)
df = df[df["n_reponses_dce"] == N_SITUATIONS].copy()
print(f"[4] Répondants incomplets exclus : {n_avant - len(df)} -> reste {len(df)}")

# ------------------------------------------------------------------
# 7. EXCLUSION SUR LE PIÈGE D'ATTENTION (Situation 8 doit être "Neuf")
# ------------------------------------------------------------------
n_avant = len(df)
df = df[df[f"situation_{TRAP_QUESTION}"] == TRAP_CORRECT_ANSWER].copy()
print(f"[5] Échecs au piège d'attention exclus : {n_avant - len(df)} -> reste {len(df)}")

# ------------------------------------------------------------------
# 8. SAUVEGARDE DES DÉMOGRAPHIQUES (1 ligne / répondant retenu)
# ------------------------------------------------------------------
demo_cols = ["respondent_id", "age", "genre", "region", "statut", "achete_lui_meme",
             "frequence_achat", "revenu_disponible", "depense_vetements", "a_achete_sm_12m",
             "attitude_ecologie", "attitude_impact_env", "attitude_effort_conso",
             "attitude_style_identite", "attitude_recherche_unicite"]
df[demo_cols].to_csv(OUT_DIR / "respondents_demographics.csv", index=False)

# ------------------------------------------------------------------
# 9. PASSAGE AU FORMAT LONG (1 ligne = répondant x situation)
#    On retire la question piège (8) du jeu de données de modélisation
# ------------------------------------------------------------------
df_long = df.melt(
    id_vars=["respondent_id"],
    value_vars=situation_cols_new,
    var_name="situation_col",
    value_name="choix",
)
df_long["situation"] = df_long["situation_col"].str.extract(r"(\d+)").astype(int)
df_long = df_long.drop(columns="situation_col")
df_long = df_long[df_long["situation"] != TRAP_QUESTION].copy()  # on retire le piège du modèle

df_long = df_long.sort_values(["respondent_id", "situation"]).reset_index(drop=True)
df_long.to_csv(OUT_DIR / "choices_long.csv", index=False)

print(f"\n[RÉSUMÉ] Répondants finaux retenus : {df['respondent_id'].nunique()}")
print(f"[RÉSUMÉ] Observations de choix (hors piège) : {len(df_long)}")
print(f"[RÉSUMÉ] Fichiers écrits dans : {OUT_DIR.resolve()}")