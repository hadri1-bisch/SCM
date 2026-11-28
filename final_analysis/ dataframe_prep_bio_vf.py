"""
prepare_data.py
Fusionne les choix nettoyés avec le design, et prépare le dataframe final au format Biogeme.
Entrées :
    data/proccessed/choices_long.csv
    data/design/design_dce_numeric.csv
Sortie :
    data/proccessed/biogeme_data.csv
"""

import pandas as pd
from pathlib import Path

PROC_DIR = Path("data/proccessed")
DESIGN_DIR = Path("data/design")

# ------------------------------------------------------------------
# 1. CHARGEMENT
# ------------------------------------------------------------------
choices = pd.read_csv(PROC_DIR / "choices_long.csv")
design = pd.read_csv(DESIGN_DIR / "design_dce_numeric.csv")

print(f"Choix chargés : {len(choices)} lignes, {choices['respondent_id'].nunique()} répondants")
print(f"Design chargé : {len(design)} lignes (dont piège)")

# ------------------------------------------------------------------
# 2. FUSION choices (situation) <-> design (question)
#    Le piège (question 8) n'est de toute façon plus dans choices_long
# ------------------------------------------------------------------
merged = choices.merge(
    design,
    left_on="situation",
    right_on="question",
    how="left",
    validate="many_to_one",
)

# Vérification : aucune ligne ne doit matcher le piège
assert not merged["is_piege"].any(), "Une ligne correspond encore au piège, vérifie le filtrage en amont."
assert merged["Prix_SM"].notna().all(), "Fusion incomplète : certaines situations n'ont pas de design associé."

# ------------------------------------------------------------------
# 3. RECODAGE DU CHOIX EN NUMÉRIQUE
#    IMPORTANT : doit correspondre à V_final = {1: V_sm, 2: V_neuf}
# ------------------------------------------------------------------
choice_map = {"Seconde_main": 1, "Neuf": 2}
merged["CHOICE"] = merged["choix"].map(choice_map)
assert merged["CHOICE"].notna().all(), "Des choix n'ont pas pu être recodés — vérifie les valeurs de 'choix'."
merged["CHOICE"] = merged["CHOICE"].astype(int)

# ------------------------------------------------------------------
# 4. DISPONIBILITÉ DES ALTERNATIVES (toujours dispo ici)
# ------------------------------------------------------------------
merged["AV_1"] = 1   # Seconde main
merged["AV_2"] = 1   # Neuf

# ------------------------------------------------------------------
# 5. ID NUMÉRIQUE POUR LA STRUCTURE PANEL
# ------------------------------------------------------------------
id_map = {rid: i + 1 for i, rid in enumerate(sorted(merged["respondent_id"].unique()))}
merged["ID"] = merged["respondent_id"].map(id_map)

# ------------------------------------------------------------------
# 6. SÉLECTION ET ORDRE DES COLONNES FINALES
# ------------------------------------------------------------------
cols_finales = [
    "ID", "respondent_id", "situation", "CHOICE", "AV_1", "AV_2",
    "Prix_SM", "Qualite_SM", "Unicite_SM", "Retours_SM",
    "Prix_neuf", "Unicite_neuf", "Retours_neuf",
]
biogeme_df = merged[cols_finales].sort_values(["ID", "situation"]).reset_index(drop=True)

# ------------------------------------------------------------------
# 7. EXPORT
# ------------------------------------------------------------------
PROC_DIR.mkdir(parents=True, exist_ok=True)
biogeme_df.to_csv(PROC_DIR / "biogeme_data.csv", index=False)

print(f"\n[RÉSUMÉ] Dataframe final : {len(biogeme_df)} observations, {biogeme_df['ID'].nunique()} répondants")
print(f"Colonnes : {list(biogeme_df.columns)}")
print(biogeme_df.head(13))
print(f"\nFichier écrit : {(PROC_DIR / 'biogeme_data.csv').resolve()}")