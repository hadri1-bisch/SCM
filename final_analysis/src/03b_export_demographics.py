"""
03b_export_demographics.py
Associe l'ID numérique (utilisé dans biogeme_data.csv) aux variables
socio-démographiques et attitudinales, pour un usage futur en interactions.
Ce fichier n'est PAS utilisé dans le modèle basique actuel.

Entrées :
    data/proccessed/biogeme_data.csv           (pour le mapping ID <-> respondent_id)
    data/proccessed/respondents_demographics.csv
Sortie :
    data/proccessed/demographics_for_interactions.csv
"""

import pandas as pd
from pathlib import Path

PROC_DIR = Path("data/proccessed")

# ------------------------------------------------------------------
# 1. Récupérer le mapping ID <-> respondent_id depuis biogeme_data.csv
#    (une seule ligne par respondent_id suffit)
# ------------------------------------------------------------------
biogeme_df = pd.read_csv(PROC_DIR / "biogeme_data.csv")
id_mapping = biogeme_df[["ID", "respondent_id"]].drop_duplicates().reset_index(drop=True)
print(f"Mapping récupéré pour {len(id_mapping)} répondants")

# ------------------------------------------------------------------
# 2. Charger les démographiques
# ------------------------------------------------------------------
demo = pd.read_csv(PROC_DIR / "respondents_demographics.csv")
print(f"Démographiques chargées pour {len(demo)} répondants")

# ------------------------------------------------------------------
# 3. Fusionner sur respondent_id
# ------------------------------------------------------------------
demo_with_id = id_mapping.merge(demo, on="respondent_id", how="left", validate="one_to_one")

assert demo_with_id["ID"].notna().all(), "Mapping incomplet : un respondent_id n'a pas de démographiques."
assert len(demo_with_id) == len(id_mapping), "Nombre de lignes incohérent après fusion."

# ------------------------------------------------------------------
# 4. Export
# ------------------------------------------------------------------
demo_with_id = demo_with_id.sort_values("ID").reset_index(drop=True)
demo_with_id.to_csv(PROC_DIR / "demographics_for_interactions.csv", index=False)

print(f"\n[RÉSUMÉ] {len(demo_with_id)} répondants exportés")
print(f"Colonnes : {list(demo_with_id.columns)}")
print(demo_with_id.head())
print(f"\nFichier écrit : {(PROC_DIR / 'demographics_for_interactions.csv').resolve()}")