"""
build_design.py
Reconstitue le design D-efficient des 12 questions DCE + insère le piège en position 8.
Entrée : data/design/mes_priors_estimes.csv
Sortie : data/design/design_dce_numeric.csv   (codes numériques, pour fusion + Biogeme)
         data/design/design_dce_lisible.csv   (libellés, pour vérification visuelle)
"""

import numpy as np
import pandas as pd
from choicedesign.expressions import Attribute, Parameter, ASC
from choicedesign.design import EffDesign
from itertools import product
from pathlib import Path

DESIGN_DIR = Path("data/design")
PRIORS_PATH = DESIGN_DIR / "mes_priors_estimes.csv"

# ==================================================
# 1. RÉCUPÉRATION DES PRIORS
# ==================================================
betas_df = pd.read_csv(PRIORS_PATH)
if "Name" in betas_df.columns:
    betas_df = betas_df.set_index("Name")

val_asc_sm = betas_df.loc["ASC_SM", "Value"]
val_b_prix = betas_df.loc["B_PRIX", "Value"]
val_b_qualite = betas_df.loc["B_QUALITE", "Value"]
val_b_unicite = betas_df.loc["B_UNICITE", "Value"]
val_b_retours_sm = betas_df.loc["B_RETOURS_SM", "Value"]
val_b_retours_neuf = betas_df.loc["B_RETOURS_NEUF", "Value"]

print(f"Priors injectés -> Prix: {val_b_prix:.4f}, Qualité: {val_b_qualite:.4f}, "
      f"Unicité: {val_b_unicite:.4f}, Retours SM: {val_b_retours_sm:.4f}, "
      f"Retours Neuf: {val_b_retours_neuf:.4f}, ASC SM: {val_asc_sm:.4f}")

# ==================================================
# 2. ATTRIBUTS ET PARAMÈTRES
# ==================================================
prix_sm_niveaux = [20, 40]
qualite_sm_niveaux = [1, 2]
unicite_sm_niveaux = [1, 2]
garantie_sm_niveaux = [1, 2]

prix_neuf_niveaux = [40, 60, 80]
unicite_neuf_niveaux = [1, 2]
garantie_neuf_niveaux = [1, 2]

prix_sm = Attribute("Prix_SM", prix_sm_niveaux)
qualite_sm = Attribute("Qualite_SM", qualite_sm_niveaux)
unicite_sm = Attribute("Unicite_SM", unicite_sm_niveaux)
retours_sm = Attribute("Retours_SM", garantie_sm_niveaux)

prix_neuf = Attribute("Prix_neuf", prix_neuf_niveaux)
unicite_neuf = Attribute("Unicite_neuf", unicite_neuf_niveaux)
retours_neuf = Attribute("Retours_neuf", garantie_neuf_niveaux)

beta_prix = Parameter("beta_prix", val_b_prix)
beta_unicite = Parameter("beta_unicite", val_b_unicite)
beta_qualite = Parameter("beta_qualite", val_b_qualite)
beta_retours_sm = Parameter("beta_retours_sm", val_b_retours_sm)
beta_retours_neuf = Parameter("beta_retours_neuf", val_b_retours_neuf)
asc_sm = ASC("asc_sm", val_asc_sm)

V_sm_final = (
    asc_sm
    + beta_prix * prix_sm
    + beta_qualite * (qualite_sm == 2)
    + beta_unicite * (unicite_sm == 2)
    + beta_retours_sm * (retours_sm == 2)
)

V_neuf_final = (
    beta_prix * prix_neuf
    + beta_unicite * (unicite_neuf == 2)
    + beta_retours_neuf * (retours_neuf == 2)
)

V_final = {1: V_sm_final, 2: V_neuf_final}

# ==================================================
# 3. CANDIDATS (plan factoriel filtré des paires dominées)
# ==================================================
profils_neuf = pd.DataFrame(
    list(product(prix_neuf_niveaux, unicite_neuf_niveaux, garantie_neuf_niveaux)),
    columns=['Prix', 'Unicité', 'Garantie']
)
profils_sm = pd.DataFrame(
    list(product(prix_sm_niveaux, qualite_sm_niveaux, unicite_sm_niveaux, garantie_sm_niveaux)),
    columns=['Prix', 'Qualité', 'Unicité', 'Garantie']
)

paires = []
for (_, profil_sm), (_, profil_neuf) in product(profils_sm.iterrows(), profils_neuf.iterrows()):
    paires.append({
        "Prix_SM": profil_sm["Prix"], "Qualite_SM": profil_sm["Qualité"],
        "Unicite_SM": profil_sm["Unicité"], "Retours_SM": profil_sm["Garantie"],
        "Prix_neuf": profil_neuf["Prix"], "Unicite_neuf": profil_neuf["Unicité"],
        "Retours_neuf": profil_neuf["Garantie"]
    })
df_paires_candidates = pd.DataFrame(paires)

def est_evident(row):
    sm_mieux = (row["Prix_SM"] <= row["Prix_neuf"] and row["Unicite_SM"] >= row["Unicite_neuf"]
                and row["Retours_SM"] >= row["Retours_neuf"])
    neuf_mieux = (row["Prix_neuf"] <= row["Prix_SM"] and row["Unicite_neuf"] >= row["Unicite_SM"]
                  and row["Retours_neuf"] >= row["Retours_SM"])
    return sm_mieux or neuf_mieux

candidates = df_paires_candidates[~df_paires_candidates.apply(est_evident, axis=1)].reset_index(drop=True)

# ==================================================
# 4. RECHERCHE LOCALE D-EFFICIENT (identique à l'original)
# ==================================================
colonnes_modele = ["Prix_SM", "Qualite_SM", "Unicite_SM", "Retours_SM",
                   "Prix_neuf", "Unicite_neuf", "Retours_neuf"]

design = EffDesign(X=[prix_sm, qualite_sm, unicite_sm, retours_sm, prix_neuf, unicite_neuf, retours_neuf], ncs=12)

def evaluer_selection(indices):
    plan = candidates.iloc[indices][colonnes_modele].copy()
    nb_standard = (plan["Qualite_SM"] == 1).sum()
    penalite = (5 - nb_standard) * 10.0 if nb_standard < 5 else 0.0
    plan.insert(0, "CS", range(1, len(plan) + 1))
    d_error, equilibre = design.evaluate(plan, V=V_final, criterion="d")
    return float(d_error) + penalite, float(equilibre)

rng = np.random.default_rng(42)
meilleur_plan, meilleur_d_error, meilleur_equilibre = None, np.inf, None
nombre_depart, iterations_max, taille_echantillon = 5, 25, 70

for depart in range(nombre_depart):
    while True:
        selection = list(rng.choice(len(candidates), size=12, replace=False))
        if (candidates.iloc[selection]["Qualite_SM"] == 1).sum() >= 5:
            break
    d_error, equilibre = evaluer_selection(selection)

    for _ in range(iterations_max):
        indices_sel = set(selection)
        restants = [i for i in range(len(candidates)) if i not in indices_sel]
        testes = rng.choice(restants, size=min(taille_echantillon, len(restants)), replace=False)

        meilleur_echange, meilleur_d_local, meilleur_eq_local = None, d_error, equilibre
        for position in range(12):
            for candidate_idx in testes:
                essai = selection.copy()
                essai[position] = candidate_idx
                d_essai, eq_essai = evaluer_selection(essai)
                if np.isfinite(d_essai) and d_essai < meilleur_d_local - 1e-10:
                    meilleur_d_local, meilleur_eq_local, meilleur_echange = d_essai, eq_essai, essai

        if meilleur_echange is None:
            break
        selection, d_error, equilibre = meilleur_echange, meilleur_d_local, meilleur_eq_local

    print(f"Départ {depart + 1}/{nombre_depart} — D-error : {d_error:.4f}")
    if d_error < meilleur_d_error:
        meilleur_d_error, meilleur_equilibre, meilleur_plan = d_error, equilibre, selection.copy()

print(f"\nD-error final : {meilleur_d_error:.4f} | Équilibre : {meilleur_equilibre:.4f}")

# ==================================================
# 5. CONSTRUCTION DU DESIGN FINAL (12 + piège en position 8)
# ==================================================
df_final = candidates.iloc[meilleur_plan].copy().reset_index(drop=True)
df_final.insert(0, "question", range(1, len(df_final) + 1))
df_final["is_piege"] = False

piege = pd.DataFrame([{
    "Prix_SM": 60, "Qualite_SM": 1, "Unicite_SM": 1, "Retours_SM": 1,
    "Prix_neuf": 40, "Unicite_neuf": 2, "Retours_neuf": 2, "is_piege": True
}])

partie_1, partie_2 = df_final.iloc[:7].copy(), df_final.iloc[7:].copy()
df_final_complet = pd.concat([partie_1, piege, partie_2], ignore_index=True)
df_final_complet["question"] = range(1, 14)
df_final_complet = df_final_complet[["question", "is_piege"] + colonnes_modele]

# ==================================================
# 6. EXPORT NUMÉRIQUE (pour fusion + Biogeme)
# ==================================================
DESIGN_DIR.mkdir(parents=True, exist_ok=True)
df_final_complet.to_csv(DESIGN_DIR / "design_dce_numeric.csv", index=False)

# ==================================================
# 7. EXPORT LISIBLE (pour vérification visuelle vs les images Tally)
# ==================================================
labels_qualite = {1: "Bon état, avec traces d'usure visible", 2: "Comme neuf"}
labels_unicite = {1: "Pièce mainstream", 2: "Trouvaille unique"}
labels_garantie = {1: "Sans retour", 2: "Retours 30j"}

df_lisible = df_final_complet.copy()
df_lisible["Qualite_SM"] = df_lisible["Qualite_SM"].replace(labels_qualite)
df_lisible["Unicite_SM"] = df_lisible["Unicite_SM"].replace(labels_unicite)
df_lisible["Retours_SM"] = df_lisible["Retours_SM"].replace(labels_garantie)
df_lisible["Unicite_neuf"] = df_lisible["Unicite_neuf"].replace(labels_unicite)
df_lisible["Retours_neuf"] = df_lisible["Retours_neuf"].replace(labels_garantie)
df_lisible.to_csv(DESIGN_DIR / "design_dce_lisible.csv", index=False)

print(f"\nFichiers écrits dans {DESIGN_DIR.resolve()}")
print(df_lisible)