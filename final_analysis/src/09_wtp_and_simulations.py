"""
09_wtp_and_simulations.py
1. Calcul des Consentements à Payer (WTP) pour les modèles MNL, Panel Logit
   et Panel Logit + Interactions (par profil comportemental).
2. Simulations de parts de marché (scénarios what-if et courbe de demande prix)
   en intégrant l'hétérogénéité aléatoire (SIGMA_SM) par Monte Carlo et par
   énumération sur l'échantillon des 97 répondants.

Entrées :
    results/model_basic_estimated_parameters.csv
    results/model_panel_estimated_parameters.csv
    results/model_interactions_estimated_parameters.csv
    data/proccessed/demographics_for_interactions_clean.csv
Sorties :
    results/wtp_summary.csv
    results/simulations_what_if.csv
    results/simulations_by_profile.csv
    results/simulation_scenarios_plot.png
    results/simulation_price_curve_plot.png
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

PROC_DIR = Path("data/proccessed")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------
# 1. CHARGEMENT DES PARAMÈTRES ESTIMÉS
# ------------------------------------------------------------------
def load_params(filename):
    df = pd.read_csv(RESULTS_DIR / filename)
    return df.set_index("Name")

p_mnl = load_params("model_basic_estimated_parameters.csv")
p_panel = load_params("model_panel_estimated_parameters.csv")
p_inter = load_params("model_interactions_estimated_parameters.csv")

# ------------------------------------------------------------------
# 2. CALCUL DES WTP (Consentement à Payer en CHF)
#    WTP = - beta_attribut / beta_prix
# ------------------------------------------------------------------
wtp_rows = []

for model_label, df_p in [
    ("MNL de base", p_mnl),
    ("Panel Logit", p_panel),
    ("Panel + Interactions (profil moyen, z=0)", p_inter),
]:
    b_prix = df_p.loc["B_PRIX", "Value"]
    for attr_name, label in [
        ("B_QUALITE", "Qualité : Comme neuf (vs usure visible)"),
        ("B_UNICITE", "Unicité : Trouvaille unique (vs mainstream)"),
        ("ASC_SM", "Constante Seconde Main (décote de base)"),
        ("B_RETOURS_SM", "Retours 30j Seconde Main (non signif.)"),
        ("B_RETOURS_NEUF", "Retours 30j Neuf (non signif.)"),
    ]:
        val = df_p.loc[attr_name, "Value"]
        pval = df_p.loc[attr_name, "Robust p-value"]
        wtp = -val / b_prix
        wtp_rows.append(
            {
                "Modele": model_label,
                "Attribut": label,
                "Beta": round(val, 4),
                "p_value": round(pval, 4),
                "Significatif_5pct": "Oui" if pval < 0.05 else "Non",
                "WTP_CHF": round(wtp, 2),
            }
        )

# WTP par profil d'unicité (modèle Interactions, z = -1, 0, +1 écart-type)
b_prix_int = p_inter.loc["B_PRIX", "Value"]
b_unic_base = p_inter.loc["B_UNICITE", "Value"]
b_unic_att = p_inter.loc["B_UNICITE_x_ATT_UNICITE", "Value"]

for z, desc in [
    (-1, "Faible recherche d'unicité (-1 SD)"),
    (0, "Recherche d'unicité moyenne (0 SD)"),
    (1, "Forte recherche d'unicité (+1 SD)"),
]:
    wtp_u = -(b_unic_base + z * b_unic_att) / b_prix_int
    wtp_rows.append(
        {
            "Modele": "Panel + Interactions (par profil)",
            "Attribut": f"Unicité — {desc}",
            "Beta": round(b_unic_base + z * b_unic_att, 4),
            "p_value": round(p_inter.loc["B_UNICITE_x_ATT_UNICITE", "Robust p-value"], 4),
            "Significatif_5pct": "Oui",
            "WTP_CHF": round(wtp_u, 2),
        }
    )

# Effet marginal de l'impact environnemental sur la décote ASC_SM (+1 SD)
b_impact = p_inter.loc["B_ASC_x_IMPACT_ENV", "Value"]
wtp_rows.append(
    {
        "Modele": "Panel + Interactions (par profil)",
        "Attribut": "Réduction décote SM par +1 SD d'impact env. à l'achat",
        "Beta": round(b_impact, 4),
        "p_value": round(p_inter.loc["B_ASC_x_IMPACT_ENV", "Robust p-value"], 4),
        "Significatif_5pct": "Oui",
        "WTP_CHF": round(-b_impact / b_prix_int, 2),
    }
)

df_wtp = pd.DataFrame(wtp_rows)
df_wtp.to_csv(RESULTS_DIR / "wtp_summary.csv", index=False)

print("\n================ RÉSUMÉ DES WTP (CHF) ================")
print(df_wtp.to_string(index=False))

# ------------------------------------------------------------------
# 3. SIMULATIONS WHAT-IF DE PARTS DE MARCHÉ (Panel Logit)
#    Intégration Monte Carlo sur l'effet aléatoire SIGMA_SM
# ------------------------------------------------------------------
rng = np.random.default_rng(42)
N_SIM_DRAWS = 10000
eta_draws = rng.normal(0.0, abs(p_panel.loc["SIGMA_SM", "Value"]), size=N_SIM_DRAWS)

def prob_sm_panel(prix_sm, qualite_sm, unicite_sm, retours_sm,
                  prix_neuf=60, unicite_neuf=1, retours_neuf=2):
    """
    Calcule la part de marché prédite de la Seconde Main (en %)
    via le Panel Logit en intégrant sur SIGMA_SM.
    Codes : qualite_sm (1=usure, 2=comme neuf),
            unicite (1=mainstream, 2=unique),
            retours (1=sans retour, 2=retours 30j).
    """
    v_sm_det = (
        p_panel.loc["ASC_SM", "Value"]
        + p_panel.loc["B_PRIX", "Value"] * prix_sm
        + p_panel.loc["B_QUALITE", "Value"] * (1 if qualite_sm == 2 else 0)
        + p_panel.loc["B_UNICITE", "Value"] * (1 if unicite_sm == 2 else 0)
        + p_panel.loc["B_RETOURS_SM", "Value"] * (1 if retours_sm == 2 else 0)
    )
    v_neuf_det = (
        p_panel.loc["B_PRIX", "Value"] * prix_neuf
        + p_panel.loc["B_UNICITE", "Value"] * (1 if unicite_neuf == 2 else 0)
        + p_panel.loc["B_RETOURS_NEUF", "Value"] * (1 if retours_neuf == 2 else 0)
    )
    diff = (v_sm_det + eta_draws) - v_neuf_det
    probs = 1.0 / (1.0 + np.exp(-diff))
    return float(probs.mean() * 100.0)


# Fixed New benchmark: New sweater at 60 CHF, Mainstream piece, 30-day returns
scenarios = [
    ("1. Baseline (SH 40 CHF, visible wear, mainstream, no returns)", 40, 1, 1, 1),
    ("2. Moderate price cut (SH 30 CHF)",                              30, 1, 1, 1),
    ("3. Strong price cut (SH 20 CHF)",                                20, 1, 1, 1),
    ("4. 'Like new' condition (SH 40 CHF)",                            40, 2, 1, 1),
    ("5. 'Unique find' piece (SH 40 CHF)",                             40, 1, 2, 1),
    ("6. 'Like new' + 'Unique find' (SH 40 CHF)",                      40, 2, 2, 1),
    ("7. Optimal offer (SH 20 CHF, like new, unique find)",            20, 2, 2, 1),
]

sim_rows = []
base_share = None
for name, p_sm, q_sm, u_sm, r_sm in scenarios:
    share_sm = prob_sm_panel(p_sm, q_sm, u_sm, r_sm)
    if base_share is None:
        base_share = share_sm
    sim_rows.append(
        {
            "Scenario": name,
            "Prix_SM_CHF": p_sm,
            "Part_SM_pct": round(share_sm, 1),
            "Part_Neuf_pct": round(100.0 - share_sm, 1),
            "Gain_vs_Ref_pts": round(share_sm - base_share, 1),
        }
    )

df_sim = pd.DataFrame(sim_rows)
df_sim.to_csv(RESULTS_DIR / "simulations_what_if.csv", index=False)

print("\n==== SIMULATIONS WHAT-IF (vs Pull Neuf : 60 CHF, Mainstream, Retours 30j) ====")
print(df_sim.to_string(index=False))

# ------------------------------------------------------------------
# 4. SIMULATIONS PAR PROFIL SUR LES 97 RÉPONDANTS (Modèle Interactions)
# ------------------------------------------------------------------
df_demo = pd.read_csv(PROC_DIR / "demographics_for_interactions_clean.csv")
df_demo["femme_bin"] = (df_demo["genre"].astype(str).str.strip() == "Femme").astype(int)
df_demo["etudiant_bin"] = (df_demo["statut"].astype(str).str.strip() == "Étudiant(e)").astype(int)
df_demo["revenu_std"] = (df_demo["revenu_num"] - df_demo["revenu_num"].mean()) / df_demo["revenu_num"].std()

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

eta_inter = rng.normal(0.0, abs(p_inter.loc["SIGMA_SM", "Value"]), size=2000)

def sample_enumeration_sm(df_sub, prix_sm, qualite_sm, unicite_sm, retours_sm,
                          prix_neuf=60, unicite_neuf=1, retours_neuf=2):
    """Énumération sur les répondants réels avec intégration sur SIGMA_SM."""
    ind_probs = []
    for _, row in df_sub.iterrows():
        asc_ind = (
            p_inter.loc["ASC_SM", "Value"]
            + p_inter.loc["B_ASC_x_SM12M", "Value"] * row["sm_12m_bin"]
            + p_inter.loc["B_ASC_x_FEMME", "Value"] * row["femme_bin"]
            + p_inter.loc["B_ASC_x_ECOLO", "Value"] * row["attitude_ecologie_std"]
            + p_inter.loc["B_ASC_x_IMPACT_ENV", "Value"] * row["attitude_impact_env_std"]
            + p_inter.loc["B_ASC_x_EFFORT_CONSO", "Value"] * row["attitude_effort_conso_std"]
        )
        b_prix_i = (
            p_inter.loc["B_PRIX", "Value"]
            + p_inter.loc["B_PRIX_x_ETUDIANT", "Value"] * row["etudiant_bin"]
            + p_inter.loc["B_PRIX_x_REVENU", "Value"] * row["revenu_std"]
        )
        b_unic_i = (
            p_inter.loc["B_UNICITE", "Value"]
            + p_inter.loc["B_UNICITE_x_ATT_UNICITE", "Value"] * row["attitude_recherche_unicite_std"]
        )
        v1 = (
            asc_ind
            + b_prix_i * prix_sm
            + p_inter.loc["B_QUALITE", "Value"] * (1 if qualite_sm == 2 else 0)
            + b_unic_i * (1 if unicite_sm == 2 else 0)
            + p_inter.loc["B_RETOURS_SM", "Value"] * (1 if retours_sm == 2 else 0)
        )
        v2 = (
            b_prix_i * prix_neuf
            + b_unic_i * (1 if unicite_neuf == 2 else 0)
            + p_inter.loc["B_RETOURS_NEUF", "Value"] * (1 if retours_neuf == 2 else 0)
        )
        p_i = (1.0 / (1.0 + np.exp(-((v1 + eta_inter) - v2)))).mean()
        ind_probs.append(p_i)
    return float(np.mean(ind_probs) * 100.0)

med_impact = df_demo["attitude_impact_env"].median()
med_unic = df_demo["attitude_recherche_unicite"].median()

subgroups = {
    f"Full sample (n={len(df_demo)})": df_demo,
    f"Impact env. faible (<= {med_impact:.0f}/10)": df_demo[df_demo["attitude_impact_env"] <= med_impact],
    f"Impact env. élevé (> {med_impact:.0f}/10)": df_demo[df_demo["attitude_impact_env"] > med_impact],
    f"Recherche unicité faible (<= {med_unic:.0f}/10)": df_demo[df_demo["attitude_recherche_unicite"] <= med_unic],
    f"Recherche unicité élevée (> {med_unic:.0f}/10)": df_demo[df_demo["attitude_recherche_unicite"] > med_unic],
}

prof_rows = []
for grp_name, df_sub in subgroups.items():
    prof_rows.append(
        {
            "Segment": grp_name,
            "n": len(df_sub),
            "Ref_40CHF_Usure_pct": round(sample_enumeration_sm(df_sub, 40, 1, 1, 1), 1),
            "CommeNeuf_40CHF_pct": round(sample_enumeration_sm(df_sub, 40, 2, 1, 1), 1),
            "Unique_40CHF_pct": round(sample_enumeration_sm(df_sub, 40, 1, 2, 1), 1),
            "CommeNeuf_Unique_40CHF_pct": round(sample_enumeration_sm(df_sub, 40, 2, 2, 1), 1),
        }
    )

df_prof = pd.DataFrame(prof_rows)
df_prof.to_csv(RESULTS_DIR / "simulations_by_profile.csv", index=False)

print("\n==== PARTS DE MARCHÉ SECONDE MAIN PAR PROFIL (Énumération sur les 97 répondants) ====")
print(df_prof.to_string(index=False))

# ------------------------------------------------------------------
# 5. PLOTS FOR THE REPORT
# ------------------------------------------------------------------
# Plot 1: Horizontal bar chart of What-If scenarios
plt.figure(figsize=(10, 5.5))
colors = ["#95A5A6"] + ["#4C72B0"] * 5 + ["#55A868"]
bars = plt.barh(df_sim["Scenario"][::-1], df_sim["Part_SM_pct"][::-1], color=colors[::-1])
plt.axvline(50, color="#C44E52", linestyle="--", linewidth=1.2, label="Parity threshold (50%)")
for bar in bars:
    w = bar.get_width()
    plt.text(w + 1.2, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", fontsize=9.5)
plt.xlim(0, 100)
plt.xlabel("Predicted Second-Hand Market Share (%)")
plt.title("What-If Simulations: Second-Hand Market Share\n(vs. New Sweater at 60 CHF, Mainstream, 30-Day Returns)")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "simulation_scenarios_plot.png", dpi=300, bbox_inches="tight")
plt.close()

# Plot 2: Price sensitivity curve (Good condition vs. Like new vs. Like new + Unique find)
prix_grid = np.arange(15, 65, 5)
curve_usure = [prob_sm_panel(p, 1, 1, 1) for p in prix_grid]
curve_neuf = [prob_sm_panel(p, 2, 1, 1) for p in prix_grid]
curve_combo = [prob_sm_panel(p, 2, 2, 1) for p in prix_grid]

plt.figure(figsize=(9, 5.5))
plt.plot(prix_grid, curve_usure, marker="o", linewidth=2, label="SH: Good condition (visible wear) + Mainstream")
plt.plot(prix_grid, curve_neuf, marker="s", linewidth=2, label="SH: Like new + Mainstream")
plt.plot(prix_grid, curve_combo, marker="^", linewidth=2, label="SH: Like new + Unique find")
plt.axhline(50, color="#C44E52", linestyle="--", linewidth=1.1, label="Parity (50%)")
plt.xlabel("Second-Hand Sweater Price (CHF)")
plt.ylabel("Predicted Second-Hand Market Share (%)")
plt.title("Impact of Price and Product Attributes on Second-Hand Choice\n(vs. New Sweater at 60 CHF, Mainstream, 30-Day Returns)")
plt.ylim(0, 100)
plt.grid(True, linestyle=":", alpha=0.6)
plt.legend()
plt.tight_layout()
plt.savefig(RESULTS_DIR / "simulation_price_curve_plot.png", dpi=300, bbox_inches="tight")
plt.close()

print(f"\nCSV tables and PNG plots saved in: {RESULTS_DIR.resolve()}")