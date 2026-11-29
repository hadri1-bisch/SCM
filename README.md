# SCM

file pre test: scm_survey_part3_v8_pre_test.ipynb |
file prior estimation: Beta_estimation.py   |
file valid DCE : DCE_questions_with_priors
# Analyse DCE — Seconde main vs Fast Fashion

Étude de choix discret (DCE) sur les préférences de consommation entre
vêtements de seconde main et vêtements neufs. Pipeline complet :
nettoyage des réponses Tally → reconstitution du design expérimental →
préparation des données → estimation du modèle logit (Biogeme).

---

## 📁 Structure du projet

```
final_analysis/
├── data/
│   ├── raw/              → export brut Tally (jamais modifié)
│   ├── design/            → priors du pré-test + design DCE reconstitué
│   └── proccessed/        → données nettoyées, prêtes pour Biogeme
├── src/                   → scripts du pipeline, à exécuter DANS L'ORDRE
├── notebooks/              → analyses de présentation (composition échantillon, évaluation modèle)
├── results/               → sorties des modèles (coefficients, stats, CV)
├── biogeme_outputs/        → rapports Biogeme (.html, .yaml) générés automatiquement
└── README.md               → ce fichier
```

---

## 🔢 Pipeline — ordre d'exécution

Tous les scripts s'exécutent depuis la racine `final_analysis/` (pas depuis `src/`).

| # | Script | Entrée | Sortie |
|---|--------|--------|--------|
| 1 | `src/01_clean_responses.py` | `data/raw/*.csv` (export Tally) | `data/proccessed/choices_long.csv`, `respondents_demographics.csv` |
| 2 | `src/02_build_design.py` | `data/design/mes_priors_estimes.csv` | `data/design/design_dce_numeric.csv`, `design_dce_lisible.csv` |
| 3 | `src/03_prepare_data.py` | sorties de 1 + 2 | `data/proccessed/biogeme_data.csv` |
| 3b | `src/03b_export_demographics.py` | sorties de 1 + 3 | `data/proccessed/demographics_for_interactions.csv` |
| 4 | `src/04_model_basic_MNL.py` | `biogeme_data.csv` | `results/model_basic_*.csv` + rapports dans `biogeme_outputs/` |
| 5 | `src/05_cross_validation.py` | `biogeme_data.csv` | `results/cross_validation_*.csv` + rapports dans `biogeme_outputs/` |

**Ce que fait chaque étape :**
- **01** : nettoie l'export Tally brut — supprime les abandons, déduplique les répondants, exclut les échecs au piège d'attention (question 8/13).
- **02** : reconstitue le design D-efficient des 12 questions + piège (algorithme identique à celui utilisé pour générer le questionnaire Tally).
- **03** : fusionne les choix nettoyés avec le design, recode au format attendu par Biogeme (`CHOICE`, `AV_1`, `AV_2`, `ID` numérique).
- **03b** : exporte séparément les variables socio-démographiques et attitudinales (genre, âge, revenu, attitudes écologiques...) associées au même `ID` — **pas encore utilisées dans le modèle**, prêtes pour des interactions futures.
- **04** : estime le modèle logit multinomial de base (MNL, plat, non-panel).
- **05** : validation croisée à 5 plis (k-fold), découpée **par répondant** (pas par observation) pour respecter la structure panel des données (12 obs/répondant).

---

## 📓 Notebooks (`notebooks/`)

- `analyse_echantillon.ipynb` : composition de l'échantillon (tableaux + graphiques démographiques/attitudinaux).
- `evaluation_modele.ipynb` : comparaison des bêtas (modèle complet vs moyenne CV), AIC/BIC/ρ², robustesse.

Ces notebooks **lisent** les CSV déjà produits par `src/` — ils ne relancent jamais le pipeline depuis zéro.

---

## ⚙️ Dépendances

```bash
pip install pandas numpy biogeme choicedesign matplotlib
```

---

## ⚠️ Points d'attention / pièges connus

- **`model_name` de Biogeme** : doit être défini **avant** `.estimate()`, sinon les fichiers de sortie (`.html`) ne sont pas rangés dans `biogeme_outputs/`.
- **Dossier `.iter`** : Biogeme écrit les fichiers de sauvegarde d'itération dans un dossier `__biogeme_outputs/` (préfixe collé, pas de sous-dossier) — ce dossier doit exister, sinon `estimate()` plante avec un `FileNotFoundError`.
- **`calculate_null_loglikelihood(av)`** : à appeler explicitement avant `.estimate()` si on veut le ρ² (sinon `rho_square_null` lève une erreur).
- **API Biogeme instable entre versions** : `get_estimated_parameters()` → déprécié, utiliser `get_pandas_estimated_parameters(estimation_results=...)` (fonction du module `biogeme.results_processing`, pas une méthode de `results`).

---

## 🚧 Travail en cours / prochaines étapes

- [ ] Modèle **panel logit** (actuellement : MNL plat, ne corrige pas la corrélation intra-répondant).
- [ ] Interactions avec les variables socio-démo/attitudinales (`demographics_for_interactions.csv` déjà prêt).
- [ ] Éventuel mixed logit (préférences hétérogènes).

---

## 🗄️ Archives

Les fichiers du pré-test (notebooks d'exploration, anciens scripts de ta collègue, design et résultats du pré-test) sont conservés dans `../Archives/` à la racine du dépôt, hors de `final_analysis/` — ils ne sont plus utilisés par le pipeline actuel mais gardés pour traçabilité.
