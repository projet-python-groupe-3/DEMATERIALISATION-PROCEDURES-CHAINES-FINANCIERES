# Système Intelligent d'Évaluation des Décaissements — ENSPY

UE 10 : Programmation Python — 4IFA — 2026-2027 — Enseignant : Dr SIGNE FRANCK XAVIER

Application Streamlit qui prédit le temps de traitement et le risque de retard d'un dossier de dépense (données simulées).

- Application en ligne : https://enspy-decaissements.streamlit.app
  (déployée sur Streamlit Community Cloud depuis la copie `ghemkamleonel/DEMATERIALISATION-PROCEDURES-CHAINES-FINANCIERES` ;
  après une modification de ce dépôt, cliquer sur « Sync fork » dans la copie pour mettre l'application à jour)
- Lancer en local : `pip install -r requirements.txt` puis `streamlit run app.py`

## Contenu du dépôt

| Élément | Rôle |
|---|---|
| `app.py` | Application Streamlit (6 onglets : prédiction, mode batch, tableau de bord, évaluation, ROI, data mining) |
| `models/` | Modèles entraînés : `classification.pkl` (XGBoost, retard) et `regression.pkl` (Gradient Boosting, délai) |
| `data/dossiers.csv` | 100 000 dossiers simulés |
| `assets/` | Logo et graphiques SHAP / LIME affichés dans l'application |
| `notebook_projet.ipynb` | Analyse, fouille de données et entraînement des modèles |
| `requirements.txt` | Bibliothèques, aux versions utilisées pour entraîner les modèles |

## Déploiement (Streamlit Community Cloud)

- Fichier principal : `app.py`, branche `main`, Python 3.12.
- Le mode administrateur lit son mot de passe dans les secrets Streamlit (Advanced settings → Secrets) :

```toml
ADMIN_PASSWORD = "votre-mot-de-passe"
```

## Équipe
AKWAKO NGOUPA NATACHA · ASSOUMOU ULRICH TEDDY · MEKAM KAMWA OCEANNE M. · MENYENG BELINGA YVES LANDRY · MOUDON DANIEL · OUBEL LEANDRA PHANUELA G. · TCHUENE GHEMKAM LEONEL
