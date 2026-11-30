# -*- coding: utf-8 -*-
"""
Système Intelligent d'Évaluation des Décaissements - ENSPY
UE 10 : Programmation Python - 2026-2027

Lancer en local :   streamlit run app.py
Fichiers attendus :
    models/regression.pkl, models/classification.pkl, data/dossiers.csv
    assets/logo_polytech.png (facultatif)  et  assets/shap_global.png, shap_local.png, lime_explication.png (facultatifs)
"""
from __future__ import annotations

import hmac
import io
import uuid
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

try:  # nécessaire pour recharger le modèle de classification
    import xgboost  # noqa: F401
except Exception:  # pragma: no cover
    pass

# ----------------------------------------------------------------------------
# CONSTANTES
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
ASSETS_DIR = BASE_DIR / "assets"

TYPES_DEPENSE = ["fourniture", "mission", "maintenance", "formation", "salaire"]
SERVICES = ["Scolarité", "Ressources Humaines", "Direction", "Recherche", "Informatique"]
URGENCES = ["basse", "normale", "haute", "critique"]
URGENCE_NIVEAU = {"basse": 0, "normale": 1, "haute": 2, "critique": 3}
URGENCE_DIV = {"basse": 1, "normale": 2, "haute": 3, "critique": 4}
SEUIL_RETARD_JOURS = 7

FEATURES = [
    "type_depense", "service_emetteur", "niveau_urgence", "numerise", "montant_fcfa",
    "nb_pieces_jointes", "anciennete_service", "complexite_dossier", "ratio_montant_urgence",
    "charge_par_piece", "log_montant", "service_urgence", "complexite_x_numerise",
]
COLS_BATCH = ["type_depense", "service_emetteur", "niveau_urgence", "numerise",
              "montant_fcfa", "nb_pieces_jointes", "anciennete_service"]

NOMS = ["AKWAKO NGOUPA NATACHA", "ASSOUMOU ULRICH TEDDY", "MEKAM KAMWA OCEANNE M.",
        "MENYENG BELINGA YVES LANDRY", "MOUDON DANIEL", "OUBEL LEANDRA PHANUELA G.",
        "TCHUENE GHEMKAM LEONEL"]


# ----------------------------------------------------------------------------
# FONCTIONS DE CALCUL (sans interface)
# ----------------------------------------------------------------------------
def ajouter_variables_derivees(d: pd.DataFrame) -> pd.DataFrame:
    """Calcule les variables dérivées exactement comme dans le notebook."""
    d = d.copy()
    d["complexite_dossier"] = (
        d["nb_pieces_jointes"] * 0.3
        + np.log1p(d["montant_fcfa"]) / 10
        + d["niveau_urgence"].map(URGENCE_NIVEAU)
    ).round(2)
    d["ratio_montant_urgence"] = d["montant_fcfa"] / d["niveau_urgence"].map(URGENCE_DIV)
    d["charge_par_piece"] = d["montant_fcfa"] / d["nb_pieces_jointes"].clip(lower=1)
    d["log_montant"] = np.log1p(d["montant_fcfa"])
    d["service_urgence"] = d["service_emetteur"] + "_" + d["niveau_urgence"]
    d["complexite_x_numerise"] = d["complexite_dossier"] * d["numerise"]
    return d[FEATURES]


def construire_dossier(type_depense, service, urgence, montant, nb_pieces, anciennete, numerise) -> pd.DataFrame:
    base = pd.DataFrame([{
        "type_depense": type_depense, "service_emetteur": service, "niveau_urgence": urgence,
        "numerise": int(numerise), "montant_fcfa": float(montant),
        "nb_pieces_jointes": int(nb_pieces), "anciennete_service": int(anciennete),
    }])
    return ajouter_variables_derivees(base)


def predire(reg, clf, X: pd.DataFrame):
    jours = float(reg.predict(X)[0])
    proba = float(clf.predict_proba(X)[0, 1])
    return max(jours, 0.0), proba


def recommandation(proba: float) -> tuple[str, str]:
    if proba >= 0.6:
        return "critique", ("ACTION CRITIQUE REQUISE : Alerte immédiate du Chef de Service. "
                            "Le dossier présente un risque de blocage majeur.")
    if proba >= 0.4:
        return "attention", ("VIGILANCE : suivre ce dossier chaque jour et vérifier que toutes "
                             "les pièces sont présentes.")
    return "ok", "DOSSIER SANS RISQUE MAJEUR : un traitement normal est attendu."


# Affichage de la probabilité : on n'annonce jamais une certitude totale.
# Le modèle est bien calibré (voir onglet Évaluation) ; au-delà de 95 % ou en deçà de 5 %,
# on affiche « > 95 % » ou « < 5 % » plutôt que 100 % ou 0 %.
BORNE_BASSE, BORNE_HAUTE = 0.05, 0.95


def texte_proba(p: float) -> str:
    if p >= BORNE_HAUTE:
        return "> 95 %"
    if p <= BORNE_BASSE:
        return "< 5 %"
    return f"{p * 100:.1f} %"


def niveau_risque(p: float) -> str:
    return {"critique": "Risque élevé", "attention": "Risque modéré", "ok": "Risque faible"}[recommandation(p)[0]]


def calcul_roi(df: pd.DataFrame, volume: int):
    g = df.groupby("numerise")[["temps_traitement_jours", "cout_fcfa"]].mean()
    gain_jours = g.loc[0, "temps_traitement_jours"] - g.loc[1, "temps_traitement_jours"]
    gain_cout = g.loc[0, "cout_fcfa"] - g.loc[1, "cout_fcfa"]
    return volume * gain_jours, volume * gain_cout


def tableau_fiabilite(proba: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    """Compare, par tranche, la probabilité annoncée et la part de dossiers réellement en retard."""
    tranches = [0, 0.05, 0.20, 0.40, 0.60, 0.80, 0.95, 1.0001]
    libelles = ["0 à 5 %", "5 à 20 %", "20 à 40 %", "40 à 60 %", "60 à 80 %", "80 à 95 %", "95 à 100 %"]
    t = pd.DataFrame({"p": proba, "y": np.asarray(y)})
    t["tranche"] = pd.cut(t["p"], tranches, labels=libelles, right=False)
    f = t.groupby("tranche", observed=False).agg(dossiers=("y", "size"), annonce=("p", "mean"), reel=("y", "mean"))
    f = f[f["dossiers"] > 0].reset_index()
    f["annonce"] = (f["annonce"] * 100).round(1)
    f["reel"] = (f["reel"] * 100).round(1)
    return f.rename(columns={"tranche": "Probabilité annoncée", "dossiers": "Dossiers de test",
                             "annonce": "Moyenne annoncée (%)", "reel": "Réellement en retard (%)"})


def calculer_performances_core(reg, clf, df: pd.DataFrame) -> dict:
    from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix,
                                 mean_absolute_error, r2_score, roc_auc_score, roc_curve)
    from sklearn.model_selection import train_test_split

    X = df[FEATURES]
    _, Xt, _, yt = train_test_split(X, df["en_retard"], test_size=0.2, random_state=42,
                                    stratify=df["en_retard"])
    proba = clf.predict_proba(Xt)[:, 1]
    pred = (proba >= 0.5).astype(int)
    fpr, tpr, _ = roc_curve(yt, proba)
    _, Xr, _, yr = train_test_split(X, df["temps_traitement_jours"], test_size=0.2, random_state=42)
    pr = reg.predict(Xr)
    return {
        "cm": confusion_matrix(yt, pred), "fpr": fpr, "tpr": tpr,
        "auc": roc_auc_score(yt, proba), "acc": accuracy_score(yt, pred),
        "r2": r2_score(yr, pr), "mae": mean_absolute_error(yr, pr),
        "fiabilite": tableau_fiabilite(proba, yt), "brier": brier_score_loss(yt, proba),
    }


def preparer_mining(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    if "cluster" not in d.columns or "anomalie" not in d.columns:
        from sklearn.cluster import KMeans
        from sklearn.ensemble import IsolationForest
        from sklearn.preprocessing import StandardScaler
        Xc = StandardScaler().fit_transform(d[["montant_fcfa", "complexite_dossier", "temps_traitement_jours"]])
        d["cluster"] = KMeans(n_clusters=3, random_state=42, n_init=10).fit_predict(Xc)
        d["anomalie"] = IsolationForest(contamination=0.02, random_state=42).fit_predict(Xc)
    return d


def rapport_pdf(res: dict) -> bytes | None:
    """Fiche PDF du dossier (nécessite reportlab)."""
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.units import cm
        from reportlab.pdfgen import canvas
    except Exception:
        return None
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    W, H = A4
    c.setFont("Helvetica-Bold", 16)
    c.drawString(2 * cm, H - 2.5 * cm, "ENSPY - Rapport d'évaluation de décaissement")
    c.setFont("Helvetica", 10)
    c.drawString(2 * cm, H - 3.3 * cm, f"Référence : {res['ref']}    Date : {res['date']}")
    y = H - 4.6 * cm
    c.setFont("Helvetica-Bold", 12)
    c.drawString(2 * cm, y, "Caractéristiques du dossier")
    c.setFont("Helvetica", 11)
    for libelle, val in res["entrees"].items():
        y -= 0.7 * cm
        c.drawString(2.4 * cm, y, f"{libelle} : {val}")
    y -= 1.3 * cm
    c.setFont("Helvetica-Bold", 12)
    c.drawString(2 * cm, y, "Résultats")
    c.setFont("Helvetica", 11)
    y -= 0.8 * cm
    c.drawString(2.4 * cm, y, f"Temps de traitement prévu : {res['jours']:.1f} jours")
    y -= 0.7 * cm
    c.drawString(2.4 * cm, y, f"Probabilité de retard : {texte_proba(res['proba'])} ({niveau_risque(res['proba'])})")
    y -= 1.3 * cm
    c.setFont("Helvetica-Bold", 12)
    c.drawString(2 * cm, y, "Recommandation")
    c.setFont("Helvetica", 11)
    y -= 0.8 * cm
    texte = recommandation(res["proba"])[1]
    mots, ligne = texte.split(), ""
    for m in mots:
        if len(ligne) + len(m) > 80:
            c.drawString(2.4 * cm, y, ligne); y -= 0.6 * cm; ligne = ""
        ligne += m + " "
    c.drawString(2.4 * cm, y, ligne)
    c.setFont("Helvetica-Oblique", 8.5)
    c.drawString(2 * cm, 1.8 * cm, "Résultat obtenu à partir de données simulées - UE 10 Programmation Python, 4IFA, 2026-2027")
    c.save()
    return buf.getvalue()


# ----------------------------------------------------------------------------
# CHARGEMENT (avec cache)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Chargement des modèles...")
def charger_modeles():
    reg = joblib.load(MODELS_DIR / "regression.pkl")
    clf = joblib.load(MODELS_DIR / "classification.pkl")
    return reg, clf


@st.cache_data(show_spinner="Chargement des données...")
def charger_donnees() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "dossiers.csv")


@st.cache_data(show_spinner="Calcul des performances...")
def calculer_performances():
    reg, clf = charger_modeles()
    return calculer_performances_core(reg, clf, charger_donnees())


@st.cache_data(show_spinner=False)
def donnees_mining() -> pd.DataFrame:
    return preparer_mining(charger_donnees())


# ----------------------------------------------------------------------------
# GRAPHIQUES
# ----------------------------------------------------------------------------
def jauge_temps(valeur: float):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=valeur, number={"valueformat": ".2f"},
        title={"text": "Temps de traitement (Jours)"},
        gauge={"axis": {"range": [0, 20]}, "bar": {"color": "#1E3A8A"},
               "steps": [{"range": [0, SEUIL_RETARD_JOURS], "color": "#DBE7FB"},
                         {"range": [SEUIL_RETARD_JOURS, 20], "color": "#FEE2E2"}]}))
    fig.update_layout(height=320, margin=dict(l=20, r=20, t=60, b=10))
    return fig


def jauge_proba(p: float):
    if p >= BORNE_HAUTE:
        valeur, nombre = 95, {"prefix": "> ", "suffix": " %", "valueformat": ".0f"}
    elif p <= BORNE_BASSE:
        valeur, nombre = 5, {"prefix": "< ", "suffix": " %", "valueformat": ".0f"}
    else:
        valeur, nombre = p * 100, {"suffix": " %", "valueformat": ".1f"}
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=valeur, number=nombre,
        title={"text": "Probabilité de retard"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#DC2626"},
               "steps": [{"range": [0, 40], "color": "#D1FAE5"},
                         {"range": [40, 60], "color": "#FEF3C7"},
                         {"range": [60, 100], "color": "#FEE2E2"}]}))
    fig.update_layout(height=320, margin=dict(l=20, r=20, t=60, b=10))
    return fig


def afficher_image(nom: str, legende: str = "") -> bool:
    for dossier in (ASSETS_DIR, BASE_DIR):
        chemin = dossier / nom
        if chemin.exists():
            st.image(str(chemin), caption=legende)
            return True
    return False


# ----------------------------------------------------------------------------
# ADMIN
# ----------------------------------------------------------------------------
def est_admin(saisie: str) -> bool:
    try:
        secret = str(st.secrets["ADMIN_PASSWORD"])
    except Exception:
        return False
    return bool(saisie) and hmac.compare_digest(saisie.encode(), secret.encode())


# ----------------------------------------------------------------------------
# INTERFACE
# ----------------------------------------------------------------------------
CSS = """
<style>
.banniere {background:#3D5599; padding:28px 20px; border-radius:22px; text-align:center;
           color:white; box-shadow:0 6px 18px rgba(0,0,0,.15); margin-bottom:18px;}
.banniere h1 {color:white; margin:0; font-size:2.6rem; font-weight:800;}
.banniere p {margin:6px 0 0 0; opacity:.92;}
</style>
"""


def sidebar():
    logo = None
    for dossier in (ASSETS_DIR, BASE_DIR):
        for nom in ("logo_polytech.png", "logo.png"):
            if (dossier / nom).exists():
                logo = dossier / nom
                break
        if logo:
            break
    if logo:
        st.sidebar.image(str(logo))

    st.sidebar.header("Espace Administrateur")
    saisie = st.sidebar.text_input("Mot de passe administrateur :", type="password")
    st.sidebar.caption("Laissez vide pour le mode utilisateur standard.")
    admin = est_admin(saisie)

    st.sidebar.divider()
    st.sidebar.header("Description du dossier")
    type_depense = st.sidebar.selectbox("Type de dépense", TYPES_DEPENSE)
    service = st.sidebar.selectbox("Service émetteur", SERVICES)
    urgence = st.sidebar.selectbox("Niveau d'urgence", URGENCES, index=1)
    montant = st.sidebar.number_input("Montant (FCFA)", min_value=1000, max_value=500_000_000,
                                      value=150_000, step=10_000)
    nb_pieces = st.sidebar.slider("Nombre de pièces jointes", 1, 16, 5)
    anciennete = st.sidebar.slider("Ancienneté (ans)", 1, 29, 10)
    numerisation = st.sidebar.radio("Numérisation", ["Papier", "Numérisé"])
    lancer = st.sidebar.button("Lancer l'analyse")

    st.sidebar.divider()
    st.sidebar.markdown("**Réalisé par (4IFA) :**")
    st.sidebar.markdown("\n".join(f"{i}. {n}" for i, n in enumerate(NOMS, 1)))
    return admin, lancer, dict(type_depense=type_depense, service=service, urgence=urgence,
                               montant=montant, nb_pieces=nb_pieces, anciennete=anciennete,
                               numerise=1 if numerisation == "Numérisé" else 0)


def onglet_prediction(reg, clf, lancer: bool, saisie: dict):
    if lancer:
        X = construire_dossier(saisie["type_depense"], saisie["service"], saisie["urgence"],
                               saisie["montant"], saisie["nb_pieces"], saisie["anciennete"], saisie["numerise"])
        jours, proba = predire(reg, clf, X)
        st.session_state["res"] = {
            "ref": f"ENSPY-DEC-{datetime.now():%Y%m%d}-{uuid.uuid4().hex[:6].upper()}",
            "date": f"{datetime.now():%d/%m/%Y %H:%M}", "jours": jours, "proba": proba,
            "saisie": saisie, "whatif": None,
            "entrees": {"Type de dépense": saisie["type_depense"], "Service": saisie["service"],
                        "Urgence": saisie["urgence"], "Montant (FCFA)": f"{saisie['montant']:,.0f}".replace(",", " "),
                        "Pièces jointes": saisie["nb_pieces"], "Ancienneté (ans)": saisie["anciennete"],
                        "Numérisation": "Numérisé" if saisie["numerise"] else "Papier"},
        }
    res = st.session_state.get("res")
    if not res:
        st.info("Veuillez remplir le formulaire dans le menu latéral gauche pour générer une prédiction.")
        return

    st.subheader(f"Résultats de l'analyse (Réf: {res['ref']})")
    c1, c2 = st.columns(2)
    c1.plotly_chart(jauge_temps(res["jours"]))
    c2.plotly_chart(jauge_proba(res["proba"]))
    c2.markdown(f"<p style='text-align:center; font-size:1.1rem; font-weight:700; margin-top:-10px'>"
                f"{niveau_risque(res['proba'])}</p>", unsafe_allow_html=True)
    st.caption("La probabilité est affichée entre 5 % et 95 % : au-delà, le modèle est très sûr de lui, "
               "mais aucune prévision n'est certaine (les dossiers d'apprentissage sont simulés).")

    st.divider()
    st.subheader("Simulateur 'What-If' (Et si on numérise ce dossier ?)")
    if res["saisie"]["numerise"] == 1:
        st.success("Ce dossier est déjà numérisé.")
    elif st.button("Simuler le passage au numérique"):
        s = res["saisie"]
        Xn = construire_dossier(s["type_depense"], s["service"], s["urgence"], s["montant"],
                                s["nb_pieces"], s["anciennete"], 1)
        res["whatif"] = predire(reg, clf, Xn)
    if res.get("whatif"):
        j2, p2 = res["whatif"]
        m1, m2 = st.columns(2)
        m1.metric("Temps de traitement si numérisé", f"{j2:.1f} jours", f"{j2 - res['jours']:.1f} jours", delta_color="inverse")
        m2.metric("Probabilité de retard si numérisé", texte_proba(p2), f"{(p2 - res['proba']) * 100:.1f} points", delta_color="inverse")

    st.divider()
    st.subheader("Recommandations et plan d'action")
    niveau, message = recommandation(res["proba"])
    {"critique": st.error, "attention": st.warning, "ok": st.success}[niveau](message)
    pdf = rapport_pdf(res)
    if pdf:
        st.download_button("Télécharger le rapport officiel (PDF)", pdf,
                           file_name=f"rapport_{res['ref']}.pdf", mime="application/pdf")


def onglet_batch(reg, clf, admin: bool):
    st.subheader("Traitement par lot (Import CSV)")
    if not admin:
        st.warning("Cet espace est réservé aux administrateurs. Veuillez entrer le mot de passe dans le menu latéral.")
        return
    modele = pd.DataFrame([{"type_depense": "mission", "service_emetteur": "Recherche", "niveau_urgence": "normale",
                            "numerise": 0, "montant_fcfa": 150000, "nb_pieces_jointes": 5, "anciennete_service": 10}])
    st.download_button("Télécharger un fichier modèle (CSV)", modele.to_csv(index=False).encode("utf-8"),
                       file_name="modele_dossiers.csv", mime="text/csv")
    fichier = st.file_uploader("Importer un fichier CSV de dossiers", type=["csv"])
    if not fichier:
        return
    try:
        d = pd.read_csv(fichier)
        manque = [c for c in COLS_BATCH if c not in d.columns]
        if manque:
            st.error(f"Colonnes manquantes : {', '.join(manque)}")
            return
        d = d[COLS_BATCH].dropna()
        for col, valeurs in [("type_depense", TYPES_DEPENSE), ("service_emetteur", SERVICES), ("niveau_urgence", URGENCES)]:
            inconnus = sorted(set(d[col]) - set(valeurs))
            if inconnus:
                st.error(f"Valeurs non reconnues dans « {col} » : {inconnus}")
                return
        X = ajouter_variables_derivees(d)
        sortie = d.copy()
        sortie["delai_prevu_jours"] = np.clip(reg.predict(X), 0, None).round(1)
        proba = clf.predict_proba(X)[:, 1]
        sortie["probabilite_retard"] = [texte_proba(p) for p in proba]
        sortie["statut"] = np.where(proba >= 0.6, "Critique", np.where(proba >= 0.4, "Vigilance", "Normal"))
        st.success(f"{len(sortie)} dossiers analysés.")
        st.dataframe(sortie)
        st.download_button("Télécharger les résultats (CSV)", sortie.to_csv(index=False).encode("utf-8-sig"),
                           file_name="resultats_batch.csv", mime="text/csv")
    except Exception as e:
        st.error(f"Impossible de traiter ce fichier : {e}")


def onglet_dashboard(df: pd.DataFrame):
    st.subheader("Indicateurs Globaux")
    c1, c2 = st.columns([3, 2])
    services = c1.multiselect("Filtrer par service", sorted(df["service_emetteur"].unique()),
                              default=sorted(df["service_emetteur"].unique()))
    statut = c2.selectbox("Statut de numérisation", ["Tous", "Papier", "Numérisé"])
    d = df[df["service_emetteur"].isin(services)]
    if statut == "Papier":
        d = d[d["numerise"] == 0]
    elif statut == "Numérisé":
        d = d[d["numerise"] == 1]
    if d.empty:
        st.warning("Aucun dossier ne correspond à ces filtres.")
        return
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Dossiers", f"{len(d):,}")
    k2.metric("Temps moyen (j)", f"{d['temps_traitement_jours'].mean():.1f}")
    k3.metric("Coût moyen (FCFA)", f"{d['cout_fcfa'].mean():,.0f}")
    k4.metric("Taux de retard", f"{d['en_retard'].mean() * 100:.1f}%")
    st.divider()
    dd = d.assign(numerise=d["numerise"].map({0: "0 (papier)", 1: "1 (numérisé)"}))
    g1, g2 = st.columns(2)
    g1.markdown("**Distribution des temps**")
    g1.plotly_chart(px.histogram(dd, x="temps_traitement_jours", color="numerise", barmode="overlay",
                                 opacity=0.6, nbins=60, labels={"temps_traitement_jours": "jours"}))
    g2.markdown("**Distribution des coûts**")
    g2.plotly_chart(px.histogram(dd, x="cout_fcfa", color="numerise", barmode="overlay",
                                 opacity=0.6, nbins=60, labels={"cout_fcfa": "FCFA"}))


def onglet_evaluation(clf):
    st.subheader("Performance et Confiance (XAI)")
    st.info("Un modèle d'intelligence artificielle ne doit pas être une boîte noire. "
            "Cet onglet prouve au décideur que le modèle a été testé scientifiquement.")
    try:
        p = calculer_performances()
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("AUC (retard)", f"{p['auc']:.3f}")
        m2.metric("Exactitude", f"{p['acc'] * 100:.1f} %")
        m3.metric("R² (délai)", f"{p['r2']:.3f}")
        m4.metric("Erreur moyenne", f"{p['mae']:.2f} jour")
        a, b = st.columns(2)
        a.markdown("**Matrice de confusion**")
        fig = px.imshow(p["cm"], text_auto=True, color_continuous_scale="Blues",
                        x=["À l'heure", "En retard"], y=["À l'heure", "En retard"],
                        labels=dict(x="Prédiction", y="Réalité"))
        a.plotly_chart(fig)
        b.markdown("**Courbe ROC**")
        roc = go.Figure()
        roc.add_trace(go.Scatter(x=p["fpr"], y=p["tpr"], name=f"AUC = {p['auc']:.4f}"))
        roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash"), name="Hasard"))
        roc.update_layout(xaxis_title="Taux de faux positifs", yaxis_title="Taux de vrais positifs")
        b.plotly_chart(roc)

        st.markdown("**Fiabilité des probabilités**")
        st.caption("Pour chaque tranche de probabilité annoncée par le modèle, part des dossiers de test réellement "
                   "en retard. Des valeurs proches signifient que les probabilités sont fiables : le modèle n'est "
                   f"ni trop optimiste ni trop pessimiste (score de Brier : {p['brier']:.3f}, 0 = parfait).")
        st.dataframe(p["fiabilite"], hide_index=True)
    except Exception as e:
        st.warning(f"Performances non disponibles : {e}")

    st.divider()
    st.subheader("Explicabilité (SHAP & LIME)")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**SHAP (Impact global)**")
        if not afficher_image("shap_global.png", "Impact global des variables"):
            try:
                noms = clf.named_steps["prep"].get_feature_names_out()
                imp = pd.Series(clf.named_steps["model"].feature_importances_, index=noms).nlargest(10)[::-1]
                st.plotly_chart(px.bar(imp, orientation="h", labels={"value": "Importance", "index": ""}))
            except Exception:
                st.info("Image SHAP non disponible.")
    with c2:
        st.markdown("**LIME (Explication locale)**")
        if not afficher_image("lime_explication.png", "Explication locale"):
            st.info("Image LIME non disponible.")


def onglet_roi(df: pd.DataFrame):
    st.subheader("Simulateur d'impact financier")
    volume = st.slider("Volume annuel de dossiers à l'ENSPY :", 10, 50000, 3970)
    jours, argent = calcul_roi(df, volume)
    c1, c2 = st.columns(2)
    c1.metric("Jours cumulés économisés", f"{jours:,.0f}")
    c2.metric("Économies annuelles", f"{argent / 1e6:.2f} M FCFA")
    st.info(f"Analyse : Pour {volume} dossiers traités par an, la numérisation permet d'économiser "
            f"environ {argent / 1e6:.2f} millions de FCFA.")


def onglet_mining():
    st.subheader("Segmentation et Anomalies")
    d = donnees_mining()
    s = d.sample(min(8000, len(d)), random_state=42)
    c1, c2 = st.columns(2)
    c1.markdown("**Clusters K-Means**")
    c1.plotly_chart(px.scatter(s.assign(cluster=s["cluster"].astype(str)), x="complexite_dossier",
                               y="temps_traitement_jours", color="cluster", opacity=0.6))
    c2.markdown("**Isolation Forest**")
    c2.plotly_chart(px.scatter(s.assign(Statut=np.where(s["anomalie"] == -1, "Anomalie", "Normal")),
                               x="montant_fcfa", y="temps_traitement_jours", color="Statut", opacity=0.6,
                               color_discrete_map={"Normal": "#1E3A8A", "Anomalie": "#F97316"}))
    st.markdown("**Profil moyen de chaque groupe**")
    profil = d.groupby("cluster").agg(dossiers=("cluster", "size"), temps_moyen=("temps_traitement_jours", "mean"),
                                      montant_moyen=("montant_fcfa", "mean"), part_numerise=("numerise", "mean")).round(2)
    st.dataframe(profil)
    st.caption(f"Dossiers atypiques détectés : {(d['anomalie'] == -1).sum():,} sur {len(d):,}.")


def main():
    st.set_page_config(page_title="ENSPY - Évaluation des Décaissements", page_icon="📊", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)

    manquants = [str(p.relative_to(BASE_DIR)) for p in
                 (MODELS_DIR / "regression.pkl", MODELS_DIR / "classification.pkl", DATA_DIR / "dossiers.csv") if not p.exists()]
    if manquants:
        st.error("Fichiers introuvables : " + ", ".join(manquants) + ". Ajoutez-les dans le dépôt GitHub.")
        st.stop()
    try:
        reg, clf = charger_modeles()
        df = charger_donnees()
    except Exception as e:
        st.error(f"Impossible de charger les modèles ou les données : {e}")
        st.stop()

    admin, lancer, saisie = sidebar()
    st.markdown("""<div class="banniere"><h1>ENSPY</h1>
        <p style="font-size:1.25rem">Système Intelligent d'Évaluation des Décaissements</p>
        <p>UE 10 : Programmation Python - 2026-2027 | Enseignant : Dr SIGNE FRANCK XAVIER</p></div>""",
                unsafe_allow_html=True)

    t1, t2, t3, t4, t5, t6 = st.tabs(["Prédiction Unitaire", "Mode Batch (Admin)", "Tableau de Bord",
                                      "Évaluation & Explicabilité", "Simulateur ROI", "Data Mining"])
    with t1:
        onglet_prediction(reg, clf, lancer, saisie)
    with t2:
        onglet_batch(reg, clf, admin)
    with t3:
        onglet_dashboard(df)
    with t4:
        onglet_evaluation(clf)
    with t5:
        onglet_roi(df)
    with t6:
        onglet_mining()


if __name__ == "__main__":
    main()
