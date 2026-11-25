"""Écrit requirements.txt avec VOS versions exactes (celles qui ont servi à entraîner les modèles).
À lancer UNE fois, dans Anaconda Prompt, depuis le dossier du projet :   python make_requirements.py
"""
import importlib.metadata as md

paquets = ["streamlit", "pandas", "numpy", "scikit-learn", "xgboost", "plotly", "joblib", "reportlab"]
lignes = []
for p in paquets:
    try:
        lignes.append(f"{p}=={md.version(p)}")
    except md.PackageNotFoundError:
        lignes.append(p)          # non installé ici : version libre
        print(f"(info) {p} n'est pas installé dans cet environnement : version libre")
open("requirements.txt", "w", encoding="utf-8").write("\n".join(lignes) + "\n")
print("requirements.txt écrit :")
print("\n".join(lignes))
