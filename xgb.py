# J9, exercice 1 : XGBoost par défaut, sur les variables mergées (lag1, mean3, site, catégorie)
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

from features import DIMENSIONS, construire

VARIABLES = ["lag1", "mean3"]                      # les variables de la branche mergée feat-mean3

data = construire()
X, y = data[VARIABLES + DIMENSIONS], data["dechetterie_kg"]
test = data["semaine"] == data["semaine"].max()    # semaine 8, comme toujours


def creer_xgboost(**reglages):
    preparation = ColumnTransformer(
        [("nombres", "passthrough", VARIABLES),                                  # les arbres n'ont pas besoin d'échelle
         ("dimensions", OneHotEncoder(handle_unknown="ignore", sparse_output=False), DIMENSIONS)],
        verbose_feature_names_out=False)
    return Pipeline([("preparation", preparation), ("modele", XGBRegressor(random_state=0, **reglages))])


xgb = creer_xgboost().fit(X[~test], y[~test])
print(f"XGBoost par défaut : MAE train {mean_absolute_error(y[~test], xgb.predict(X[~test])):.0f} kg · "
      f"MAE test {mean_absolute_error(y[test], xgb.predict(X[test])):.0f} kg (champion v0.1 : 9 kg)")

# --- Exercice 2 : trois réglages raisonnés, chacun tracé dans MLflow ---
import subprocess

import mlflow
from sklearn.metrics import max_error



commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
REGLAGES = {
    "xgb profond/rapide": dict(max_depth=6, learning_rate=0.3, n_estimators=100),
    "xgb moyen": dict(max_depth=3, learning_rate=0.1, n_estimators=200),
    "xgb simple/lent": dict(max_depth=2, learning_rate=0.05, n_estimators=400),
}
mlflow.set_experiment("J8 - benchmark")             # la même expérience : tout se compare au même endroit
for nom, reglage in REGLAGES.items():
    with mlflow.start_run(run_name=nom):
        modele = creer_xgboost(**reglage).fit(X[~test], y[~test])
        mae_train = mean_absolute_error(y[~test], modele.predict(X[~test]))
        mae_test = mean_absolute_error(y[test], modele.predict(X[test]))
        mlflow.log_params({**reglage, "variables": ", ".join(VARIABLES), "git_commit": commit})
        mlflow.log_metrics({"mae_train": mae_train, "mae": mae_test,
                            "pire_erreur": max_error(y[test], modele.predict(X[test]))})
        print(f"{nom:20s} MAE train {mae_train:4.0f} kg · MAE test {mae_test:3.0f} kg")




# --- Exercice 3 : expliquer le XGBoost retenu avec SHAP ---
import os

import matplotlib.pyplot as plt
import pandas as pd
import shap

retenu = creer_xgboost(**REGLAGES["xgb simple/lent"]).fit(X[~test], y[~test])
X_test_prep = pd.DataFrame(retenu[:-1].transform(X[test]),                     # les colonnes vues par le modèle
                           columns=retenu[:-1].get_feature_names_out(), index=X[test].index)

explications = shap.TreeExplainer(retenu[-1])(X_test_prep)

os.makedirs("figures", exist_ok=True)
shap.plots.bar(explications, show=False)                                      # lecture globale
plt.savefig("figures/shap_global.png", bbox_inches="tight")
plt.close()

importance = pd.Series(abs(explications.values).mean(axis=0), index=X_test_prep.columns)
print((importance / importance.sum() * 100).round(0).sort_values(ascending=False).head(3))

ligne = data[test & (data["site"] == "Montreuil") & (data["categorie"] == "Textile")].index[0]
k = list(X_test_prep.index).index(ligne)
print(k)                                      # lecture locale : une prédiction
print(f"Montreuil × Textile, semaine 8 : prédit {retenu.predict(X.loc[[ligne]])[0]:.0f} kg (réel {y[ligne]:.0f})")
print(f"  point de départ (moyenne apprise) : {explications.base_values[k]:.0f} kg")
for variable, contribution in pd.Series(explications.values[k], index=X_test_prep.columns).sort_values(key=abs, ascending=False).head(2).items():
    print(f"  {variable} = {X_test_prep.loc[ligne, variable]:.0f} -> {contribution:+.0f} kg")


# Montreuil × Textile, semaine 8 : prédit 653 kg (réel 635)
# point de départ (moyenne apprise) : 127 kg
# lag1 : s7 = 575 -> s8 = +507 kg (507 due a l'aprentissage d'arbre)
# shap ajoute toute les contributions a la  prédiction finale
#   653 kg : la prédiction pour Montreuil × Textile, soit 127 + 507 + 15 + 4. 
# mean3 = 600 -> +15 kg
# 
# moyenne mean3 600 + 15 kg
# mean3  proche du reel : 615 pour  635 reel