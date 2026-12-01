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