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