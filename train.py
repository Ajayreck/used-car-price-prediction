"""Compare regression models, pick the best one and save it.

Run:  python train.py
"""
import json

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data_prep import CATEGORICAL, NUMERIC, ROOT, TARGET, clean, load_raw

SEED = 42
MODEL_FILE = ROOT / "models" / "model.joblib"
METRICS_FILE = ROOT / "reports" / "metrics.json"
CV = KFold(n_splits=5, shuffle=True, random_state=SEED)


def build(estimator, features):
    """Preprocessing + model in one object, so the app reuses the same steps."""
    numeric = [c for c in features if c in NUMERIC]
    categorical = [c for c in features if c in CATEGORICAL]
    prep = ColumnTransformer([
        ("num", Pipeline([("fill", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), numeric),
        # brands with fewer than 20 cars are grouped together
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist",
                              min_frequency=20, sparse_output=False), categorical),
    ])
    # Prices are very skewed, so the model learns log(price).
    return TransformedTargetRegressor(
        regressor=Pipeline([("prep", prep), ("model", estimator)]),
        func=np.log1p, inverse_func=np.expm1)


def candidates():
    """name -> (estimator, small grid of settings to try)"""
    p = "regressor__model__"
    return {
        "Linear Regression": (LinearRegression(), {}),
        "Random Forest": (
            RandomForestRegressor(n_estimators=200, random_state=SEED),
            {p + "min_samples_leaf": [1, 3], p + "max_features": [0.4, 1.0]}),
        "Gradient Boosting": (
            GradientBoostingRegressor(n_estimators=400, subsample=0.8,
                                      random_state=SEED),
            {p + "max_depth": [3, 5], p + "learning_rate": [0.05, 0.1]}),
    }


def scores(actual, predicted):
    return {
        "r2": float(r2_score(actual, predicted)),
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(root_mean_squared_error(actual, predicted)),
        "mape": float(mean_absolute_percentage_error(actual, predicted)),
    }


def select_features(X, y):
    """Shuffle one column at a time and see how much worse the error gets.

    Uses a validation part of the training data; the test data is not touched.
    """
    features = NUMERIC + CATEGORICAL
    X_fit, X_val, y_fit, y_val = train_test_split(
        X, y, test_size=0.25, random_state=SEED)
    model = build(RandomForestRegressor(n_estimators=200, min_samples_leaf=2,
                                        random_state=SEED, n_jobs=-1), features)
    model.fit(X_fit[features], y_fit)
    result = permutation_importance(
        model, X_val[features], y_val, scoring="neg_mean_absolute_error",
        n_repeats=10, random_state=SEED)
    table = pd.Series(result.importances_mean, index=features)
    table = table.sort_values(ascending=False)
    # keep a column only if shuffling it raises the error by at least 1%
    base_error = mean_absolute_error(y_val, model.predict(X_val[features]))
    kept = [f for f in features if table[f] >= 0.01 * base_error]
    return kept, table


def train():
    df = clean(load_raw())
    X, y = df.drop(columns=TARGET), df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED)

    features, importance = select_features(X_train, y_train)
    print("Error increase (Rs) when a column is shuffled:")
    print(importance.round(0).to_string())
    print("Selected features:", features, "\n")

    baseline = DummyRegressor(strategy="median").fit(X_train, y_train)
    results = {"Baseline (median price)": {
        "cv_mae": None, **scores(y_test, baseline.predict(X_test))}}

    fitted = {}
    for name, (estimator, grid) in candidates().items():
        search = GridSearchCV(build(estimator, features), grid, cv=CV,
                              scoring="neg_mean_absolute_error", n_jobs=-1)
        search.fit(X_train[features], y_train)
        fitted[name] = search.best_estimator_
        results[name] = {
            "cv_mae": float(-search.best_score_),
            **scores(y_test, search.predict(X_test[features])),
            "best_settings": {k.split("__")[-1]: v
                              for k, v in search.best_params_.items()},
        }

    # The winner is chosen by cross-validation on the training data,
    # not by looking at the test score.
    best = min(fitted, key=lambda n: results[n]["cv_mae"])
    model = fitted[best]

    # How far off are predictions on cars the model has not seen?
    # Used by the app to show a price range that covers about 80% of cars.
    unseen = cross_val_predict(model, X_train[features], y_train, cv=CV, n_jobs=-1)
    low, high = np.quantile(y_train / unseen, [0.1, 0.9])
    test_pred = model.predict(X_test[features])
    coverage = np.mean((y_test >= test_pred * low) & (y_test <= test_pred * high))

    metrics = {
        "raw_rows": len(load_raw()), "clean_rows": len(df),
        "train_rows": len(X_train), "test_rows": len(X_test),
        "features": features, "best_model": best, "results": results,
        "range_low": float(low), "range_high": float(high),
        "range_coverage_on_test": float(coverage),
    }
    METRICS_FILE.parent.mkdir(exist_ok=True)
    METRICS_FILE.write_text(json.dumps(metrics, indent=2))
    MODEL_FILE.parent.mkdir(exist_ok=True)
    bundle = {"model": model, "metrics": metrics,
              "sklearn_version": sklearn.__version__}
    joblib.dump(bundle, MODEL_FILE, compress=3)

    test_table = X_test.assign(actual=y_test, predicted=test_pred)
    return bundle, test_table, importance


if __name__ == "__main__":
    bundle, test_table, importance = train()
    m = bundle["metrics"]
    table = pd.DataFrame(m["results"]).T[["cv_mae", "r2", "mae", "rmse", "mape"]]
    print(table.astype(float).round(3).to_string())
    print(f"\nBest model: {m['best_model']}  (saved to {MODEL_FILE.name})")

    from charts import model_charts
    model_charts(m, test_table, importance)
