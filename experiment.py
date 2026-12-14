"""Run the Project 3 red wine regression benchmark from any directory."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
SEED = 31


# 1. Data preprocessing
def prepare():
    raw = pd.read_csv(ROOT / "data/winequality-red.csv", sep=";")
    wine = raw.drop_duplicates()
    labels = wine["quality"]
    features = wine.drop(columns="quality").copy()
    assert not features.isna().any().any()
    assert not features.duplicated().any()

    total_sulfur = features["total sulfur dioxide"]
    free_sulfur = features["free sulfur dioxide"]
    features["bound sulfur dioxide"] = total_sulfur - free_sulfur
    features["free sulfur fraction"] = free_sulfur / total_sulfur
    assert np.isfinite(features).all().all()
    return train_test_split(
        features, labels, test_size=0.2, stratify=labels, random_state=SEED
    )


# 2. Baseline evaluation
def baselines():
    return [
        ("Linear regression", LinearRegression(), {}),
        (
            "Random forest",
            RandomForestRegressor(
                n_estimators=150, random_state=SEED, n_jobs=1
            ),
            {"max_depth": [6, None], "min_samples_leaf": [1, 3, 5]},
        ),
        (
            "RBF SVR",
            make_pipeline(StandardScaler(), SVR()),
            {"svr__C": [0.5, 2, 8], "svr__epsilon": [0.1, 0.3]},
        ),
    ]


# 3. Novel technique application
def benchmark():
    train_features, test_features, train_scores, test_scores = prepare()
    folds = list(
        StratifiedKFold(5, shuffle=True, random_state=SEED).split(
            train_features, train_scores
        )
    )
    candidates = baselines() + [
        (
            "XGBoost",
            XGBRegressor(
                objective="reg:squarederror",
                tree_method="hist",
                n_jobs=1,
                random_state=SEED,
            ),
            {
                "max_depth": [2, 4],
                "learning_rate": [0.03, 0.1],
                "n_estimators": [100, 250],
            },
        )
    ]
    OUT.mkdir(exist_ok=True)
    rows = []
    fitted = []
    for name, model, param_grid in candidates:
        search = GridSearchCV(
            model,
            param_grid,
            scoring="neg_root_mean_squared_error",
            cv=folds,
            refit=False,
            error_score="raise",
        )
        search.fit(train_features, train_scores)
        model.set_params(**search.best_params_)
        start = perf_counter()
        model.fit(train_features, train_scores)
        fit_time = perf_counter() - start
        fitted.append(
            (name, model, fit_time, -search.best_score_, search.best_params_)
        )
    predictions = pd.DataFrame({"actual": test_scores}).rename_axis(
        "source_row"
    )
    for name, model, fit_time, cv_rmse, params in fitted:
        start = perf_counter()
        predicted = model.predict(test_features)
        latency = perf_counter() - start
        predictions[name] = predicted
        rows.append(
            [
                name,
                cv_rmse,
                root_mean_squared_error(test_scores, predicted),
                mean_absolute_error(test_scores, predicted),
                fit_time,
                latency,
                json.dumps(params),
            ]
        )
    scores = pd.DataFrame(
        rows,
        columns=[
            "model",
            "cv_rmse",
            "rmse",
            "mae",
            "fit_s",
            "predict_s",
            "parameters",
        ],
    )
    scores.to_csv(OUT / "benchmark.csv", index=False)
    print(scores.to_string(index=False))
    inspect_errors(predictions)


# 4. Error or failure-mode inspection
def inspect_errors(predictions):
    errors = predictions["XGBoost"] - predictions.actual
    detail = predictions.assign(error=errors, abs_error=errors.abs())
    largest_errors = detail.nlargest(5, "abs_error")
    print("\nFive largest XGBoost errors (index is the original row ID)")
    print(largest_errors.to_string())
    detail.groupby("actual").agg(
        count=("error", "size"),
        bias=("error", "mean"),
        mae=("abs_error", "mean"),
    ).to_csv(OUT / "errors_by_score.csv")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        benchmark()
