"""Two-stage, training-only hyperparameter search for the churn pipeline."""

from pathlib import Path

import pandas as pd
from scipy.stats import loguniform
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, recall_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from baseline import RANDOM_STATE, TEST_SIZE

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"


def prepare_split():
    data = pd.read_csv(DATA_PATH, na_values=["", " "])
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    data = data.drop(columns=["customerID"])
    X = data.drop(columns=["Churn"])
    y = data["Churn"].map({"No": 0, "Yes": 1})
    if y.isna().any():
        raise ValueError("Churn contains values other than Yes/No or missing values.")
    return train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )


def build_pipeline(X_train):
    numeric = X_train.select_dtypes(include="number").columns.tolist()
    categorical = X_train.select_dtypes(exclude="number").columns.tolist()
    prep = ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), numeric),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical),
    ])
    return Pipeline([
        ("preprocessing", prep),
        ("classifier", LogisticRegression(random_state=RANDOM_STATE)),
    ])


def report_candidates(search, title, count=8):
    results = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
    display = results.head(count)
    print(f"\n{title}: primeros {len(display)} candidatos por recall CV")
    for _, row in display.iterrows():
        print(
            f"mean={row['mean_test_score']:.4f}, "
            f"std={row['std_test_score']:.4f}, "
            f"params={row['params']}"
        )


def main():
    X_train, _, y_train, _ = prepare_split()
    pipeline = build_pipeline(X_train)
    scorer = make_scorer(recall_score, pos_label=1)

    randomized = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions={
            "classifier__C": loguniform(1e-3, 1e3),
            "classifier__l1_ratio": [0.0, 1.0],
            "classifier__solver": ["liblinear"],
            "classifier__class_weight": [None, "balanced"],
        },
        n_iter=30,
        scoring=scorer,
        cv=5,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        refit=True,
        return_train_score=False,
    )
    randomized.fit(X_train, y_train)
    report_candidates(randomized, "RandomizedSearchCV")

    # Focus the grid around the best random-search region: test the winning C
    # and its adjacent decade, then cross with both penalties and class weights.
    best = randomized.best_params_
    best_c = float(best["classifier__C"])
    candidate_c = sorted({max(best_c / 10, 1e-4), best_c, min(best_c * 10, 1e4)})
    grid = {
        "classifier__C": candidate_c,
        "classifier__l1_ratio": [best["classifier__l1_ratio"], 1.0 - best["classifier__l1_ratio"]],
        "classifier__solver": ["liblinear"],
        "classifier__class_weight": [best["classifier__class_weight"], None if best["classifier__class_weight"] == "balanced" else "balanced"],
    }
    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=grid,
        scoring=scorer,
        cv=5,
        n_jobs=-1,
        refit=True,
        return_train_score=False,
    )
    grid_search.fit(X_train, y_train)
    report_candidates(grid_search, "GridSearchCV")

    print("\nMejor aleatorio:", randomized.best_params_)
    print(f"Recall CV aleatorio: {randomized.best_score_:.4f}")
    print("Mejor grid:", grid_search.best_params_)
    print(f"Recall CV grid: {grid_search.best_score_:.4f}")
    print("Grid best_estimator_ ya fue refit sobre todo el conjunto de entrenamiento.")
    print("El test se reservó y no se ha evaluado en esta fase.")


if __name__ == "__main__":
    main()
