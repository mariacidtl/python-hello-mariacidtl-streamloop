"""Baseline churn classifier: stratified split, preprocessing pipeline, and test metrics."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"
TEST_SIZE = 0.2
RANDOM_STATE = 42


def main() -> None:
    # Load and minimally normalize empty fields. TotalCharges contains blank
    # strings, which are converted to NaN and handled inside the pipeline.
    data = pd.read_csv(DATA_PATH, na_values=["", " "])
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    data = data.drop(columns=["customerID"])

    X = data.drop(columns=["Churn"])
    y = data["Churn"].map({"No": 0, "Yes": 1})
    if y.isna().any():
        raise ValueError("Churn contains values other than Yes/No or missing values.")

    # The holdout is created before fitting any preprocessing or model step.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    numeric_features = X.select_dtypes(include="number").columns.tolist()
    categorical_features = X.select_dtypes(exclude="number").columns.tolist()

    numeric_preprocessing = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_preprocessing = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessing = ColumnTransformer(
        transformers=[
            ("numeric", numeric_preprocessing, numeric_features),
            ("categorical", categorical_preprocessing, categorical_features),
        ]
    )

    # LogisticRegression is a strong, interpretable baseline for mixed
    # tabular churn data. The classifier itself uses sklearn defaults.
    baseline = Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            ("classifier", LogisticRegression()),
        ]
    )
    baseline.fit(X_train, y_train)

    # The test set is evaluated once for the baseline. These same metrics
    # should be used for the final tuned model in the later project phase.
    predictions = baseline.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "recall_yes": recall_score(y_test, predictions, pos_label=1),
        "precision_yes": precision_score(y_test, predictions, pos_label=1),
        "f1_yes": f1_score(y_test, predictions, pos_label=1),
    }

    print(f"Dataset: {DATA_PATH.relative_to(PROJECT_ROOT)} ({len(data)} rows)")
    print(f"Train/test sizes: {len(X_train)}/{len(X_test)}")
    print(f"Training prevalence (Churn=Yes): {y_train.mean():.4f}")
    print("Baseline test metrics:")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")


if __name__ == "__main__":
    main()
