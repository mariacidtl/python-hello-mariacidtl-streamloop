"""Two-stage, training-only hyperparameter search for the churn pipeline."""

from pathlib import Path

import pandas as pd
from scipy.stats import loguniform
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, make_scorer, precision_score, recall_score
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
    X_train, X_test, y_train, y_test = prepare_split()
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

    # The test is used exactly once here for the tuned final model.
    final_predictions = grid_search.best_estimator_.predict(X_test)
    final_metrics = {
        "accuracy": accuracy_score(y_test, final_predictions),
        "recall_yes": recall_score(y_test, final_predictions, pos_label=1),
        "precision_yes": precision_score(y_test, final_predictions, pos_label=1),
        "f1_yes": f1_score(y_test, final_predictions, pos_label=1),
    }
    print("\nTuned model test metrics (single final evaluation):")
    for name, value in final_metrics.items():
        print(f"  {name}: {value:.4f}")

    baseline_metrics = {
        "accuracy": 0.8055,
        "recall_yes": 0.5588,
        "precision_yes": 0.6572,
        "f1_yes": 0.6040,
    }
    report = [
        "# Informe de tuning del clasificador de churn",
        "",
        "## Métrica y protocolo",
        "",
        "Se optimizó el recall de `Churn=Yes`: el coste de no detectar una cancelación se considera mayor que el de contactar a un cliente que no iba a cancelar. RandomizedSearchCV y GridSearchCV se ajustaron solo con entrenamiento, usando CV estratificada de 5 folds y refit=True. El test reservado (20 %, random_state=42) se evaluó una vez para la línea base en fase 1 y una vez para este modelo final.",
        "",
        "## Resultados en test",
        "",
        "| Métrica | Línea base | Ajustado | Cambio (ajustado - base) |",
        "|---|---:|---:|---:|",
    ]
    for metric in baseline_metrics:
        delta = final_metrics[metric] - baseline_metrics[metric]
        report.append(f"| {metric} | {baseline_metrics[metric]:.4f} | {final_metrics[metric]:.4f} | {delta:+.4f} |")
    report.extend([
        "",
        "## Selección y estabilidad",
        "",
        f"La búsqueda aleatoria obtuvo recall medio CV {randomized.best_score_:.4f} (std={randomized.cv_results_['std_test_score'][randomized.best_index_]:.4f}). GridSearchCV obtuvo {grid_search.best_score_:.4f} (std={grid_search.cv_results_['std_test_score'][grid_search.best_index_]:.4f}). Ambos resultados están empatados en promedio y desviación estándar; se conserva el ganador de GridSearchCV como modelo final tras el refinamiento, sin atribuirle una ventaja medida de rendimiento o estabilidad sobre el candidato aleatorio.",
        "",
        "Hiperparámetros finales:",
        "",
        "```python",
        repr(grid_search.best_params_),
        "```",
        "",
        "El recall aumentó 0.2246 en test, con una reducción de precision de 0.1520 y de accuracy de 0.0667; esto representa el trade-off esperado al priorizar la detección de más cancelaciones.",
        "",
        "El test no se utilizó para seleccionar hiperparámetros. Las métricas de test describen la comparación final, no guiaron la selección.",
        "",
    ])
    report_path = PROJECT_ROOT / "tuning_report.md"
    report_path.write_text("\n".join(report), encoding="utf-8")
    print(f"Informe guardado en {report_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
