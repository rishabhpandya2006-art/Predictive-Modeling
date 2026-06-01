from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


ROOT = Path(__file__).resolve().parents[1]
CLEAN_DATA = ROOT / "data" / "processed" / "sales_cleaned.csv"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODEL_REPORTS_DIR = REPORTS_DIR / "model"


def build_outcome(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    high_value_threshold = df["net_revenue"].median()
    df["high_value_order"] = (df["net_revenue"] >= high_value_threshold).astype(int)
    return df


def make_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_preprocessor(numeric_features: list[str], categorical_features: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_features),
            ("categorical", make_encoder(), categorical_features),
        ]
    )


def get_models(numeric_features: list[str], categorical_features: list[str]) -> dict[str, Pipeline]:
    return {
        "Logistic Regression": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(numeric_features, categorical_features)),
                ("model", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        ),
        "Decision Tree": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(numeric_features, categorical_features)),
                ("model", DecisionTreeClassifier(max_depth=4, random_state=42)),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(numeric_features, categorical_features)),
                ("model", RandomForestClassifier(n_estimators=200, random_state=42)),
            ]
        ),
    }


def evaluate_model(name: str, model: Pipeline, x_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float | str]:
    predictions = model.predict(x_test)
    probabilities = model.predict_proba(x_test)[:, 1]

    return {
        "model": name,
        "accuracy": round(accuracy_score(y_test, predictions), 4),
        "precision": round(precision_score(y_test, predictions, zero_division=0), 4),
        "recall": round(recall_score(y_test, predictions, zero_division=0), 4),
        "f1_score": round(f1_score(y_test, predictions, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_test, probabilities), 4),
    }


def save_confusion_matrix(name: str, model: Pipeline, x_test: pd.DataFrame, y_test: pd.Series) -> None:
    predictions = model.predict(x_test)
    matrix = confusion_matrix(y_test, predictions)

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Standard Order", "High-Value Order"],
    )
    display.plot(cmap="Blues", values_format="d")
    plt.title(f"{name} Confusion Matrix")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"{name.lower().replace(' ', '_')}_confusion_matrix.png", dpi=160)
    plt.close()


def save_roc_curves(models: dict[str, Pipeline], x_test: pd.DataFrame, y_test: pd.Series) -> None:
    plt.figure(figsize=(8, 6))
    ax = plt.gca()

    for name, model in models.items():
        RocCurveDisplay.from_estimator(model, x_test, y_test, name=name, ax=ax)

    plt.title("ROC Curve Comparison")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "model_roc_curves.png", dpi=160)
    plt.close()


def save_feature_importance(best_model_name: str, best_model: Pipeline) -> None:
    if "Forest" not in best_model_name and "Tree" not in best_model_name:
        return

    preprocessor = best_model.named_steps["preprocessor"]
    model = best_model.named_steps["model"]
    feature_names = preprocessor.get_feature_names_out()

    importance = (
        pd.DataFrame({"feature": feature_names, "importance": model.feature_importances_})
        .sort_values("importance", ascending=False)
        .head(10)
    )

    plt.figure(figsize=(9, 5))
    sns.barplot(data=importance, x="importance", y="feature", hue="feature", palette="viridis", legend=False)
    plt.title(f"Top Feature Importance: {best_model_name}")
    plt.xlabel("Importance")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "feature_importance.png", dpi=160)
    plt.close()


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CLEAN_DATA)
    df = build_outcome(df)

    numeric_features = ["quantity", "unit_price", "discount"]
    categorical_features = ["region", "product_category", "payment_method", "month"]
    target = "high_value_order"

    x = df[numeric_features + categorical_features]
    y = df[target]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.3,
        random_state=42,
        stratify=y,
    )

    models = get_models(numeric_features, categorical_features)

    metrics = []
    reports = {}
    prediction_output = x_test.copy()
    prediction_output["actual_high_value_order"] = y_test.values

    for name, model in models.items():
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)
        probabilities = model.predict_proba(x_test)[:, 1]

        metrics.append(evaluate_model(name, model, x_test, y_test))
        reports[name] = classification_report(
            y_test,
            predictions,
            target_names=["Standard Order", "High-Value Order"],
            zero_division=0,
        )
        prediction_output[f"{name}_prediction"] = predictions
        prediction_output[f"{name}_high_value_probability"] = probabilities.round(4)
        save_confusion_matrix(name, model, x_test, y_test)

    metrics_df = pd.DataFrame(metrics).sort_values("roc_auc", ascending=False)
    best_model_name = metrics_df.iloc[0]["model"]
    best_model = models[best_model_name]

    save_roc_curves(models, x_test, y_test)
    save_feature_importance(best_model_name, best_model)

    metrics_df.to_csv(MODEL_REPORTS_DIR / "model_metrics.csv", index=False)
    prediction_output.to_csv(MODEL_REPORTS_DIR / "model_predictions.csv", index=False)

    with open(MODEL_REPORTS_DIR / "classification_reports.txt", "w", encoding="utf-8") as file:
        for name, report in reports.items():
            file.write(f"{name}\n")
            file.write("=" * len(name))
            file.write("\n")
            file.write(report)
            file.write("\n\n")

    print("Model training complete.")
    print(metrics_df.to_string(index=False))
    print(f"\nBest model by ROC AUC: {best_model_name}")
    print(f"Model reports saved to: {MODEL_REPORTS_DIR}")
    print(f"Performance charts saved to: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
