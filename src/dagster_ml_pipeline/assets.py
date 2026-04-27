import os

import pandas as pd
from dagster import AssetExecutionContext, MetadataValue, Output, asset
from joblib import dump
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


MODEL_PATH = "iris_model.pkl"
LEGACY_TEMP_FILES = ["iris_raw.pkl", "iris_transformed.pkl", "iris_eval.pkl"]


@asset
def load_data(context: AssetExecutionContext):
    iris = load_iris()
    feature_columns = list(iris.feature_names)
    target_names = iris.target_names.tolist()

    df = pd.DataFrame(iris.data, columns=feature_columns)
    df["target"] = iris.target
    df["target_name"] = [target_names[i] for i in iris.target]

    context.log.info(f"Extracted {len(df)} rows dari dataset Iris.")

    yield Output(
        value={
            "dataframe": df,
            "feature_columns": feature_columns,
            "target_names": target_names,
        },
        metadata={
            "num_rows": MetadataValue.int(len(df)),
            "num_features": MetadataValue.int(len(feature_columns)),
            "classes": MetadataValue.text(", ".join(target_names)),
        },
    )


@asset
def transform(context: AssetExecutionContext, load_data):
    df = load_data["dataframe"]
    feature_columns = load_data["feature_columns"]
    target_names = load_data["target_names"]

    X = df[feature_columns]
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    context.log.info(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

    yield Output(
        value={
            "X_train": X_train_scaled,
            "X_test": X_test_scaled,
            "y_train": y_train.reset_index(drop=True),
            "y_test": y_test.reset_index(drop=True),
            "target_names": target_names,
        },
        metadata={
            "train_size": MetadataValue.int(len(X_train)),
            "test_size": MetadataValue.int(len(X_test)),
        },
    )


@asset
def train(context: AssetExecutionContext, transform):
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(transform["X_train"], transform["y_train"])

    dump(
        {
            "model": model,
            "target_names": transform["target_names"],
        },
        MODEL_PATH,
    )

    context.log.info(f"Model selesai dilatih dan disimpan ke {MODEL_PATH}.")

    yield Output(
        value={
            "model": model,
            "model_path": MODEL_PATH,
            "model_type": "RandomForestClassifier",
            "train_rows": len(transform["y_train"]),
            "X_test": transform["X_test"],
            "y_test": transform["y_test"],
            "target_names": transform["target_names"],
        },
        metadata={
            "model_type": MetadataValue.text("RandomForestClassifier"),
            "n_estimators": MetadataValue.int(100),
            "model_saved": MetadataValue.text(MODEL_PATH),
        },
    )


@asset
def evaluate(context: AssetExecutionContext, train):
    y_pred = train["model"].predict(train["X_test"])
    accuracy = accuracy_score(train["y_test"], y_pred)
    report = classification_report(
        train["y_test"],
        y_pred,
        target_names=train["target_names"],
        output_dict=True,
    )

    f1_scores = {
        cls: round(report[cls]["f1-score"], 4)
        for cls in train["target_names"]
        if cls in report
    }

    context.log.info(f"Accuracy: {accuracy:.4f}")

    yield Output(
        value={
            "accuracy": accuracy,
            "report": report,
            "model_path": train["model_path"],
        },
        metadata={
            "accuracy": MetadataValue.float(round(accuracy, 4)),
            **{
                f"f1_{cls}": MetadataValue.float(score)
                for cls, score in f1_scores.items()
            },
        },
    )


@asset
def cleanup(context: AssetExecutionContext, evaluate):
    removed = []

    for path in LEGACY_TEMP_FILES:
        if os.path.exists(path):
            os.remove(path)
            removed.append(path)

    context.log.info(f"File lama yang dibersihkan: {removed}")
    context.log.info(f"Model final tersimpan di: {evaluate['model_path']}")
    context.log.info(f"Final accuracy: {evaluate['accuracy']:.4f}")

    yield Output(
        value={
            "removed_files": removed,
            "model_path": evaluate["model_path"],
            "final_accuracy": evaluate["accuracy"],
        },
        metadata={
            "removed_files": MetadataValue.text(str(removed)),
            "model_saved": MetadataValue.text(evaluate["model_path"]),
            "final_accuracy": MetadataValue.float(round(evaluate["accuracy"], 4)),
        },
    )
