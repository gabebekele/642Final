
import json
import pickle
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "demonstrations"
MODEL_DIR = PROJECT_ROOT / "models"

FEATURES = ["left_sensor", "center_sensor", "right_sensor"]
LABELS = ["left", "straight", "right"]

# Runs reserved for testing
HOLDOUT = {
    ("oval", "clockwise", "top_straight"),
    ("oval", "counterclockwise", "curve_2"),
    ("s_curve", "clockwise", "curve_1"),
    ("s_curve", "counterclockwise", "bottom_straight"),
}


def make_model():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPClassifier(
            hidden_layer_sizes=(32, 16),
            activation="relu",
            solver="adam",
            batch_size=256,
            max_iter=100,
            n_iter_no_change=10,
            random_state=42,
        )),
    ])


def main():
    files = sorted(DATA_DIR.glob("*.csv"))
    if len(files) != 16:
        raise ValueError(f"Expected 16 training CSVs, found {len(files)}")

    runs = []

    for file in files:
        df = pd.read_csv(file)
        key = tuple(df.iloc[0][["track", "direction", "start_position"]])

        if not df["track"].isin(["oval", "s_curve"]).all():
            raise ValueError(f"Unexpected track in {file.name}")

        if not df["action"].isin(LABELS).all():
            raise ValueError(f"Unexpected action in {file.name}")

        runs.append((file.name, key, df))

    if len({key for _, key, _ in runs}) != 16:
        raise ValueError("Duplicate training run configuration")

    # Separate training and held-out demonstrations
    train_runs = [df for _, key, df in runs if key not in HOLDOUT]
    test_runs = [(name, df) for name, key, df in runs if key in HOLDOUT]

    if len(test_runs) != 4:
        raise ValueError("Expected four held-out runs")

    # Sample every third training observation
    train = pd.concat(
        [df.iloc[::3] for df in train_runs],
        ignore_index=True
    )

    test = pd.concat(
        [df for _, df in test_runs],
        ignore_index=True
    )

    # Evaluate on the held-out runs
    model = make_model()
    model.fit(train[FEATURES].to_numpy(), train["action"].to_numpy())

    predictions = model.predict(test[FEATURES].to_numpy())

    accuracy = accuracy_score(test["action"], predictions)
    macro_f1 = f1_score(
        test["action"], predictions, labels=LABELS, average="macro"
    )
    matrix = confusion_matrix(
        test["action"], predictions, labels=LABELS
    )

    print(f"Training runs: {len(train_runs)}, held-out runs: {len(test_runs)}")
    print(f"Accuracy: {accuracy:.4%}, macro F1: {macro_f1:.4f}")
    print("Confusion matrix (left, straight, right):\n", matrix)

    # Train the deployed model using all 16 demonstrations
    full_data = pd.concat(
        [df.iloc[::3] for _, _, df in runs],
        ignore_index=True
    )

    model = make_model()
    model.fit(full_data[FEATURES].to_numpy(), full_data["action"].to_numpy())

    MODEL_DIR.mkdir(exist_ok=True)

    with (MODEL_DIR / "mlp_pipeline.pkl").open("wb") as f:
        pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)

    metrics = {
        "total_runs": len(runs),
        "total_samples": sum(len(df) for _, _, df in runs),
        "training_samples": len(full_data),
        "holdout_runs": [name for name, _ in test_runs],
        "holdout_samples": len(test),
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "labels": LABELS,
        "confusion_matrix": matrix.tolist(),
        "features": FEATURES,
        "model": "StandardScaler + MLPClassifier(hidden_layer_sizes=(32,16))",
    }

    (MODEL_DIR / "training_metrics.json").write_text(
        json.dumps(metrics, indent=2)
    )

    print("Saved model in models/")


if __name__ == "__main__":
    main()
