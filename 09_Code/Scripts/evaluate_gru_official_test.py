import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rul_project.config import SUBSETS, TABLES_DIR, ensure_project_dirs
from rul_project.data import feature_columns, load_official_rul, load_test_subset, load_train_subset
from rul_project.features import make_last_sequences, make_sequences
from rul_project.metrics import regression_report
from train_gru_baseline import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate GRU on the official CMAPSS test set.")
    parser.add_argument("--subset", choices=SUBSETS, default="FD001")
    parser.add_argument("--sequence-length", type=int, default=80)
    parser.add_argument("--gru-units", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tf.keras.utils.set_random_seed(42)
    ensure_project_dirs()

    train_df = load_train_subset(args.subset)
    test_df = load_test_subset(args.subset)
    official_rul = load_official_rul(args.subset)
    features = feature_columns(train_df)

    scaler = StandardScaler()
    train_scaled = train_df.copy()
    test_scaled = test_df.copy()
    train_scaled[features] = scaler.fit_transform(train_df[features])
    test_scaled[features] = scaler.transform(test_df[features])

    x_train, y_train = make_sequences(train_scaled, features, args.sequence_length)
    x_test, test_units = make_last_sequences(test_scaled, features, args.sequence_length)
    y_test = (
        pd.DataFrame({"unit": test_units})
        .merge(official_rul, on="unit", how="inner")
        .sort_values("unit")["rul"]
        .to_numpy(dtype="float32")
    )

    model = build_model(args.sequence_length, len(features), gru_units=args.gru_units)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="loss",
            patience=6,
            restore_best_weights=True,
        )
    ]
    model.fit(
        x_train,
        y_train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=2,
    )

    predictions = model.predict(x_test, verbose=0).reshape(-1)
    report = regression_report(y_test, predictions)
    report.update(
        {
            "subset": args.subset,
            "model": "gru_official_test",
            "sequence_length": args.sequence_length,
            "gru_units": args.gru_units,
            "n_test_units": int(len(y_test)),
        }
    )

    model_dir = Path("04_Model_Development") / "GRU"
    model_dir.mkdir(parents=True, exist_ok=True)
    model.save(model_dir / f"gru_official_test_{args.subset}.keras")

    output_path = TABLES_DIR / f"gru_official_test_{args.subset}.json"
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

