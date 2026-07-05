import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rul_project.config import PROCESSED_DATA_DIR, SUBSETS, TABLES_DIR, ensure_project_dirs
from rul_project.data import feature_columns
from rul_project.features import make_sequences
from rul_project.metrics import regression_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a GRU baseline on processed CMAPSS data.")
    parser.add_argument("--subset", choices=SUBSETS, default="FD001")
    parser.add_argument("--sequence-length", type=int, default=50)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


def build_model(sequence_length: int, n_features: int, gru_units: int = 64, dropout: float = 0.2) -> tf.keras.Model:
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(sequence_length, n_features)),
            tf.keras.layers.GRU(gru_units, dropout=dropout),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(1),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="mse",
        metrics=[tf.keras.metrics.MeanAbsoluteError(name="mae")],
    )
    return model


def main() -> None:
    args = parse_args()
    tf.keras.utils.set_random_seed(42)
    ensure_project_dirs()
    subset_dir = PROCESSED_DATA_DIR / args.subset
    train_path = subset_dir / "train_tabular.csv"
    val_path = subset_dir / "validation_tabular.csv"

    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(f"Run preprocess_cmapss.py --subset {args.subset} first.")

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    features = feature_columns(train_df)

    x_train, y_train = make_sequences(train_df, features, args.sequence_length)
    x_val, y_val = make_sequences(val_df, features, args.sequence_length)

    if len(x_train) == 0 or len(x_val) == 0:
        raise ValueError("No sequences were created. Try a shorter --sequence-length.")

    model = build_model(args.sequence_length, len(features))
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=8,
            restore_best_weights=True,
        )
    ]
    model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=2,
    )

    predictions = model.predict(x_val, verbose=0).reshape(-1)
    report = regression_report(y_val, predictions)
    report.update(
        {
            "subset": args.subset,
            "model": "gru_baseline",
            "sequence_length": args.sequence_length,
        }
    )

    model_dir = Path("04_Model_Development") / "GRU"
    model_dir.mkdir(parents=True, exist_ok=True)
    model.save(model_dir / f"gru_{args.subset}.keras")

    output_path = TABLES_DIR / f"gru_baseline_{args.subset}.json"
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
